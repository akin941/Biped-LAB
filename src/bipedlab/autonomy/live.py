"""Run a mission on a robot in another process, real or simulated (ADR-0016).

:class:`LiveMission` is the navigator and dead reckoning fed only by the runtime's
status stream (``biped-runtime --status``): its clock, gyro, gate output and range
sensors. Nothing here knows whether the robot is MuJoCo (``scripts/sim_robot.py``) or
hardware, and nothing here is safety-critical: the gate, the supervisor and the MCU
stop the robot whatever this process does. It stops the robot by sending zero and
finally by silence (the gate's 0.5 s timeout).

What it does when things go wrong is fixed, not configurable per mission:

====================================  =================================================
a range sensor has no reading (NaN)   zero until every sensor reads again; gives up after
                                      ``UNKNOWN_ABORT_S``
no status for ``LOST_HOLD_S``         zero; gives up after ``LOST_ABORT_S``
statuses ``LOST_HOLD_S`` late         zero until they are current again; gives up when
                                      ``LOST_ABORT_S`` late, or after ``UNKNOWN_ABORT_S``
torque off, or a fault bit latched    gives up at once
mission longer than ``max_s``         gives up
====================================  =================================================

These limits run on this computer's clock; odometry and the navigator run on the time in
the status. The mission's own time (walk and stop seconds, step timeouts) stands still
while the robot stands held for a missing reading, so a held walk is not cut short.

"Late" is how far the robot's clock has fallen behind this computer's since the most
prompt status: a link that queues packets keeps delivering, but the robot is no longer
where the statuses say. A simulator too slow for real time looks the same.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol, TextIO

from bipedlab.autonomy.mission import Step
from bipedlab.autonomy.navigator import Navigator, NavLimits, Pose2D, RangeFan
from bipedlab.autonomy.odometry import DeadReckoning
from bipedlab.command_channel import MAX, RobotStatus
from bipedlab.telemetry.runtime_log import FAULT_NAMES

COMMAND_PERIOD_S = 0.1  # 10 Hz; the gate's timeout is 0.5 s
POLL_S = 0.01
CONNECT_S = 5.0  # for the welcome, then again for the first status
SETTLE_S = 1.0  # stand still this long (robot time) before the mission starts
UNKNOWN_ABORT_S = 3.0
LOST_HOLD_S = 0.3
LOST_ABORT_S = 1.0
TAIL_S = 1.0  # zeros after the end; the gate ramps to zero in at most 0.6 s

StatusHook = Callable[[RobotStatus, dict[str, Any]], None]
STOP = (0.0, 0.0)


class Transport(Protocol):
    """What :class:`bipedlab.command_channel.CommandSender` offers; nothing blocks."""

    def poll_connect(self) -> bool: ...
    def poll_status(self) -> list[RobotStatus]: ...
    def send(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None: ...
    def close(self) -> None: ...


def known_ranges(ranges: Sequence[float], max_range: float) -> list[float] | None:
    """The readings cut to the sensor's maximum (= nothing in range), or None if any of
    them is not a distance: NaN is "no reading", never "free" (ADR-0016)."""
    if any(math.isnan(r) or r < 0 for r in ranges):
        return None
    return [min(r, max_range) for r in ranges]


def fault_names(faults: int) -> str:
    names = [FAULT_NAMES.get(1 << b, f"bit {b}") for b in range(8) if faults & (1 << b)]
    return ", ".join(names)


def _json(value: Any) -> Any:
    """Strict JSON: NaN and inf become null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list | tuple):
        return [_json(v) for v in value]
    return value


class LiveMission:
    """One mission over one connection; call :meth:`run` once.

    ``fan`` is the sensors' geometry, one status range per cone. ``on_status`` gets every
    new status with ``{"pose", "step", "mission_command", "front"}`` (the keys
    ``telemetry.live.sample_from_status`` reads); ``log`` gets one JSON line per status
    and per command."""

    def __init__(
        self,
        mission: Sequence[Step],
        sender: Transport,
        start: Pose2D | None = None,
        limits: NavLimits | None = None,
        fan: RangeFan | None = None,
        odometry: DeadReckoning | None = None,
        max_s: float = 120.0,
        on_status: StatusHook | None = None,
        log: TextIO | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.fan = fan or RangeFan.tof()
        self.n_ranges = len(self.fan.cones or self.fan.angles)
        self.nav = Navigator(mission, limits, self.fan)
        self.odometry = odometry or DeadReckoning()
        self.odometry.pose = start or Pose2D(0.0, 0.0, 0.0)
        self.sender = sender
        self.max_s = max_s
        self.on_status = on_status
        self.log = log
        self.clock = clock
        self.sleep = sleep

        self.reason: str | None = None  # why it gave up
        self.status: RobotStatus | None = None  # the newest one
        self.readings: list[float] | None = None  # its ranges, None if any is unknown
        self.cmd = STOP
        self.commands = 0
        self.statuses = 0
        self.held_commands = 0
        self.path: list[tuple[float, float, float, float]] = []  # t, x, y, yaw at 10 Hz
        self.first_time = 0.0  # robot clock of the first status
        self._t0 = 0.0  # local clock: connected (then: first status)
        self._last_rx = 0.0
        self._offset = math.inf  # least (local clock - robot clock) of any status
        self._lag = 0.0  # how late the newest status is, against that
        self._late_since: float | None = None
        self._known_at = 0.0  # local clock: last status with every range known
        self._holding = True
        self._nav_t = 0.0

    # --- inputs -----------------------------------------------------------------------

    def _bad_status(self, s: RobotStatus) -> str | None:
        """Why this status ends the mission, if it does."""
        if s.faults:
            return f"robot fault: {fault_names(s.faults)}"
        if not s.torque_enable:
            return "torque is off"
        if not all(math.isfinite(v) for v in (s.time, s.gyro[2], *s.command)):
            return "status with a non-finite clock, gyro or command"
        if len(s.ranges) != self.n_ranges:
            return f"robot reports {len(s.ranges)} range sensors, need {self.n_ranges} (--tof?)"
        if self.status is not None and not 0 <= s.time - self.status.time <= LOST_ABORT_S:
            return f"robot clock jumped from {self.status.time:.2f} to {s.time:.2f} s"
        return None

    def _receive(self, now: float) -> None:
        for s in self.sender.poll_status():
            prev, bad = self.status, self._bad_status(s)
            self.reason = self.reason or bad
            self.statuses += 1
            self._last_rx = now
            if bad is None:
                if prev is None:
                    self.first_time = s.time
                    self._t0 = self._known_at = now
                else:
                    self._odometry(prev, s)
                self.readings = known_ranges(s.ranges, self.fan.max_range)
                if self.readings is not None:
                    self._known_at = now
                self.status = s
                self._offset = min(self._offset, now - s.time)
                self._lag = now - s.time - self._offset
            self._report(s)
        if self._lag <= LOST_HOLD_S:
            self._late_since = None
        elif self._late_since is None:
            self._late_since = now

    def _odometry(self, prev: RobotStatus, s: RobotStatus) -> None:
        # The gate's output of the previous period drove the interval up to this gyro
        # reading; over a gap (lost packets) the mean of both ends is the better guess.
        dt = s.time - prev.time
        vx, wz, rate = prev.command[0], prev.command[2], s.gyro[2]
        if s.step - prev.step > 1:
            vx, wz = (vx + s.command[0]) / 2, (wz + s.command[2]) / 2
            rate = (prev.gyro[2] + rate) / 2
        self.odometry.update(dt, vx, rate, wz)
        # Walking time: also what the robot still walked after a hold or a gap began.
        if not self._holding or prev.command[0] != 0.0 or prev.command[2] != 0.0:
            self._nav_t += dt

    def _report(self, s: RobotStatus) -> None:
        if self.log is not None:
            fields = {k: _json(v) for k, v in vars(s).items()}
            self.log.write(json.dumps({"status": fields}) + "\n")
        if self.on_status is not None:
            self.on_status(s, self.info())

    def info(self) -> dict[str, Any]:
        front = None
        if self.readings is not None:
            beams = self.fan.per_beam(self.readings)
            front = min(zip(self.fan.angles, beams, strict=True), key=lambda b: abs(b[0]))[1]
        return {
            "pose": self.odometry.pose,
            "step": self.nav.status.step,
            "mission_command": (self.cmd[0], 0.0, self.cmd[1]),
            "front": front,
        }

    # --- outputs ----------------------------------------------------------------------

    def _send(self, cmd: tuple[float, float]) -> None:
        if not (math.isfinite(cmd[0]) and math.isfinite(cmd[1])):
            raise ValueError(f"non-finite command {cmd}")  # ends as any crash does: zeros
        vx = max(-MAX[0], min(MAX[0], cmd[0]))
        wz = max(-MAX[2], min(MAX[2], cmd[1]))
        self.cmd = (vx, wz)
        self.commands += 1
        # No route for a moment (Wi-Fi) is a lost packet; lost statuses decide the rest.
        with contextlib.suppress(OSError):
            self.sender.send(vx, 0.0, wz)

    def _must_hold(self, now: float) -> bool:
        """Too little is known to move, or what is known is old."""
        if self.status is None or self.readings is None:
            return True
        return max(self._lag, now - self._last_rx) > LOST_HOLD_S

    def _command(self, now: float) -> None:
        s, readings = self.status, self.readings
        settling = s is not None and s.time - self.first_time < SETTLE_S
        self._holding = self._must_hold(now) or settling
        if self._holding or s is None or readings is None:
            self.held_commands += 1
            self._send(STOP)
        else:
            beams = self.fan.per_beam(readings)
            self._send(self.nav.update(self._nav_t, self.odometry.pose, beams))
        if s is not None:
            p = self.odometry.pose
            self.path.append((s.time, p.x, p.y, p.yaw))
        if self.log is not None:
            entry = {"t": None if s is None else s.time, "cmd": self.cmd, "hold": self._holding}
            self.log.write(json.dumps(entry) + "\n")

    # --- loop -------------------------------------------------------------------------

    def _connect(self) -> None:
        start = self.clock()
        while self.clock() - start <= CONNECT_S:
            with contextlib.suppress(OSError):  # no route yet
                if self.sender.poll_connect():
                    return
            self.sleep(POLL_S)
        self.reason = "no answer from the robot (address, key, or runtime not running?)"

    def _overdue(self, now: float) -> str | None:
        if self.status is None:
            if now - self._t0 > CONNECT_S:
                return "no status (runtime without --status, or locked on another client?)"
            return None
        if now - self._last_rx > LOST_ABORT_S:
            return f"no status for {LOST_ABORT_S:g} s"
        late = self._late_since is not None and now - self._late_since > UNKNOWN_ABORT_S
        if self._lag > LOST_ABORT_S or late:
            return f"statuses arrive {self._lag:.1f} s late (slow network or simulator)"
        if now - self._known_at > UNKNOWN_ABORT_S:
            return f"range sensor without a reading for {UNKNOWN_ABORT_S:g} s"
        if now - self._t0 > self.max_s:
            return f"mission not finished in {self.max_s:g} s"
        return None

    def _loop(self) -> None:
        self._t0 = next_command = self.clock()
        while self.reason is None and not (self.nav.status.done or self.nav.status.failed):
            now = self.clock()
            self._receive(now)
            self.reason = self.reason or self._overdue(now)
            if self.reason is not None:
                return
            # Zeros are sent from the start: the runtime answers only the peer whose
            # valid command it saw first. A hold does not wait for the next tick.
            if now >= next_command or (self.cmd != STOP and self._must_hold(now)):
                next_command = now + COMMAND_PERIOD_S - 1e-9
                self._command(now)
            self.sleep(POLL_S)

    def _tail(self, crashed: bool) -> None:
        """Zeros for a moment; unless crashed, keeps listening while the robot stops."""
        end = self.clock() + TAIL_S
        while (now := self.clock()) < end:
            self._send(STOP)
            until = min(end, now + COMMAND_PERIOD_S - 1e-9)
            while self.clock() < until:
                if not crashed:
                    self._receive(self.clock())
                self.sleep(POLL_S)

    def run(self) -> dict[str, Any]:
        """Runs the mission and closes the connection; Ctrl-C gives it up, any other
        exception stops the robot and is raised again."""
        connected = crashed = False
        try:
            try:
                self._connect()
                connected = self.reason is None
                if connected:
                    self._loop()
            except KeyboardInterrupt:
                self.reason = "interrupted"
            except BaseException:
                crashed = True
                raise
            finally:
                if connected:
                    with contextlib.suppress(KeyboardInterrupt):  # a second one: be silent now
                        self._tail(crashed)
        finally:
            self.sender.close()
        return self.result()

    def result(self) -> dict[str, Any]:
        nav, odo, p = self.nav.status, self.odometry, self.odometry.pose
        reason = self.reason or nav.failed
        if reason is None and not nav.done:
            reason = "not finished"
        return {
            "done": reason is None,
            "failed": reason is not None,
            "reason": reason,
            "steps_completed": nav.step,
            "steps_total": len(self.nav.mission),
            "events": nav.events,
            "time_s": 0.0 if self.status is None else self.status.time - self.first_time,
            "est_end_pose": {"x": p.x, "y": p.y, "yaw_deg": math.degrees(p.yaw)},
            "est_path_m": round(odo.distance, 3),
            "path": self.path,
            "gyro_bias_updates": odo.bias_updates,
            "gyro_bias_est": round(odo.gyro_bias_est, 5),
            "min_front_range_m": None if math.isinf(self.nav.min_front) else self.nav.min_front,
            "statuses": self.statuses,
            "commands": self.commands,
            "held_commands": self.held_commands,
        }
