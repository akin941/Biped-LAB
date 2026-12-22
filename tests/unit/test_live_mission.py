"""ADR-0016: a mission run from the status stream alone, against a Python fake robot.

The fake robot is the kinematic stand-in behind the gate mirror and the real packet
formats; the client is the real ``CommandSender`` on a fake or a real UDP socket. The
clock is fake: every sleep of the client lets the robot run that long, so a one-minute
mission takes a second."""

import hmac
import io
import json
import math
import socket
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from bipedlab import command_channel as cc
from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import live, runner, world
from bipedlab.autonomy import mission as ms
from bipedlab.autonomy.navigator import NavLimits, Pose2D, RangeFan
from bipedlab.autonomy.odometry import DeadReckoning, GateMirror, pose_error

ROOT = Path(__file__).resolve().parents[2]
COURSES = ROOT / "simulation/courses"
KEY = bytes(range(32))
SESSION = 0xBEEF
DT = 0.02
WALK = ms.parse_mission([{"walk": {"vx": 0.2, "wz": 0.0, "seconds": 20}}])


class FakeRobot:
    """The runtime's command channel, gate and status stream around a KinematicRobot."""

    addr = ("127.0.0.1", 9870)

    def __init__(self, obstacles=(), gyro_bias=0.0, n_ranges=3, **bot):
        self.bot = world.KinematicRobot(wz_bias=0.06, stop_sway=0.6, stop_drift=0.1, **bot)
        self.gate = GateMirror()
        self.fan = RangeFan.tof()
        self.obstacles = obstacles
        self.gyro_bias = gyro_bias
        self.n_ranges = n_ranges
        self.now = 0.0  # the clock both sides share
        self.steps = 0
        self.seq = 0
        self.peer = None
        self.last_command_seq = 0
        self.commands = []  # (t, vx, vy, wz) received
        self.gated = []  # (t, vx, wz) the gate's output
        self.sent = []
        self.closed_at = None
        self.min_clearance = math.inf
        self.change = lambda s: s  # a test's fault injection: status -> status / None
        self.on_sleep = lambda: None
        self.inbox = []  # datagrams waiting for the client: (bytes, sender)

    # the client's clock and socket

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.on_sleep()
        self.now += seconds
        while (self.steps + 1) * DT <= self.now + 1e-9:
            self.period()

    def sendto(self, buf, addr):
        assert addr == self.addr
        self.receive(buf, "client")

    def recvfrom(self, size):
        if not self.inbox:
            raise BlockingIOError
        buf, sender = self.inbox.pop(0)
        return buf[:size], sender

    def setblocking(self, flag):
        assert flag is False

    def close(self):
        self.closed_at = self.closed_at or self.now

    # the runtime's side

    def reply(self, buf, to):
        self.inbox.append((buf, self.addr))

    def receive(self, buf, sender):
        if buf[:4] == cc.HELLO:
            nonce = cc.HELLO_FMT.unpack(buf)[2]
            self.reply(cc.encode_welcome(KEY, nonce, SESSION), sender)
            return
        magic, version, session, seq, vx, vy, wz = cc.COMMAND_FMT.unpack(buf[:46])
        assert (magic, version, session) == (cc.COMMAND, cc.VERSION, SESSION)
        assert hmac.compare_digest(cc.tag(KEY, buf[:46]), buf[46:])
        assert seq > self.last_command_seq
        self.last_command_seq = seq
        self.peer = self.peer or sender
        self.commands.append((self.now, vx, vy, wz))
        self.gate.submit(self.bot.t, vx, wz)
        self.bot.submit(vx, wz)

    def period(self):
        self.steps += 1
        bot = self.bot
        vx, wz = self.gate.output(bot.t, DT)
        self.gated.append((self.now, vx, wz))
        boxes = world.boxes_at(self.obstacles, bot.t)
        p = bot.pose
        self.min_clearance = min(self.min_clearance, world.box_clearance(p.x, p.y, boxes))
        if self.peer is not None:
            h = p.yaw / 2
            ranges = self.fan.per_sensor(bot.ranges(self.fan, boxes))[: self.n_ranges]
            s = cc.RobotStatus(
                seq=self.seq + 1, step=self.steps, time=bot.t,
                quat=(math.cos(h), 0.0, 0.0, math.sin(h)),
                gyro=(0.0, 0.0, bot.yaw_rate + self.gyro_bias), command=(vx, 0.0, wz),
                ranges=tuple(ranges),
            )  # fmt: skip
            s = self.change(s)
            if s is not None:
                self.seq = s.seq
                self.sent.append(cc.encode_status(KEY, SESSION, s))
                self.reply(self.sent[-1], self.peer)
        bot.step(DT)


def client(robot, key=KEY):
    tx = cc.CommandSender(*robot.addr, key)
    tx.sock.close()
    tx.sock = robot
    return tx


def fly(robot, mission=WALK, tx=None, **kw):
    # 0.9 = the stand-in's walked / commanded speed (KinematicRobot.vx_gain).
    kw.setdefault("odometry", DeadReckoning(vx_gain=0.9))
    m = live.LiveMission(
        mission, tx or client(robot), clock=robot.clock, sleep=robot.sleep, **kw
    )  # fmt: skip
    return m, m.run()


def assert_stopped(robot, by):
    """The last moving command is not after ``by``; then zeros until the connection
    closes, with the gate back at zero."""
    moving = [i for i, c in enumerate(robot.commands) if c[1:] != (0.0, 0.0, 0.0)][-1]
    zeros = robot.commands[moving + 1 :]
    assert robot.commands[moving][0] <= by + 1e-6 and len(zeros) >= 10
    assert zeros[0][0] <= by + 0.1  # at once, or at the next tick after a finished step
    assert robot.closed_at == pytest.approx(zeros[0][0] + live.TAIL_S, abs=0.15)
    assert robot.gated[-1][1:] == (0.0, 0.0)


def after(robot, t, change):
    """Injects ``change`` into every status from robot time ``t`` on."""
    robot.change = lambda s: change(s) if s.time >= t else s


# --- missions complete ---------------------------------------------------------------


@pytest.mark.parametrize("name", ["square", "doorway", "obstacle"])
def test_course_completes_from_status_only(name):
    course = world.load_course(COURSES / f"{name}.json")
    robot = FakeRobot(course.obstacles, gyro_bias=0.005)
    m, r = fly(robot, course.mission)
    assert r["done"] and not r["failed"] and r["reason"] is None, r["reason"]
    assert r["steps_completed"] == r["steps_total"] == len(course.mission)
    assert robot.min_clearance >= 0.10
    # The estimate is dead reckoning: close to the truth, but not the truth.
    err = pose_error(m.odometry.pose, robot.bot.pose)[0]
    assert 1e-4 < err < max(0.15, 0.1 * r["est_path_m"])
    # Commands: 10 Hz, inside the gate's range, zero before the first status and at the end.
    assert len(robot.commands) == r["commands"] == pytest.approx(10 * robot.now, rel=0.05)
    for _, vx, vy, wz in robot.commands:
        assert abs(vx) <= cc.MAX[0] and vy == 0.0 and abs(wz) <= cc.MAX[2]
    assert robot.gated[-1][1:] == (0.0, 0.0) and robot.commands[-1][1:] == (0.0, 0.0, 0.0)
    assert m.sender.status_stats.rejected == m.sender.status_stats.foreign == 0


WIRE_S = 0.001  # real time given to a loopback datagram


class UdpRobot(FakeRobot):
    """The same robot on a real loopback socket."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.setblocking(False)
        self.addr = self.sock.getsockname()
        self.on_the_way = 0

    def reply(self, buf, to):
        self.sock.sendto(buf, to)
        self.on_the_way += 1

    def sleep(self, seconds):
        super().sleep(seconds)
        # The clock is fake but the socket is not: macOS delivers loopback datagrams a
        # moment after ``sendto``, which must not count as minutes of silence.
        if self.on_the_way:
            time.sleep(WIRE_S)
            self.on_the_way = 0

    def period(self):
        while True:
            try:
                self.receive(*self.sock.recvfrom(128))
            except BlockingIOError:
                break
        super().period()


def test_mission_over_a_real_udp_socket():
    robot = UdpRobot()
    try:
        steps = ms.parse_mission([{"go_to": {"x": 0.6, "y": 0.0}}, {"stop": {}}])
        m, r = fly(robot, steps, cc.CommandSender(*robot.addr, KEY))
    finally:
        robot.sock.close()
    assert r["done"], r["reason"]
    assert abs(robot.bot.pose.x - 0.6) < 0.15
    assert r["statuses"] >= robot.seq - 2 and robot.peer != robot.addr
    assert m.sender.sock.fileno() == -1  # closed


def test_only_zeros_before_the_first_status_and_while_settling():
    robot = FakeRobot()
    robot.change = lambda s: s if s.time >= 2.0 else None  # the stream starts late
    fly(robot, ms.parse_mission([{"walk": {"vx": 0.2, "wz": 0.0, "seconds": 1}}]))
    moving = [c for c in robot.commands if c[1:] != (0.0, 0.0, 0.0)]
    early = [c for c in robot.commands if c[0] < 2.0]
    assert len(early) >= 19 and all(c[1:] == (0.0, 0.0, 0.0) for c in early)
    assert moving and moving[0][0] >= 2.0 + live.SETTLE_S


def test_commands_are_cut_to_the_gate_limits():
    robot = FakeRobot()
    limits = NavLimits(vx_max=2.0, wz_max=9.0, k_heading=50.0)
    steps = ms.parse_mission([{"go_to": {"x": 1.0, "y": 0.0}}, {"turn_to": {"heading_deg": 170}}])
    _, r = fly(robot, steps, limits=limits, max_s=20.0)
    vx, wz = (max(abs(c[i]) for c in robot.commands) for i in (1, 3))
    assert (vx, wz) == (cc.MAX[0], cc.MAX[2])


def test_start_pose_and_gyro_bias_estimate():
    robot = FakeRobot(gyro_bias=0.01)
    robot.bot.stop_sway = robot.bot.stop_drift = 0.0
    steps = ms.parse_mission(
        [{"stop": {"seconds": 2}}, {"go_to": {"x": 1.0, "y": 2.5}}, {"stop": {}}]
    )
    m, r = fly(robot, steps, start=Pose2D(1.0, 2.0, math.pi / 2))
    assert r["done"] and r["est_end_pose"]["y"] == pytest.approx(2.45, abs=0.1)
    assert r["path"][0][1:3] == pytest.approx((1.0, 2.0), abs=1e-6)
    assert r["gyro_bias_updates"] >= 1 and r["gyro_bias_est"] == pytest.approx(0.01, abs=1e-3)


def test_lost_packets_do_not_lose_distance_or_heading():
    robot = FakeRobot()
    robot.change = lambda s: s if s.step % 7 == 0 else None  # 6 of 7 lost
    steps = ms.parse_mission([{"go_to": {"x": 1.0, "y": 0.0}}, {"turn_to": {"heading_deg": 90}}])
    m, r = fly(robot, steps)
    assert r["done"], r["reason"]
    assert pose_error(m.odometry.pose, robot.bot.pose)[0] < 0.15


# --- giving up -----------------------------------------------------------------------


@pytest.mark.parametrize("bit", range(8))
def test_any_latched_fault_bit_aborts_at_once(bit):
    robot = FakeRobot()
    after(robot, 3.0, lambda s: replace(s, bits=1 << bit | 1 << 10))
    _, r = fly(robot)
    assert r["failed"] and not r["done"] and "robot fault" in r["reason"]
    assert max(c[1] for c in robot.commands) > 0.1  # it was walking
    assert_stopped(robot, 3.0 + 2 * DT)


def test_event_bits_do_not_abort():
    robot = FakeRobot()
    robot.change = lambda s: replace(s, bits=rb.EVENT_SLEW_LIMIT | rb.EVENT_DERATE)
    _, r = fly(robot, ms.parse_mission([{"walk": {"vx": 0.1, "wz": 0.0, "seconds": 1}}]))
    assert r["done"], r["reason"]


def test_torque_off_aborts_at_once():
    robot = FakeRobot()
    after(robot, 3.0, lambda s: replace(s, torque_enable=False))
    _, r = fly(robot)
    assert r["reason"] == "torque is off"
    assert_stopped(robot, 3.0 + 2 * DT)


def test_fault_while_stopping_after_the_last_step_fails_the_mission():
    robot = FakeRobot()
    after(robot, 2.3, lambda s: replace(s, bits=rb.FAULT_TILT))
    _, r = fly(robot, ms.parse_mission([{"walk": {"vx": 0.2, "wz": 0.0, "seconds": 1}}]))
    assert r["steps_completed"] == 1 and not r["done"] and "tilt" in r["reason"]


def test_unknown_range_holds_then_resumes():
    robot = FakeRobot()
    nan = lambda s: replace(s, ranges=(s.ranges[0], math.nan, s.ranges[2]))  # noqa: E731
    robot.change = lambda s: nan(s) if 3.0 <= s.time < 5.0 else s
    steps = ms.parse_mission([{"walk": {"vx": 0.2, "wz": 0.0, "seconds": 4}}])
    m, r = fly(robot, steps)
    assert r["done"], r["reason"]
    held = [c for c in robot.commands if 3.0 + 2 * DT <= c[0] < 5.0]
    assert len(held) >= 19 and all(c[1] == 0.0 for c in held)
    # The held time does not count as walking time: ~4 s at 0.2 m/s in total.
    walked = sum(DT for _, vx, _ in robot.gated if vx > 0.19)
    assert walked == pytest.approx(3.3, abs=0.4)


def test_unknown_range_gives_up_after_3_s():
    robot = FakeRobot()
    after(robot, 3.0, lambda s: replace(s, ranges=(math.nan, 1.2, 1.2)))
    _, r = fly(robot)
    assert "range sensor" in r["reason"]
    stop = 3.0 + 2 * DT
    assert all(c[1:] == (0.0, 0.0, 0.0) for c in robot.commands if c[0] >= stop)
    assert robot.closed_at == pytest.approx(3.0 + live.UNKNOWN_ABORT_S + live.TAIL_S, abs=0.1)


def test_navigator_never_sees_nan_and_nothing_in_range_is_the_maximum():
    assert live.known_ranges((0.3, math.nan, 1.2), 1.2) is None
    assert live.known_ranges((0.3, -0.1, 1.2), 1.2) is None
    assert live.known_ranges((0.3, 8.19, math.inf), 1.2) == [0.3, 1.2, 1.2]


def test_silence_holds_then_gives_up():
    robot = FakeRobot()
    after(robot, 3.0, lambda s: None)
    _, r = fly(robot)
    assert "no status" in r["reason"]
    last = 3.0  # arrival of the last status, within a period
    walking = [c for c in robot.commands if c[1] > 0.1]
    assert walking[-1][0] <= last + live.LOST_HOLD_S
    zeros = [c for c in robot.commands if c[0] > walking[-1][0]]
    assert zeros[0][0] == pytest.approx(last + live.LOST_HOLD_S, abs=0.05)
    assert all(c[1:] == (0.0, 0.0, 0.0) for c in zeros)
    assert robot.closed_at == pytest.approx(last + live.LOST_ABORT_S + live.TAIL_S, abs=0.1)


def test_short_silence_is_survived():
    robot = FakeRobot()
    robot.change = lambda s: None if 3.0 <= s.time < 3.8 else s
    m, r = fly(robot, ms.parse_mission([{"go_to": {"x": 1.0, "y": 0.0}}]))
    assert r["done"], r["reason"]
    assert pose_error(m.odometry.pose, robot.bot.pose)[0] < 0.2


class SlowLink(FakeRobot):
    """Statuses pass a queue that lets ``rate`` per second through from 2 s to ``until``."""

    def __init__(self, *a, rate, until=math.inf, **kw):
        super().__init__(*a, **kw)
        self.rate, self.until = rate, until
        self.queue, self.next_out = [], 0.0

    def reply(self, buf, to):
        self.queue.append((buf, to))

    def sleep(self, seconds):
        super().sleep(seconds)
        slow = 2.0 <= self.now < self.until
        while self.queue and not (slow and self.now < self.next_out):
            super().reply(*self.queue.pop(0))
            if slow:
                self.next_out = max(self.next_out, self.now - 0.02) + 1 / self.rate


@pytest.mark.parametrize("rate", [45, 30, 10])
def test_a_link_that_queues_statuses_does_not_drive_on_old_ones(rate):
    robot = SlowLink([world.Box(1.6, 0.0, 0.05, 1.0)], rate=rate)
    acted_on = []

    def hook(s, info):
        if info["mission_command"] != (0.0, 0.0, 0.0):
            acted_on.append(robot.now - s.time)

    steps = ms.parse_mission([{"walk": {"vx": 0.2, "wz": 0.0, "seconds": 20}}])
    _, r = fly(robot, steps, on_status=hook)
    assert "late" in r["reason"]
    assert max(acted_on) < live.LOST_HOLD_S + 0.15 and robot.min_clearance > 0.1
    assert robot.gated[-1][1:] == (0.0, 0.0)


def test_a_queue_that_drains_is_survived():
    robot = SlowLink(rate=30, until=3.5)
    m, r = fly(robot, ms.parse_mission([{"go_to": {"x": 1.0, "y": 0.0}}]))
    assert r["done"], r["reason"]
    assert m.held_commands > 12  # it did hold, beyond settling
    assert pose_error(m.odometry.pose, robot.bot.pose)[0] < 0.2


def test_outages_do_not_lengthen_a_timed_walk():
    def walked(change):
        robot = FakeRobot()
        robot.change = change
        _, r = fly(robot, ms.parse_mission([{"walk": {"vx": 0.2, "wz": 0.0, "seconds": 10}}]))
        assert r["done"], r["reason"]
        return robot.bot.pose.x

    # 0.4 s without a status in every second.
    lossy = walked(lambda s: None if s.time > 2 and s.time % 1.0 < 0.4 else s)
    assert lossy <= 1.1 * walked(lambda s: s)


def test_mission_time_is_limited():
    robot = FakeRobot()
    _, r = fly(robot, max_s=5.0)
    assert r["reason"] == "mission not finished in 5 s"
    assert robot.closed_at == pytest.approx(5.0 + live.TAIL_S, abs=0.2)


def test_navigator_failure_is_reported():
    robot = FakeRobot([world.Box(1.0, 0.0, 0.05, 1.0)])
    _, r = fly(robot)
    assert r["failed"] and "walk blocked" in r["reason"]
    assert robot.min_clearance > 0.10


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda s: replace(s, ranges=()), "0 range sensors"),
        (lambda s: replace(s, gyro=(0.0, 0.0, math.nan)), "non-finite"),
        (lambda s: replace(s, time=math.nan), "non-finite"),
        (lambda s: replace(s, time=s.time - 2.5), "clock jumped"),
        (lambda s: replace(s, time=s.time + 2.5), "clock jumped"),
    ],
)
def test_unusable_status_aborts(change, why):
    robot = FakeRobot()
    after(robot, 3.0, change)
    _, r = fly(robot)
    assert why in r["reason"]
    assert_stopped(robot, 3.0 + 2 * DT)
    json.dumps(r, allow_nan=False)


def test_no_welcome_and_no_status():
    robot = FakeRobot()
    _, r = fly(robot, tx=client(robot, bytes(32)))  # wrong key: every welcome fails
    assert "no answer" in r["reason"] and robot.commands == [] and robot.closed_at
    robot = FakeRobot()
    robot.change = lambda s: None  # runtime without --status
    _, r = fly(robot)
    assert r["reason"].startswith("no status") and robot.closed_at
    assert robot.commands and all(c[1:] == (0.0, 0.0, 0.0) for c in robot.commands)


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_interrupt_and_crash_stop_the_robot(error):
    robot = FakeRobot()

    def boom():
        if robot.now >= 3.0:
            robot.on_sleep = lambda: None
            raise error

    robot.on_sleep = boom
    if error is KeyboardInterrupt:
        _, r = fly(robot)
        assert r["reason"] == "interrupted" and not r["done"]
    else:
        with pytest.raises(RuntimeError):
            fly(robot)
    assert robot.commands[-1][0] > 3.8
    assert_stopped(robot, 3.0 + DT)


def test_broken_hook_stops_the_robot_and_is_not_called_again():
    robot = FakeRobot()
    calls = []

    def hook(status, info):
        calls.append(status.time)
        if status.time >= 3.0:
            raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        fly(robot, on_status=hook)
    assert calls[-1] == pytest.approx(3.0, abs=DT)
    assert_stopped(robot, 3.0 + DT)


def test_unreachable_network_is_lost_packets_not_a_crash():
    robot = FakeRobot()
    tx = client(robot)
    send = robot.sendto

    def sendto(buf, addr):
        if 3.0 <= robot.now < 3.6:
            raise OSError(101, "Network is unreachable")
        send(buf, addr)

    robot.sendto = sendto
    _, r = fly(robot, ms.parse_mission([{"walk": {"vx": 0.2, "wz": 0.0, "seconds": 3}}]), tx)
    assert r["done"], r["reason"]


# --- forged, replayed and foreign statuses -------------------------------------------


def test_forged_replayed_and_foreign_statuses_change_nothing():
    clean = FakeRobot()
    steps = ms.parse_mission([{"go_to": {"x": 1.0, "y": 0.0}}, {"stop": {}}])
    m0, r0 = fly(clean, steps)

    robot = FakeRobot()
    bad = cc.RobotStatus(
        seq=10**9, step=1, time=0.5, quat=(1.0, 0.0, 0.0, 0.0), gyro=(0.0, 0.0, 3.0),
        command=(0.3, 0.0, 1.0), bits=1, torque_enable=False, ranges=(0.1, 0.1, 0.1),
    )  # fmt: skip
    injected = {"rejected": 0, "stale": 0, "foreign": 0}

    def attack():
        if len(robot.sent) < 20:
            return
        good = robot.sent[-1]
        flipped = good[:60] + bytes([good[60] ^ 1]) + good[61:]
        forged = [cc.encode_status(bytes(32), SESSION, bad), flipped, good[:-1], b"", b"x" * 1500]
        forged.append(cc.encode_status(KEY, SESSION - 1, bad))  # recorded in another run
        robot.inbox += [(b, robot.addr) for b in forged]
        robot.inbox.append((robot.sent[5], robot.addr))
        robot.inbox.append((cc.encode_status(KEY, SESSION, bad), ("10.0.0.9", 9870)))
        robot.inbox.append((cc.encode_status(KEY, SESSION, bad), ("127.0.0.1", 9999)))
        for k, n in (("rejected", len(forged)), ("stale", 1), ("foreign", 2)):
            injected[k] += n

    robot.on_sleep = attack
    m, r = fly(robot, steps)
    assert r == r0 and r["done"]
    stats = m.sender.status_stats
    # The last injection comes after the last poll.
    assert 0 <= injected["rejected"] - stats.rejected <= 6 and stats.rejected > 1000
    assert injected["foreign"] - stats.foreign <= 2 and injected["stale"] - stats.stale <= 1
    assert stats.accepted == m0.sender.status_stats.accepted


def test_forged_statuses_do_not_hide_a_silent_robot():
    robot = FakeRobot()
    after(robot, 3.0, lambda s: None)
    robot.on_sleep = lambda: robot.sent and robot.inbox.append((robot.sent[-1], robot.addr))
    _, r = fly(robot)
    assert "no status" in r["reason"]


# --- hook, log, scripts --------------------------------------------------------------


def test_hook_and_log():
    robot = FakeRobot([world.Box(1.2, 0.0, 0.05, 0.05)])
    robot.change = lambda s: replace(s, ranges=(math.nan, 1.2, 1.2)) if s.step == 80 else s
    seen, log = [], io.StringIO()
    steps = ms.parse_mission([{"walk": {"vx": 0.1, "wz": 0.0, "seconds": 2}}])
    _, r = fly(robot, steps, on_status=lambda s, i: seen.append((s, i)), log=log)
    assert r["done"], r["reason"]
    assert len(seen) == r["statuses"]
    status, info = seen[-40]
    assert set(info) == {"pose", "step", "mission_command", "front"}
    assert info["front"] == status.ranges[1] < 1.2 and info["pose"].x > 0.05
    assert [i["front"] for s, i in seen if math.isnan(s.ranges[0])] == [None]
    lines = [json.loads(x) for x in log.getvalue().splitlines()]
    assert sum("cmd" in x for x in lines) == r["commands"] - 11  # not the tail
    statuses = [x["status"] for x in lines if "status" in x]
    assert len(statuses) == r["statuses"] and "NaN" not in log.getvalue()
    assert [s["ranges"][0] for s in statuses if s["step"] == 80] == [None]


def _script(*args):
    cmd = [sys.executable, str(ROOT / "scripts/robot_mission.py"), *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60)


def test_script_dry_run_and_refusals(tmp_path):
    r = _script("robot.invalid:9870", "--say", "2 metre ileri git, eve dön", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["mission"][0] == {"go_to": {"x": 2.0, "y": 0.0}}
    r = _script("127.0.0.1:9", "--say", "uç")
    assert r.returncode == 2 and "refused" in r.stderr and r.stdout == ""


def test_script_refuses_before_connecting(tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("rm", ROOT / "scripts/robot_mission.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    say = ["--say", "1 metre ileri"]
    bad = tmp_path / "bad.json"
    bad.write_text('{"mission": [{"fly": {}}]}')
    for args in (
        ["192.168.1.20:9870", *say],  # no key on the network
        ["127.0.0.1", *say],
        ["127.0.0.1:0", *say],
        ["127.0.0.1:9870", *say, "--command-key", str(tmp_path / "none.hex")],
        ["127.0.0.1:9870", str(bad)],
        ["127.0.0.1:9870", str(tmp_path / "none.json")],
    ):
        assert rm.main(args) == 2, args
        assert "refused" in capsys.readouterr().err
    for args in (["127.0.0.1:9870"], ["127.0.0.1:9870", *say, "--odom-vx-gain", "nan"]):
        with pytest.raises(SystemExit) as e:
            rm.main(args)
        assert e.value.code == 2


def test_the_estimate_is_compared_from_where_the_mission_began():
    # The robot turned 90 deg and slid 0.3 m before the client came, then walked 2 m
    # "ahead" by its own estimate and 0.1 m further in truth, now along +y.
    robot = {"passed": True, "path": [(0.0, 0.0, 0.0, 0.0), (1.0, 0.3, 0.0, math.pi / 2)]}
    robot["path"] += [(1.0 + k, 0.3, 0.7 * k, math.pi / 2) for k in (1, 2, 3)]
    client = {"done": True, "path": [(1.0 + k, 2.0 / 3 * k, 0.0, 0.0) for k in range(4)]}
    r = runner.compare_with_truth(client, robot)
    assert r["final_pose_error_m"] == pytest.approx(0.1) == r["max_pose_error_m"]
    assert r["final_heading_error_deg"] == 0.0 and r["path_m"] == pytest.approx(2.1)
    assert r["moved_before_start_m"] == 0.3 and r["turned_before_start_deg"] == 90.0
    assert r["passed"] and r["allowed_m"] == 0.21
    robot["path"][-1] = (4.0, 0.6, 2.1, math.pi / 2)  # and 0.3 m to its right
    r = runner.compare_with_truth(client, robot)
    assert not r["passed"] and r["final_pose_error_m"] == pytest.approx(
        math.hypot(0.1, 0.3), abs=1e-3
    )
    with pytest.raises(ValueError, match="same run"):
        runner.compare_with_truth({"done": True, "path": [(9.0, 0, 0, 0)]}, robot)
