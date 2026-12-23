"""WP7-02: a lasting connection to the robot that takes one wish after another.

``LiveMission`` runs one mission and hangs up, and the runtime stays locked to its first
client (ADR-0014). A robot one talks to needs the opposite: stay connected, stand and wait,
do what is asked, and drop it at once for something new. All of ``LiveMission``'s checks stay
in force the whole time, also while waiting: a fault, a silent or late robot ends the session."""

from __future__ import annotations

import math
import queue
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from bipedlab.autonomy import live, phrases
from bipedlab.autonomy.mission import GoTo, MissionError, Step, Stop, TurnTo, parse_mission
from bipedlab.autonomy.navigator import Navigator, Pose2D
from bipedlab.brain.intents import Intent

HOME = Pose2D(0.0, 0.0, 0.0)
_STAND: list[Step] = [Stop(0.0)]


def place(intent: Intent, pose: Pose2D, home: Pose2D = HOME) -> list[Step]:
    """The steps of a spoken mission, starting where the robot stands now.

    "İki metre ileri" is two metres from here; "eve dön" is where the session began."""
    steps: list[Step] = []
    at = pose
    for clause in intent.heard.split(", "):
        if clause == "eve don":
            step: Step = GoTo(home.x, home.y)
            steps.append(step)
            far = math.hypot(home.x - at.x, home.y - at.y) > 1e-6
            yaw = math.atan2(home.y - at.y, home.x - at.x) if far else at.yaw
            at = Pose2D(home.x, home.y, yaw)
            continue
        for s in parse_mission(phrases.plan_text(clause, at)):
            if isinstance(s, GoTo):
                at = Pose2D(s.x, s.y, at.yaw)
            elif isinstance(s, TurnTo):
                at = Pose2D(at.x, at.y, math.radians(s.heading_deg))
            elif clause != "dur" and s == Stop():
                continue  # plan_text ends every plan with one
            steps.append(s)
    # The schema has the last word here too: number of steps, distance from the start.
    return parse_mission([*map(_as_json, steps), {"stop": {}}])


def _as_json(s: Step) -> dict[str, Any]:
    name = {GoTo: "go_to", TurnTo: "turn_to", Stop: "stop"}[type(s)]
    return {name: asdict(s)}


class RobotSession(live.LiveMission):
    """``run`` blocks until ``close``, a fault or a lost robot; the other methods may be
    called from other threads. ``say`` gets one Turkish sentence whenever something is worth
    telling the person."""

    def __init__(self, sender: Any, say: Callable[[str], None] = print, **kw: Any) -> None:
        super().__init__(_STAND, sender, **kw)
        self.say = say
        self.busy = False
        self.finished = 0  # missions that reached their end
        self._wishes: queue.SimpleQueue[Intent | None] = queue.SimpleQueue()
        self._closing = False

    # --- from any thread ----------------------------------------------------------------

    def ask(self, intent: Intent) -> None:
        self._wishes.put(intent)

    def stop(self) -> None:
        self._wishes.put(Intent("stop"))

    def close(self) -> None:
        self._wishes.put(None)

    # --- the loop -----------------------------------------------------------------------

    def _start(self, steps: list[Step]) -> None:
        self.nav = Navigator(steps, self.nav.lim, self.fan)
        self._nav_t = 0.0

    def _take_wishes(self) -> None:
        while not self._wishes.empty():
            wish = self._wishes.get()
            if wish is None:
                self._closing = True
                return
            if wish.kind == "stop":
                self._start(_STAND)
                self._send(live.STOP)  # now, not at the next tick
                self.say("Durdum." if self.busy else "Zaten duruyorum.")
                self.busy = False
            elif wish.kind == "mission":
                try:
                    self._start(place(wish, self.odometry.pose))
                    self.busy = True
                except MissionError as e:  # e.g. further from the start than 20 m
                    self._start(_STAND)  # the old plan is not wanted any more either
                    self.busy = False
                    self.say(f"Bunu yapamam: {e}")

    def _loop(self) -> None:
        self._t0 = next_command = self.clock()
        while self.reason is None and not self._closing:
            now = self.clock()
            self._receive(now)
            self.reason = self.reason or self._overdue(now)
            if self.reason is not None:
                return
            self._take_wishes()
            if self.busy and (self.nav.status.done or self.nav.status.failed):
                failed = self.nav.status.failed
                self.finished += not failed
                self.say("Yapamadım, yol kapalı ya da süre doldu." if failed else "Bitti.")
                self.busy = False
                self._start(_STAND)
            if now >= next_command or (self.cmd != live.STOP and self._must_hold(now)):
                next_command = now + live.COMMAND_PERIOD_S - 1e-9
                self._command(now)
            self.sleep(live.POLL_S)

    def _overdue(self, now: float) -> str | None:
        # A session has no length: the mission's own step limits still apply.
        self.max_s = float("inf")
        return super()._overdue(now)
