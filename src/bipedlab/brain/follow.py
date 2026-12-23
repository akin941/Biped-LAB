"""WP7-04: "beni takip et": keep near one person, and stand when unsure who or where.

Works on :class:`Sighting` s (where a person appears from the camera), whoever makes them: a
detector on real pictures or the simulator. :class:`Tracker` holds on to the person who asked:
the next sighting must be where that person can have walked and look alike (the colours of the
clothes), otherwise it is somebody else.
:class:`Follow` keeps a goal ``KEEP_M`` short of the person for the navigator, which still
avoids obstacles; every speed limit and check of the session stays as it is."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from bipedlab.autonomy.mission import GoTo, Step, Stop, TurnTo
from bipedlab.autonomy.navigator import Pose2D, wrap

KEEP_M = 1.0  # distance to the person
START_M = 4.0  # someone further away than this did not mean this robot
WALK_M_S = 1.0  # how fast a person may move between two sightings
SLACK_M = 0.35  # measuring error of a sighting
UNSURE_S = 1.0  # without a sighting: stand
GIVE_UP_S = 10.0  # and give up
MOVE_M = 0.2  # the person must have moved this much before the robot does
FACE_RAD = math.radians(15)
SMOOTH = 0.4  # share of a new sighting in the place: one bad distance is no step
NOBODY = "Seni göremiyorum. Önüme geçer misin?"
MANY = "Birden fazla kişi görüyorum. Önüme yalnız sen geç."
ALIKE = 0.925  # cosine of two looks of the same person (measured, WP7-04)


@dataclass(frozen=True)
class Sighting:
    """One person in one picture: ``bearing`` rad (+ = left of the camera axis), ``distance`` m;
    ``look``: numbers for the appearance, e.g. a colour histogram (empty = not known)."""

    bearing: float
    distance: float
    look: tuple[float, ...] = ()


@dataclass
class Tracker:
    """The followed person's place in the odometry frame."""

    x: float
    y: float
    seen: float  # time of the last sighting
    look: tuple[float, ...] = ()

    @staticmethod
    def choose(t: float, pose: Pose2D, people: Sequence[Sighting]) -> Tracker | str:
        """Who says "follow me"? The one in front. Two equally good people: ask."""
        near = sorted((p for p in people if p.distance <= START_M), key=_centre)
        if not near:
            return NOBODY
        if len(near) > 1 and _centre(near[1]) - _centre(near[0]) < 0.35:
            return MANY
        x, y = _place(pose, near[0])
        return Tracker(x, y, t, near[0].look)

    def see(self, t: float, pose: Pose2D, people: Sequence[Sighting]) -> bool:
        """Takes the sighting that can be the same person; False if there is none, or if two
        can be (then it is better to stand than to run after a stranger)."""
        reach = SLACK_M + WALK_M_S * min(t - self.seen, 2.0)
        fits = []
        for p in people:
            x, y = _place(pose, p)
            away = math.dist((x, y), (self.x, self.y))
            if away <= reach and alike(p.look, self.look):
                fits.append((away, x, y, p.look))
        fits.sort()
        if not fits or (len(fits) > 1 and fits[1][0] - fits[0][0] < SLACK_M):
            return False
        _, x, y, look = fits[0]
        share = SMOOTH if t - self.seen < UNSURE_S else 1.0
        self.x += share * (x - self.x)
        self.y += share * (y - self.y)
        self.seen = t
        if len(look) == len(self.look):  # light and pose change slowly
            self.look = tuple(0.95 * a + 0.05 * b for a, b in zip(self.look, look, strict=True))
        return True


def alike(a: Sequence[float], b: Sequence[float]) -> bool:
    """Whether two looks can be one person; an unknown look can be anybody."""
    if len(a) != len(b) or not a:
        return True
    size = math.hypot(*a) * math.hypot(*b)
    return size > 0 and sum(x * y for x, y in zip(a, b, strict=True)) / size >= ALIKE


def _centre(p: Sighting) -> float:
    return abs(p.bearing) + 0.2 * p.distance


def _place(pose: Pose2D, p: Sighting) -> tuple[float, float]:
    a = pose.yaw + p.bearing
    return pose.x + p.distance * math.cos(a), pose.y + p.distance * math.sin(a)


@dataclass
class Follow:
    person: Tracker
    _goal: tuple[float, float] | None = field(default=None)

    def update(self, t: float, pose: Pose2D, people: Sequence[Sighting] | None) -> Step | None:
        """The step for now, or None to give up. ``people`` is None without a new picture."""
        if people is not None:
            self.person.see(t, pose, people)
        gone = t - self.person.seen
        if gone > GIVE_UP_S:
            return None
        dx, dy = self.person.x - pose.x, self.person.y - pose.y
        dist, bearing = math.hypot(dx, dy), math.atan2(dy, dx)
        if gone > UNSURE_S:  # no step, but a look to where the person was
            self._goal = None
            if abs(wrap(bearing - pose.yaw)) > FACE_RAD:
                return TurnTo(math.degrees(bearing))
            return Stop()
        if self._goal is None and dist < KEEP_M + MOVE_M:
            # Near enough: only turn towards the person. Never walk backwards from them.
            if abs(wrap(bearing - pose.yaw)) > FACE_RAD:
                return TurnTo(math.degrees(bearing))
            return Stop()
        if dist <= KEEP_M:
            self._goal = None
            return Stop()
        far = (dist - KEEP_M) / dist
        self._goal = (pose.x + dx * far, pose.y + dy * far)
        return GoTo(*self._goal, tolerance=0.05)
