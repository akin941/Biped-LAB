"""WP7-04: a person and a camera for the simulator, with the faults of real ones.

No picture is drawn: a detector would have to be trained on puppets to see them, and that
would say nothing about people. What is simulated is what a detector gives: late, noisy, blind
behind obstacles and at the edge of the picture, and sometimes nothing at all."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from bipedlab.autonomy.navigator import Pose2D, wrap
from bipedlab.autonomy.world import Box, boxes_at, ray_boxes_2d
from bipedlab.brain.follow import Sighting

BODY_M = 0.2  # half width of a person's legs for the range sensors


@dataclass(frozen=True)
class SimPerson:
    """Walks along ``path`` at ``speed`` from time ``start`` and then stays there. Has ``at``
    like a moving :class:`Box`, so the robot's range sensors see the person too."""

    path: tuple[tuple[float, float], ...]
    speed: float = 0.15  # m/s
    start: float = 0.0
    look: tuple[float, ...] = (1.0, 0.0, 0.0)
    moving: bool = True

    # What ``add_obstacles`` needs to put a body into the scene.
    hx: float = BODY_M
    hy: float = BODY_M
    h: float = 1.0

    @property
    def x(self) -> float:
        return self.path[0][0]

    @property
    def y(self) -> float:
        return self.path[0][1]

    def where(self, t: float) -> tuple[float, float]:
        left = max(0.0, t - self.start) * self.speed
        for (x, y), (nx, ny) in zip(self.path, self.path[1:], strict=False):
            leg = math.hypot(nx - x, ny - y)
            if left < leg:
                return x + left / leg * (nx - x), y + left / leg * (ny - y)
            left -= leg
        return self.path[-1]

    def at(self, t: float) -> Box:
        x, y = self.where(t)
        return Box(x, y, self.hx, self.hy, self.h)


@dataclass
class SimEyes:
    pose: Callable[[], Pose2D]  # the robot's true pose
    clock: Callable[[], float]
    people: Sequence[SimPerson]
    walls: Sequence[Box] = ()
    period: float = 0.15  # s between pictures (~7 a second, a Pi 5 without accelerator)
    delay: float = 0.2  # s from the picture to its result
    half_view: float = math.radians(31)
    far: float = 5.0
    miss: float = 0.1  # share of pictures in which a visible person is not found
    seed: int = 0
    _next: float = 0.0
    _late: deque[tuple[float, list[Sighting]]] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def _picture(self, t: float) -> list[Sighting]:
        p, out = self.pose(), []
        for who in self.people:
            x, y = who.where(t)
            d = math.hypot(x - p.x, y - p.y)
            b = wrap(math.atan2(y - p.y, x - p.x) - p.yaw)
            if d > self.far or abs(b) > self.half_view or self._rng.random() < self.miss:
                continue
            others = [*boxes_at(list(self.walls), t), *(o.at(t) for o in self.people if o != who)]
            if ray_boxes_2d(p.x, p.y, p.yaw + b, others, self.far) < d - BODY_M:
                continue
            look = tuple(float(v + self._rng.normal(0, 0.08)) for v in who.look)
            bearing, distance = b + self._rng.normal(0, 0.03), d * (1 + self._rng.normal(0, 0.08))
            out.append(Sighting(float(bearing), float(distance), look))
        return out

    def __call__(self) -> list[Sighting] | None:
        t = self.clock()
        if t >= self._next:
            self._next = t + self.period
            self._late.append((t + self.delay, self._picture(t)))
        return self._late.popleft()[1] if self._late and self._late[0][0] <= t else None
