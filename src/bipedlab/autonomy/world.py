"""Courses, range sensing and a kinematic stand-in for the walking robot (WP6-01).

* :class:`Course` = a mission plus box obstacles (JSON file, ``simulation/courses/``).
* :func:`add_obstacles` puts the boxes into a robot model (MuJoCo ``MjSpec``).
* :class:`MjRangeSensor` casts the beam fan from the trunk with ``mj_ray``; the real
  robot would need a range sensor (e.g. a ToF fan); none is in the BOM yet.
* :class:`KinematicRobot` is a unicycle that follows commands the way the runtime's
  gate passes them (same clamp, slew limit and timeout as ``runtime/src/gate.rs``) with
  a first-order lag and a yaw bias like the walking policy's drift. It lets the
  navigator be tested in seconds without a trained policy; it is not walking evidence.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from bipedlab.autonomy.mission import MissionError, Step, parse_mission
from bipedlab.autonomy.navigator import Pose2D, RangeFan, wrap

OBSTACLE_PREFIX = "obstacle_"


@dataclass(frozen=True)
class Box:
    """Axis-aligned box on the floor: centre (x, y), half sizes (hx, hy), height h (m).

    WP6-08: with ``speed`` > 0 the box moves back and forth between (x, y) and
    (to_x, to_y) at that speed (m/s), starting ``phase`` metres along the way; a
    stand-in for a person or a pet crossing the robot's path."""

    x: float
    y: float
    hx: float
    hy: float
    h: float = 0.3
    to_x: float | None = None
    to_y: float | None = None
    speed: float = 0.0
    phase: float = 0.0

    @property
    def moving(self) -> bool:
        return self.speed > 0 and self.to_x is not None and self.to_y is not None

    def at(self, t: float) -> Box:
        """The box where it is at time ``t`` (a static copy)."""
        if not self.moving:
            return self
        assert self.to_x is not None and self.to_y is not None
        dx, dy = self.to_x - self.x, self.to_y - self.y
        length = math.hypot(dx, dy)
        if length < 1e-9:
            return Box(self.x, self.y, self.hx, self.hy, self.h)
        d = (self.speed * t + self.phase) % (2 * length)
        f = (d if d <= length else 2 * length - d) / length
        return Box(self.x + f * dx, self.y + f * dy, self.hx, self.hy, self.h)


def boxes_at(boxes: Sequence[Box], t: float) -> list[Box]:
    return [b.at(t) for b in boxes]


@dataclass(frozen=True)
class Course:
    mission: list[Step]
    obstacles: list[Box]
    start: Pose2D = Pose2D(0.0, 0.0, 0.0)
    name: str = ""


def parse_course(data: Any, name: str = "") -> Course:
    if not isinstance(data, dict) or set(data) - {"mission", "obstacles", "start"}:
        raise MissionError("a course is {mission, obstacles?, start?}")
    boxes = []
    for i, b in enumerate(data.get("obstacles", [])):
        allowed = {"x", "y", "hx", "hy", "h", "to_x", "to_y", "speed", "phase"}
        if not isinstance(b, dict) or set(b) - allowed:
            raise MissionError(f"obstacle {i}: fields {sorted(allowed)}")
        box = Box(**{k: float(v) for k, v in b.items()})
        if min(box.hx, box.hy, box.h) <= 0:
            raise MissionError(f"obstacle {i}: sizes must be > 0")
        if box.speed < 0 or box.speed > 0.5 or (box.speed > 0 and not box.moving):
            raise MissionError(f"obstacle {i}: speed in [0, 0.5] m/s, with to_x and to_y")
        boxes.append(box)
    s = data.get("start", {})
    start = Pose2D(float(s.get("x", 0.0)), float(s.get("y", 0.0)),
                   math.radians(float(s.get("yaw_deg", 0.0))))  # fmt: skip
    return Course(parse_mission(data["mission"]), boxes, start, name)


def load_course(path: str | Path) -> Course:
    path = Path(path)
    return parse_course(json.loads(path.read_text()), path.stem)


def add_obstacles(xml_path: str | Path, boxes: Sequence[Box]) -> mujoco.MjModel:
    """The robot scene at ``xml_path`` with static boxes added to the world."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    for i, b in enumerate(boxes):
        if b.moving:  # a mocap body: moved by set_moving_obstacles, still collides
            body = spec.worldbody.add_body()
            body.name = f"{OBSTACLE_PREFIX}body_{i}"
            body.mocap = True
            body.pos = [b.x, b.y, b.h / 2]
            g = body.add_geom()
            g.name = f"{OBSTACLE_PREFIX}{i}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [b.hx, b.hy, b.h / 2]
            g.rgba = [0.85, 0.2, 0.2, 1.0]
            g.contype = 3
            g.conaffinity = 3
            continue
        g = spec.worldbody.add_geom()
        g.name = f"{OBSTACLE_PREFIX}{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [b.hx, b.hy, b.h / 2]
        g.pos = [b.x, b.y, b.h / 2]
        g.rgba = [0.8, 0.45, 0.2, 1.0]
        # Collide with the robot's servo boxes (contype 2) and feet (contype 1); the
        # default 0 / 0 made the boxes ghosts the legs walked through (found in MAC-59).
        g.contype = 3
        g.conaffinity = 3
    return spec.compile()


def set_moving_obstacles(
    m: mujoco.MjModel, d: mujoco.MjData, boxes: Sequence[Box], t: float
) -> None:
    """Puts every moving box of :func:`add_obstacles` where it is at time ``t``."""
    for i, b in enumerate(boxes):
        if b.moving:
            mid = m.body_mocapid[m.body(f"{OBSTACLE_PREFIX}body_{i}").id]
            now = b.at(t)
            d.mocap_pos[mid] = [now.x, now.y, b.h / 2]


def pose_from_data(m: mujoco.MjModel, d: mujoco.MjData) -> Pose2D:
    """Trunk pose (oracle): free joint position and the heading of its x axis."""
    w, x, y, z = d.qpos[3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return Pose2D(float(d.qpos[0]), float(d.qpos[1]), yaw)


class MjRangeSensor:
    """Horizontal beam fan from the trunk centre; ignores the robot's own geoms."""

    def __init__(self, m: mujoco.MjModel, fan: RangeFan, body: str = "trunk") -> None:
        self.m = m
        self.fan = fan
        self.body = m.body(body).id
        # Only geoms of other bodies than the robot (root != the robot's root) count.
        robot_root = m.body_rootid[self.body]
        self.robot_geoms = {
            g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == robot_root
        }
        self.floor = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE}

    def read(self, d: mujoco.MjData) -> list[float]:
        m = self.m
        origin = d.xpos[self.body].copy()
        pose = pose_from_data(m, d)
        out = []
        geomid = np.zeros(1, dtype=np.int32)
        for a in self.fan.angles:
            yaw = pose.yaw + a
            vec = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            r = self.fan.max_range
            # Re-cast past the robot's own geoms (and the floor, never hit horizontally).
            start = origin.copy()
            travelled = 0.0
            for _ in range(8):
                dist = mujoco.mj_ray(m, d, start, vec, None, 1, self.body, geomid)
                if dist < 0 or travelled + dist >= r:
                    break
                g = int(geomid[0])
                if g not in self.robot_geoms and g not in self.floor:
                    r = travelled + dist
                    break
                step = dist + 1e-4
                start = start + vec * step
                travelled += step
            out.append(float(r))
        return self.fan.apply_cones(out)


def ray_boxes_2d(x: float, y: float, yaw: float, boxes: Sequence[Box], max_range: float) -> float:
    """Distance along a 2D ray to the first box (slab method), or ``max_range``."""
    dx, dy = math.cos(yaw), math.sin(yaw)
    best = max_range
    for b in boxes:
        tmin, tmax = -math.inf, math.inf
        for o, dv, c, h in ((x, dx, b.x, b.hx), (y, dy, b.y, b.hy)):
            if abs(dv) < 1e-12:
                if not c - h <= o <= c + h:
                    tmin, tmax = math.inf, -math.inf
                    break
                continue
            t1, t2 = (c - h - o) / dv, (c + h - o) / dv
            tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
        if tmax >= max(tmin, 0.0):
            best = min(best, max(tmin, 0.0))
    return best


def box_clearance(x: float, y: float, boxes: Sequence[Box]) -> float:
    """Distance from a point to the nearest box (0 inside), or inf without boxes."""
    best = math.inf
    for b in boxes:
        ex = max(abs(x - b.x) - b.hx, 0.0)
        ey = max(abs(y - b.y) - b.hy, 0.0)
        best = min(best, math.hypot(ex, ey))
    return best


# Mirrors GateLimits::default() in runtime/src/gate.rs (checked by a unit test).
GATE_MAX = (0.3, 0.15, 1.0)
GATE_RATE = (0.5, 0.5, 2.0)
GATE_TIMEOUT_S = 0.5


@dataclass
class KinematicRobot:
    """Unicycle behind a gate mirror; ``tau`` lag, ``vx_gain`` tracking, ``wz_bias`` drift."""

    pose: Pose2D = Pose2D(0.0, 0.0, 0.0)
    tau: float = 0.3
    vx_gain: float = 0.9
    wz_bias: float = 0.06  # rad/s, the reference policy's straight-walk |wz| (MAC-54)
    # MAC-64: after the gate reaches (0, 0) the walking policy keeps stepping: trunk yaw
    # sways (up to ~0.66 rad/s) and drifts a few degrees net. ``stop_sway`` is the sway
    # amplitude (rad/s, 1.8 Hz, decaying with 2 s), ``stop_drift`` the net yaw rate
    # (rad/s, decaying with 1 s); both 0 = the robot stops dead.
    stop_sway: float = 0.0
    stop_drift: float = 0.0
    # WP6-13 runtime --hold-still AFTER:BLEND: the sway fades out over BLEND once the
    # robot has been stopped AFTER s (None = keeps stepping).
    hold_still: tuple[float, float] | None = None
    t: float = 0.0
    yaw_rate: float = 0.0  # what the gyro measures (bias not included)
    _stopped_s: float = -1.0  # < 0: has not walked yet
    _fresh: tuple[float, float, float] | None = None  # (t, vx, wz) last accepted
    _gate: list[float] = field(default_factory=lambda: [0.0, 0.0])
    _vel: list[float] = field(default_factory=lambda: [0.0, 0.0])

    def submit(self, vx: float, wz: float) -> None:
        if not (math.isfinite(vx) and math.isfinite(wz)):
            return
        vx = max(-GATE_MAX[0], min(GATE_MAX[0], vx))
        wz = max(-GATE_MAX[2], min(GATE_MAX[2], wz))
        self._fresh = (self.t, vx, wz)

    def step(self, dt: float) -> None:
        f = self._fresh
        target = (f[1], f[2]) if f is not None and self.t - f[0] <= GATE_TIMEOUT_S else (0.0, 0.0)
        for i, rate in enumerate((GATE_RATE[0], GATE_RATE[2])):
            delta = max(-rate * dt, min(rate * dt, target[i] - self._gate[i]))
            self._gate[i] += delta
        a = dt / (self.tau + dt)
        self._vel[0] += a * (self.vx_gain * self._gate[0] - self._vel[0])
        moving = abs(self._gate[0]) > 1e-3
        self._vel[1] += a * (self._gate[1] + (self.wz_bias if moving else 0.0) - self._vel[1])
        if moving or abs(self._gate[1]) > 1e-3:
            self._stopped_s = 0.0
        elif self._stopped_s >= 0.0:
            self._stopped_s += dt
        ts = self._stopped_s
        after = (
            self.stop_sway * math.sin(2 * math.pi * 1.8 * ts) * math.exp(-ts / 2.0)
            + self.stop_drift * math.exp(-ts / 1.0)
            if ts > 0
            else 0.0
        )
        if self.hold_still is not None and ts > self.hold_still[0]:
            after *= max(0.0, 1.0 - (ts - self.hold_still[0]) / self.hold_still[1])
        self.yaw_rate = self._vel[1] + after
        p = self.pose
        yaw = wrap(p.yaw + self.yaw_rate * dt)
        self.pose = Pose2D(p.x + self._vel[0] * math.cos(yaw) * dt,
                           p.y + self._vel[0] * math.sin(yaw) * dt, yaw)  # fmt: skip
        self.t += dt

    def ranges(self, fan: RangeFan, boxes: Sequence[Box]) -> list[float]:
        p = self.pose
        return fan.apply_cones(
            [ray_boxes_2d(p.x, p.y, p.yaw + a, boxes, fan.max_range) for a in fan.angles]
        )


def _free_path_exists(
    boxes: Sequence[Box],
    goal: tuple[float, float],
    radius: float,
    cell: float = 0.05,
    start_xy: tuple[float, float] = (0.0, 0.0),
    bounds: tuple[float, float, float, float] | None = None,
) -> bool:
    """Grid search (4-connected) from ``start_xy`` to ``goal`` for a disc of ``radius``
    inside ``bounds`` (x0, x1, y0, y1); default x in [-0.5, goal_x + 0.5], |y| <= 1.6."""
    x0, x1, y0, y1 = bounds or (-0.5, goal[0] + 0.5, -1.6, 1.6)
    xs = np.arange(x0, x1 + 1e-9, cell)
    ys = np.arange(y0, y1 + 1e-9, cell)
    free = np.array([[box_clearance(x, y, boxes) > radius for y in ys] for x in xs])

    def idx(px: float, py: float) -> tuple[int, int]:
        return int(round((px - xs[0]) / cell)), int(round((py - ys[0]) / cell))

    start, end = idx(*start_xy), idx(*goal)
    if not (free[start] and free[end]):
        return False
    seen = {start}
    todo = [start]
    while todo:
        i, j = todo.pop()
        if (i, j) == end:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (i + di, j + dj)
            if 0 <= n[0] < len(xs) and 0 <= n[1] < len(ys) and free[n] and n not in seen:
                seen.add(n)
                todo.append(n)
    return False


def random_course(
    seed: int, n_boxes: tuple[int, int] = (2, 5), passage: float = 0.2, movers: int = 0
) -> Course:
    """WP6-05: a seeded random course: go to (2-3 m, +-0.5 m), 2-5 boxes in between.

    Boxes keep 0.4 m from the start and the goal, and a disc of radius ``passage``
    (robot half width + margin) must fit through to the goal, so every course is
    solvable for the navigator's robot width; the sensors still see only part of it."""
    rng = np.random.default_rng([seed, 605])
    for _ in range(200):
        goal = (float(rng.uniform(2.0, 3.0)), float(rng.uniform(-0.5, 0.5)))
        boxes = []
        for _ in range(int(rng.integers(n_boxes[0], n_boxes[1] + 1))):
            b = Box(
                float(rng.uniform(0.5, goal[0] - 0.4)),
                float(rng.uniform(-1.0, 1.0)),
                float(rng.uniform(0.05, 0.3)),
                float(rng.uniform(0.05, 0.4)),
            )
            if min(box_clearance(0.0, 0.0, [b]), box_clearance(*goal, [b])) < 0.4:
                continue
            boxes.append(b)
        if boxes and _free_path_exists(boxes, goal, passage):
            # WP6-08: movers cross the start-goal line back and forth (not part of
            # the solvability check: they only block for a while).
            mrng = np.random.default_rng([seed, 608])
            for _ in range(movers):
                x = float(mrng.uniform(0.8, goal[0] - 0.5))
                y0, y1 = (-1.0, 1.0) if mrng.random() < 0.5 else (1.0, -1.0)
                size = float(mrng.uniform(0.08, 0.15))
                boxes.append(Box(x, y0, size, size, 0.3, to_x=x, to_y=y1,
                                 speed=float(mrng.uniform(0.06, 0.15)),
                                 phase=float(mrng.uniform(0.0, 4.0))))  # fmt: skip
            mission = parse_mission([{"go_to": {"x": goal[0], "y": goal[1]}}, {"stop": {}}])
            name = f"random_{seed}" + (f"_m{movers}" if movers else "")
            return Course(mission, boxes, Pose2D(0.0, 0.0, 0.0), name)
    raise RuntimeError(f"no solvable course for seed {seed}")


TOUR_ROOM = (-0.5, 3.5, -1.6, 1.6)  # x0, x1, y0, y1: a 4 m x 3.2 m room


def random_tour(
    seed: int,
    legs: int = 3,
    n_boxes: tuple[int, int] = (4, 8),
    passage: float = 0.2,
    pause_s: float = 2.0,
) -> Course:
    """WP6-09: a longer mission: ``legs`` random waypoints in a 4 m x 3.2 m room, each
    at least 1.5 m from the one before, then back to the start (so odometry error shows
    as the distance from home), with 4-8 random boxes. After each waypoint the robot
    stands ``pause_s``.

    Boxes keep 0.4 m from every waypoint and the start; every leg must be passable for
    a disc of ``passage``, inside the room (grid search)."""
    if legs < 1:
        raise ValueError("legs >= 1")
    rng = np.random.default_rng([seed, 609])
    x0, x1, y0, y1 = TOUR_ROOM
    for _ in range(200):
        points: list[tuple[float, float]] = [(0.0, 0.0)]
        while len(points) <= legs:
            p = (float(rng.uniform(0.5, x1 - 0.5)), float(rng.uniform(y0 + 0.4, y1 - 0.4)))
            if math.hypot(p[0] - points[-1][0], p[1] - points[-1][1]) >= 1.5:
                points.append(p)
        points.append((0.0, 0.0))
        boxes = []
        for _ in range(int(rng.integers(n_boxes[0], n_boxes[1] + 1))):
            b = Box(
                float(rng.uniform(x0 + 0.3, x1 - 0.3)),
                float(rng.uniform(y0 + 0.3, y1 - 0.3)),
                float(rng.uniform(0.05, 0.3)),
                float(rng.uniform(0.05, 0.3)),
            )
            if min(box_clearance(px, py, [b]) for px, py in points) < 0.4:
                continue
            boxes.append(b)
        if len(boxes) >= n_boxes[0] and all(
            _free_path_exists(boxes, b, passage, start_xy=a, bounds=TOUR_ROOM)
            for a, b in zip(points, points[1:], strict=False)
        ):
            steps: list[dict[str, Any]] = []
            for px, py in points[1:]:
                steps.append({"go_to": {"x": px, "y": py}})
                if pause_s > 0:  # stand still: lets odometry re-estimate the gyro bias
                    steps.append({"walk": {"vx": 0.0, "wz": 0.0, "seconds": pause_s}})
            mission = parse_mission([*steps, {"stop": {}}])
            return Course(mission, boxes, Pose2D(0.0, 0.0, 0.0), f"tour_{seed}_l{legs}")
    raise RuntimeError(f"no solvable tour for seed {seed}")
