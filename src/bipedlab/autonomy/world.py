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
    """Axis-aligned box on the floor: centre (x, y), half sizes (hx, hy), height h (m)."""

    x: float
    y: float
    hx: float
    hy: float
    h: float = 0.3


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
        if not isinstance(b, dict) or set(b) - {"x", "y", "hx", "hy", "h"}:
            raise MissionError(f"obstacle {i}: fields x, y, hx, hy, h")
        box = Box(**{k: float(v) for k, v in b.items()})
        if min(box.hx, box.hy, box.h) <= 0:
            raise MissionError(f"obstacle {i}: sizes must be > 0")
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
    t: float = 0.0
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
        p = self.pose
        yaw = wrap(p.yaw + self._vel[1] * dt)
        self.pose = Pose2D(p.x + self._vel[0] * math.cos(yaw) * dt,
                           p.y + self._vel[0] * math.sin(yaw) * dt, yaw)  # fmt: skip
        self.t += dt

    def ranges(self, fan: RangeFan, boxes: Sequence[Box]) -> list[float]:
        p = self.pose
        return fan.apply_cones(
            [ray_boxes_2d(p.x, p.y, p.yaw + a, boxes, fan.max_range) for a in fan.angles]
        )
