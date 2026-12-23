"""Mission navigator (WP6-01): mission steps + pose + range readings -> (vx, wz).

Runs off the real-time path (10 Hz here); its output is a request that still goes
through the runtime's command gate (``runtime/src/gate.rs``: clamp, slew limit,
0.5 s timeout to zero). Obstacle avoidance is a follow-the-gap rule on a fan of
horizontal range beams: among beam directions that are clear for the robot's width,
steer to the one nearest the goal bearing; slow down as the way ahead closes; turn
in place when nothing is clear.

The pose is an input. In simulation it is the trunk's true pose (an oracle); the
real robot has no position estimate yet, so ``go_to`` / ``turn_to`` on hardware wait
for odometry or a localisation source (Phase 6 gate, after Phase 5).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from bipedlab.autonomy.mission import GoTo, Step, Stop, TurnTo, Walk


def wrap(a: float) -> float:
    """Angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class NavLimits:
    vx_max: float = 0.2  # m/s; the reference policy walks 0.15-0.25
    wz_max: float = 0.6  # rad/s
    k_heading: float = 1.5  # wz per rad of heading error
    slow_radius: float = 0.3  # m, vx ramps down inside this distance to a goal
    turn_in_place: float = math.radians(50)  # |heading error| above which vx = 0
    # Obstacles (all m): robot half width incl. margin, stop / slow distances.
    half_width: float = 0.15  # trunk+legs fit in ~0.09 m (bounding spheres)
    stop_dist: float = 0.25
    slow_dist: float = 0.6
    clear_dist: float = 0.8  # a beam is "clear" if free this far (or past the goal)
    # WP6-03 (MAC-59): with coarse ToF cones two gaps can tie and the choice flips side
    # every update, so the robot turns back and forth on the spot. Switching side costs
    # this many radians of extra heading, and a turn on the spot keeps its direction.
    switch_cost: float = 0.6
    # Prefer headings that stay free further (towards the goal distance, up to the
    # sensor range): rad of extra cost per metre short. Without it a heading that is
    # free for clear_dist but then meets a wall ties with an open doorway.
    shortfall_cost: float = 1.0
    # WP6-06: remember range hits (world frame, from the pose the navigator is given)
    # for this many seconds, so a box that left a narrow sensor cone still blocks;
    # 0 = off. Hits on a 2 cm grid, at most memory_points of them.
    memory_s: float = 5.0
    memory_points: int = 300
    # WP6-14: track clusters of current hits; a cluster that has moved consistently
    # (>= predict_min_speed over 3 readings) also blocks where it will be over the
    # next predict_s seconds. 0 = off, the default: in the cloud kinematic test 1 s
    # helps random movers a little (tof3 2 movers 81 -> 85 / 100) but crossing.json
    # drops to 0.0003 m clearance and a static tour fails (WP6-14, not adopted).
    predict_s: float = 0.0
    predict_min_speed: float = 0.04
    # WP6-21: while a steadily moving cluster (as tracked above) was seen in the last
    # moving_hold_s seconds, plan with this robot half width instead of half_width;
    # 0 = off, the default.
    moving_half_width: float = 0.0
    moving_hold_s: float = 2.0
    moving_min_speed: float = 0.05  # m/s across the robot's heading


@dataclass(frozen=True)
class RangeFan:
    """Beam angles (rad, body frame, + = left) and their maximum range (m).

    ``cones`` (WP6-03) groups beams into the field of view of one real sensor: a
    single-zone ToF reports only the nearest return in its cone, so after a read every
    beam of a cone carries that cone's minimum (:meth:`apply_cones`)."""

    angles: tuple[float, ...]
    max_range: float
    cones: tuple[tuple[int, ...], ...] | None = None

    @staticmethod
    def default() -> RangeFan:
        return RangeFan(tuple(np.radians(np.linspace(-75, 75, 31)).tolist()), 2.0)

    @staticmethod
    def tof(
        centers_deg: Sequence[float] = (-30.0, 0.0, 30.0),
        fov_deg: float = 25.0,
        rays: int = 5,
        max_range: float = 1.2,
    ) -> RangeFan:
        """Single-zone ToF sensors (VL53L0X: ~25 deg cone, ~1.2 m in default mode)."""
        angles: list[float] = []
        cones = []
        for c in centers_deg:
            first = len(angles)
            angles += np.radians(np.linspace(c - fov_deg / 2, c + fov_deg / 2, rays)).tolist()
            cones.append(tuple(range(first, len(angles))))
        return RangeFan(tuple(angles), max_range, tuple(cones))

    @staticmethod
    def multizone(
        centers_deg: Sequence[float] = (0.0,),
        fov_deg: float = 45.0,
        zones: int = 8,
        rays: int = 2,
        max_range: float = 2.0,
    ) -> RangeFan:
        """WP6-18: multizone ToF (VL53L5CX: 45 deg square field, 8 x 8 zones, ~2 m
        indoors at 15 Hz); each of the ``zones`` columns is a cone reporting its
        nearest return (the rows are folded: the robot plans in 2D)."""
        width = fov_deg / zones
        centers = [c - fov_deg / 2 + width * (k + 0.5) for c in centers_deg for k in range(zones)]
        return RangeFan.tof(centers_deg=centers, fov_deg=width, rays=rays, max_range=max_range)

    @staticmethod
    def lidar(beams: int = 180, max_range: float = 4.0) -> RangeFan:
        """WP6-18: a cheap 360 deg 2D lidar (LD06 / RPLIDAR C1 class: ~1 deg, 10 Hz,
        8-12 m); 2 deg beams and a 4 m cap are plenty for a 4 m room and cheaper."""
        step = 360.0 / beams
        return RangeFan(tuple(np.radians(np.arange(-180.0 + step, 180.0 + 1e-9, step)).tolist()),
                        max_range)  # fmt: skip

    def apply_cones(self, ranges: Sequence[float]) -> list[float]:
        out = list(ranges)
        for cone in self.cones or ():
            m = min(out[i] for i in cone)
            for i in cone:
                out[i] = m
        return out

    def per_sensor(self, ranges: Sequence[float]) -> list[float]:
        """One value per sensor (cone minimum), in the order of the cones; without
        cones every beam is a sensor."""
        if self.cones is None:
            return list(ranges)
        return [min(ranges[i] for i in cone) for cone in self.cones]

    def per_beam(self, readings: Sequence[float]) -> list[float]:
        """The inverse of :meth:`per_sensor`: every beam of a cone gets its reading."""
        if self.cones is None:
            return list(readings)
        out = [self.max_range] * len(self.angles)
        for cone, r in zip(self.cones, readings, strict=True):
            for i in cone:
                out[i] = r
        return out


@dataclass
class Status:
    step: int  # index of the step being run; == len(mission) when done
    done: bool = False
    failed: str | None = None
    events: list[str] = field(default_factory=list)


def corridor_clearance(
    heading: float, ranges: np.ndarray, angles: np.ndarray, max_range: float, half_width: float
) -> float:
    """Free distance along ``heading`` (body frame) for a robot ``2 * half_width`` wide:
    the nearest beam hit whose lateral offset from that line is under ``half_width``."""
    hit = ranges < max_range - 1e-9
    rel = angles[hit] - heading
    lon = ranges[hit] * np.cos(rel)
    lat = ranges[hit] * np.sin(rel)
    inside = (np.abs(lat) < half_width) & (lon > 0)
    return float(lon[inside].min()) if inside.any() else max_range


def choose_heading(
    goal_bearing: float,
    goal_dist: float,
    ranges: Sequence[float],
    fan: RangeFan,
    lim: NavLimits,
    side: float = 0.0,
    remembered: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float | None, float]:
    """Follow-the-gap on robot-wide corridors (``side`` > 0 / < 0: the detour so far
    passes left / right of the goal bearing; a detour on the other side costs
    ``lim.switch_cost`` more): (body-frame heading to steer to, or
    None if no direction is clear; free distance along that heading, or straight
    ahead when blocked)."""
    r = np.asarray(ranges, dtype=float)
    a = np.asarray(fan.angles, dtype=float)
    # WP6-06: hits remembered from earlier scans (body-frame range, bearing) block
    # corridors like current ones, but are not candidate headings.
    rr, aa = r, a
    if remembered is not None and len(remembered[0]):
        rr = np.concatenate([r, remembered[0]])
        aa = np.concatenate([a, remembered[1]])
    need = min(lim.clear_dist, goal_dist + lim.half_width)
    # The goal direction itself is a candidate; when it lies outside the fan the robot
    # turns towards it if the way out of the fan's edge is clear.
    lo, hi = float(a.min()), float(a.max())
    candidates = [min(max(goal_bearing, lo), hi), *a.tolist()]
    best: float | None = None
    best_free = 0.0
    best_cost = math.inf
    for h in candidates:
        free = corridor_clearance(h, rr, aa, fan.max_range, lim.half_width)
        if free < need:
            continue
        dev = wrap(h - goal_bearing)
        cost = abs(dev) + lim.shortfall_cost * max(0.0, min(goal_dist, fan.max_range) - free)
        if side * dev < 0 and cost > 0.1:
            cost += lim.switch_cost
        if cost < best_cost - 1e-9:
            best, best_free, best_cost = h, free, cost
    if best is None:
        return None, corridor_clearance(0.0, rr, aa, fan.max_range, lim.half_width)
    if best in (lo, hi) and abs(goal_bearing) > abs(best):
        best = goal_bearing  # beyond the fan's edge: turn towards the goal itself
    return best, best_free


class Navigator:
    """Steps through a mission; call :meth:`update` at a fixed rate."""

    def __init__(
        self,
        mission: Sequence[Step],
        limits: NavLimits | None = None,
        fan: RangeFan | None = None,
        step_timeout_s: float = 60.0,
    ) -> None:
        self.mission = list(mission)
        self.lim = limits or NavLimits()
        self.fan = fan or RangeFan.default()
        self.step_timeout_s = step_timeout_s
        self.status = Status(step=0)
        self._step_t0: float | None = None
        self.min_front = math.inf
        self._side = 0.0  # side of the current detour around an obstacle, for hysteresis
        self._memory: dict[tuple[int, int], tuple[float, float, float]] = {}  # cell -> x, y, t
        # WP6-14 tracks: centroid x, y, velocity vx, vy, matches, last time
        self._tracks: list[list[float]] = []
        self._moving_seen = -math.inf

    def _advance(self, t: float, why: str) -> None:
        self.status.events.append(f"{t:.2f}s step {self.status.step} {why}")
        self.status.step += 1
        self._step_t0 = None
        self._side = 0.0
        if self.status.step >= len(self.mission):
            self.status.done = True

    def _remember(
        self, t: float, pose: Pose2D, ranges: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Store this scan's hits; return the older remembered ones in the body frame.

        A single-zone ToF cone only says "something at r somewhere in the cone", so its
        hit is stored as an arc over the cone's rays. Such arcs pile up as phantoms
        across a doorway (MAC-62: the robot walked round the wall instead), so every
        reading also clears remembered points it sees through: inside its cone (or
        beam) and nearer than what it measures now."""
        lim = self.lim
        if lim.memory_s <= 0:
            return None
        mem = self._memory
        fan = self.fan
        angles = np.asarray(fan.angles)
        r_now = np.asarray(ranges, dtype=float)
        if fan.cones:
            zones = [(angles[list(c)].min(), angles[list(c)].max(), float(r_now[c[0]]),
                      angles[list(c)]) for c in fan.cones]  # fmt: skip
        else:
            half = float(np.min(np.diff(angles))) / 2 if len(angles) > 1 else 0.01
            zones = [(a - half, a + half, float(r), np.array([a]))
                     for a, r in zip(angles, r_now, strict=True)]  # fmt: skip
        for k, (x, y, t0) in list(mem.items()):
            if t - t0 > lim.memory_s:
                del mem[k]
                continue
            dist = math.hypot(x - pose.x, y - pose.y)
            bear = wrap(math.atan2(y - pose.y, x - pose.x) - pose.yaw)
            if any(lo <= bear <= hi and dist < r - 0.03 for lo, hi, r, _ in zones):
                del mem[k]  # seen through now
        old = [(x, y) for x, y, _ in mem.values()]
        hits: list[tuple[float, float]] = []
        for _, _, r, rays in zones:
            if r < fan.max_range - 1e-9:
                for a in rays:
                    x = pose.x + r * math.cos(pose.yaw + a)
                    y = pose.y + r * math.sin(pose.yaw + a)
                    hits.append((x, y))
                    mem[(round(x / 0.02), round(y / 0.02))] = (x, y, t)
        while len(mem) > lim.memory_points:
            del mem[min(mem, key=lambda k: mem[k][2])]
        if lim.predict_s > 0 or lim.moving_half_width > 0:
            old += self._predict(t, hits, pose.yaw)
        if not old:
            return None
        pts = np.array(old)
        dx, dy = pts[:, 0] - pose.x, pts[:, 1] - pose.y
        return np.hypot(dx, dy), np.arctan2(dy, dx) - pose.yaw

    def _predict(
        self, t: float, hits: list[tuple[float, float]], yaw: float = 0.0
    ) -> list[tuple[float, float]]:
        """WP6-14: cluster this scan's hits (0.15 m links), match clusters to tracks by
        nearest centroid (0.25 m), smooth their velocity, and return the hits of every
        steadily moving cluster shifted along its velocity over ``predict_s``."""
        lim = self.lim
        clusters: list[list[tuple[float, float]]] = []
        for p in hits:
            near = [
                c for c in clusters if any(math.hypot(p[0] - q[0], p[1] - q[1]) < 0.15 for q in c)
            ]
            merged = [p]
            for c in near:
                merged += c
                clusters.remove(c)
            clusters.append(merged)
        tracks, out, used = [], [], set()
        for c in clusters:
            cx = sum(q[0] for q in c) / len(c)
            cy = sum(q[1] for q in c) / len(c)
            best, bd = None, 0.25
            for i, tr in enumerate(self._tracks):
                d = math.hypot(cx - tr[0], cy - tr[1])
                if i not in used and d < bd and 0 < t - tr[5] <= 0.3:
                    best, bd = i, d
            if best is None:
                tracks.append([cx, cy, 0.0, 0.0, 0.0, t])
                continue
            used.add(best)
            tr = self._tracks[best]
            dt = t - tr[5]
            vx = 0.5 * tr[2] + 0.5 * (cx - tr[0]) / dt
            vy = 0.5 * tr[3] + 0.5 * (cy - tr[1]) / dt
            n = tr[4] + 1
            tracks.append([cx, cy, vx, vy, n, t])
            speed = math.hypot(vx, vy)
            if n >= 3 and lim.predict_min_speed <= speed <= 0.6:
                # WP6-21: hits on a static wall slide along it as the robot walks, so
                # only motion across the robot's heading counts as a moving obstacle.
                if abs(-vx * math.sin(yaw) + vy * math.cos(yaw)) >= lim.moving_min_speed:
                    self._moving_seen = t
                for k in range(1, 5):
                    h = lim.predict_s * k / 4
                    if h > 0:
                        out += [(q[0] + vx * h, q[1] + vy * h) for q in c]
        self._tracks = tracks
        return out

    def update(self, t: float, pose: Pose2D, ranges: Sequence[float] | None) -> tuple[float, float]:
        """Velocity request (vx m/s, wz rad/s) for time ``t``; (0, 0) once done or failed."""
        if self.status.done or self.status.failed:
            return 0.0, 0.0
        if self._step_t0 is None:
            self._step_t0 = t
        elapsed = t - self._step_t0
        step = self.mission[self.status.step]
        lim = self.lim
        if isinstance(step, Stop):
            if elapsed >= step.seconds:
                self._advance(t, "stop done")
            return 0.0, 0.0
        if isinstance(step, Walk):
            if elapsed >= step.seconds:
                self._advance(t, "walk done")
                return self.update(t, pose, ranges)
            vx = step.vx
            if ranges is not None and vx > 0:
                front = corridor_clearance(0.0, np.asarray(ranges, dtype=float),
                                           np.asarray(self.fan.angles), self.fan.max_range,
                                           lim.half_width)  # fmt: skip
                self.min_front = min(self.min_front, front)
                if front < lim.stop_dist:
                    self.status.failed = f"step {self.status.step}: walk blocked at {front:.2f} m"
                    return 0.0, 0.0
            return vx, step.wz
        if elapsed > self.step_timeout_s:
            self.status.failed = f"step {self.status.step}: timeout after {self.step_timeout_s} s"
            return 0.0, 0.0
        if isinstance(step, TurnTo):
            err = wrap(math.radians(step.heading_deg) - pose.yaw)
            if abs(err) <= math.radians(step.tolerance_deg):
                self._advance(t, "heading reached")
                return self.update(t, pose, ranges)
            return 0.0, float(np.clip(lim.k_heading * err, -lim.wz_max, lim.wz_max))
        assert isinstance(step, GoTo)
        dx, dy = step.x - pose.x, step.y - pose.y
        dist = math.hypot(dx, dy)
        if dist <= step.tolerance:
            self._advance(t, "goal reached")
            return self.update(t, pose, ranges)
        bearing = wrap(math.atan2(dy, dx) - pose.yaw)
        heading: float | None = bearing
        speed_scale = 1.0
        if ranges is not None:
            remembered = self._remember(t, pose, ranges)
            plan = lim
            if lim.moving_half_width > 0 and t - self._moving_seen <= lim.moving_hold_s:
                plan = replace(lim, half_width=lim.moving_half_width)
            heading, front = choose_heading(
                bearing, dist, ranges, self.fan, plan, self._side, remembered
            )
            self.min_front = min(self.min_front, front)
            if front < lim.slow_dist:
                speed_scale = max(0.0, (front - lim.stop_dist) / (lim.slow_dist - lim.stop_dist))
        if heading is None:  # boxed in ahead: turn on the spot, keeping the last side
            side = self._side or (bearing if bearing != 0 else 1.0)
            self._side = math.copysign(1.0, side)
            return 0.0, math.copysign(lim.wz_max, side)
        # Remember which side of the goal the detour takes; forget it once the robot
        # can head (nearly) straight at the goal again.
        dev = wrap(heading - bearing)
        self._side = math.copysign(1.0, dev) if abs(dev) > 0.1 else 0.0
        wz = float(np.clip(lim.k_heading * heading, -lim.wz_max, lim.wz_max))
        if abs(heading) > lim.turn_in_place:
            return 0.0, wz
        vx = lim.vx_max * min(1.0, dist / lim.slow_radius) * math.cos(heading) ** 2 * speed_scale
        return float(vx), wz
