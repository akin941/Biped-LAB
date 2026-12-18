"""Run a course (WP6-01): kinematic stand-in, or the real loop through the runtime.

Runtime loop (``run_course_with_runtime``)::

    navigator (10 Hz, Python) --UDP, HMAC--> biped-runtime: command gate -> policy
        -> supervisor --TCP--> sim bridge (MuJoCo, obstacles) --pose, ranges--> navigator

The navigator sits in the bridge's ``on_step`` hook, so it runs in lockstep with the
simulation whether the runtime is paced (``--realtime``) or not; its commands use
the same authenticated channel and gate a planner on the robot's computer would use.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco

from bipedlab import command_channel as cc
from bipedlab import runtime_bridge as rb
from bipedlab.autonomy.navigator import Navigator, NavLimits, Pose2D, RangeFan
from bipedlab.autonomy.odometry import DeadReckoning, GateMirror, pose_error
from bipedlab.autonomy.world import (
    OBSTACLE_PREFIX,
    Box,
    Course,
    KinematicRobot,
    MjRangeSensor,
    add_obstacles,
    box_clearance,
    boxes_at,
    pose_from_data,
    set_moving_obstacles,
)

NAV_PERIOD_S = 0.1  # 10 Hz; the gate's timeout is 0.5 s
MIN_CLEARANCE_M = 0.10  # trunk centre to any box (robot fits in ~0.09 m)
# WP6-02: dead reckoning may be off by 0.15 m or 10 % of the path, whichever is larger.
POSE_ERROR_FLOOR_M = 0.15
POSE_ERROR_PER_M = 0.10


@dataclass
class Track:
    """What a run did: path, clearance to the boxes, commands, outcome."""

    t: list[float] = field(default_factory=list)
    pose: list[Pose2D] = field(default_factory=list)
    cmd: list[tuple[float, float]] = field(default_factory=list)
    min_clearance: float = math.inf  # trunk centre to the nearest box, m
    max_pose_error: float = 0.0  # odometry vs true position, m (0 with the oracle)
    est: Pose2D | None = None  # last pose the navigator used
    # WP6-08: the same, counted only while the robot itself moves towards that box
    # (> 0.01 m/s): a moving box that runs into a robot standing still is not the
    # robot's fault, the robot walking into one is.
    min_clearance_at_fault: float = math.inf
    moving_boxes: bool = False

    def add(self, t: float, pose: Pose2D, cmd: tuple[float, float], boxes: Sequence[Box]) -> None:
        clearance, near = math.inf, None
        for b in boxes:
            c = box_clearance(pose.x, pose.y, [b])
            if c < clearance:
                clearance, near = c, b
        self.min_clearance = min(self.min_clearance, clearance)
        if near is not None and self.pose and t > self.t[-1]:
            p0 = self.pose[-1]
            dt = t - self.t[-1]
            vx, vy = (pose.x - p0.x) / dt, (pose.y - p0.y) / dt
            # Direction to the nearest point of that box.
            nx = min(max(pose.x, near.x - near.hx), near.x + near.hx) - pose.x
            ny = min(max(pose.y, near.y - near.hy), near.y + near.hy) - pose.y
            norm = math.hypot(nx, ny)
            # Inside the box (norm 0) says nothing about who moved; the way in was judged.
            if norm > 1e-9 and (vx * nx + vy * ny) / norm > 0.01:
                self.min_clearance_at_fault = min(self.min_clearance_at_fault, clearance)
        self.t.append(t)
        self.pose.append(pose)
        self.cmd.append(cmd)

    def path_length(self) -> float:
        return sum(
            math.hypot(b.x - a.x, b.y - a.y)
            for a, b in zip(self.pose[:-1], self.pose[1:], strict=True)
        )


def summary(nav: Navigator, track: Track, course: Course, **extra: Any) -> dict[str, Any]:
    end = track.pose[-1] if track.pose else course.start
    pose_info: dict[str, Any] = {}
    if track.est is not None:
        pos_err, yaw_err = pose_error(track.est, end)
        pose_info = {
            "final_pose_error_m": round(pos_err, 4),
            "final_heading_error_deg": round(math.degrees(yaw_err), 2),
            "max_pose_error_m": round(track.max_pose_error, 4),
            "est_end_pose": {
                "x": track.est.x,
                "y": track.est.y,
                "yaw_deg": math.degrees(track.est.yaw),
            },  # fmt: skip
        }
    return {
        "course": course.name,
        "done": nav.status.done,
        "failed": nav.status.failed,
        "steps_completed": nav.status.step,
        "steps_total": len(nav.mission),
        "events": nav.status.events,
        "time_s": track.t[-1] if track.t else 0.0,
        "path_m": round(track.path_length(), 3),
        "end_pose": {"x": end.x, "y": end.y, "yaw_deg": math.degrees(end.yaw)},
        "min_clearance_m": None if math.isinf(track.min_clearance) else track.min_clearance,
        "moving_obstacles": any(b.moving for b in course.obstacles),
        "min_clearance_at_fault_m": None
        if math.isinf(track.min_clearance_at_fault)
        else track.min_clearance_at_fault,
        "min_front_range_m": None if math.isinf(nav.min_front) else nav.min_front,
        **pose_info,
        **extra,
    }


def run_course_kinematic(
    course: Course,
    max_s: float = 120.0,
    dt: float = 0.02,
    robot: KinematicRobot | None = None,
    limits: NavLimits | None = None,
    fan: RangeFan | None = None,
    odometry: DeadReckoning | None = None,
    gyro_bias: float = 0.0,
) -> dict[str, Any]:
    """Navigator + gate mirror + unicycle; seconds of CPU, no policy needed.

    With ``odometry`` the navigator sees the dead-reckoned pose (gate output and a
    gyro reading the true yaw rate plus ``gyro_bias``) instead of the true one."""
    fan = fan or RangeFan.default()
    nav = Navigator(course.mission, limits, fan)
    bot = robot or KinematicRobot(pose=course.start)
    if odometry is not None:
        odometry.pose = bot.pose
    track = Track()
    every = round(NAV_PERIOD_S / dt)
    k = 0
    cmd = (0.0, 0.0)
    while bot.t < max_s and not (nav.status.done or nav.status.failed):
        seen = bot.pose if odometry is None else odometry.pose
        if odometry is not None:
            track.est = seen
            track.max_pose_error = max(track.max_pose_error, pose_error(seen, bot.pose)[0])
        if k % every == 0:
            cmd = nav.update(bot.t, seen, bot.ranges(fan, boxes_at(course.obstacles, bot.t)))
            bot.submit(*cmd)
        track.add(bot.t, bot.pose, cmd, boxes_at(course.obstacles, bot.t))
        bot.step(dt)
        if odometry is not None:
            odometry.update(dt, bot._gate[0], bot.yaw_rate + gyro_bias, bot._gate[1])
        k += 1
    if not (nav.status.done or nav.status.failed):
        nav.status.failed = f"course not finished in {max_s} s"
    return summary(nav, track, course, mode="kinematic",
                   pose_source="oracle" if odometry is None else "odometry",
                   **_bias_fields(odometry))  # fmt: skip


def _bias_fields(odometry: DeadReckoning | None) -> dict[str, Any]:
    if odometry is None:
        return {}
    return {"gyro_bias_updates": odometry.bias_updates,
            "gyro_bias_est": round(odometry.gyro_bias_est, 5)}  # fmt: skip


class MissionDriver:
    """The bridge's ``on_step`` hook: pose + ranges -> navigator -> command channel."""

    def __init__(
        self,
        course: Course,
        model: mujoco.MjModel,
        sender: cc.CommandSender,
        limits: NavLimits | None = None,
        fan: RangeFan | None = None,
        settle_s: float = 1.0,
        tail_s: float = 1.5,
        odometry: DeadReckoning | None = None,
        gyro_bias: float = 0.0,
    ) -> None:
        self.course = course
        self.fan = fan or RangeFan.default()
        self.nav = Navigator(course.mission, limits, self.fan)
        self.sensor = MjRangeSensor(model, self.fan)
        self.sender = sender
        self.settle_s = settle_s  # stand still this long before the mission starts
        self.tail_s = tail_s  # keep running (stopped) this long after it ends
        self.track = Track()
        self.next_nav = 0.0
        self.cmd = (0.0, 0.0)
        self.ended_at: float | None = None
        self.connected_at: float | None = None
        self.obstacle_geoms = {
            g for g in range(model.ngeom) if (model.geom(g).name or "").startswith(OBSTACLE_PREFIX)
        }
        self.contacts = 0  # periods with robot-obstacle contact
        # WP6-02: without the oracle the navigator sees dead reckoning from the gate's
        # output (mirrored here) and the IMU gyro, as the robot itself could.
        self.odometry = odometry
        self.gyro_bias = gyro_bias
        self.gate = GateMirror()
        self.gyro_adr = model.sensor_adr[model.sensor("gyro").id]
        self.prev_t: float | None = None
        self.gated_vx = 0.0
        self.gated_wz = 0.0
        self.period = 0.02  # set from the bridge's control_dt by run_course_with_runtime

    def __call__(self, m: mujoco.MjModel, d: mujoco.MjData) -> bool:
        t = float(d.time)
        set_moving_obstacles(m, d, self.course.obstacles, t)
        if self.connected_at is None:
            if self.sender.poll_connect():
                self.connected_at = t
            return False
        pose = pose_from_data(m, d)
        seen = pose
        if self.odometry is not None:
            if self.prev_t is not None:
                # The gate's output of the previous period drove the last interval.
                gyro_z = float(d.sensordata[self.gyro_adr + 2]) + self.gyro_bias
                self.odometry.update(t - self.prev_t, self.gated_vx, gyro_z, self.gated_wz)
            else:
                self.odometry.pose = pose  # starts where the robot stands
            seen = self.odometry.pose
            self.track.est = seen
            self.track.max_pose_error = max(self.track.max_pose_error, pose_error(seen, pose)[0])
        self.prev_t = t
        if any(
            d.contact[i].geom1 in self.obstacle_geoms or d.contact[i].geom2 in self.obstacle_geoms
            for i in range(d.ncon)
        ):
            self.contacts += 1
        if t >= self.next_nav:
            self.next_nav = t + NAV_PERIOD_S - 1e-9
            if t >= self.settle_s:
                self.cmd = self.nav.update(t - self.settle_s, seen, self.sensor.read(d))
            self.sender.send(self.cmd[0], 0.0, self.cmd[1])
            self.gate.submit(t, *self.cmd)
        if self.odometry is not None:
            self.gated_vx, self.gated_wz = self.gate.output(t, self.period)
        self.track.add(t, pose, self.cmd, boxes_at(self.course.obstacles, t))
        if self.ended_at is None and (self.nav.status.done or self.nav.status.failed):
            self.ended_at = t
        return self.ended_at is not None and t - self.ended_at >= self.tail_s


def run_course_with_runtime(
    course: Course,
    scene: str | Path,
    runtime_args: Sequence[str],
    max_s: float = 120.0,
    binary: str | Path = rb.DEFAULT_BINARY,
    bridge: rb.BridgeConfig | None = None,
    limits: NavLimits | None = None,
    odometry: DeadReckoning | None = None,
    gyro_bias: float = 0.0,
    fan: RangeFan | None = None,
) -> dict[str, Any]:
    """The full loop; ``runtime_args`` pick the controller (e.g. ``--controller policy:P``).

    ``--command-udp 127.0.0.1:PORT`` is added here. The course's start pose is not
    applied to the robot (the bridge starts at its keyframe, at the origin facing +x),
    so courses for this mode start at (0, 0, 0)."""
    model = add_obstacles(scene, course.obstacles)
    port = _free_udp_port()
    sender = cc.CommandSender("127.0.0.1", port)
    driver = MissionDriver(
        course, model, sender, limits, fan, odometry=odometry, gyro_bias=gyro_bias
    )
    cfg = bridge or rb.BridgeConfig()
    cfg.seconds = max_s
    cfg.on_step = driver
    driver.period = cfg.control_dt
    try:
        result = rb.run_with_runtime(
            binary, [*runtime_args, "--command-udp", f"127.0.0.1:{port}"], cfg, model=model
        )
    finally:
        sender.close()
    nav = driver.nav
    if not (nav.status.done or nav.status.failed):
        nav.status.failed = f"course not finished in {max_s} s"
    sim = result["sim"]
    return summary(
        nav,
        driver.track,
        course,
        mode="runtime",
        pose_source="oracle" if odometry is None else "odometry",
        **_bias_fields(odometry),
        connected_at_s=driver.connected_at,
        obstacle_contact_periods=driver.contacts,
        fell=sim.get("fell"),
        max_tilt_deg=sim.get("max_tilt_deg"),
        bits_seen=sim.get("bits_seen"),
        runtime=result["runtime"],
        exit_code=result["exit_code"],
        stderr=result["stderr"][-2000:],
    )


def _free_udp_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def verdict(r: dict[str, Any]) -> tuple[bool, list[str]]:
    why = []
    if not r["done"]:
        why.append(f"not done: {r['failed']}")
    # With moving boxes (WP6-08) only the robot's own approach counts; a box that
    # runs into it while it stands or backs off is reported, not failed (a fall is).
    moving = r.get("moving_obstacles", False)
    clearance = r["min_clearance_at_fault_m"] if moving else r["min_clearance_m"]
    if clearance is not None and clearance < MIN_CLEARANCE_M:
        what = "clearance while approaching" if moving else "clearance"
        why.append(f"{what} {clearance:.3f} m < {MIN_CLEARANCE_M}")
    if r["pose_source"] == "odometry":
        allowed = max(POSE_ERROR_FLOOR_M, POSE_ERROR_PER_M * r["path_m"])
        if r["final_pose_error_m"] > allowed:
            why.append(f"odometry off by {r['final_pose_error_m']:.3f} m > {allowed:.3f}")
    if r["mode"] == "runtime":
        if r["fell"]:
            why.append("fell")
        if r["bits_seen"]:
            why.append(f"supervisor bits {r['bits_seen']:#x}")
        if r["obstacle_contact_periods"] and not moving:
            why.append(f"touched an obstacle in {r['obstacle_contact_periods']} periods")
        if r["exit_code"] != 0:
            why.append(f"runtime exit {r['exit_code']}")
    return not why, why
