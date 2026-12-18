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
from bipedlab.autonomy.world import (
    OBSTACLE_PREFIX,
    Course,
    KinematicRobot,
    MjRangeSensor,
    add_obstacles,
    box_clearance,
    pose_from_data,
)

NAV_PERIOD_S = 0.1  # 10 Hz; the gate's timeout is 0.5 s


@dataclass
class Track:
    """What a run did: path, clearance to the boxes, commands, outcome."""

    t: list[float] = field(default_factory=list)
    pose: list[Pose2D] = field(default_factory=list)
    cmd: list[tuple[float, float]] = field(default_factory=list)
    min_clearance: float = math.inf  # trunk centre to the nearest box, m

    def add(self, t: float, pose: Pose2D, cmd: tuple[float, float], clearance: float) -> None:
        self.t.append(t)
        self.pose.append(pose)
        self.cmd.append(cmd)
        self.min_clearance = min(self.min_clearance, clearance)

    def path_length(self) -> float:
        return sum(
            math.hypot(b.x - a.x, b.y - a.y)
            for a, b in zip(self.pose[:-1], self.pose[1:], strict=True)
        )


def summary(nav: Navigator, track: Track, course: Course, **extra: Any) -> dict[str, Any]:
    end = track.pose[-1] if track.pose else course.start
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
        "min_front_range_m": None if math.isinf(nav.min_front) else nav.min_front,
        **extra,
    }


def run_course_kinematic(
    course: Course,
    max_s: float = 120.0,
    dt: float = 0.02,
    robot: KinematicRobot | None = None,
    limits: NavLimits | None = None,
    fan: RangeFan | None = None,
) -> dict[str, Any]:
    """Navigator + gate mirror + unicycle; seconds of CPU, no policy needed."""
    fan = fan or RangeFan.default()
    nav = Navigator(course.mission, limits, fan)
    bot = robot or KinematicRobot(pose=course.start)
    track = Track()
    every = round(NAV_PERIOD_S / dt)
    k = 0
    cmd = (0.0, 0.0)
    while bot.t < max_s and not (nav.status.done or nav.status.failed):
        if k % every == 0:
            cmd = nav.update(bot.t, bot.pose, bot.ranges(fan, course.obstacles))
            bot.submit(*cmd)
        track.add(bot.t, bot.pose, cmd, box_clearance(bot.pose.x, bot.pose.y, course.obstacles))
        bot.step(dt)
        k += 1
    if not (nav.status.done or nav.status.failed):
        nav.status.failed = f"course not finished in {max_s} s"
    return summary(nav, track, course, mode="kinematic")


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

    def __call__(self, m: mujoco.MjModel, d: mujoco.MjData) -> bool:
        t = float(d.time)
        if self.connected_at is None:
            if self.sender.poll_connect():
                self.connected_at = t
            return False
        pose = pose_from_data(m, d)
        if any(
            d.contact[i].geom1 in self.obstacle_geoms or d.contact[i].geom2 in self.obstacle_geoms
            for i in range(d.ncon)
        ):
            self.contacts += 1
        if t >= self.next_nav:
            self.next_nav = t + NAV_PERIOD_S - 1e-9
            if t >= self.settle_s:
                self.cmd = self.nav.update(t - self.settle_s, pose, self.sensor.read(d))
            self.sender.send(self.cmd[0], 0.0, self.cmd[1])
        boxes = self.course.obstacles
        self.track.add(t, pose, self.cmd, box_clearance(pose.x, pose.y, boxes))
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
) -> dict[str, Any]:
    """The full loop; ``runtime_args`` pick the controller (e.g. ``--controller policy:P``).

    ``--command-udp 127.0.0.1:PORT`` is added here. The course's start pose is not
    applied to the robot (the bridge starts at its keyframe, at the origin facing +x),
    so courses for this mode start at (0, 0, 0)."""
    model = add_obstacles(scene, course.obstacles)
    port = _free_udp_port()
    sender = cc.CommandSender("127.0.0.1", port)
    driver = MissionDriver(course, model, sender, limits)
    cfg = bridge or rb.BridgeConfig()
    cfg.seconds = max_s
    cfg.on_step = driver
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
