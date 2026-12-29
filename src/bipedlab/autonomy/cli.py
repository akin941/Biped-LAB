"""Shared command line for running courses (WP6-01..05): ``scripts/run_mission.py``
runs one course, ``scripts/nav_benchmark.py`` many random ones."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from bipedlab import robots
from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import odometry, runner, world
from bipedlab.autonomy.navigator import RangeFan
from bipedlab.design.biped_v3 import MOTOR_SETS
from bipedlab.rl import biped_velocity_env as bve

MODELS = {
    "biped_v1": bve.DEFAULT_SCENE,
    "biped_ds3218": bve.DS3218_SCENE,
    "biped_ds3218b": bve.DS3218B_SCENE,
    "biped_ds3218b_heavy": bve.DS3218B_HEAVY_SCENE,
    "biped_v3": bve.V3_SCENE,
    "biped_v3_arms": bve.V3_ARMS_SCENE,
}
SENSORS: dict[str, Callable[[], RangeFan]] = {
    "fan31": RangeFan.default,  # 31 beams over +-75 deg, 2 m (idealised scanner)
    "tof3": RangeFan.tof,  # WP6-03: 3 x VL53L0X at -30 / 0 / +30 deg, 25 deg cones, 1.2 m
    # WP6-18 sensor layout study:
    # WP6-19: +-50 / +-25 / 0 deg (+-60 / +-30 cost doorway, static and tours)
    "tof5": partial(RangeFan.tof, centers_deg=(-50.0, -25.0, 0.0, 25.0, 50.0)),
    "mz1": partial(RangeFan.multizone, centers_deg=(0.0,)),  # 1 x VL53L5CX, 8 columns
    "mz2": partial(RangeFan.multizone, centers_deg=(-22.5, 22.5)),  # 2 x VL53L5CX
    "lidar": RangeFan.lidar,  # cheap 360 deg 2D lidar (LD06 / RPLIDAR C1 class)
}


def _pair(text: str | None) -> tuple[float, float] | None:
    if text is None:
        return None
    after, blend = (float(v) for v in text.split(":"))
    return after, blend


def add_robot_arguments(p: argparse.ArgumentParser) -> None:
    """The simulated robot itself (also ``scripts/sim_robot.py``)."""
    p.add_argument(
        "--robot",
        choices=robots.ids(),
        help="robot package (robots/): sets model, servo, policy and runtime arguments; "
        "any of them can still be given",
    )
    p.add_argument("--model", choices=sorted(MODELS), default="biped_ds3218b_heavy")
    p.add_argument("--binary", type=Path, default=rb.DEFAULT_BINARY)
    p.add_argument("--torque-limit", type=float, default=None, help="N*m (WP4-30)")
    p.add_argument("--motor-no-load-speed", type=float, default=None, help="rad/s (WP4-28)")
    p.add_argument("--motors", choices=sorted(MOTOR_SETS), help="a curve per joint (WP8-02)")


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--kinematic", action="store_true", help="no runtime, unicycle stand-in")
    p.add_argument("--wz-bias", type=float, default=0.06, help="kinematic yaw drift, rad/s")
    p.add_argument(
        "--stop-sway",
        type=float,
        default=0.6,
        help="kinematic: yaw sway after stopping, rad/s (MAC-64: the policy keeps stepping)",
    )
    p.add_argument(
        "--stop-hold",
        default=None,
        help="kinematic: AFTER:BLEND, the stand-in stands still like runtime --hold-still",
    )
    p.add_argument(
        "--stop-drift", type=float, default=0.1, help="kinematic: net yaw rate after stopping"
    )
    add_robot_arguments(p)
    p.add_argument("--max-s", type=float, default=120.0)
    p.add_argument("--realtime", action="store_true", help="runtime paces at 50 Hz wall clock")
    p.add_argument(
        "--pose",
        choices=["oracle", "odometry"],
        default="oracle",
        help="what the navigator sees: the sim's true pose, or dead reckoning (WP6-02)",
    )
    p.add_argument("--odom-vx-gain", type=float, default=1.0, help="walked / commanded speed")
    p.add_argument(
        "--gyro-bias",
        type=float,
        default=0.005,
        help="rad/s left on the gyro after the start-up calibration (odometry)",
    )
    p.add_argument(
        "--no-gyro-bias-estimate",
        action="store_true",
        help="WP6-09 off: keep the start-up bias, do not re-estimate it while standing",
    )
    p.add_argument("--sensor", choices=sorted(SENSORS), default="fan31")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--env-label", default="unlabelled", help="cloud / gha-linux / mac-m5")


def parse(p: argparse.ArgumentParser) -> argparse.Namespace:
    """Parses up to ``--``; what follows goes to biped-runtime (``a.runtime_args``).
    (argparse refuses a ``--`` after a positional argument, so split by hand.)"""
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = p.parse_args(argv[:cut])
    a.runtime_args = argv[cut + 1 :]
    if a.robot:
        try:
            defaults, args = robot_defaults(robots.load(a.robot), vars(a))
        except robots.RobotError as e:
            p.error(str(e))
        p.set_defaults(**defaults)
        a = p.parse_args(argv[:cut])  # again: what the user typed wins over the package
        a.runtime_args = [*args, *argv[cut + 1 :]]
    return a


def robot_defaults(r: robots.Robot, options: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """A package as defaults for the script's ``options``, and its runtime arguments."""
    model = next((n for n, path in MODELS.items() if Path(path) == r.model), None)
    if model is None:
        raise robots.RobotError(f"{r.id}: {r.model.name} is not a model the scripts know")
    values = {
        "model": model,
        "torque_limit": r.torque_limit,
        "motor_no_load_speed": r.no_load_speed,
        "motors": r.motors,
        "sensor": r.range_sensor,
        "odom_vx_gain": r.policies["walk"].odom_vx_gain,
    }
    args = list(r.runtime_args)
    if not options.get("kinematic"):
        controller = f"policy:{r.find_policy()}"
        if "controller" in options:
            values["controller"] = controller
        else:
            args = ["--controller", controller, *args]
    return {k: v for k, v in values.items() if k in options}, args


def run(course: world.Course, a: argparse.Namespace) -> dict[str, Any]:
    """One course with the options in ``a``; adds ``passed`` / ``reasons``."""
    odo = (
        odometry.DeadReckoning(vx_gain=a.odom_vx_gain, estimate_bias=not a.no_gyro_bias_estimate)
        if a.pose == "odometry"
        else None
    )
    bias = a.gyro_bias if odo is not None else 0.0
    if a.kinematic:
        r = runner.run_course_kinematic(
            course,
            max_s=a.max_s,
            robot=world.KinematicRobot(
                pose=course.start,
                wz_bias=a.wz_bias,
                stop_sway=a.stop_sway,
                stop_drift=a.stop_drift,
                hold_still=_pair(a.stop_hold),
            ),
            odometry=odo,
            gyro_bias=bias,
            fan=SENSORS[a.sensor](),
        )
    else:
        cfg = rb.BridgeConfig(torque_limit=a.torque_limit,
                              motor_no_load_speed=a.motor_no_load_speed,
                              motors=MOTOR_SETS.get(a.motors))  # fmt: skip
        extra = [*a.runtime_args, *(["--realtime"] if a.realtime else [])]
        r = runner.run_course_with_runtime(
            course, MODELS[a.model], extra, max_s=a.max_s, binary=a.binary, bridge=cfg,
            odometry=odo, gyro_bias=bias, fan=SENSORS[a.sensor](),
        )  # fmt: skip
        r["model"] = a.model
    ok, why = runner.verdict(r)
    r.update(env_label=a.env_label, sensor=a.sensor, passed=ok, reasons=why)
    return r
