"""WP6-01: run a course (bounded mission + obstacles) and print what happened.

Usage:
  # navigator only, kinematic stand-in for the walking robot (seconds, no policy):
  uv run python scripts/run_mission.py simulation/courses/doorway.json --kinematic

  # the full loop: navigator -> authenticated UDP -> biped-runtime (gate, policy,
  # supervisor) -> MuJoCo bridge with the obstacles (needs a trained policy):
  (cd runtime && cargo build --release)
  uv run python scripts/run_mission.py simulation/courses/doorway.json \\
      --model biped_ds3218b_heavy --out reports/wp6/doorway.json --env-label mac-m5 \\
      -- --controller policy:mac54.bpml --joint-feedback commanded

Pass criteria for a runtime run (MAC-57): every step completed, no fall, no
supervisor bit, no obstacle contact, trunk at least 0.10 m from every box.
By default the navigator sees the simulator's true pose (oracle). With
``--pose odometry`` (WP6-02, MAC-58) it sees what the robot could know (gate output
x tracking gain along the gyro heading), and the final true position must also be
within max(0.15 m, 10 % of the path) of where the robot thinks it is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import odometry, runner, world
from bipedlab.autonomy.navigator import RangeFan
from bipedlab.rl import biped_velocity_env as bve

MODELS = {
    "biped_v1": bve.DEFAULT_SCENE,
    "biped_ds3218": bve.DS3218_SCENE,
    "biped_ds3218b": bve.DS3218B_SCENE,
    "biped_ds3218b_heavy": bve.DS3218B_HEAVY_SCENE,
}
MIN_CLEARANCE_M = 0.10
SENSORS = {
    "fan31": RangeFan.default,  # 31 beams over +-75 deg, 2 m (idealised scanner)
    "tof3": RangeFan.tof,  # WP6-03: 3 x VL53L0X at -30 / 0 / +30 deg, 25 deg cones, 1.2 m
}
# WP6-02: dead reckoning may be off by 0.15 m or 10 % of the path, whichever is larger.
POSE_ERROR_FLOOR_M = 0.15
POSE_ERROR_PER_M = 0.10


def verdict(r: dict[str, Any]) -> tuple[bool, list[str]]:
    why = []
    if not r["done"]:
        why.append(f"not done: {r['failed']}")
    clearance = r["min_clearance_m"]
    if clearance is not None and clearance < MIN_CLEARANCE_M:
        why.append(f"clearance {clearance:.3f} m < {MIN_CLEARANCE_M}")
    if r["pose_source"] == "odometry":
        allowed = max(POSE_ERROR_FLOOR_M, POSE_ERROR_PER_M * r["path_m"])
        if r["final_pose_error_m"] > allowed:
            why.append(f"odometry off by {r['final_pose_error_m']:.3f} m > {allowed:.3f}")
    if r["mode"] == "runtime":
        if r["fell"]:
            why.append("fell")
        if r["bits_seen"]:
            why.append(f"supervisor bits {r['bits_seen']:#x}")
        if r["obstacle_contact_periods"]:
            why.append(f"touched an obstacle in {r['obstacle_contact_periods']} periods")
        if r["exit_code"] != 0:
            why.append(f"runtime exit {r['exit_code']}")
    return not why, why


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("course", type=Path)
    p.add_argument("--kinematic", action="store_true", help="no runtime, unicycle stand-in")
    p.add_argument("--wz-bias", type=float, default=0.06, help="kinematic yaw drift, rad/s")
    p.add_argument("--model", choices=sorted(MODELS), default="biped_ds3218b_heavy")
    p.add_argument("--binary", type=Path, default=rb.DEFAULT_BINARY)
    p.add_argument("--max-s", type=float, default=120.0)
    p.add_argument("--realtime", action="store_true", help="runtime paces at 50 Hz wall clock")
    p.add_argument("--torque-limit", type=float, default=None, help="N*m (WP4-30)")
    p.add_argument("--motor-no-load-speed", type=float, default=None, help="rad/s (WP4-28)")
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
    p.add_argument("--sensor", choices=sorted(SENSORS), default="fan31")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--env-label", default="unlabelled", help="cloud / gha-linux / mac-m5")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = p.parse_args(argv[:cut])
    a.runtime_args = argv[cut + 1 :]  # biped-runtime arguments after --
    course = world.load_course(a.course)
    odo = odometry.DeadReckoning(vx_gain=a.odom_vx_gain) if a.pose == "odometry" else None
    bias = a.gyro_bias if odo is not None else 0.0
    if a.kinematic:
        r = runner.run_course_kinematic(
            course,
            max_s=a.max_s,
            robot=world.KinematicRobot(pose=course.start, wz_bias=a.wz_bias),
            odometry=odo,
            gyro_bias=bias,
            fan=SENSORS[a.sensor](),
        )
    else:
        cfg = rb.BridgeConfig(torque_limit=a.torque_limit,
                              motor_no_load_speed=a.motor_no_load_speed)  # fmt: skip
        extra = [*a.runtime_args, *(["--realtime"] if a.realtime else [])]
        r = runner.run_course_with_runtime(
            course, MODELS[a.model], extra, max_s=a.max_s, binary=a.binary, bridge=cfg,
            odometry=odo, gyro_bias=bias, fan=SENSORS[a.sensor](),
        )  # fmt: skip
        r["model"] = a.model
    ok, why = verdict(r)
    r.update(env_label=a.env_label, sensor=a.sensor, passed=ok, reasons=why)
    text = json.dumps(r, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
