"""WP8-03: does a trained flip land and stand? (G8.3)

Flips from standing with sensor noise. A flip counts when the body has turned once and,
through the whole last second, is upright, slow and on both feet with nothing else on
the floor. Every physics step the joint torque is compared with the motor's curve.

  uv run --extra policy python scripts/eval_flip.py runs/flip/policy.onnx [--dr]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort

from bipedlab.rl import biped_flip_env as flip
from bipedlab.rl import biped_velocity_env as bve

SECONDS = 5.0


def run(
    policy: Path | None, envs: int, seed: int, dr: bool, motion: Path, substeps: int
) -> dict[str, Any]:
    env = flip.BipedFlipEnv(
        num_envs=envs, seed=seed, dr=dr, start_fraction=1.0, episode_s=SECONDS + 1,
        common_step=10**6, motion_file=motion, substeps=substeps,
    )  # fmt: skip
    session = ort.InferenceSession(str(policy)) if policy else None
    motors = env.motors
    assert motors is not None
    seen = {"over_motor_curve_nm": 0.0, "peak_power_w": 0.0}
    step = mujoco.mj_step

    def checked(m: Any, d: Any, nstep: int = 1) -> None:
        speed = d.qvel[env.actuator_dof].copy()
        step(m, d, nstep)
        for force, w, motor in zip(d.actuator_force, speed, motors, strict=True):
            most = motor.available(w) if force * w > 0 else motor.peak_torque
            seen["over_motor_curve_nm"] = max(seen["over_motor_curve_nm"], abs(force) - most)
        power = float(np.maximum(d.actuator_force * speed, 0).sum())
        seen["peak_power_w"] = max(seen["peak_power_w"], power)

    up = np.ones(envs, dtype=bool)
    still = np.ones(envs, dtype=bool)
    steps = round(SECONDS / bve.STEP_DT)
    obs = env.obs
    mujoco.mj_step = checked
    try:
        for k in range(steps):
            action = np.zeros((envs, bve.ACT_DIM), dtype=np.float32)
            if session is not None:
                name = session.get_inputs()[0].name
                action = np.concatenate([session.run(None, {name: o[None]})[0] for o in obs])
            out = env.step(action)
            obs = out.obs
            up &= ~out.terminated
            if k >= steps - round(1 / bve.STEP_DT):
                still &= env.standing(env._state())
    finally:
        mujoco.mj_step = step
    return {
        "flips": envs,
        "seed": seed,
        "randomised": dr,
        "physics_step_ms": round(1000 * bve.PHYSICS_DT / substeps, 2),
        "landed_and_standing": int((up & still).sum()),
        "not_fallen": int(up.sum()),
        **{k: round(v, 3) for k, v in seen.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("policy", type=Path, nargs="?", help="ONNX; none = the motion alone")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--dr", action="store_true", help="friction, mass, rotor inertia, delay drawn")
    p.add_argument("--flip", choices=sorted(flip.MOTIONS), default="back-flip")
    p.add_argument(
        "--substeps", type=int, default=flip.SUBSTEPS,
        help="physics steps per 5 ms; a flip counts only if it also lands at finer steps",
    )  # fmt: skip
    a = p.parse_args()
    print(json.dumps(run(a.policy, a.envs, a.seed, a.dr, flip.MOTIONS[a.flip], a.substeps)))


if __name__ == "__main__":
    main()
