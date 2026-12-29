"""WP8-04: how hard a shove does a v3 walking policy survive, with and without arms?

Each robot is shoved once, from one of 16 directions, at a random moment of its step: the
whole body gets the extra speed at once. A robot that is still up 4 s later survived.
Sensor noise is on; the body is the nominal one, or randomised with --dr.

  uv run --extra policy python scripts/eval_shoves.py runs/v3-arms/policy.onnx --model biped_v3_arms
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from bipedlab.rl import biped_velocity_env as bve

BODIES = {
    "biped_v3": (bve.V3_SCENE, bve.V3_MOTORS),
    "biped_v3_arms": (bve.V3_ARMS_SCENE, bve.V3_ARMS_MOTORS),
}
SPEEDS = (0.4, 0.6, 0.8, 1.0, 1.2, 1.4)  # m/s
COMMANDS = {"stand": (0.0, 0.0, 0.0), "walk 0.4 m/s": (0.4, 0.0, 0.0)}
SETTLE_S, SHOVE_S, WATCH_S = 2.0, 0.8, 4.0  # every robot is shoved within SHOVE_S


def run(
    policy: ort.InferenceSession, model: str, command: tuple[float, float, float], speed: float,
    envs: int, seed: int, dr: bool = False, hold_arms: bool = False, substeps: int = 1,
) -> dict[str, Any]:  # fmt: skip
    scene, motors = BODIES[model]
    env = bve.BipedVelocityEnv(
        scene=scene, motors=motors, scale=bve.V3_SCALE, num_envs=envs, seed=seed, dr=dr,
        episode_s=SETTLE_S + SHOVE_S + WATCH_S + 1, common_step=10**6, hold_arms=hold_arms,
        substeps=substeps,
    )  # fmt: skip
    if dr:
        env.push_left[:] = np.inf  # only our shove
    env.freeze_commands(np.array(command))
    rng = np.random.default_rng([seed, 11])
    angle = 2 * np.pi * (np.arange(envs) % 16) / 16
    at = round(SETTLE_S / bve.STEP_DT) + rng.integers(round(SHOVE_S / bve.STEP_DT), size=envs)
    up = np.ones(envs, dtype=bool)
    early = np.zeros(envs, dtype=bool)
    name = policy.get_inputs()[0].name
    obs = env.obs
    for k in range(round((SETTLE_S + SHOVE_S + WATCH_S) / bve.STEP_DT)):
        for i in np.flatnonzero(at == k):
            env.datas[i].qvel[:2] += speed * np.array([np.cos(angle[i]), np.sin(angle[i])])
        action = np.concatenate([policy.run(None, {name: o[None]})[0] for o in obs])
        out = env.step(action)
        obs = out.obs
        early |= out.terminated & (k < at)
        up &= ~out.terminated
    return {"shove_m_s": speed, "robots": envs, "stayed_up": int(up.sum()),
            "fell_before_the_shove": int(early.sum())}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("policy", type=Path)
    p.add_argument("--model", choices=sorted(BODIES), default="biped_v3")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--speeds", type=float, nargs="+", default=SPEEDS)
    p.add_argument("--dr", action="store_true")
    p.add_argument("--hold-arms", action="store_true", help="for a policy trained that way")
    p.add_argument("--substeps", type=int, default=1, help="physics steps per 5 ms")
    a = p.parse_args()
    session = ort.InferenceSession(str(a.policy))
    for label, command in COMMANDS.items():
        for v in a.speeds:
            row = run(session, a.model, command, v, a.envs, a.seed, a.dr, a.hold_arms, a.substeps)
            print(json.dumps({"command": label, **row}), flush=True)


if __name__ == "__main__":
    main()
