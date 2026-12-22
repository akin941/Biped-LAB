"""WP4-42: electrical budget of the DS3218MG build, measured on a simulated run.

Runs a controller through ``biped-runtime`` in the sim bridge, records every joint's
torque and speed once per control period, and turns them into servo supply current,
battery time and winding heat (``bipedlab.design.power``).

  uv run python scripts/power_budget.py --out f.json --env-label cloud \
      -- --controller policy:P.bpml --joint-feedback commanded --command 0:30:0.25:0:0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from bipedlab import runtime_bridge as rb
from bipedlab.autonomy.cli import MODELS
from bipedlab.design import power


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--binary", type=Path, default=rb.DEFAULT_BINARY)
    p.add_argument("--model", choices=sorted(MODELS), default="biped_ds3218b_heavy")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--measure-from", type=float, default=2.0, help="s skipped at the start")
    p.add_argument("--stall-current", type=float, default=power.ServoSupply().stall_current)
    p.add_argument("--capacity-mah", type=float, default=power.Pack().capacity_mah)
    p.add_argument("--init-seed", type=int, default=None)
    p.add_argument("--env-label", default="unlabelled", help="cloud / gha-linux / mac-m5")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("runtime_args", nargs="*", help="biped-runtime arguments after --")
    a = p.parse_args()
    servo = power.ServoSupply(stall_current=a.stall_current)
    model = mujoco.MjModel.from_xml_path(str(MODELS[a.model]))
    joints = model.actuator_trnid[:, 0]
    dofs = model.jnt_dofadr[joints]
    torque: list[np.ndarray] = []
    speed: list[np.ndarray] = []

    def record(_m: mujoco.MjModel, d: mujoco.MjData) -> None:
        if d.time >= a.measure_from:
            torque.append(d.actuator_force.copy())
            speed.append(d.qvel[dofs].copy())

    cfg = rb.BridgeConfig(seconds=a.seconds, measure_from=a.measure_from, init_seed=a.init_seed,
                          torque_limit=servo.stall_torque,
                          motor_no_load_speed=servo.no_load_speed, on_step=record)  # fmt: skip
    r = rb.run_with_runtime(a.binary, a.runtime_args, cfg, model=model)
    sim = r["sim"]
    if r["exit_code"] != 0 or "error" in sim or not torque:
        raise SystemExit(f"runtime did not run cleanly: {r['stderr'] or sim}")
    out = {
        "env_label": a.env_label,
        "model": a.model,
        "runtime_args": a.runtime_args,
        "vx_body_mean": sim.get("vx_body_mean"),
        "fell": sim["fell"],
        "bits_seen": sim["bits_seen"],
        **power.budget(
            np.array(torque),
            np.array(speed),
            [model.joint(j).name for j in joints],
            servo,
            power.Pack(capacity_mah=a.capacity_mah),
        ),
    }
    text = json.dumps(out, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
