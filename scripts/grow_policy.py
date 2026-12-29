"""WP8-04: give a walking policy of biped_v3 (10 joints) the arms of biped_v3_arms (16 joints).

The new body starts with the old gait instead of nothing: the arms' inputs get zero weights and
their outputs are zero, so at first the policy walks as before and holds its arms in the stand
pose. Training goes on from there.

  python scripts/grow_policy.py runs/v3/model.pt runs/v3-arms/start.pt
  python scripts/train_ppo.py --robot biped_v1 --model biped_v3_arms \\
      --resume runs/v3-arms/start.pt ...
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from bipedlab.rl import biped_velocity_env as bve

ARMS = len(bve.ARM_NAMES)
LEGS = bve.ACT_DIM
# Spread of the new inputs until the normaliser has seen them: position (rad), speed, action.
SPREAD = (0.2, 2.0, 0.4)
STD = 0.2  # exploration noise of the arms
SEEN = 1_000_000  # samples the normaliser counts as seen, so that it still learns the new inputs


def widen(x: torch.Tensor, fill: tuple[float, float, float]) -> torch.Tensor:
    """``fill`` for the arms after each of the three blocks of leg joints, on the last axis."""
    parts, at = [x[..., :6]], 6
    for value in fill:
        parts += [x[..., at : at + LEGS], x.new_full((*x.shape[:-1], ARMS), value)]
        at += LEGS
    return torch.cat([*parts, x[..., at:]], dim=-1)


def grow_net(net: dict[str, Any], actor: bool) -> dict[str, Any]:
    width = net["mlp.0.weight"].shape[1]
    if width != (bve.OBS_DIM if actor else bve.CRITIC_DIM):
        raise SystemExit(f"not a policy for {LEGS} joints: {width} inputs")
    out = dict(net)
    out["mlp.0.weight"] = widen(net["mlp.0.weight"], (0.0, 0.0, 0.0))
    out["obs_normalizer._mean"] = widen(net["obs_normalizer._mean"], (0.0, 0.0, 0.0))
    out["obs_normalizer._std"] = widen(net["obs_normalizer._std"], SPREAD)
    a, b, c = (s * s for s in SPREAD)
    out["obs_normalizer._var"] = widen(net["obs_normalizer._var"], (a, b, c))
    count = net["obs_normalizer.count"]
    out["obs_normalizer.count"] = torch.minimum(count, torch.full_like(count, SEEN))
    if actor:
        last = max(k for k in net if k.startswith("mlp."))[: -len(".weight")]
        for key in (f"{last}.weight", f"{last}.bias"):
            old = net[key]
            out[key] = torch.cat([old, old.new_zeros((ARMS, *old.shape[1:]))])
        std = net["distribution.std_param"]
        out["distribution.std_param"] = torch.cat([std, std.new_full((ARMS,), STD)])
    return out


def grow(ckpt: dict[str, Any]) -> dict[str, Any]:
    out = dict(ckpt)
    out["actor_state_dict"] = grow_net(ckpt["actor_state_dict"], actor=True)
    out["critic_state_dict"] = grow_net(ckpt["critic_state_dict"], actor=False)
    # Adam starts again: its averages belong to the old shapes.
    groups = ckpt["optimizer_state_dict"]["param_groups"]
    out["optimizer_state_dict"] = {"state": {}, "param_groups": groups}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("policy", type=Path, help="model_N.pt of scripts/train_ppo.py, 10 joints")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(grow(torch.load(a.policy, map_location="cpu", weights_only=False)), a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
