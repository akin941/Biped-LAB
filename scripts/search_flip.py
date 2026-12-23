"""WP8-03: search the open-loop targets of v3's back flip (CMA-ES), the start for training.

Both legs alike; hip pitch, knee and ankle go crouch -> push -> tuck -> reach for the
floor. The motion is played exactly as the training environment plays it: 50 Hz targets,
the model's position servos, each motor's torque-speed curve.

  uv run python scripts/search_flip.py --seconds 600 --seed 0 \\
      --out simulation/motions/v3_back_flip.json
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from bipedlab.rl import biped_flip_env as flip
from bipedlab.rl import biped_velocity_env as bve

ROWS = 100  # control periods, 2 s
PUSH_AT = 0.9  # s
# crouch, push, tuck, reach (hip, knee, ankle each, rad); push s, tuck s, ankle and hip delay s
START = np.array([-1.7, 1.9, -0.7, 0.9, 0.0, 0.7, -2.0, 2.2, 0.0, -0.7, 1.0, -0.4,
                  0.2, 0.35, 0.0, 0.0])  # fmt: skip
SPREAD = np.array([0.4, 0.3, 0.25, 0.4, 0.3, 0.3, 0.3, 0.3, 0.4, 0.3, 0.3, 0.25,
                   0.06, 0.1, 0.05, 0.05])  # fmt: skip
MODEL = mujoco.MjModel.from_xml_path(str(bve.V3_SCENE))
JOINTS = MODEL.actuator_trnid[2:5, 0]
LOW, HIGH = MODEL.jnt_range[JOINTS].T
STAND = MODEL.key_ctrl[0][2:5].copy()
FEET = [MODEL.geom(f"{s}_foot").id for s in ("left", "right")]


def targets(x: np.ndarray) -> np.ndarray:
    """One row per control period; a switch inside a period counts for its share of it."""
    crouch, push, tuck, reach = (np.clip(x[i : i + 3], LOW, HIGH) for i in (0, 3, 6, 9))
    delay = np.array([np.clip(x[15], -0.1, 0.1), 0.0, np.clip(x[14], -0.1, 0.15)])
    to_push = PUSH_AT + delay
    to_tuck = PUSH_AT + np.clip(x[12], 0.12, 0.5)
    to_reach = to_tuck + np.clip(x[13], 0.05, 0.7)
    rows = []
    for k in range(ROWS):
        t = k * bve.STEP_DT
        q = STAND + (crouch - STAND) * min(1.0, t / 0.6)
        for at, pose in ((to_push, push), (to_tuck, tuck), (to_reach, reach)):
            q = q + (pose - q) * np.clip((t + bve.STEP_DT - at) / bve.STEP_DT, 0.0, 1.0)
        rows.append(q)
    return np.array(rows)


def score(x: np.ndarray, front: bool = False) -> tuple[float, dict[str, float]]:
    try:
        m = flip.Motion.play(targets(x), MODEL, bve.V3_MOTORS)
    except ValueError:
        return -10.0, {}
    k = m.landing - 1  # the last period in the air
    d = mujoco.MjData(MODEL)
    d.qpos[:], d.qvel[:] = m.qpos[k], m.qvel[k]
    mujoco.mj_forward(MODEL, d)
    turned = (1 if front else -1) * float(m.turn[k]) / (2 * math.pi)
    foot = float(np.mean([d.geom_xpos[g][2] for g in FEET]))
    others = [i for i in range(MODEL.ngeom) if MODEL.geom_bodyid[i] and i not in FEET]
    lowest = float(np.min(d.geom_xpos[others, 2]))
    out = {
        "turned_deg": 360 * turned,
        "steps_on_body": m.on_body,
        "air_s": (m.landing - m.takeoff) * bve.STEP_DT,
        "trunk_height_m": float(m.height[k]),
        "feet_below_the_rest_m": lowest - foot,
        "forward_m": float(d.subtree_com[1][0] - np.mean([d.geom_xpos[g][0] for g in FEET])),
    }
    s = 4 * min(turned, 1.0) - 6 * max(0.0, turned - 1.03) + 5 * min(out["air_s"], 0.6)
    s -= 0.5 * m.on_body  # a roll on the floor is no flip
    if turned > 0.8 and not m.on_body:  # only a body that is nearly round can land on its feet
        s += 3 * min(out["trunk_height_m"], 0.8) + 5 * min(out["feet_below_the_rest_m"], 0.05)
        s -= abs(out["forward_m"])
    return s, out


def search(
    pool: ProcessPoolExecutor, seed: int, seconds: float, x0: np.ndarray, sigma: float, front: bool
) -> tuple[float, np.ndarray, dict[str, float]]:
    """CMA-ES (Hansen's defaults, 32 per generation)."""
    rng, n, lam, mu = np.random.default_rng(seed), len(x0), 32, 16
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    eff = 1 / np.sum(w**2)
    cs = (eff + 2) / (n + eff + 5)
    ds = 1 + cs + 2 * max(0.0, math.sqrt((eff - 1) / (n + 1)) - 1)
    cc = (4 + eff / n) / (n + 4 + 2 * eff / n)
    c1 = 2 / ((n + 1.3) ** 2 + eff)
    cm = min(1 - c1, 2 * (eff - 2 + 1 / eff) / ((n + 2) ** 2 + eff))
    chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    mean, cov, ps, pc = np.zeros(n), np.eye(n), np.zeros(n), np.zeros(n)
    best: tuple[float, np.ndarray, dict[str, float]] = (-math.inf, x0, {})
    start, it = perf_counter(), 0
    while perf_counter() - start < seconds and sigma > 1e-3:
        it += 1
        values, axes = np.linalg.eigh(cov)
        root = np.sqrt(np.maximum(values, 1e-12))
        steps = (rng.normal(size=(lam, n)) * root) @ axes.T
        xs = x0 + SPREAD * (mean + sigma * steps)
        got = list(pool.map(partial(score, front=front), xs, chunksize=4))
        order = np.argsort([-g[0] for g in got])
        if got[order[0]][0] > best[0]:
            best = (got[order[0]][0], xs[order[0]], got[order[0]][1])
        top = steps[order[:mu]]
        move = w @ top
        mean = mean + sigma * move
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * eff) * (axes @ ((axes.T @ move) / root))
        length = float(np.linalg.norm(ps))
        h = length / math.sqrt(1 - (1 - cs) ** (2 * it)) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + h * math.sqrt(cc * (2 - cc) * eff) * move
        cov = (1 - c1 - cm) * cov + c1 * np.outer(pc, pc) + cm * (top.T * w) @ top
        sigma *= math.exp(cs / ds * (length / chi - 1))
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seconds", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sigma", type=float, default=0.8, help="first step size")
    p.add_argument("--start", type=Path, default=None, help="continue from this file")
    p.add_argument("--front", action="store_true", help="a front flip instead")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    x0 = np.array(json.loads(a.start.read_text())["x"]) if a.start else START
    with ProcessPoolExecutor(a.workers) as pool:
        s, x, facts = search(pool, a.seed, a.seconds, x0, a.sigma, a.front)
    rows = np.round(targets(x), 3).tolist()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    way = "front" if a.front else "back"
    made_by = f"scripts/search_flip.py --seconds {a.seconds:g} --seed {a.seed} --sigma {a.sigma:g}"
    body = {
        "what": f"v3 {way} flip, open loop: hip pitch, knee, ankle targets (rad) at 50 Hz",
        "made_by": made_by + (" --start (an earlier result)" if a.start else ""),
        "score": round(s, 3),
        "facts": {k: round(v, 3) for k, v in facts.items()},
        "x": np.round(x, 5).tolist(),
    }
    text = json.dumps(body, indent=1)[:-2] + ',\n "targets": [\n  '
    a.out.write_text(text + ",\n  ".join(map(json.dumps, rows)) + "\n ]\n}\n")
    print(a.out.name, f"score {s:.2f}", body["facts"])


if __name__ == "__main__":
    main()
