"""WP6-05: navigation success rate over seeded random courses.

Usage:
  uv run python scripts/nav_benchmark.py --seeds 0:100 --kinematic --sensor tof3 --pose odometry
  uv run python scripts/nav_benchmark.py --seeds 0:40 --sensor tof3 --pose odometry \\
      --odom-vx-gain 1.11 --torque-limit 1.96 --motor-no-load-speed 7.0 --env-label mac-m5 \\
      --out runs/mac61/tof3.json -- --controller policy:P.bpml --joint-feedback commanded

Each course (``world.random_course``): goal 2-3 m ahead within +-0.5 m, 2-5 random boxes,
always solvable for a 0.4 m wide robot. A run passes as in ``run_mission.py``. The
summary lists the pass rate and every failed seed with its reasons.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from bipedlab.autonomy import cli, world

KINDS = ("timeout", "blocked", "not finished", "clearance", "odometry", "fell", "touched",
         "supervisor", "runtime exit")  # fmt: skip


def kind(reason: str) -> str:
    return next((k for k in KINDS if k in reason), "other")


def seeds(text: str) -> range:
    lo, hi = (int(v) for v in text.split(":"))
    if not 0 <= lo < hi:
        raise argparse.ArgumentTypeError("seeds as LO:HI with 0 <= LO < HI")
    return range(lo, hi)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=seeds, default=range(0, 50))
    p.add_argument("--movers", type=int, default=0, help="boxes crossing the path (WP6-08)")
    cli.add_arguments(p)
    p.set_defaults(max_s=90.0)
    a = cli.parse(p)
    runs = []
    for s in a.seeds:
        r = cli.run(world.random_course(s, movers=a.movers), a)
        keep = ("course", "passed", "reasons", "time_s", "path_m", "min_clearance_m",
                "min_clearance_at_fault_m",
                "final_pose_error_m", "obstacle_contact_periods", "fell", "bits_seen")  # fmt: skip
        runs.append({k: r.get(k) for k in keep})
        print(json.dumps(runs[-1]), flush=True)
    passed = sum(r["passed"] for r in runs)
    why = Counter(kind(reason) for r in runs for reason in r["reasons"])
    summary = {
        "env_label": a.env_label,
        "mode": "kinematic" if a.kinematic else "runtime",
        "sensor": a.sensor,
        "pose": a.pose,
        "seeds": f"{a.seeds.start}:{a.seeds.stop}",
        "movers": a.movers,
        "passed": passed,
        "total": len(runs),
        "pass_rate": round(passed / len(runs), 3),
        "failure_kinds": dict(why),
        "failed": [r for r in runs if not r["passed"]],
    }
    text = json.dumps(summary, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
