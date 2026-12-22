"""WP6-05: navigation success rate over seeded random courses.

Usage:
  uv run python scripts/nav_benchmark.py --seeds 0:100 --kinematic --sensor tof3 --pose odometry
  uv run python scripts/nav_benchmark.py --seeds 0:40 --sensor tof3 --pose odometry \\
      --odom-vx-gain 1.11 --torque-limit 1.96 --motor-no-load-speed 7.0 --env-label mac-m5 \\
      --out runs/mac61/tof3.json -- --controller policy:P.bpml --joint-feedback commanded

Each course (``world.random_course``): goal 2-3 m ahead within +-0.5 m, 2-5 random boxes,
always solvable for a 0.4 m wide robot. ``--tour LEGS`` (WP6-09) runs ``world.random_tour``
instead: LEGS random waypoints in a 4 m x 3.2 m room with 4-8 boxes, a stop of
``--tour-pause`` s at each, then back to the start (time limit at least 120 s per leg).
A run passes as in ``run_mission.py``. The summary lists the pass rate and every
failed seed with its reasons.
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


def pose_error_stats(runs: list[dict]) -> dict:
    errs = [r["final_pose_error_m"] for r in runs if r["final_pose_error_m"] is not None]
    hdg = [r["final_heading_error_deg"] for r in runs if r["final_heading_error_deg"] is not None]
    if not errs:
        return {}
    return {
        "final_pose_error_m": {"mean": round(sum(errs) / len(errs), 3), "max": max(errs)},
        "final_heading_error_deg": {"mean": round(sum(hdg) / len(hdg), 1), "max": max(hdg)},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=seeds, default=range(0, 50))
    p.add_argument("--movers", type=int, default=0, help="boxes crossing the path (WP6-08)")
    p.add_argument("--tour", type=int, default=0, help="WP6-09: waypoints per tour (0 = off)")
    p.add_argument("--tour-pause", type=float, default=2.0, help="stand s at each waypoint")
    cli.add_arguments(p)
    p.set_defaults(max_s=90.0)
    a = cli.parse(p)
    if a.tour < 0 or (a.tour and a.movers):
        p.error("--tour needs LEGS >= 1 and no --movers")
    if a.tour:
        a.max_s = max(a.max_s, 120.0 * (a.tour + 1))
    runs = []
    for s in a.seeds:
        course = (
            world.random_tour(s, legs=a.tour, pause_s=a.tour_pause)
            if a.tour
            else world.random_course(s, movers=a.movers)
        )
        r = cli.run(course, a)
        keep = ("course", "passed", "reasons", "time_s", "path_m", "min_clearance_m",
                "min_clearance_at_fault_m",
                "final_pose_error_m", "final_heading_error_deg",
                "gyro_bias_updates", "gyro_bias_est",
                "obstacle_contact_periods", "fell", "bits_seen")  # fmt: skip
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
        "tour_legs": a.tour,
        "gyro_bias_estimate": not a.no_gyro_bias_estimate,
        "passed": passed,
        "total": len(runs),
        "pass_rate": round(passed / len(runs), 3),
        "failure_kinds": dict(why),
        **pose_error_stats(runs),
        "failed": [r for r in runs if not r["passed"]],
    }
    text = json.dumps(summary, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
