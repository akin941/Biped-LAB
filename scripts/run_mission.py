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
from pathlib import Path

from bipedlab.autonomy import cli, world


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("course", type=Path)
    cli.add_arguments(p)
    a = cli.parse(p)
    r = cli.run(world.load_course(a.course), a)
    text = json.dumps(r, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)
    raise SystemExit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
