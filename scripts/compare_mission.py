"""ADR-0016: how far was the mission client's own position estimate off?

  uv run python scripts/compare_mission.py client.json robot.json

``client.json`` is ``robot_mission.py --out``, ``robot.json`` is ``sim_robot.py --out`` of
the same run. Exit code 0 if the client finished, nothing went wrong on the robot and the
final position error is at most max(0.15 m, 10 % of the path).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bipedlab.autonomy.runner import compare_with_truth


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("client", type=Path)
    p.add_argument("robot", type=Path)
    a = p.parse_args()
    r = compare_with_truth(json.loads(a.client.read_text()), json.loads(a.robot.read_text()))
    print(json.dumps(r, indent=2))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
