"""WP6-12: run a plain-language command (Turkish or English) as a bounded mission.

Usage:
  uv run python scripts/say_mission.py "2 metre ileri git, sola dön, 1 metre ileri, eve dön" \\
      --kinematic --sensor tof3 --pose odometry
  uv run python scripts/say_mission.py "go forward 2 m then go home" \\
      --course simulation/courses/obstacle.json --kinematic   # that course's boxes

The text becomes mission JSON (``bipedlab.autonomy.phrases``), validated by the same
schema as every other mission; a clause that is not understood rejects the whole
command and nothing runs. The planned JSON is printed first. Same run options and
pass criteria as ``run_mission.py`` (add ``-- runtime args`` for the walking policy).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bipedlab.autonomy import cli, phrases, world
from bipedlab.autonomy.mission import MissionError


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("text")
    p.add_argument("--course", type=Path, default=None, help="take obstacles and start from it")
    cli.add_arguments(p)
    a = cli.parse(p)
    base = world.load_course(a.course) if a.course else None
    start = base.start if base else world.Pose2D(0.0, 0.0, 0.0)
    try:
        planned = phrases.plan_text(a.text, start)
    except MissionError as e:
        print(f"refused: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    print(json.dumps({"text": a.text, "mission": planned}, ensure_ascii=False))
    course = world.Course(
        phrases.plan_steps(a.text, start), base.obstacles if base else [], start, "say"
    )
    r = cli.run(course, a)
    r["text"], r["mission"] = a.text, planned
    out = json.dumps(r, indent=2, ensure_ascii=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(out + "\n")
    print(out)
    raise SystemExit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
