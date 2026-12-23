"""ADR-0016: run a mission on a robot in another process, simulated or real.

Usage (the robot runs ``biped-runtime --status --command-udp ...`` with range sensors;
for a simulated one start ``scripts/sim_robot.py`` first):
  uv run python scripts/robot_mission.py 127.0.0.1:9870 simulation/courses/square.json
  uv run python scripts/robot_mission.py 127.0.0.1:9870 --say "2 metre ileri git, eve dön"
  uv run python scripts/robot_mission.py 192.168.1.20:9870 --say "go forward 1 m" \\
      --command-key ~/.config/biped/command.key --log run.jsonl --out run.json
  uv run python scripts/robot_mission.py 127.0.0.1:9870 --say "sola dön" --dry-run

Only the mission and the start pose of a course are used; its obstacles are not told to
the robot, which has to see them. ``--dashboard`` shows the run live in a browser on this
computer (it can only look). Exit code: 0 mission done, 1 it failed (the reason is
printed), 2 refused before anything was sent. Ctrl-C stops the robot. Without
``--command-key`` only a robot on this computer can be used (ADR-0014). On hardware the
Phase 5 plan and the owner's approval come first.
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from bipedlab import command_channel as cc
from bipedlab import robots
from bipedlab.autonomy import phrases, world
from bipedlab.autonomy.live import LiveMission, StatusHook
from bipedlab.autonomy.odometry import DeadReckoning
from bipedlab.telemetry.live import LiveDashboard, sample_from_status


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("robot", metavar="HOST:PORT", help="the runtime's --command-udp address")
    p.add_argument("course", type=Path, nargs="?", help="course JSON (simulation/courses/)")
    p.add_argument("--say", metavar="TEXT", help="plain-language mission (Turkish or English)")
    p.add_argument("--command-key", type=Path, default=None, metavar="FILE")
    p.add_argument("--package", choices=robots.ids(), help="robot package, for its odometry gain")
    p.add_argument("--odom-vx-gain", type=float, default=None, help="walked / commanded speed")
    p.add_argument("--max-s", type=float, default=120.0, help="give up after this long")
    p.add_argument("--dry-run", action="store_true", help="print the mission, send nothing")
    p.add_argument("--log", type=Path, default=None, help="JSON line per status and command")
    p.add_argument("--out", type=Path, default=None, help="full result, with the path")
    p.add_argument(
        "--dashboard", type=int, nargs="?", const=0, metavar="PORT",
        help="live page in the browser; prints its address (default: any free port)",
    )  # fmt: skip
    a = p.parse_args(argv)
    if (a.course is None) == (a.say is None):
        p.error("give a course file or --say TEXT")
    if a.odom_vx_gain is None:
        walk = robots.load(a.package).policies["walk"] if a.package else None
        a.odom_vx_gain = walk.odom_vx_gain if walk else 1.0
    if not 0.0 < a.odom_vx_gain <= 2.0:
        p.error("--odom-vx-gain must be in (0, 2]")
    if not 0.0 < a.max_s <= 3600.0:
        p.error("--max-s must be in (0, 3600]")
    return a


def plan(a: argparse.Namespace) -> tuple[world.Course, list[dict[str, Any]]]:
    """The validated mission and its JSON form."""
    if a.say is not None:
        planned = phrases.plan_text(a.say)
        return world.parse_course({"mission": planned}, "say"), planned
    course = world.load_course(a.course)
    return course, json.loads(a.course.read_text())["mission"]


def connect(robot: str, key_file: Path | None) -> cc.CommandSender:
    """A sender for ``robot``; ValueError or OSError if it cannot work."""
    host, _, port = robot.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"robot address must be HOST:PORT, got {robot!r}")
    sender = cc.CommandSender(host, int(port), cc.load_key(key_file) if key_file else None)
    if key_file is None and not ipaddress.ip_address(sender.addr[0]).is_loopback:
        sender.close()
        raise ValueError("a robot on the network needs --command-key")
    return sender


def run(
    a: argparse.Namespace,
    course: world.Course,
    sender: cc.CommandSender,
    log: TextIO | None = None,
    on_status: StatusHook | None = None,
) -> dict[str, Any]:
    """Runs the mission; ``on_status`` sees every status (e.g. for a dashboard)."""
    return LiveMission(
        course.mission,
        sender,
        start=course.start,
        odometry=DeadReckoning(vx_gain=a.odom_vx_gain),
        max_s=a.max_s,
        on_status=on_status,
        log=log,
    ).run()


def dashboard_hook(dash: LiveDashboard, steps: int) -> StatusHook:
    """Feeds the live page, with the mission step in the owner's words."""

    def hook(status: cc.RobotStatus, info: dict[str, Any]) -> None:
        k = info["step"]
        text = f"Adım {k + 1} / {steps}" if k < steps else "Görev bitti"
        dash.publish(sample_from_status(status, {**info, "step": text}))

    return hook


def main(argv: Sequence[str] | None = None) -> int:
    a = parse(argv)
    try:
        course, planned = plan(a)
        shown = {"mission": planned, "start": vars(course.start)}
        print(json.dumps(shown, ensure_ascii=False), flush=True)
        if a.dry_run:
            return 0
        for path in (a.log, a.out):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        log = a.log.open("w") if a.log else None
        dash = LiveDashboard(a.dashboard) if a.dashboard is not None else None
        sender = connect(a.robot, a.command_key)
    except (KeyError, TypeError, ValueError, OSError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    with log or contextlib.nullcontext(), dash or contextlib.nullcontext():
        if dash is not None:
            print(f"canlı izleme: {dash.url}", file=sys.stderr, flush=True)
        r = run(a, course, sender, log, dash and dashboard_hook(dash, len(course.mission)))
    r.update(robot=a.robot, course=course.name, mission=planned)
    r["channel"] = vars(sender.status_stats)
    if a.out:
        a.out.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "path"}, indent=2, ensure_ascii=False))
    return 0 if r["done"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
