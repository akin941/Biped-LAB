"""ADR-0016: a virtual robot: MuJoCo course + ``biped-runtime --status`` on a UDP port.

It behaves towards a mission client like the real robot: command channel in, status
stream out, nothing else. Start it, then drive it from another terminal:
  (cd runtime && cargo build --release)
  uv run python scripts/sim_robot.py simulation/courses/doorway.json --port 9870 \\
      --controller policy:mac54.bpml -- --joint-feedback commanded
  uv run python scripts/robot_mission.py 127.0.0.1:9870 simulation/courses/doorway.json

It runs in real time until ``--max-s`` or Ctrl-C and then prints what really happened
(the client only knows its own estimate): fall, supervisor bits, contacts, clearance,
true final pose. Exit code 0 if none of these went wrong. ``scripts/compare_mission.py``
sets the client's estimate against it. With a walking policy add ``--hold-still 0.5:0.5``
to the runtime arguments: without it the robot steps and slowly turns until a client
comes. Arguments after ``--`` go to biped-runtime.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import socket
import threading
from collections.abc import Callable
from pathlib import Path

from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import cli, runner, world
from bipedlab.autonomy.navigator import Pose2D
from bipedlab.brain import eyes
from bipedlab.brain.simeyes import SimEyes, SimPerson
from bipedlab.design.biped_v3 import MOTOR_SETS


def see(a: argparse.Namespace, course: world.Course) -> Callable[[float, Pose2D], None]:
    """Puts the person into the course and a camera onto the robot (WP7-04)."""
    path = tuple((float(x), float(y)) for x, y in a.person)
    person = SimPerson(path, a.person_speed, a.person_start)
    walls = list(course.obstacles)
    course.obstacles.append(person)  # type: ignore[arg-type]  # has at() and a size like a Box
    now = [0.0, Pose2D(0.0, 0.0, 0.0)]
    camera = SimEyes(lambda: now[1], lambda: now[0], [person], walls)  # type: ignore
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def watch(t: float, pose: Pose2D) -> None:
        now[:] = [t, pose]
        if (people := camera()) is not None:
            with contextlib.suppress(OSError):  # nobody listens yet
                sock.sendto(eyes.encode(people), ("127.0.0.1", a.eyes_port))

    return watch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("course", type=Path, help="obstacles are used, the mission is not")
    p.add_argument("--host", default="127.0.0.1", help="other addresses need --command-key")
    p.add_argument("--port", type=int, default=9870)
    p.add_argument("--command-key", type=Path, default=None, metavar="FILE")
    p.add_argument("--controller", default="stand", help="as biped-runtime --controller")
    p.add_argument("--max-s", type=float, default=300.0)
    p.add_argument("--gyro-bias", type=float, default=0.005, help="rad/s on the yaw rate")
    cli.add_robot_arguments(p)
    p.add_argument(
        "--person", type=json.loads, metavar="[[X,Y],...]", help="somebody who walks this path"
    )
    p.add_argument("--person-speed", type=float, default=0.15, help="m/s")
    p.add_argument("--person-start", type=float, default=10.0, help="s before the person walks")
    p.add_argument("--eyes-port", type=int, default=9880, help="the camera sends here (loopback)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--env-label", default="unlabelled", help="cloud / gha-linux / mac-m5")
    a = cli.parse(p)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    extra = ["--controller", a.controller, *a.runtime_args]
    if a.command_key:
        extra = ["--command-key", str(a.command_key), *extra]
    course = world.load_course(a.course)
    watch = see(a, course) if a.person else lambda t, pose: None
    print(f"virtual robot on udp://{a.host}:{a.port}, Ctrl-C ends it", flush=True)
    r = runner.run_virtual_robot(
        course,
        cli.MODELS[a.model],
        f"{a.host}:{a.port}",
        extra,
        max_s=a.max_s,
        binary=a.binary,
        bridge=rb.BridgeConfig(
            torque_limit=a.torque_limit,
            motor_no_load_speed=a.motor_no_load_speed,
            motors=MOTOR_SETS.get(a.motors),
            gyro_bias=a.gyro_bias,
        ),
        stop=stop.is_set,
        watch=watch,
    )
    r.update(model=a.model, env_label=a.env_label)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(r) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "path"}, indent=2))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
