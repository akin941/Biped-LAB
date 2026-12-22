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
import json
import signal
import threading
from pathlib import Path

from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import cli, runner, world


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
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--env-label", default="unlabelled", help="cloud / gha-linux / mac-m5")
    a = cli.parse(p)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    extra = ["--controller", a.controller, *a.runtime_args]
    if a.command_key:
        extra = ["--command-key", str(a.command_key), *extra]
    print(f"virtual robot on udp://{a.host}:{a.port}, Ctrl-C ends it", flush=True)
    r = runner.run_virtual_robot(
        world.load_course(a.course),
        cli.MODELS[a.model],
        f"{a.host}:{a.port}",
        extra,
        max_s=a.max_s,
        binary=a.binary,
        bridge=rb.BridgeConfig(
            torque_limit=a.torque_limit,
            motor_no_load_speed=a.motor_no_load_speed,
            gyro_bias=a.gyro_bias,
        ),
        stop=stop.is_set,
    )
    r.update(model=a.model, env_label=a.env_label)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(r) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "path"}, indent=2))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
