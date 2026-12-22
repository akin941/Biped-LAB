"""WP4-14/16: send velocity commands to a running ``biped-runtime --command-udp``.

Usage:
  uv run python scripts/teleop.py --port 9870 --hold 0.15 0 0 --seconds 5
  uv run python scripts/teleop.py --port 9870 --keyboard   # w/s a/d q/e, space = stop, x = quit
  uv run python scripts/teleop.py --port 9870 --keyboard --dashboard 8765  # live page too
  uv run python scripts/teleop.py --new-key ~/.config/biped/command.key   # once, mode 0600
  uv run python scripts/teleop.py --port 9870 --key-file ~/.config/biped/command.key --keyboard

Without ``--key-file`` it uses the loopback-only all-zero key (ADR-0014).

Sends at ``--rate`` Hz. Stopping this script stops the robot: the runtime's gate
ramps the command to zero 0.5 s after the last packet. ``--dashboard`` needs the runtime's
``--status`` (ADR-0016) and shows the robot live in a browser on this computer.
"""

from __future__ import annotations

import argparse
import time

from bipedlab.command_channel import CommandSender, KeyTeleop, load_key, new_key_file
from bipedlab.telemetry.live import LiveDashboard, sample_from_status


class Teleop:
    """The sender, plus the live page if there is one."""

    def __init__(self, tx: CommandSender, dash: LiveDashboard | None = None) -> None:
        self.tx, self.dash = tx, dash

    def send(self, vx: float, vy: float, wz: float) -> None:
        self.tx.send(vx, vy, wz)
        for status in self.tx.poll_status():  # drained even without a page to show them
            if self.dash is not None:
                info = {"step": "Elle kumanda", "mission_command": (vx, vy, wz)}
                self.dash.publish(sample_from_status(status, info))


def hold(tx: Teleop, cmd: list[float], seconds: float, rate: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        tx.send(*cmd)
        time.sleep(1.0 / rate)


def keyboard(tx: Teleop, rate: float) -> None:
    import curses

    def loop(scr: curses.window) -> None:
        scr.nodelay(True)
        tele = KeyTeleop()
        while True:
            key = scr.getch()
            if key == ord("x"):
                return
            if key != -1:
                tele.press(chr(key))
            vx, vy, wz = tele.command()
            scr.erase()
            scr.addstr(0, 0, "w/s ileri-geri  a/d sol-sag  q/e donus  bosluk dur  x cik")
            if tx.dash is not None:
                scr.addstr(1, 0, f"canli izleme: {tx.dash.url}")
            scr.addstr(2, 0, f"vx {vx:+.3f} m/s   vy {vy:+.3f} m/s   wz {wz:+.3f} rad/s")
            tx.send(vx, vy, wz)
            time.sleep(1.0 / rate)

    curses.wrapper(loop)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int)
    p.add_argument(
        "--key-file", help="hex pre-shared key (same file as biped-runtime --command-key)"
    )
    p.add_argument("--rate", type=float, default=20.0, help="packets per second")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--new-key", metavar="FILE", help="write a new random key file and exit")
    mode.add_argument("--hold", type=float, nargs=3, metavar=("VX", "VY", "WZ"))
    mode.add_argument("--keyboard", action="store_true")
    p.add_argument("--seconds", type=float, default=5.0, help="with --hold")
    p.add_argument("--dashboard", type=int, metavar="PORT", help="live page, 0 = any port")
    args = p.parse_args()
    if args.new_key:
        print(new_key_file(args.new_key))
        return
    if args.port is None:
        p.error("--port is required")
    tx = CommandSender(args.host, args.port, load_key(args.key_file) if args.key_file else None)
    dash = LiveDashboard(args.dashboard) if args.dashboard is not None else None
    try:
        tx.connect()
        if dash is not None:
            print(f"canlı izleme: {dash.url}", flush=True)
        robot = Teleop(tx, dash)
        if args.keyboard:
            keyboard(robot, args.rate)
        else:
            hold(robot, args.hold, args.seconds, args.rate)
    finally:
        tx.close()
        if dash is not None:
            dash.close()


if __name__ == "__main__":
    main()
