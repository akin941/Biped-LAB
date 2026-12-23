"""WP7-03: talk to the robot in Turkish, by voice or by typing.

  uv run bipedlab robot sim v2 --course square          # terminal 1: a virtual robot
  uv run python scripts/talk.py 127.0.0.1:9870          # terminal 2: type sentences
  uv run --extra voice python scripts/talk.py 127.0.0.1:9870 --mic

"dur" stops the robot. It is a request like any other and takes a second or two to be heard:
**it is not the emergency stop.** Speech is turned into text on this computer; nothing is
uploaded or saved. The first --mic run downloads the speech model (about 500 MB for "small").
Ctrl-C ends the conversation and the robot stops.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bipedlab import command_channel as cc
from bipedlab import robots
from bipedlab.autonomy.odometry import DeadReckoning
from bipedlab.brain.assistant import Assistant
from bipedlab.brain.eyes import UdpEyes
from bipedlab.brain.session import RobotSession
from bipedlab.brain.teach import FIND_SCORE, STORE, Dino, Memory, Teacher


def voice() -> Callable[[str], None]:
    """Prints, and speaks where the computer has a Turkish voice (macOS: Yelda)."""
    speak = shutil.which("say")

    def say(text: str) -> None:
        print(f"robot: {text}", flush=True)
        if speak:
            subprocess.Popen(  # does not wait: the robot must not be held up by talking
                [speak, "-v", "Yelda", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )

    return say


def converse(session: RobotSession, brain: Assistant, heard: Iterable[str]) -> str | None:
    """Runs the robot in a thread and the conversation here; the reason if it was lost."""
    result: dict[str, str | None] = {}
    body = threading.Thread(target=lambda: result.update(session.run()), daemon=True)
    body.start()
    try:
        for sentence in heard:
            if not body.is_alive():
                break
            print(f"duydum: {sentence}", flush=True)
            brain.hear(sentence)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        session.close()
        body.join(timeout=5.0)
    return session.reason


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("robot", metavar="HOST:PORT")
    p.add_argument("--package", choices=robots.ids(), default="v2")
    p.add_argument("--command-key", type=Path, metavar="FILE", help="needed over the network")
    p.add_argument("--mic", action="store_true", help="listen instead of reading the keyboard")
    p.add_argument("--speech-model", default="small", help="Whisper size: base, small, medium")
    p.add_argument(
        "--eyes", type=int, metavar="PORT", help="sightings from sim_robot.py --person (9880)"
    )
    p.add_argument(
        "--camera", nargs="?", const="0", metavar="N", help="a real camera (default: the first)"
    )
    p.add_argument("--things", type=Path, default=STORE, help="where taught things are kept")
    p.add_argument("--quiet", action="store_true", help="print the answers, do not speak them")
    a = p.parse_args(argv)
    robot = robots.load(a.package)
    heard: Iterable[str]
    if a.mic:
        try:
            from bipedlab.brain import speech

            print("ses modeli açılıyor ...", flush=True)
            heard = speech.sentences(speech.microphone(), speech.Whisper(a.speech_model))
        except ImportError as e:
            print(f"refused: {e}; run with: uv run --extra voice ...", file=sys.stderr)
            return 2
    else:
        heard = (line for line in sys.stdin if line.strip())
    try:
        sender = cc.connect(a.robot, a.command_key)
    except (ValueError, OSError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    say = print if a.quiet else voice()
    gain = robot.policies["walk"].odom_vx_gain
    eyes: Any = UdpEyes(a.eyes) if a.eyes else lambda: None
    look = lambda: None  # noqa: E731
    teacher = None
    if a.camera is not None:
        try:
            from bipedlab.brain.camera import open_camera

            print("kamera açılıyor ...", flush=True)
            eyes = open_camera(int(a.camera) if a.camera.isdigit() else a.camera)
            look = eyes.look
            teacher = Teacher(lambda: eyes.look(FIND_SCORE), Dino, Memory(a.things))
        except ImportError as e:
            print(f"refused: {e}; run with: uv run --extra vision ...", file=sys.stderr)
            return 2
        except (OSError, RuntimeError) as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
    session = RobotSession(sender, say=say, eyes=eyes, odometry=DeadReckoning(vx_gain=gain))
    looking = ThreadPoolExecutor(max_workers=1)
    brain = Assistant(
        session, robot.capabilities, say=say, battery=lambda: battery(session), look=look,
        teacher=teacher, later=looking.submit,
    )  # fmt: skip
    print("Dinliyorum. Çıkmak için Ctrl-C.", flush=True)
    reason = converse(session, brain, heard)
    looking.shutdown(wait=True, cancel_futures=True)
    if hasattr(eyes, "close"):
        eyes.close()  # a thread inside a detector must not outlive the program
    if reason is not None:
        print(f"robot bağlantısı bitti: {reason}", file=sys.stderr)
    return 0 if reason is None else 1


def battery(session: RobotSession) -> float | None:
    return None if session.status is None else session.status.bus_voltage


if __name__ == "__main__":
    raise SystemExit(main())
