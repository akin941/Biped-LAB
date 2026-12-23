"""WP7-04/05: a real camera as the robot's eyes.

One thread takes pictures and finds people in them as fast as the computer can; the session
asks for the newest result and is never held up. Only the newest picture is kept, in memory."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from bipedlab.brain import vision
from bipedlab.brain.follow import Sighting

STALE_S = 1.0  # an older picture answers no question


class CameraEyes:
    """``grab`` returns the next picture or None. ``find_people`` and ``find_things`` are the
    detectors; the second one is made when it is first needed (it is large)."""

    def __init__(
        self,
        grab: Callable[[], np.ndarray | None],
        find_people: Callable[[np.ndarray], list[vision.Thing]],
        make_things: Callable[[], Callable[[np.ndarray, float], list[vision.Thing]]],
        camera: vision.Camera | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.grab, self.find_people, self.make_things = grab, find_people, make_things
        self.camera, self.clock = camera or vision.Camera(), clock
        self.pictures = 0
        self.error: str | None = None
        self._things: Callable[[np.ndarray, float], list[vision.Thing]] | None = None
        self._lock = threading.Lock()
        self._picture: tuple[float, np.ndarray] | None = None
        self._new: Sequence[Sighting] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> CameraEyes:
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                picture = self.grab()
                if picture is None:
                    self._stop.wait(0.05)
                    continue
                taken = self.clock()
                seen = vision.people(picture, self.find_people(picture), self.camera)
                with self._lock:
                    self._picture, self._new = (taken, picture), seen
                    self.pictures += 1
        except Exception as e:  # a broken camera must not look like an empty room
            self.error = f"{type(e).__name__}: {e}"

    def __call__(self) -> Sequence[Sighting] | None:
        """For ``RobotSession``: the people in a new picture, None if there is none."""
        with self._lock:
            new, self._new = self._new, None
        return new

    def look(
        self, least: float = vision.THINGS_SCORE
    ) -> tuple[np.ndarray, list[vision.Thing]] | None:
        """The newest picture and the things in it; None without a fresh picture. Raises if
        the camera has failed, so that the reason is said."""
        if self.error is not None:
            raise RuntimeError(self.error)
        with self._lock:
            held = self._picture
        if held is None or self.clock() - held[0] > STALE_S:
            return None
        if self._things is None:
            self._things = self.make_things()
        return held[1], self._things(held[1], least)


def open_camera(source: int | str = 0) -> CameraEyes:
    """The computer's camera (macOS asks the owner once), or a video file for trying out."""
    import cv2

    device: Any = cv2.VideoCapture(source)
    if not device.isOpened():
        raise OSError(f"camera {source!r} does not open (permission? used by another program?)")
    device.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def grab() -> np.ndarray | None:
        ok, picture = device.read()
        return picture if ok else None

    return CameraEyes(grab, vision.Yolox(), vision.Dfine).start()
