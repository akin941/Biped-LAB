"""WP7-05: "bu benim anahtarım": knowing single things again after a few looks, no training.

A picture of the thing becomes 384 numbers (DINOv2-small, Apache-2.0); a thing is known by the
numbers of its few pictures. Thresholds were measured on 50 hand-held things in 11 places
(``docs/experiments/2026-12-23-wp7-05-teaching.md``). What decides is how many *different places*
a thing was shown in, so teaching the same name again adds to it.

Only the numbers and the name are stored, in one file on this computer; no pictures."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bipedlab.brain import vision

SURE, MAYBE = 0.63, 0.55
LOOKS = 4  # pictures for one lesson or one answer
MAX_THINGS, MAX_LOOKS_EACH = 100, 40
FIND_SCORE = 0.3  # even a wrong kind of thing shows where the thing is
MAX_SHARE = 0.4  # of the picture; what is larger is furniture, not held up
STORE = Path.home() / ".local/share/bipedlab/things.json"


class Dino:
    """A picture as a unit vector."""

    SIZE = 224
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, path: Path | None = None, threads: int = 4) -> None:
        self.net = vision._session(path or vision.model_file("looks"), threads)

    def __call__(self, picture: np.ndarray) -> np.ndarray:
        import cv2

        small = cv2.resize(picture, (self.SIZE, self.SIZE), interpolation=cv2.INTER_CUBIC)
        x = (cv2.cvtColor(small, cv2.COLOR_BGR2RGB) / 255.0 - self.MEAN) / self.STD
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        out: np.ndarray = self.net.run(None, {"pixel_values": x})[0][0][0]
        unit: np.ndarray = out / np.linalg.norm(out)
        return unit


def held(picture: np.ndarray, found: Sequence[vision.Thing]) -> np.ndarray | None:
    """The square around what is held up: the detector says where something is, right or wrong
    about what. None if it sees nothing but people; then nothing is learnt or recognised."""
    h, w = picture.shape[:2]
    things = [t for t in found if t.kind != vision.PERSON
              and t.box[2] * t.box[3] <= MAX_SHARE * w * h]  # fmt: skip
    thing = vision.shown(things, w, h)
    if thing is None:
        return None
    left, top, wide, high = thing.box
    side = min(1.5 * max(wide, high), w, h)  # as loose as the pictures the limits come from
    if side < 32:
        return None
    x = int(np.clip(left + wide / 2 - side / 2, 0, w - side))
    y = int(np.clip(top + high / 2 - side / 2, 0, h - side))
    return picture[y : y + int(side), x : x + int(side)]


@dataclass(frozen=True)
class Known:
    name: str
    likeness: float

    @property
    def sure(self) -> bool:
        return self.likeness >= SURE


class Memory:
    """Taught things: name -> its looks. Kept in ``path``, readable by this user only."""

    def __init__(self, path: Path = STORE) -> None:
        self.path = path
        self.looks: dict[str, np.ndarray] = {}
        if path.is_file():
            data = json.loads(path.read_text())
            if data.get("model") != "dinov2-small":
                raise ValueError(f"{path} was made with another model")
            self.looks = {n: np.array(v, dtype=np.float32) for n, v in data["things"].items()}

    def teach(self, name: str, looks: Sequence[np.ndarray]) -> None:
        if name not in self.looks and len(self.looks) >= MAX_THINGS:
            raise ValueError("too many things")
        new = np.array(looks, dtype=np.float32)
        old = self.looks.get(name)
        both = new if old is None else np.concatenate([old, new])
        self.looks[name] = both[-MAX_LOOKS_EACH:]
        self._save()

    def recognise(self, looks: Sequence[np.ndarray]) -> Known | None:
        """The taught thing in these pictures (all of one thing), or None. The two best pictures
        count: in some the detector pointed elsewhere, and one alone could be luck."""
        if not self.looks or not len(looks):
            return None
        x = np.array(looks, dtype=np.float32)
        like = {n: float(np.sort((x @ v.T).max(1))[-2:].mean()) for n, v in self.looks.items()}
        best = max(like, key=lambda n: like[n])
        return Known(best, like[best]) if like[best] >= MAYBE else None

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        things = {n: [[round(float(a), 4) for a in row] for row in v]
                  for n, v in self.looks.items()}  # fmt: skip
        part = self.path.with_suffix(".part")
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"model": "dinov2-small", "things": things}, f, ensure_ascii=False)
        part.replace(self.path)


# One picture and what the detector found in it; None without a fresh picture.
Look = Callable[[], tuple[np.ndarray, list[vision.Thing]] | None]


class Teacher:
    """Collects several looks at the held thing and learns or recognises it."""

    def __init__(self, look: Look, embed: Callable[[], Any], memory: Memory) -> None:
        self.look, self._make, self.memory = look, embed, memory
        self._embed: Any = None

    def _looks(self) -> list[np.ndarray]:
        out = []
        for _ in range(2 * LOOKS):  # a picture in which it is not found is no harm
            seen = self.look()
            if seen is None:
                break
            part = held(*seen)
            if part is not None:
                self._embed = self._embed or self._make()
                out.append(self._embed(part))
            if len(out) == LOOKS:
                break
        return out

    def teach(self, name: str) -> str:
        looks = self._looks()
        if len(looks) < 2:
            return "Göremedim. Kameraya yakın, ortada tutar mısın?"
        again = name in self.memory.looks
        self.memory.teach(name, looks)
        if again:
            return f"Tamam, {name} için yeni görüntüler ekledim."
        return f"Tamam, öğrendim: {name}. Başka bir yerde bir daha gösterirsen daha iyi tanırım."

    def recognise(self) -> Known | None:
        return self.memory.recognise(self._looks()) if self.memory.looks else None
