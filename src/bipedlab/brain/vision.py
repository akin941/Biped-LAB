"""WP7-04/05: what is in a picture: people to follow and things to name.

Two detectors, picked by measuring (``docs/experiments/2026-12-23-wp7-04-detectors.md``): a fast
one for people, a better one for things. Both run on this computer; pictures are neither sent
nor saved. Pictures are BGR uint8 arrays (height, width, 3), as OpenCV gives them."""

from __future__ import annotations

import hashlib
import math
import tomllib
import urllib.request
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bipedlab import REPO_ROOT
from bipedlab.brain.follow import Sighting

LOCK = REPO_ROOT / "learning/vision/models.lock.toml"
CACHE = REPO_ROOT / "learning/vision/cache"
PEOPLE_SCORE, THINGS_SCORE = 0.4, 0.6

# The 80 things of the COCO data set, in its order, as one says them in Turkish.
NAMES = (
    "insan", "bisiklet", "araba", "motosiklet", "uçak", "otobüs", "tren", "kamyon", "tekne",
    "trafik ışığı", "yangın musluğu", "dur levhası", "park sayacı", "bank", "kuş", "kedi",
    "köpek", "at", "koyun", "inek", "fil", "ayı", "zebra", "zürafa", "sırt çantası", "şemsiye",
    "el çantası", "kravat", "bavul", "frizbi", "kayak", "snowboard", "top", "uçurtma",
    "beyzbol sopası", "beyzbol eldiveni", "kaykay", "sörf tahtası", "tenis raketi", "şişe",
    "kadeh", "bardak", "çatal", "bıçak", "kaşık", "kase", "muz", "elma", "sandviç", "portakal",
    "brokoli", "havuç", "sosisli sandviç", "pizza", "donut", "pasta", "sandalye", "koltuk",
    "saksı bitkisi", "yatak", "yemek masası", "tuvalet", "televizyon", "dizüstü bilgisayar",
    "fare", "kumanda", "klavye", "cep telefonu", "mikrodalga fırın", "fırın",
    "ekmek kızartma makinesi", "lavabo", "buzdolabı", "kitap", "saat", "vazo", "makas",
    "oyuncak ayı", "saç kurutma makinesi", "diş fırçası",
)  # fmt: skip
PERSON = 0


Box4 = tuple[float, float, float, float]  # left, top, width, height in pixels


@dataclass(frozen=True)
class Thing:
    kind: int  # index in NAMES
    score: float
    box: Box4

    @property
    def name(self) -> str:
        return NAMES[self.kind]


@dataclass(frozen=True)
class Camera:
    """The camera on the robot. Defaults: Raspberry Pi Camera Module 3 Wide, 102 x 67 deg, on the
    trunk 25 cm above the floor and tilted up 10 deg: it sees feet from 0.6 m on and, at 1 m, a
    person up to the chest."""

    half_view: float = math.radians(51)
    half_view_up: float = math.radians(33.5)
    height: float = 0.25
    tilt: float = math.radians(10)

    def angles(self, u: float, v: float) -> tuple[float, float]:
        """(left, up) angles of a point; u, v in 0..1 from the left and the top."""
        left = math.atan((1 - 2 * u) * math.tan(self.half_view))
        up = math.atan((1 - 2 * v) * math.tan(self.half_view_up))
        return left, up

    def distance(self, v_bottom: float, v_top: float, pitch: float = 0.0) -> float:
        """How far a standing person is. Where the feet meet the floor, if they are in the
        picture; else by size, taking the visible part for a whole person (too near a guess:
        the robot then keeps more distance, not less). ``pitch``: trunk leaning forward, rad."""
        if v_bottom < 0.98:
            down = -(self.angles(0.5, v_bottom)[1] + self.tilt - pitch)
            if down > math.radians(1.5):
                return min(self.height / math.tan(down), 9.0)
        tall = self.angles(0.5, v_top)[1] - self.angles(0.5, v_bottom)[1]
        return min(1.7 / (2 * math.tan(max(tall, 0.02) / 2)), 9.0)


def model_file(name: str, lock: Path = LOCK, cache: Path = CACHE) -> Path:
    """The pinned model, downloaded on first use; anything with another sha256 is refused."""
    m = tomllib.loads(lock.read_text())[name]
    path = cache / f"{name}-{m['sha256'][:12]}.onnx"
    if not path.is_file():
        url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['file']}"
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read(200_000_000)
        if hashlib.sha256(data).hexdigest() != m["sha256"]:
            raise RuntimeError(f"{url}: not the pinned file")
        cache.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.replace(path)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != m["sha256"]:
        raise RuntimeError(f"{path} was changed; delete it to load it again")
    return path


def _session(path: Path, threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Yolox:
    """Fast detector (416 x 416)."""

    SIZE = 416

    def __init__(self, path: Path | None = None, threads: int = 2) -> None:
        self.net = _session(path or model_file("people"), threads)
        cells = [(k, x, y) for k in (8, 16, 32) for y in range(self.SIZE // k)
                 for x in range(self.SIZE // k)]  # fmt: skip
        grid = np.array(cells, dtype=np.float32)
        self.stride, self.corner = grid[:, :1], grid[:, 1:]

    def __call__(self, picture: np.ndarray, least: float = PEOPLE_SCORE) -> list[Thing]:
        import cv2

        h, w = picture.shape[:2]
        r = min(self.SIZE / h, self.SIZE / w)
        small = cv2.resize(picture, (max(1, round(w * r)), max(1, round(h * r))))
        square = np.full((self.SIZE, self.SIZE, 3), 114, dtype=np.uint8)
        square[: small.shape[0], : small.shape[1]] = small
        out = self.net.run(None, {"images": square.transpose(2, 0, 1)[None].astype(np.float32)})
        return self.read(out[0][0], r, w, h, least)

    def read(self, raw: np.ndarray, r: float, w: int, h: int, least: float) -> list[Thing]:
        score = raw[:, 4:5] * raw[:, 5:]
        kind = score.argmax(1)
        best = score[np.arange(len(kind)), kind]
        keep = best > least
        raw, kind, best = raw[keep], kind[keep], best[keep]
        size = np.exp(raw[:, 2:4]) * self.stride[keep] / r
        corner = (raw[:, :2] + self.corner[keep]) * self.stride[keep] / r - size / 2
        found = [Thing(int(k), float(s), _inside(c, z, w, h))
                 for k, s, c, z in zip(kind, best, corner, size, strict=True)]  # fmt: skip
        return _distinct(found)


class Dfine:
    """Better and slower detector (640 x 640)."""

    SIZE = 640

    def __init__(self, path: Path | None = None, threads: int = 4) -> None:
        self.net = _session(path or model_file("things"), threads)

    def __call__(self, picture: np.ndarray, least: float = THINGS_SCORE) -> list[Thing]:
        import cv2

        rgb = cv2.cvtColor(cv2.resize(picture, (self.SIZE, self.SIZE)), cv2.COLOR_BGR2RGB)
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        logits, boxes = self.net.run(None, {"pixel_values": x})
        h, w = picture.shape[:2]
        return self.read(logits[0], boxes[0], w, h, least)

    @staticmethod
    def read(logits: np.ndarray, boxes: np.ndarray, w: int, h: int, least: float) -> list[Thing]:
        score = 1.0 / (1.0 + np.exp(-logits))
        kind = score.argmax(1)
        found = []
        for i in np.flatnonzero(score.max(1) > least):
            size = boxes[i, 2:] * (w, h)
            corner = boxes[i, :2] * (w, h) - size / 2
            found.append(Thing(int(kind[i]), float(score[i, kind[i]]), _inside(corner, size, w, h)))
        return _distinct(found)


def _inside(corner: np.ndarray, size: np.ndarray, w: int, h: int) -> Box4:
    left, top = max(0.0, float(corner[0])), max(0.0, float(corner[1]))
    right = min(float(w), float(corner[0] + size[0]))
    bottom = min(float(h), float(corner[1] + size[1]))
    return left, top, max(0.0, right - left), max(0.0, bottom - top)


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    x = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    y = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(0.0, x) * max(0.0, y)
    return both / (a[2] * a[3] + b[2] * b[3] - both + 1e-9)


def _distinct(found: list[Thing], most: float = 0.45) -> list[Thing]:
    """The best box of each thing (one thing is often found several times)."""
    out: list[Thing] = []
    for t in sorted(found, key=lambda t: -t.score):
        if all(o.kind != t.kind or overlap(o.box, t.box) < most for o in out):
            out.append(t)
    return out


# --- for following ----------------------------------------------------------------------


def colours(picture: np.ndarray, box: Sequence[float]) -> tuple[float, ...]:
    """Clothes as numbers: a histogram of hue (with little weight for grey) and brightness over
    the middle of the box, where the background is not."""
    import cv2

    x, y, w, h = (round(v) for v in box)
    part = picture[y + h // 6 : y + h * 2 // 3, x + w // 4 : x + w - w // 4]
    if part.shape[0] < 4 or part.shape[1] < 4:
        return ()
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    # How much of a colour it is: saturation, but not in the dark, where hue is noise.
    strong = (hsv[:, 1] / 255) * np.minimum(1.0, hsv[:, 2] / 80)
    hue = np.histogram(hsv[:, 0], bins=18, range=(0, 180), weights=strong)[0]
    light = np.histogram(hsv[:, 2], bins=8, range=(0, 256), weights=1 - strong)[0]
    # Share each bin with its neighbours, so that a little more light does not make another
    # colour. Hue is a circle: red lies at both ends.
    hue = 0.5 * hue + 0.25 * (np.roll(hue, 1) + np.roll(hue, -1))
    for _ in range(2):  # brightness says less than hue: smooth it more
        ends = np.pad(light, 1, mode="edge")
        light = 0.5 * light + 0.25 * (ends[:-2] + ends[2:])
    both = np.sqrt(np.concatenate([hue, light]) / len(hsv))
    return tuple(float(v) for v in both)


def people(
    picture: np.ndarray, found: Sequence[Thing], camera: Camera, pitch: float = 0.0
) -> list[Sighting]:
    h, w = picture.shape[:2]
    out = []
    for t in found:
        if t.kind != PERSON or t.box[3] < 0.1 * h:
            continue
        left, top, wide, high = t.box
        bearing = camera.angles((left + wide / 2) / w, 0.5)[0]
        distance = camera.distance((top + high) / h, top / h, pitch)
        out.append(Sighting(bearing, distance, colours(picture, t.box)))
    return out


# --- for naming -------------------------------------------------------------------------

_COUNT = ("sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on")


def shown(found: Sequence[Thing], w: int, h: int) -> Thing | None:
    """The thing somebody holds up: clearly seen and near the middle. Size says nothing: the
    largest thing is often the furniture behind (measured, WP7-05). People hold it, they are
    not it, unless nothing else is there."""

    def rank(t: Thing) -> float:
        x, y, bw, bh = t.box
        return t.score - math.hypot((x + bw / 2) / w - 0.5, (y + bh / 2) / h - 0.5)

    things = [t for t in found if t.kind != PERSON] or list(found)
    return max(things, key=rank, default=None)


def describe(found: Sequence[Thing]) -> str:
    """ "Bir bardak ve iki sandalye görüyorum." """
    if not found:
        return "Tanıdığım bir şey görmüyorum."
    counts = Counter(t.name for t in sorted(found, key=lambda t: -t.box[2] * t.box[3]))
    parts = [f"{_COUNT[n] if n < len(_COUNT) else 'çok sayıda'} {name}"
             for name, n in counts.most_common(5)]  # fmt: skip
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " ve " + parts[-1]
    return f"{capital(text)} görüyorum."


def capital(text: str) -> str:
    return text[:1].replace("i", "İ").replace("ı", "I").upper() + text[1:]
