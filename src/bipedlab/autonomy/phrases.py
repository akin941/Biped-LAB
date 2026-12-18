"""WP6-12: plain-language commands -> bounded mission (ADR-0006), offline, no LLM.

A person (later a voice front end or a language model) types or says something like
``"2 metre ileri git, sola dön, 1 metre ileri, 3 saniye bekle, eve dön"`` or
``"go forward 1.5 m then turn right and go to 2, 1"``. :func:`plan_text` turns it
into the mission JSON of :mod:`bipedlab.autonomy.mission` and validates it there, so
the text can never ask for more than the schema allows (no joints, no speeds above
the walk caps, at most ``MAX_STEPS`` steps). Like the schema it is all or nothing:
one clause it does not understand rejects the whole command, with the reason.

Clauses are split at commas, full stops, semicolons and "sonra / ve / then / and".
Understood (Turkish or English, case and Turkish letters ignored):

- forward D: ``2 metre ileri (git)``, ``ileri 50 cm``, ``go forward 1.5 m``; D <= 5 m
- turn: ``sola / sağa dön (45 derece)``, ``turn left / right (30 degrees)`` (default
  90), ``arkana dön`` / ``turn around`` (180)
- go to a point: ``2, 1 noktasına git``, ``go to (2,1)`` (world frame, m; a comma
  needs a space after it or brackets, since ``1,5`` is a Turkish decimal comma)
- go home: ``eve / başa / geri dön``, ``go home`` / ``return``
- wait: ``3 saniye bekle``, ``wait 2 s``; ``dur`` / ``stop`` alone = stop here

Relative moves are chained from the pose the mission starts at (the course start).
Walking backwards is refused: the reference policy was not trained for it.
"""

from __future__ import annotations

import math
import re
from typing import Any

from bipedlab.autonomy.mission import MissionError, Step, parse_mission
from bipedlab.autonomy.navigator import Pose2D, wrap

MAX_FORWARD_M = 5.0
ORIGIN = Pose2D(0.0, 0.0, 0.0)
_TR = str.maketrans("çğıöşüâîûİ", "cgiosuaiui")
_WORDS = {"yarim": 0.5, "half": 0.5, "bir": 1, "one": 1, "a": 1, "iki": 2, "two": 2,
          "uc": 3, "three": 3, "dort": 4, "four": 4, "bes": 5, "five": 5}  # fmt: skip
_NUM = r"(-?\d+(?:[.,]\d+)?|" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")"
_SPLIT = re.compile(r"\s*(?:[,;.](?!\d)|\bsonra\b|\bve\b|\bthen\b|\band\b)\s*")


def _norm(text: str) -> str:
    return " ".join(text.replace("İ", "i").lower().translate(_TR).split())


def _num(tok: str) -> float:
    return float(_WORDS[tok]) if tok in _WORDS else float(tok.replace(",", "."))


def _distance(clause: str) -> float | None:
    m = re.search(_NUM + r"\s*(cm|santim\w*|centimet\w*|m|metre\w*|meter\w*|metr\w*)\b", clause)
    if m is None:
        return None
    d = _num(m.group(1))
    return d / 100.0 if m.group(2).startswith(("cm", "santim", "centi")) else d


def _clauses(text: str) -> list[str]:
    # "go to 2, 1" / "(2,1)": keep a point's comma inside its clause. A comma between
    # digits with no space and no brackets is a Turkish decimal comma ("1,5 metre").
    t = re.sub(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", r"\1 _ \2", _norm(text))
    t = re.sub(r"(-?\d+(?:[.,]\d+)?)\s*,\s+(-?\d+(?:[.,]\d+)?)", r"\1 _ \2", t)
    return [c for c in _SPLIT.split(t) if c]


def plan_text(text: str, start: Pose2D = ORIGIN) -> list[dict[str, Any]]:
    """Mission JSON for ``text``; raises :class:`MissionError` if any clause is not
    understood or the result breaks the schema."""
    clauses = _clauses(text)
    if not clauses:
        raise MissionError("empty command")
    x, y, yaw = start.x, start.y, start.yaw
    out: list[dict[str, Any]] = []
    for c in clauses:
        words = set(c.split())
        point = re.search(_NUM + r"\s*_\s*" + _NUM, c)
        if point and (words & {"git", "go", "noktasina", "noktaya", "to"}):
            nx, ny = _num(point.group(1)), _num(point.group(2))
            if math.hypot(nx - x, ny - y) > 1e-6:
                yaw = math.atan2(ny - y, nx - x)
            x, y = nx, ny
            out.append({"go_to": {"x": round(x, 3), "y": round(y, 3)}})
        elif words & {"eve", "basa", "baslangica", "home", "return"} or c in {
            "geri don",
            "geri gel",
        }:
            if math.hypot(start.x - x, start.y - y) > 1e-6:
                yaw = math.atan2(start.y - y, start.x - x)
            x, y = start.x, start.y
            out.append({"go_to": {"x": round(x, 3), "y": round(y, 3)}})
        elif words & {"geri", "back", "backward", "backwards"}:
            raise MissionError(f"{c!r}: walking backwards is not supported")
        elif words & {"ileri", "forward", "ahead", "duz", "straight"}:
            d = _distance(c)
            if d is None:
                raise MissionError(f"{c!r}: how far? (e.g. '1 metre ileri')")
            if not 0 < d <= MAX_FORWARD_M:
                raise MissionError(f"{c!r}: forward distance must be in (0, {MAX_FORWARD_M}] m")
            x, y = x + d * math.cos(yaw), y + d * math.sin(yaw)
            out.append({"go_to": {"x": round(x, 3), "y": round(y, 3)}})
        elif words & {"arkana", "around"}:
            yaw = wrap(yaw + math.pi)
            out.append({"turn_to": {"heading_deg": round(math.degrees(yaw), 1)}})
        elif words & {"sola", "left", "saga", "right", "sol", "sag"}:
            m = re.search(_NUM + r"\s*(derece|degree\w*|deg)\b", c)
            deg = _num(m.group(1)) if m else 90.0
            if not 0 < deg <= 180:
                raise MissionError(f"{c!r}: turn by (0, 180] degrees")
            left = bool(words & {"sola", "left", "sol"})
            yaw = wrap(yaw + math.radians(deg if left else -deg))
            out.append({"turn_to": {"heading_deg": round(math.degrees(yaw), 1)}})
        elif words & {"bekle", "wait", "dur", "stop", "pause"}:
            m = re.search(_NUM + r"\s*(saniye|sn|s|sec\w*)\b", c)
            out.append({"stop": {"seconds": _num(m.group(1))}} if m else {"stop": {}})
        else:
            raise MissionError(f"not understood: {c!r}")
    if "stop" not in out[-1]:
        out.append({"stop": {}})
    parse_mission(out)  # the schema has the last word
    return out


def plan_steps(text: str, start: Pose2D = ORIGIN) -> list[Step]:
    return parse_mission(plan_text(text, start))
