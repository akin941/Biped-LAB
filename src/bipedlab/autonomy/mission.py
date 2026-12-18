"""Bounded mission schema (WP6-01, ADR-0006).

A planner (a script, a person, later an LLM tool call) describes what the robot
should do only with these typed steps. Nothing here names a joint or a motor: the
navigator turns a step into ``(vx, wz)`` velocity commands, which still pass the
runtime's command gate, the locomotion policy and the safety supervisor.

JSON form (``parse_mission``): a list of one-key objects, e.g.::

    [{"go_to": {"x": 1.0, "y": 0.0}},
     {"turn_to": {"heading_deg": 90}},
     {"walk": {"vx": 0.15, "wz": 0.0, "seconds": 3}},
     {"stop": {"seconds": 1}}]

Anything else (an unknown step or field, a non-number, a value out of range, too
many steps) is refused as a whole: a mission either parses completely or not at all.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_STEPS = 32
MAX_GOAL_M = 20.0  # |x|, |y| of a goal, world frame, m
MAX_STEP_S = 120.0  # walk / stop duration, s
TOLERANCE_M = (0.05, 1.0)
# Walk speeds are capped well inside the gate (0.3 m/s, 1 rad/s) and the range the
# reference policy was trained on (vx 0.15 / 0.25 m/s, turning to 0.8 rad/s).
MAX_WALK_VX = 0.25
MAX_WALK_WZ = 0.8


class MissionError(ValueError):
    """The mission does not fit the schema; nothing of it is run."""


@dataclass(frozen=True)
class GoTo:
    x: float
    y: float
    tolerance: float = 0.1


@dataclass(frozen=True)
class TurnTo:
    heading_deg: float
    tolerance_deg: float = 8.0


@dataclass(frozen=True)
class Walk:
    vx: float
    wz: float
    seconds: float


@dataclass(frozen=True)
class Stop:
    seconds: float = 0.0


Step = GoTo | TurnTo | Walk | Stop

_FIELDS: dict[str, tuple[type, dict[str, tuple[float, float] | None]]] = {
    # step name: (class, {field: allowed closed range, or None = required finite only})
    "go_to": (
        GoTo,
        {"x": (-MAX_GOAL_M, MAX_GOAL_M), "y": (-MAX_GOAL_M, MAX_GOAL_M), "tolerance": TOLERANCE_M},
    ),
    "turn_to": (TurnTo, {"heading_deg": (-360.0, 360.0), "tolerance_deg": (2.0, 45.0)}),
    "walk": (
        Walk,
        {
            "vx": (-MAX_WALK_VX, MAX_WALK_VX),
            "wz": (-MAX_WALK_WZ, MAX_WALK_WZ),
            "seconds": (0.0, MAX_STEP_S),
        },
    ),
    "stop": (Stop, {"seconds": (0.0, MAX_STEP_S)}),
}
_OPTIONAL = {"go_to": {"tolerance"}, "turn_to": {"tolerance_deg"}, "stop": {"seconds"}}


def _number(where: str, value: Any, bounds: tuple[float, float] | None) -> float:
    # bool is an int in Python; refuse it so `true` never becomes 1 m/s.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MissionError(f"{where}: expected a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise MissionError(f"{where}: not finite")
    if bounds is not None and not bounds[0] <= v <= bounds[1]:
        raise MissionError(f"{where}: {v} outside [{bounds[0]}, {bounds[1]}]")
    return v


def parse_step(i: int, item: Any) -> Step:
    if not isinstance(item, dict) or len(item) != 1:
        raise MissionError(f"step {i}: expected one {{name: {{fields}}}} object")
    ((name, body),) = item.items()
    if name not in _FIELDS:
        raise MissionError(f"step {i}: unknown step {name!r} (allowed: {sorted(_FIELDS)})")
    if not isinstance(body, dict):
        raise MissionError(f"step {i} {name}: fields must be an object")
    cls, spec = _FIELDS[name]
    unknown = set(body) - set(spec)
    if unknown:
        raise MissionError(f"step {i} {name}: unknown field(s) {sorted(unknown)}")
    missing = set(spec) - set(body) - _OPTIONAL.get(name, set())
    if missing:
        raise MissionError(f"step {i} {name}: missing field(s) {sorted(missing)}")
    kwargs = {k: _number(f"step {i} {name}.{k}", v, spec[k]) for k, v in body.items()}
    step: Step = cls(**kwargs)
    return step


def parse_mission(data: Any) -> list[Step]:
    """Validates a decoded JSON mission; raises :class:`MissionError` on any flaw."""
    if not isinstance(data, list):
        raise MissionError("a mission is a list of steps")
    if not data:
        raise MissionError("empty mission")
    if len(data) > MAX_STEPS:
        raise MissionError(f"{len(data)} steps, at most {MAX_STEPS}")
    return [parse_step(i, item) for i, item in enumerate(data)]


def parse_mission_json(text: str) -> list[Step]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise MissionError(f"not JSON: {e}") from e
    return parse_mission(data)


def load_mission(path: str | Path) -> list[Step]:
    return parse_mission_json(Path(path).read_text())
