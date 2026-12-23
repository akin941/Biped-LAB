"""Robot packages (ADR-0018): ``robots/<id>/robot.toml`` is the only description of a robot.

``load("v1")`` checks and returns it. ``pack`` writes the archive that goes onto the robot's
own computer. Walking policies are not in git: :meth:`Robot.find_policy` finds the file and
accepts it only with the sha256 the package names."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import re
import tarfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bipedlab import REPO_ROOT
from bipedlab.design.biped_v3 import MOTOR_SETS

ROBOTS = REPO_ROOT / "robots"
POLICY_DIR_ENV = "BIPEDLAB_POLICIES"  # extra folder: <dir>/<robot>-<policy>.bpml
STATUSES = ("development", "frozen")


class RobotError(ValueError):
    """A package that is wrong, or a file it needs that is missing or different."""


@dataclass(frozen=True)
class Policy:
    task: str
    sha256: str
    search: tuple[str, ...]
    odom_vx_gain: float


@dataclass(frozen=True)
class Device:
    name: str
    target: str  # Rust target triple of its computer


@dataclass(frozen=True)
class Robot:
    id: str
    name: str
    status: str
    release_commit: str | None
    capabilities: tuple[str, ...]
    model: Path
    hello: Path
    servo: str
    torque_limit: float | None  # one limit for all joints, or
    no_load_speed: float | None
    motors: str | None  # a set of motors with a curve each (design/biped_v3.py)
    runtime_args: tuple[str, ...]
    range_sensor: str
    camera: bool
    microphone: bool
    policies: dict[str, Policy]
    devices: dict[str, Device]
    frozen: dict[str, str]

    def find_policy(self, name: str = "walk") -> Path:
        p = self.policies[name]
        places = [REPO_ROOT / s for s in p.search]
        if extra := os.environ.get(POLICY_DIR_ENV):
            places.insert(0, Path(extra) / f"{self.id}-{name}.bpml")
        wrong = []
        for f in places:
            if f.is_file():
                if sha256(f) == p.sha256:
                    return f
                wrong.append(str(f))
        looked = ", ".join(map(str, places))
        if wrong:
            raise RobotError(f"{self.id}: {', '.join(wrong)} is not the {p.task} policy (sha256)")
        raise RobotError(f"{self.id}: policy {name!r} ({p.task}) not found; looked in {looked}")

    def changed_files(self) -> list[str]:
        """Files of a frozen robot that no longer are what was frozen."""
        return [f for f, h in self.frozen.items()
                if not (REPO_ROOT / f).is_file() or sha256(REPO_ROOT / f) != h]  # fmt: skip


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Table:
    """A TOML table that must be used up: a misspelt key is an error, not a default."""

    def __init__(self, data: Any, where: str) -> None:
        if not isinstance(data, dict):
            raise RobotError(f"{where}: expected a table")
        self.data, self.where = dict(data), where

    def take(self, key: str, kind: type, default: Any = ...) -> Any:
        if key not in self.data:
            if default is ...:
                raise RobotError(f"{self.where}: {key} is missing")
            return default
        v = self.data.pop(key)
        if kind is float and type(v) is int:
            v = float(v)
        if type(v) is not kind:
            raise RobotError(f"{self.where}: {key} must be {kind.__name__}, got {v!r}")
        return v

    def strings(self, key: str) -> tuple[str, ...]:
        v = self.take(key, list)
        if not all(isinstance(x, str) for x in v):
            raise RobotError(f"{self.where}: {key} must be a list of strings")
        return tuple(v)

    def table(self, key: str, default: Any = ...) -> _Table:
        return _Table(self.take(key, dict, default), f"{self.where}: [{key}]")

    def done(self) -> None:
        if self.data:
            raise RobotError(f"{self.where}: unknown {', '.join(sorted(self.data))}")


def _positive(t: _Table, key: str) -> float:
    v: float = t.take(key, float)
    if not 0.0 < v < 1e4:
        raise RobotError(f"{t.where}: {key} must be positive, got {v}")
    return v


def _hash(t: _Table, key: str) -> str:
    v: str = t.take(key, str)
    if not re.fullmatch(r"[0-9a-f]{64}", v):
        raise RobotError(f"{t.where}: {key} is not a sha256")
    return v


def _inside(rel: str, where: str) -> str:
    if not (REPO_ROOT / rel).resolve().is_relative_to(REPO_ROOT):
        raise RobotError(f"{where}: {rel} is outside the repository")
    return rel


def ids(root: Path = ROBOTS) -> list[str]:
    return sorted(p.parent.name for p in root.glob("*/robot.toml"))


def load(robot: str, root: Path = ROBOTS) -> Robot:
    if robot not in ids(root):
        raise RobotError(f"no robot {robot!r}; there are: {', '.join(ids(root))}")
    where = f"robots/{robot}/robot.toml"
    try:
        t = _Table(tomllib.loads((root / robot / "robot.toml").read_text()), where)
    except tomllib.TOMLDecodeError as e:
        raise RobotError(f"{where}: {e}") from e
    if (schema := t.take("schema", int)) != 1:
        raise RobotError(f"{where}: schema {schema} is not supported")
    if (rid := t.take("id", str)) != robot:
        raise RobotError(f"{where}: id is {rid!r}")
    status = t.take("status", str)
    if status not in STATUSES:
        raise RobotError(f"{where}: status must be one of {', '.join(STATUSES)}")
    commit = t.take("release_commit", str, None)
    body, servo, sensors = t.table("body"), t.table("servo"), t.table("sensors")
    runtime = t.table("runtime")
    motors = servo.take("motors", str, None)
    if motors is not None and motors not in MOTOR_SETS:
        raise RobotError(f"{where}: motors must be one of {', '.join(MOTOR_SETS)}")
    policies, devices = {}, {}
    pol, dev = t.table("policy"), t.table("device", {})
    for name in list(pol.data):
        p = pol.table(name)
        search = tuple(_inside(s, p.where) for s in p.strings("search"))
        policies[name] = Policy(
            p.take("task", str), _hash(p, "sha256"), search, _positive(p, "odom_vx_gain")
        )
        p.done()
    for name in list(dev.data):
        d = dev.table(name)
        devices[name] = Device(d.take("name", str), d.take("target", str))
        d.done()
    fr = t.table("frozen", {})
    frozen = {_inside(f, fr.where): _hash(fr, f) for f in list(fr.data)}
    r = Robot(
        id=rid,
        name=t.take("name", str),
        status=status,
        release_commit=commit,
        capabilities=t.strings("capabilities"),
        model=REPO_ROOT / _inside(body.take("model", str), body.where),
        hello=REPO_ROOT / _inside(body.take("hello", str), body.where),
        servo=servo.take("name", str),
        torque_limit=None if motors else _positive(servo, "torque_limit"),
        no_load_speed=None if motors else _positive(servo, "no_load_speed"),
        motors=motors,
        runtime_args=runtime.strings("args"),
        range_sensor=sensors.take("range", str),
        camera=sensors.take("camera", bool),
        microphone=sensors.take("microphone", bool),
        policies=policies,
        devices=devices,
        frozen=frozen,
    )
    for x in (body, servo, sensors, runtime, pol, dev, fr, t):
        x.done()
    if "walk" not in policies:
        raise RobotError(f"{where}: [policy.walk] is missing")
    if (status == "frozen") != bool(frozen and commit):
        raise RobotError(f"{where}: a frozen robot, and only that, has release_commit and [frozen]")
    for f in (r.model, r.hello):
        if not f.is_file():
            raise RobotError(f"{where}: {f.relative_to(REPO_ROOT)} does not exist")
    return r


START = """#!/bin/sh
# {id} ({name}) on {device}. Never run on a real robot yet.
# First power-on: robot on its stand, emergency stop in hand, owner present
# (docs/testing/PHASE5_BRINGUP_PLAN.md). Torque stays at 30 % unless TORQUE is set.
set -eu
cd "$(dirname "$0")"
: "${{SERVO_PORT:?set SERVO_PORT, e.g. /dev/serial0}}" "${{IMU:?set IMU, e.g. mpu6050:/dev/i2c-1}}"
: "${{COMMAND_KEY:?set COMMAND_KEY to the key file shared with your computer (ADR-0014)}}"
exec ./biped-runtime --device "$SERVO_PORT" --servos pwm --hello joints.hello --imu "$IMU" \\
    --torque-fraction "${{TORQUE:-0.3}}" --controller policy:walk.bpml {args} \\
    --command-udp "${{LISTEN:-0.0.0.0:9870}}" --command-key "$COMMAND_KEY" --status "$@"
"""


def pack(robot: Robot, device: str, binary: Path, out: Path) -> dict[str, str]:
    """Writes ``out`` (.tar.gz) for ``device``; returns the sha256 of each file in it.

    The same inputs give the same bytes, so two packs can be compared by hash."""
    if device not in robot.devices:
        raise RobotError(f"{robot.id} has no device {device!r}: {', '.join(robot.devices)}")
    if changed := robot.changed_files():
        raise RobotError(f"{robot.id} is frozen, but these changed: {', '.join(changed)}")
    head = binary.read_bytes()[:20]
    # ELF, 64 bit, little-endian, machine 183 = AArch64.
    if robot.devices[device].target.startswith("aarch64") and (
        head[:6] != b"\x7fELF\x02\x01" or head[18:20] != b"\xb7\x00"
    ):
        raise RobotError(f"{binary} is not a program for {robot.devices[device].name}")
    start = START.format(
        id=robot.id,
        name=robot.name,
        device=robot.devices[device].name,
        args=" ".join(robot.runtime_args),
    )
    files = {
        "biped-runtime": (binary.read_bytes(), 0o755),
        "joints.hello": (robot.hello.read_bytes(), 0o644),
        "robot.toml": ((ROBOTS / robot.id / "robot.toml").read_bytes(), 0o644),
        "start.sh": (start.encode(), 0o755),
        "walk.bpml": (robot.find_policy().read_bytes(), 0o644),
    }
    sums = {n: hashlib.sha256(b).hexdigest() for n, (b, _) in files.items()}
    files["SHA256SUMS"] = ("".join(f"{h}  {n}\n" for n, h in sums.items()).encode(), 0o644)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, (data, mode) in files.items():
            info = tarfile.TarInfo(f"{robot.id}-{device}/{name}")
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(buf.getvalue(), mtime=0))
    return sums
