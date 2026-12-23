"""Host side of the runtime command channel (WP4-14, authenticated in WP4-17).

Velocity commands go to ``biped-runtime --command-udp HOST:PORT [--command-key FILE]``
(format in ``runtime/src/channel.rs``, design in ADR-0014). The sender first asks
for the runtime's session number (hello -> welcome), then sends commands tagged
with HMAC-SHA256 over a pre-shared key. The runtime's command gate clamps them,
limits their rate and stops the robot 0.5 s after the last accepted packet, so a
sender just keeps sending at 10-50 Hz; stopping to send means stop.

With ``--status`` the runtime answers its locked peer with one :class:`RobotStatus`
per control period (ADR-0016); :meth:`CommandSender.poll_status` reads them.

Without a key file both sides use an all-zero key, which the runtime allows only
on a loopback address.

:class:`KeyTeleop` turns key presses into a held command (for ``scripts/teleop.py``);
it has no terminal code, so it is tested on its own.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import ipaddress
import os
import secrets
import socket
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

VERSION = 2
HELLO, WELCOME, COMMAND, STATUS = b"BPCH", b"BPCN", b"BPCM", b"BPST"
HELLO_FMT = struct.Struct("<4sHQ")  # 14
WELCOME_FMT = struct.Struct("<4sHQQ")  # 22 + 16 tag
COMMAND_FMT = struct.Struct("<4sHQQ3d")  # 46 + 16 tag
# session, seq, step, time, quat, gyro, command, volts, deg C, bits, torque_enable, n
STATUS_FMT = struct.Struct("<4sHQQQd4d3d3d2dIBB")  # 140 + 8 n ranges + 16 tag
MAX_RANGES = 16  # sanity bound on n; the robot has three sensors
RECV_SIZE = 2048  # larger than any packet: a truncated one could never be told apart
MAX_PER_POLL = 256  # datagrams read per poll_status at most, so a flood cannot hang it
TAG = 16
MIN_KEY = 16
ZERO_KEY = bytes(32)

# Matches GateLimits::default() in runtime/src/gate.rs (the gate clamps anyway).
MAX = (0.3, 0.15, 1.0)


def tag(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()[:TAG]


def encode_hello(client_nonce: int) -> bytes:
    return HELLO_FMT.pack(HELLO, VERSION, client_nonce)


def encode_welcome(key: bytes, client_nonce: int, session: int) -> bytes:
    body = WELCOME_FMT.pack(WELCOME, VERSION, client_nonce, session)
    return body + tag(key, body)


def decode_welcome(key: bytes, buf: bytes, client_nonce: int) -> int:
    """The session number in a welcome, if it is authentic and answers our hello."""
    if len(buf) != WELCOME_FMT.size + TAG:
        raise ValueError("not a welcome")
    body = buf[: WELCOME_FMT.size]
    magic, version, nonce, session = WELCOME_FMT.unpack(body)
    if magic != WELCOME or version != VERSION:
        raise ValueError("not a welcome")
    if not hmac.compare_digest(tag(key, body), buf[WELCOME_FMT.size :]):
        raise ValueError("welcome fails authentication (wrong key?)")
    if nonce != client_nonce:
        raise ValueError("welcome answers another hello")
    return int(session)


def encode_command(key: bytes, session: int, seq: int, vx: float, vy: float, wz: float) -> bytes:
    body = COMMAND_FMT.pack(COMMAND, VERSION, session, seq, vx, vy, wz)
    return body + tag(key, body)


@dataclass(frozen=True)
class RobotStatus:
    """What the runtime knew and did in one control period (ADR-0016)."""

    seq: int
    step: int
    time: float  # s, the runtime's clock
    quat: tuple[float, ...]  # w x y z
    gyro: tuple[float, ...]  # rad/s, body
    command: tuple[float, ...]  # vx vy wz, the gate's output this period
    bus_voltage: float = 7.4  # V
    max_temperature: float = 35.0  # deg C
    bits: int = 0  # the action's fault (low 8, latched) and event bits
    torque_enable: bool = True
    ranges: tuple[float, ...] = ()  # m, one per sensor; NaN = no fresh reading

    @property
    def faults(self) -> int:
        return self.bits & 0xFF


def encode_status(key: bytes, session: int, s: RobotStatus) -> bytes:
    """The runtime's side of the format, for tests and fake robots."""
    if len(s.ranges) > MAX_RANGES:
        raise ValueError(f"at most {MAX_RANGES} ranges")
    body = STATUS_FMT.pack(
        STATUS, VERSION, session, s.seq, s.step, s.time, *s.quat, *s.gyro, *s.command,
        s.bus_voltage, s.max_temperature, s.bits, int(s.torque_enable), len(s.ranges),
    ) + struct.pack(f"<{len(s.ranges)}d", *s.ranges)  # fmt: skip
    return body + tag(key, body)


def decode_status(key: bytes, session: int, buf: bytes) -> RobotStatus:
    """The status in ``buf``, if it is authentic and of this session (else ValueError)."""
    if len(buf) < STATUS_FMT.size + TAG:
        raise ValueError("not a status")
    head = STATUS_FMT.unpack_from(buf)
    n = head[-1]
    if head[0] != STATUS or head[1] != VERSION or n > MAX_RANGES:
        raise ValueError("not a status")
    if len(buf) != STATUS_FMT.size + 8 * n + TAG:
        raise ValueError("not a status")
    if not hmac.compare_digest(tag(key, buf[:-TAG]), buf[-TAG:]):
        raise ValueError("status fails authentication")
    if head[2] != session:
        raise ValueError("status of another session")
    return RobotStatus(
        seq=head[3], step=head[4], time=head[5], quat=head[6:10], gyro=head[10:13],
        command=head[13:16], bus_voltage=head[16], max_temperature=head[17], bits=head[18],
        torque_enable=bool(head[19]), ranges=struct.unpack_from(f"<{n}d", buf, STATUS_FMT.size),
    )  # fmt: skip


@dataclass
class StatusStats:
    accepted: int = 0
    rejected: int = 0  # malformed, wrong key, tampered, or another session
    stale: int = 0  # authentic but not newer than the last one (replayed, reordered)
    foreign: int = 0  # not from the robot's address


def load_key(path: str | Path) -> bytes:
    key = bytes.fromhex(Path(path).read_text().strip())
    if len(key) < MIN_KEY:
        raise ValueError(f"command key needs at least {MIN_KEY} bytes")
    return key


def new_key_file(path: str | Path, nbytes: int = 32) -> Path:
    """Writes a random hex key readable only by its owner (mode 0600)."""
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(secrets.token_hex(nbytes) + "\n")
    return path


class CommandSender:
    """Handshakes with the runtime, then sends tagged commands with rising ``seq``."""

    def __init__(self, host: str, port: int, key: bytes | None = None) -> None:
        # Resolved once: replies are compared with it, and no DNS lookup per packet.
        self.addr: tuple[str, int] = (socket.gethostbyname(host), port)
        self.key = key or ZERO_KEY
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.session: int | None = None
        self.seq = 0
        self.status_seq = 0
        self.status_stats = StatusStats()
        self._nonce: int | None = None  # poll_connect's hello

    def connect(self, timeout_s: float = 5.0, retry_s: float = 0.05) -> int:
        """Sends hellos until an authentic welcome arrives; returns the session."""
        nonce = secrets.randbits(64)
        end = time.monotonic() + timeout_s
        self.sock.settimeout(retry_s)
        while time.monotonic() < end:
            with contextlib.suppress(ConnectionRefusedError):
                self.sock.sendto(encode_hello(nonce), self.addr)
            try:
                buf, sender = self.sock.recvfrom(RECV_SIZE)
            except (TimeoutError, ConnectionRefusedError):
                continue
            if sender != self.addr:
                continue
            with contextlib.suppress(ValueError):
                self.session = decode_welcome(self.key, buf, nonce)
                return self.session
        raise TimeoutError(f"no authentic welcome from {self.addr} in {timeout_s} s")

    def poll_connect(self) -> bool:
        """Non-blocking handshake for a caller that runs in lockstep with the runtime
        (WP6-01): sends a hello and reads any waiting welcome; True once connected.

        Call it once per period until it returns True; the runtime answers a hello
        only when it processes its next period."""
        if self.session is not None:
            return True
        if self._nonce is None:
            self._nonce = secrets.randbits(64)
            self.sock.setblocking(False)
        while True:
            try:
                buf, sender = self.sock.recvfrom(RECV_SIZE)
            except (BlockingIOError, ConnectionRefusedError):
                break
            if sender != self.addr:
                continue
            with contextlib.suppress(ValueError):
                self.session = decode_welcome(self.key, buf, self._nonce)
                return True
        with contextlib.suppress(BlockingIOError, ConnectionRefusedError):
            self.sock.sendto(encode_hello(self._nonce), self.addr)
        return False

    def send(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        if self.session is None:
            raise RuntimeError("connect() first")
        self.seq += 1
        # Nothing listening (ICMP unreachable): keep sending; the gate stops the robot.
        with contextlib.suppress(ConnectionRefusedError, BlockingIOError):
            self.sock.sendto(
                encode_command(self.key, self.session, self.seq, vx, vy, wz), self.addr
            )

    def poll_status(self) -> list[RobotStatus]:
        """The new statuses waiting in the socket, oldest first; never blocks."""
        if self.session is None:
            raise RuntimeError("connect() first")
        self.sock.setblocking(False)
        new: list[RobotStatus] = []
        stats = self.status_stats
        for _ in range(MAX_PER_POLL):
            try:
                buf, sender = self.sock.recvfrom(RECV_SIZE)
            except BlockingIOError:
                break
            except ConnectionRefusedError:
                continue
            if sender != self.addr:
                stats.foreign += 1
                continue
            if buf[:4] == WELCOME:  # the answer to an extra hello
                continue
            try:
                s = decode_status(self.key, self.session, buf)
            except ValueError:
                stats.rejected += 1
                continue
            if s.seq <= self.status_seq:
                stats.stale += 1
                continue
            self.status_seq = s.seq
            stats.accepted += 1
            new.append(s)
        return new

    def close(self) -> None:
        self.sock.close()


def connect(robot: str, key_file: Path | None) -> CommandSender:
    """A sender for ``robot``; ValueError or OSError if it cannot work."""
    host, _, port = robot.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"robot address must be HOST:PORT, got {robot!r}")
    sender = CommandSender(host, int(port), load_key(key_file) if key_file else None)
    if key_file is None and not ipaddress.ip_address(sender.addr[0]).is_loopback:
        sender.close()
        raise ValueError("a robot on the network needs --command-key")
    return sender


@dataclass
class KeyTeleop:
    """w/s forward/back, a/d left/right, q/e turn, space stop; steps of ``step`` x max."""

    step: float = 0.25
    cmd: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    KEYS = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "q": (2, 1), "e": (2, -1)}

    def press(self, key: str) -> tuple[float, float, float]:
        if key == " ":
            self.cmd = [0.0, 0.0, 0.0]
        elif key in self.KEYS:
            axis, sign = self.KEYS[key]
            v = self.cmd[axis] + sign * self.step * MAX[axis]
            self.cmd[axis] = round(max(-MAX[axis], min(MAX[axis], v)), 6)
        return self.command()

    def command(self) -> tuple[float, float, float]:
        return (self.cmd[0], self.cmd[1], self.cmd[2])
