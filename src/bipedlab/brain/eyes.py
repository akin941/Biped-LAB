"""WP7-04: sightings from another process on this computer (the simulator, or a camera
program), one JSON datagram per picture. Loopback only: what the camera sees stays here."""

from __future__ import annotations

import json
import math
import socket
from collections.abc import Sequence

from bipedlab.brain.follow import Sighting

MAX_PEOPLE = 20
MAX_BYTES = 8192


def encode(people: Sequence[Sighting]) -> bytes:
    rows = [[round(p.bearing, 4), round(p.distance, 3), [round(v, 3) for v in p.look]]
            for p in people[:MAX_PEOPLE]]  # fmt: skip
    return json.dumps(rows).encode()


def decode(data: bytes) -> list[Sighting]:
    """ValueError for anything that is not a list of plausible sightings."""
    rows = json.loads(data)
    if not isinstance(rows, list) or len(rows) > MAX_PEOPLE:
        raise ValueError("not a list of sightings")
    out = []
    for row in rows:
        try:
            bearing, distance, look = row
            p = Sighting(float(bearing), float(distance), tuple(float(v) for v in look))
        except (TypeError, ValueError) as e:
            raise ValueError(f"not a sighting: {row!r}") from e
        good = abs(p.bearing) <= math.pi and 0.0 < p.distance < 100.0
        if not good or len(p.look) > 512 or not all(math.isfinite(v) for v in p.look):
            raise ValueError(f"not a sighting: {row!r}")
        out.append(p)
    return out


class UdpEyes:
    """Call it for the people in the newest picture; None if there is no new one."""

    def __init__(self, port: int) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)
        self.port: int = self.sock.getsockname()[1]
        self.bad = 0

    def __call__(self) -> list[Sighting] | None:
        newest = None
        for _ in range(64):
            try:
                data = self.sock.recv(MAX_BYTES)
            except BlockingIOError:
                break
            try:
                newest = decode(data)
            except ValueError:
                self.bad += 1
        return newest

    def close(self) -> None:
        self.sock.close()
