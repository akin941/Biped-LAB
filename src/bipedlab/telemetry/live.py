"""Read-only live telemetry page for the owner (backlog MAC-05).

A control client calls :meth:`LiveDashboard.publish` at 50 Hz; a browser on the same
computer shows the last 20 s in Turkish (page: ``live.html``, no internet needed).

The page can only look. There are two routes, ``GET /`` and ``GET /events``
(Server-Sent Events); nothing sent by a browser reaches the control client. The server
binds to IPv4 loopback, checks the Host header (DNS rebinding) and sends no CORS headers.

``publish`` never waits for a browser: it appends to a ring buffer that the server
threads read, so a slow browser misses samples instead of slowing the robot.

Try it without a robot: ``python -m bipedlab.telemetry.live --demo``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import ipaddress
import itertools
import json
import math
import re
import secrets
import socketserver
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any

import numpy as np

PAGE = Path(__file__).with_name("live.html")
RING = 1000  # samples kept: the page's 20 s window at 50 Hz
BATCH_S = 0.1  # samples go to the browser in batches at ~10 Hz
SOCKET_TIMEOUT_S = 5.0  # a browser that takes nothing for this long is dropped
MAX_CLIENTS = 8  # event streams open at once
MAX_ITEMS = 32  # longest list kept per value
MAX_TEXT = 200  # longest string kept per value

# What publish() keeps from a sample; anything else is dropped.
KEYS = (
    "t",  # robot clock (s); a repeated t with nothing new to say is old data, dropped
    "command",  # vx, vy (m/s), wz (rad/s) as let through by the gate
    "gyro",  # x, y, z (rad/s, body)
    "roll_deg",
    "pitch_deg",
    "tilt_deg",
    "voltage",
    "temperature",
    "bits",
    "torque",
    "ranges",  # m, right to left; None = no reading
    "pose",  # estimated x, y (m), yaw (rad)
    "step",  # text, or the navigator's step index (0 = first)
    "mission_command",  # vx, vy, wz the mission asked for, before the gate
    "front",  # nearest range ahead (m)
)

# bit -> (is a latching fault, name, meaning); FAULT_* / EVENT_* in runtime/src/safety.rs.
BITS: dict[int, tuple[bool, str, str]] = {
    0: (True, "Devrilme sınırı aşıldı", "Gövde 45 dereceden fazla eğildi."),
    1: (True, "Eklem çok hızlı döndü", "Bir motor, izin verilen hızın üstüne çıktı."),
    2: (True, "Bozuk sensör verisi", "Sensörlerden anlamsız bir değer geldi."),
    3: (True, "Sensör verisi kesildi", "Robotun durumu zamanında okunamadı."),
    4: (True, "Acil durdurma", "Durdurma komutu verildi."),
    5: (True, "Pil çok düşük", "Pil gerilimi güvenli sınırın altına indi."),
    6: (True, "Motor çok ısındı", "En sıcak motor güvenli sınırın üstüne çıktı."),
    8: (
        False,
        "Geçersiz hedef atlandı",
        "Hatalı motor hedefi geldi; son güvenli hedef tutuldu.",
    ),
    9: (False, "Eklem sınırında", "Hedef, eklemin güvenli aralığına çekildi."),
    10: (False, "Hareket yavaşlatıldı", "Hedef çok hızlı değişti; motor hızına göre yumuşatıldı."),
    11: (False, "Kuvvet sınırlandı", "İstenen motor kuvveti izin verilen sınıra çekildi."),
    12: (False, "Güç azaltıldı", "Pil düşük ya da motorlar sıcak; kuvvet yarıya indirildi."),
}


def _clean(value: Any) -> Any:
    """A bounded, strict-JSON copy of ``value`` (NaN / inf become None)."""
    if isinstance(value, np.ndarray):
        value = value.ravel()[:MAX_ITEMS].tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, int):
        return value if abs(value) < 2**53 else None
    if isinstance(value, list | tuple):
        return [
            None if isinstance(v, list | tuple | np.ndarray) else _clean(v)
            for v in value[:MAX_ITEMS]
        ]
    return str(value)[:MAX_TEXT]


def _vector(value: Any) -> list[float | None] | None:
    """Floats of a sequence with None for NaN / inf; None if it is not one."""
    try:
        out = [float(v) for v in value]
    except (TypeError, ValueError, OverflowError):
        return None
    return [v if math.isfinite(v) else None for v in out]


def _attitude_deg(quat: Any) -> tuple[float | None, float | None, float | None]:
    """Roll, pitch and tilt (body z against vertical, as the supervisor) in degrees."""
    q = _vector(quat)
    if q is None or len(q) != 4:
        return None, None, None
    w, x, y, z = (math.nan if v is None else v for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(n) or n < 1e-6:
        return None, None, None
    w, x, y, z = w / n, x / n, y / n, z / n
    up = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(2.0 * (w * x + y * z), up)
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    tilt = math.acos(max(-1.0, min(1.0, up)))
    return math.degrees(roll), math.degrees(pitch), math.degrees(tilt)


def sample_from_status(status: Any, info: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Sample for :meth:`LiveDashboard.publish` from a robot status object.

    ``status`` is duck typed (ADR-0016 names): time, quat (w, x, y, z), gyro, command,
    bus_voltage, max_temperature, bits, torque_enable, ranges; missing ones become None.
    ``info`` may add what only the planner knows: pose (x, y, yaw or an object with
    those attributes), step, mission_command (vx, vy, wz) and front (m).
    """

    def get(name: str) -> Any:
        return getattr(status, name, None)

    info = info or {}
    roll, pitch, tilt = _attitude_deg(get("quat"))
    torque = get("torque_enable")
    pose: Any = info.get("pose")
    if hasattr(pose, "yaw"):
        pose = (pose.x, pose.y, pose.yaw)
    return {
        "t": _clean(get("time")),
        "command": _vector(get("command")),
        "gyro": _vector(get("gyro")),
        "roll_deg": roll,
        "pitch_deg": pitch,
        "tilt_deg": tilt,
        "voltage": _clean(get("bus_voltage")),
        "temperature": _clean(get("max_temperature")),
        "bits": _clean(get("bits")),
        "torque": None if torque is None else bool(torque),
        "ranges": _vector(get("ranges")),
        "pose": _vector(pose),
        "step": _clean(info.get("step")),
        "mission_command": _vector(info.get("mission_command")),
        "front": _clean(info.get("front")),
    }


def _csp(page: str) -> str:
    """Policy that allows exactly the page's own inline script and style."""

    def hashes(element: str) -> str:
        blocks = re.findall(rf"<{element}>(.*?)</{element}>", page, re.DOTALL)
        digests = (base64.b64encode(hashlib.sha256(b.encode()).digest()).decode() for b in blocks)
        return " ".join(f"'sha256-{d}'" for d in digests)

    return (
        f"default-src 'none'; script-src {hashes('script')}; style-src {hashes('style')}; "
        "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    )


def _is_loopback(name: str) -> bool:
    if name.lower() == "localhost":
        return True
    try:
        return ipaddress.IPv4Address(name).is_loopback
    except ValueError:
        return False


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, address: tuple[str, int], dashboard: LiveDashboard) -> None:
        self.dashboard = dashboard
        super().__init__(address, _Handler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind looks up the host's name, which can hang for seconds.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]  # type: ignore[assignment]

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A browser that goes away is normal and must not write over the client's terminal.
        if not isinstance(sys.exception(), OSError):
            super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    timeout = SOCKET_TIMEOUT_S

    def log_message(self, format: str, *args: Any) -> None:
        """Quiet: the control client owns the terminal."""

    def version_string(self) -> str:
        return "bipedlab"

    def _headers(self, code: int, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Security-Policy", self.server.dashboard.csp)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")

    def _reply(self, code: int, content_type: str, body: bytes) -> None:
        self._headers(code, content_type)
        if code == 405:
            self.send_header("Allow", "GET")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        # The base class answers 501 to every method without a do_* function: only GET exists.
        code = 405 if code == 501 else code
        self._reply(code, "text/plain; charset=utf-8", f"{code}\n".encode())

    def _host_ok(self) -> bool:
        """Only loopback names: another name for this server means DNS rebinding."""
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1:
            return False
        match = re.fullmatch(r"([^:]+)(:\d{1,5})?", hosts[0].strip())
        return match is not None and _is_loopback(match[1])

    def do_GET(self) -> None:
        dashboard = self.server.dashboard
        # Browsers say where a request comes from; other sites have no business here.
        if not self._host_ok() or self.headers.get("Sec-Fetch-Site") == "cross-site":
            self.send_error(403)
        elif self.path == "/":
            self._reply(200, "text/html; charset=utf-8", dashboard.page)
        elif self.path == "/events":
            if not dashboard.slots.acquire(blocking=False):
                self.send_error(503)
                return
            try:
                self._stream(dashboard)
            except OSError:
                pass  # browser closed, or took nothing for SOCKET_TIMEOUT_S
            finally:
                dashboard.slots.release()
        else:
            self.send_error(404)

    def _stream(self, dashboard: LiveDashboard) -> None:
        self._headers(200, "text/event-stream; charset=utf-8")
        self.end_headers()
        hello = {
            "run": dashboard.run,
            "demo": dashboard.demo,
            "bits": {bit: list(entry) for bit, entry in BITS.items()},
        }
        self.wfile.write(f"event: hello\ndata: {json.dumps(hello)}\n\n".encode())
        last = 0
        while True:
            items = [s for s in dashboard.snapshot() if s[0] > last]
            if items:
                last = items[-1][0]
            # Sent even without samples: "now" lets the page tell how old the last one is.
            samples = ",".join(text for _, text in items)
            data = f'{{"now":{time.monotonic()!r},"samples":[{samples}]}}'
            self.wfile.write(f"data: {data}\n\n".encode())
            if dashboard.closed.wait(BATCH_S):
                return


class LiveDashboard:
    """Serves the live page in background threads; also a context manager.

    ``demo`` labels the page as made-up data. ``dropped`` counts samples that could not
    be used (bad values, not an error for the caller).
    """

    def __init__(self, port: int = 0, host: str = "127.0.0.1", *, demo: bool = False) -> None:
        if not _is_loopback(host):
            raise ValueError(f"live dashboard only serves this computer, not {host!r}")
        page = PAGE.read_text(encoding="utf-8")
        self.page = page.encode()
        self.csp = _csp(page)
        self.demo = demo
        self.run = secrets.token_hex(8)  # tells an open page that the server restarted
        self.dropped = 0
        self.closed = threading.Event()
        self.slots = threading.BoundedSemaphore(MAX_CLIENTS)
        self._ring: deque[tuple[int, str]] = deque(maxlen=RING)
        self._count = itertools.count(1)
        self._last: Any = None
        address = "127.0.0.1" if host.lower() == "localhost" else host
        self._server = _Server((address, port), self)
        self.url = f"http://{address}:{self._server.server_address[1]}/"
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.1,), name="live-dashboard", daemon=True
        )
        self._thread.start()

    def publish(self, sample: Mapping[str, Any]) -> None:
        """Queue one sample (see ``KEYS``). Bounded work, never blocks, never raises."""
        if self.closed.is_set():
            return
        try:
            clean = {k: _clean(sample[k]) for k in KEYS if k in sample}
            t = clean.get("t")
            # The same status again must not make old data look live. The runtime's last
            # packet repeats the clock too, but says that torque is off and why.
            same = (t, clean.get("bits"), clean.get("torque"))
            if t is not None and same == self._last:
                return
            n = next(self._count)
            text = json.dumps({"n": n, "at": time.monotonic(), **clean}, allow_nan=False)
            self._ring.append((n, text))
            self._last = same
        except Exception:
            self.dropped += 1

    def snapshot(self) -> list[tuple[int, str]]:
        """Queued samples, oldest first. Lock-free so that it cannot delay publish()."""
        for _ in range(10):
            try:
                return list(self._ring)
            except RuntimeError:  # publish() appended during the copy
                continue
        return []

    def close(self) -> None:
        """Stop serving; safe to call twice, and publish() stays harmless afterwards."""
        if self.closed.is_set():
            return
        self.closed.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)
        self._ring.clear()

    def __enter__(self) -> LiveDashboard:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def demo_samples(dt: float = 0.02) -> Iterator[dict[str, Any]]:
    """Endless made-up robot: 40 s rounds of walking, turning at a wall, then a fall."""
    while True:
        x = y = yaw = 0.0
        vx = wz = 0.0
        for i in range(round(40.0 / dt)):
            t = i * dt
            turning = 8.0 <= t < 12.0 or 20.0 <= t < 24.0
            fallen = t >= 34.0
            ask = (0.0, 0.0, 0.0) if fallen else (0.05, 0.0, 0.4) if turning else (0.2, 0.0, 0.0)
            vx += (ask[0] - vx) * dt / 0.3
            wz += (ask[2] - wz) * dt / 0.3
            turn = 0.0 if fallen else 0.9 * wz + 0.08 * math.sin(2 * math.pi * 1.6 * t)
            yaw += turn * dt
            x += 0.0 if fallen else 0.9 * vx * math.cos(yaw) * dt
            y += 0.0 if fallen else 0.9 * vx * math.sin(yaw) * dt
            roll = math.radians(2.5 * math.sin(2 * math.pi * 1.6 * t))
            pitch = math.radians(1.5 + 0.8 * math.sin(2 * math.pi * 3.2 * t))
            pitch += math.radians(min(80.0, 110.0 * max(0.0, t - 33.4)))
            front = max(0.3, 1.8 - 0.18 * t if t < 10.0 else 1.6 - 0.12 * (t - 12.0))
            # min(1.2, nan) would be 1.2: a silent sensor must stay "no reading".
            right = math.nan if 15.0 <= t < 17.0 else min(1.2, 0.7 + 0.25 * math.sin(0.5 * t))
            ranges = [right, min(1.2, front), min(1.2, 1.0 + 0.4 * math.sin(0.3 * t))]
            status = SimpleNamespace(
                time=t,
                quat=(
                    math.cos(roll / 2) * math.cos(pitch / 2),
                    math.sin(roll / 2) * math.cos(pitch / 2),
                    math.cos(roll / 2) * math.sin(pitch / 2),
                    -math.sin(roll / 2) * math.sin(pitch / 2),
                ),
                gyro=(0.0, 0.0, turn),
                command=(vx, 0.0, wz),
                bus_voltage=7.9 - 0.01 * t,
                max_temperature=36.0 + 0.2 * t,
                bits=1 if fallen else (1 << 10 if turning and t % 4.0 < 1.0 else 0),
                torque_enable=not fallen,
                ranges=ranges,
            )
            step = "Sola dönüyor" if turning else "İleri yürüyor"
            info = {
                "pose": (x, y, yaw),
                "step": "Görev durdu" if fallen else step,
                "mission_command": ask,
                "front": ranges[1],
            }
            yield sample_from_status(status, info)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--demo", action="store_true", required=True, help="publish a made-up robot")
    p.add_argument("--port", type=int, default=0, help="default: any free port")
    p.add_argument(
        "--stop-after",
        type=float,
        default=math.inf,
        metavar="S",
        help="stop publishing after S seconds but keep serving, to see the no-data state",
    )
    a = p.parse_args(argv)
    with LiveDashboard(port=a.port, demo=True) as dashboard:
        print(f"Canlı izleme (DEMO, gerçek robot değil): {dashboard.url}", flush=True)
        print("Bu adresi tarayıcıda açın. Kapatmak için Ctrl-C.", flush=True)
        start = time.monotonic()
        try:
            for i, sample in enumerate(demo_samples()):
                time.sleep(max(0.0, start + i * 0.02 - time.monotonic()))
                if time.monotonic() - start < a.stop_after:
                    dashboard.publish(sample)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
