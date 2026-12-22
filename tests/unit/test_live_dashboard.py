"""Live dashboard (MAC-05): sample conversion, the event stream and what it refuses."""

import http.client
import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bipedlab.telemetry import live, runtime_log

SAFETY_RS = Path(__file__).parents[2] / "runtime" / "src" / "safety.rs"


@pytest.fixture
def dash() -> Iterator[live.LiveDashboard]:
    with live.LiveDashboard() as d:
        yield d


def request(d: live.LiveDashboard, path: str, method: str = "GET", **headers: str) -> Any:
    conn = http.client.HTTPConnection("127.0.0.1", d._server.server_port, timeout=20)
    conn.request(method, path, headers={k.replace("_", "-"): v for k, v in headers.items()})
    return conn.getresponse()


def events(response: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    def no_constant(name: str) -> None:
        raise AssertionError(f"{name} is not strict JSON")

    kind = "message"
    while line := response.readline().decode().rstrip("\n"):
        if line.startswith("event: "):
            kind = line[7:]
            continue
        yield kind, json.loads(line[6:], parse_constant=no_constant)
        assert response.readline() == b"\n"
        kind = "message"


def stored(d: live.LiveDashboard) -> list[dict[str, Any]]:
    return [json.loads(text) for _, text in d.snapshot()]


def test_sample_from_status() -> None:
    a = math.radians(30)
    status = SimpleNamespace(
        time=1.5,
        quat=(math.cos(a / 2), 0.0, math.sin(a / 2), 0.0),
        gyro=np.array([0.0, math.nan, 0.5]),
        command=(0.2, 0.0, -0.1),
        bus_voltage=7.4,
        max_temperature=math.inf,
        bits=1 << 10,
        torque_enable=1,
        ranges=(0.4, math.nan, 1.2),
    )
    pose = SimpleNamespace(x=1.0, y=2.0, yaw=0.5)
    s = live.sample_from_status(status, {"pose": pose, "step": 2, "front": 0.4})
    assert s["pitch_deg"] == pytest.approx(30)
    assert s["tilt_deg"] == pytest.approx(30)
    assert s["roll_deg"] == pytest.approx(0)
    assert s["gyro"] == [0.0, None, 0.5]
    assert s["ranges"] == [0.4, None, 1.2]
    assert s["temperature"] is None
    assert (s["t"], s["voltage"], s["bits"], s["torque"]) == (1.5, 7.4, 1024, True)
    assert (s["pose"], s["step"], s["front"]) == ([1.0, 2.0, 0.5], 2, 0.4)
    assert set(s) == set(live.KEYS)
    json.dumps(s, allow_nan=False)


def test_missing_status_fields_become_none() -> None:
    s = live.sample_from_status(SimpleNamespace(quat=(math.nan, 0.0, 0.0, 0.0)))
    assert set(s) == set(live.KEYS)
    assert all(v is None for v in s.values())


def test_bit_names_match_the_supervisor() -> None:
    source = SAFETY_RS.read_text(encoding="utf-8")
    found = re.findall(r"pub const (FAULT|EVENT)_\w+: u32 = 1 << (\d+);", source)
    assert {int(bit): kind == "FAULT" for kind, bit in found} == {
        bit: latching for bit, (latching, _, _) in live.BITS.items()
    }
    assert {1 << bit for bit in live.BITS} == set(runtime_log.FAULT_NAMES)
    assert "Devrilme" in live.BITS[0][1]
    assert "Acil" in live.BITS[4][1]


def test_events_deliver_published_samples(dash: live.LiveDashboard) -> None:
    dash.publish({"t": 0.0, "voltage": math.nan, "ranges": [math.inf, np.float32(0.5)]})
    stream = events(request(dash, "/events"))
    kind, hello = next(stream)
    assert kind == "hello"
    assert hello["demo"] is False
    assert hello["bits"]["0"][0] is True
    _, first = next(stream)
    assert [s["t"] for s in first["samples"]] == [0.0]
    assert first["samples"][0]["voltage"] is None
    assert first["samples"][0]["ranges"] == [None, 0.5]
    assert first["now"] >= first["samples"][0]["at"]

    dash.publish({"t": 0.02})
    for _, batch in stream:  # empty batches in between only carry the clock
        if batch["samples"]:
            assert [s["t"] for s in batch["samples"]] == [0.02]
            break


def test_buffer_and_samples_are_bounded(dash: live.LiveDashboard) -> None:
    for i in range(live.RING + 50):
        dash.publish({"t": float(i)})
    kept = stored(dash)
    assert len(kept) == live.RING
    assert kept[-1]["t"] == live.RING + 49
    dash.publish({"t": -1.0, "step": "x" * 10_000, "ranges": np.zeros(10_000), "other": "x"})
    last = stored(dash)[-1]
    assert len(last["step"]) == live.MAX_TEXT
    assert len(last["ranges"]) == live.MAX_ITEMS
    assert "other" not in last


def test_repeated_status_is_not_a_new_sample(dash: live.LiveDashboard) -> None:
    for _ in range(3):
        dash.publish({"t": 1.0})
    assert len(stored(dash)) == 1


def test_the_last_status_shows_why_the_robot_stopped(dash: live.LiveDashboard) -> None:
    # The runtime's last packet repeats the clock of the one before it.
    dash.publish({"t": 3.0, "bits": 0, "torque": True})
    for _ in range(2):
        dash.publish({"t": 3.0, "bits": 8, "torque": False})
    assert [(s["bits"], s["torque"]) for s in stored(dash)] == [(0, True), (8, False)]


def test_publish_never_raises(dash: live.LiveDashboard) -> None:
    class Bad:
        def __str__(self) -> str:
            raise RuntimeError("no")

    dash.publish({"step": Bad()})
    dash.publish(None)  # type: ignore[arg-type]
    assert dash.dropped == 2
    dash.close()
    dash.close()
    dash.publish({"t": 1.0})
    assert stored(dash) == []


def test_close_ends_open_streams() -> None:
    d = live.LiveDashboard()
    response = request(d, "/events")
    d.close()
    response.read()  # returns only when the server ends the stream


def test_host_header_must_be_loopback(dash: live.LiveDashboard) -> None:
    port = dash._server.server_port
    for host in (f"127.0.0.1:{port}", f"localhost:{port}", "localhost"):
        assert request(dash, "/", Host=host).status == 200
    for host in (f"evil.example:{port}", "127.0.0.1.evil.example", "192.168.1.5", "", "a:b:c"):
        assert request(dash, "/", Host=host).status == 403
        assert request(dash, "/events", Host=host).status == 403
    assert request(dash, "/events", Sec_Fetch_Site="cross-site").status == 403


def test_only_two_routes_and_only_get(dash: live.LiveDashboard) -> None:
    for path in ("/index.html", "/events/", "/../live.py", "/command", "/?x"):
        assert request(dash, path).status == 404
    for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD", "TRACE"):
        response = request(dash, "/", method)
        assert response.status == 405
        assert response.getheader("Allow") == "GET"


def test_event_streams_are_limited(dash: live.LiveDashboard) -> None:
    streams = [request(dash, "/events") for _ in range(live.MAX_CLIENTS)]
    assert all(s.status == 200 for s in streams)
    assert request(dash, "/events").status == 503
    assert request(dash, "/").status == 200


@pytest.mark.parametrize("host", ["0.0.0.0", "", "192.168.1.5", "example.com", "::"])
def test_refuses_other_interfaces(host: str) -> None:
    with pytest.raises(ValueError, match="only serves this computer"):
        live.LiveDashboard(host=host)


def test_page_is_self_contained(dash: live.LiveDashboard) -> None:
    response = request(dash, "/")
    page = response.read().decode()
    assert not re.search(r"(https?:|wss?:)?//[a-z0-9]", re.sub(r"^\s*//.*$", "", page, flags=re.M))
    assert not re.search(r"innerHTML|insertAdjacentHTML|document\.write|eval\(", page)
    assert not re.search(r"\sstyle=|\son\w+=|<form|<input|<button", page)
    assert "fetch(" not in page and "XMLHttpRequest" not in page
    policy = response.getheader("Content-Security-Policy")
    assert "default-src 'none'" in policy
    assert "unsafe" not in policy
    assert policy.count("'sha256-") == 2
    assert response.getheader("Access-Control-Allow-Origin") is None


def test_demo_samples_are_strict_json_and_show_a_fault() -> None:
    samples = [s for s, _ in zip(live.demo_samples(dt=0.1), range(420), strict=False)]
    json.dumps(samples, allow_nan=False)
    assert any(s["bits"] == 1 and s["torque"] is False for s in samples)
    assert any(None in s["ranges"] for s in samples)
    assert max(s["tilt_deg"] for s in samples) > 45
