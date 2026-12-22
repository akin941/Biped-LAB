"""WP4-14/16: authenticated host command packets and the key teleop state."""

import hashlib
import hmac
import math
import socket
import stat
import struct
import time
from dataclasses import replace

import pytest

from bipedlab import command_channel as cc

KEY = bytes(range(32))


def test_packet_sizes_match_the_rust_decoder():
    assert len(cc.encode_hello(1)) == 14
    assert len(cc.encode_welcome(KEY, 1, 2)) == 38
    b = cc.encode_command(KEY, 0xABC, 9, 0.1, -0.2, 0.3)
    assert len(b) == 62 and b[:4] == b"BPCM" and b[4:6] == b"\x02\x00"
    assert struct.unpack_from("<QQ3d", b, 6) == (0xABC, 9, 0.1, -0.2, 0.3)
    want = hmac.new(KEY, b[:46], hashlib.sha256).digest()[:16]
    assert b[46:] == want


def test_welcome_is_checked_for_key_nonce_and_shape():
    w = cc.encode_welcome(KEY, 77, 1234)
    assert cc.decode_welcome(KEY, w, 77) == 1234
    with pytest.raises(ValueError, match="authentication"):
        cc.decode_welcome(bytes(32), w, 77)
    with pytest.raises(ValueError, match="another hello"):
        cc.decode_welcome(KEY, w, 78)
    with pytest.raises(ValueError):
        cc.decode_welcome(KEY, w[:-1], 77)
    tampered = w[:14] + bytes([w[14] ^ 1]) + w[15:]  # flip a session bit
    with pytest.raises(ValueError):
        cc.decode_welcome(KEY, tampered, 77)


def test_key_files(tmp_path):
    p = cc.new_key_file(tmp_path / "k.hex")
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert len(cc.load_key(p)) == 32
    with pytest.raises(FileExistsError):
        cc.new_key_file(p)  # never overwrite a key
    short = tmp_path / "short.hex"
    short.write_text("00" * 8)
    with pytest.raises(ValueError):
        cc.load_key(short)


def test_send_needs_connect():
    tx = cc.CommandSender("127.0.0.1", 9)
    with pytest.raises(RuntimeError):
        tx.send(0.1)
    tx.close()


def test_key_teleop_steps_clamps_and_stops():
    t = cc.KeyTeleop(step=0.25)
    assert t.press("w") == (0.075, 0.0, 0.0)
    for _ in range(10):
        t.press("w")
    assert t.command()[0] == 0.3  # clamped at the gate maximum
    t.press("a")
    t.press("e")
    assert t.command() == (0.3, 0.0375, -0.25)
    assert t.press(" ") == (0.0, 0.0, 0.0)
    assert t.press("z") == (0.0, 0.0, 0.0)  # unknown keys do nothing


SESSION = 0xBEEF
STATUS = cc.RobotStatus(
    seq=3, step=4, time=0.5, quat=(1.0, 0.1, 0.2, 0.3), gyro=(0.4, 0.5, 0.6),
    command=(0.7, 0.8, 0.9), bus_voltage=7.1, max_temperature=41.0, bits=0x401,
    torque_enable=True, ranges=(0.2, 1.2, 0.9),
)  # fmt: skip


def test_status_packet_layout():
    """Offsets of ADR-0016, spelled out so the Rust side can be checked against them."""
    b = cc.encode_status(KEY, SESSION, STATUS)
    assert len(b) == 156 + 8 * 3 and b[:6] == b"BPST\x02\x00"
    assert struct.unpack_from("<QQQ", b, 6) == (SESSION, 3, 4)
    floats = struct.unpack_from("<13d", b, 30)
    assert floats == (0.5, 1.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 7.1, 41.0)
    assert struct.unpack_from("<IBB", b, 134) == (0x401, 1, 3)
    assert struct.unpack_from("<3d", b, 140) == STATUS.ranges
    assert b[-16:] == hmac.new(KEY, b[:-16], hashlib.sha256).digest()[:16]


def test_status_round_trip():
    for s in (STATUS, replace(STATUS, ranges=(), torque_enable=False, bits=0)):
        assert cc.decode_status(KEY, SESSION, cc.encode_status(KEY, SESSION, s)) == s
    assert STATUS.faults == 1
    nan = replace(STATUS, ranges=(math.nan, 0.5))
    got = cc.decode_status(KEY, SESSION, cc.encode_status(KEY, SESSION, nan))
    assert math.isnan(got.ranges[0]) and got.ranges[1] == 0.5


def test_bad_statuses_are_refused():
    good = cc.encode_status(KEY, SESSION, STATUS)
    for i in range(len(good)):  # every byte is covered by the tag or the header checks
        with pytest.raises(ValueError):
            cc.decode_status(KEY, SESSION, good[:i] + bytes([good[i] ^ 1]) + good[i + 1 :])
        with pytest.raises(ValueError):
            cc.decode_status(KEY, SESSION, good[:i])
    with pytest.raises(ValueError, match="authentication"):
        cc.decode_status(bytes(32), SESSION, good)
    with pytest.raises(ValueError, match="another session"):
        cc.decode_status(KEY, SESSION + 1, good)
    with pytest.raises(ValueError):
        cc.decode_status(KEY, SESSION, good + b"\0")
    with pytest.raises(ValueError):
        cc.encode_status(KEY, SESSION, replace(STATUS, ranges=(1.0,) * (cc.MAX_RANGES + 1)))
    body = bytearray(good[:-16] + bytes(8 * 14))  # authentic, but n = 17
    body[139] = 17
    with pytest.raises(ValueError, match="not a status"):
        cc.decode_status(KEY, SESSION, bytes(body) + cc.tag(KEY, bytes(body)))


@pytest.fixture
def robot_socket():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        s.settimeout(2.0)
        yield s


def until(condition, timeout_s=2.0):
    """Repeats ``condition`` until it holds: macOS delivers loopback datagrams a moment
    after ``sendto`` returns, so one non-blocking read may come too early."""
    end = time.monotonic() + timeout_s
    while not (ok := condition()) and time.monotonic() < end:
        time.sleep(0.002)
    return ok


def test_handshake_ignores_statuses_and_strangers(robot_socket):
    """Statuses for an earlier client on this port, and welcomes from another address."""
    tx = cc.CommandSender("localhost", robot_socket.getsockname()[1], KEY)
    assert not tx.poll_connect()
    hello, client = robot_socket.recvfrom(64)
    nonce = cc.HELLO_FMT.unpack(hello)[2]
    robot_socket.sendto(cc.encode_status(KEY, SESSION, STATUS), client)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stranger:
        stranger.sendto(cc.encode_welcome(KEY, nonce, 1), client)
    assert not until(tx.poll_connect, timeout_s=0.1) and tx.session is None
    robot_socket.sendto(cc.encode_status(KEY, SESSION, STATUS), client)
    robot_socket.sendto(cc.encode_welcome(KEY, nonce, SESSION), client)
    assert until(tx.poll_connect) and tx.session == SESSION
    tx.close()


def test_poll_status_keeps_only_new_ones_from_the_robot(robot_socket):
    tx = cc.CommandSender(*robot_socket.getsockname(), KEY)
    with pytest.raises(RuntimeError):
        tx.poll_status()
    tx.session = SESSION
    tx.send(0.0)
    client = robot_socket.recvfrom(64)[1]
    assert tx.poll_status() == []  # nothing waiting: returns at once
    packet = {k: cc.encode_status(KEY, SESSION, replace(STATUS, seq=k)) for k in range(1, 6)}
    for k in (1, 2, 2, 4, 3, 5):
        robot_socket.sendto(packet[k], client)
    robot_socket.sendto(cc.encode_status(bytes(32), SESSION, replace(STATUS, seq=9)), client)
    robot_socket.sendto(cc.encode_welcome(KEY, 5, SESSION), client)  # late, not an attack
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stranger:
        stranger.sendto(cc.encode_status(KEY, SESSION, replace(STATUS, seq=9)), client)
    seen = []

    def all_counted():
        seen.extend(s.seq for s in tx.poll_status())
        return sum(vars(tx.status_stats).values()) >= 8  # all but the welcome

    assert until(all_counted) and seen == [1, 2, 4, 5]
    assert tx.status_stats == cc.StatusStats(accepted=4, rejected=1, stale=2, foreign=1)
    assert tx.poll_status() == []
    tx.close()
