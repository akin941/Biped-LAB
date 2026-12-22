"""ADR-0016: a mission client that knows only the status stream drives the virtual robot
(MuJoCo + the real runtime binary) over real UDP, in real time.

The stand controller ignores velocity commands, so this checks the plumbing (statuses,
ranges, gate, faults), not walking.
"""

import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from bipedlab import command_channel as cc
from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import mission as ms
from bipedlab.autonomy import runner, world
from bipedlab.autonomy.live import LiveMission
from bipedlab.rl import biped_velocity_env as bve

pytestmark = pytest.mark.runtime

ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("BIPEDLAB_RUNTIME_BIN", rb.DEFAULT_BINARY))
STEPS = ms.parse_mission([{"walk": {"vx": 0.15, "wz": 0.0, "seconds": 1}}, {"stop": {}}])


@pytest.fixture(scope="module", autouse=True)
def _binary():
    if not BINARY.exists():
        if os.environ.get("BIPEDLAB_REQUIRE_RUNTIME") == "1":
            pytest.fail(f"runtime binary missing: {BINARY}")
        pytest.skip(f"runtime binary not built: {BINARY}")


def drive(tmp_path, bridge, exit_code=0):
    """(what the client reports, its statuses, the ground truth)."""
    key = cc.new_key_file(tmp_path / "k.hex")
    port = runner._free_udp_port()
    course = world.Course(STEPS, [world.Box(0.9, 0.0, 0.1, 0.1)])  # straight ahead
    truth: dict = {}
    done = threading.Event()

    def robot():
        truth.update(
            runner.run_virtual_robot(
                course,
                bve.DS3218B_HEAVY_SCENE,
                f"127.0.0.1:{port}",
                ["--controller", "stand", "--command-key", str(key)],
                max_s=10.0,
                binary=BINARY,
                bridge=bridge,
                stop=done.is_set,
            )  # fmt: skip
        )

    th = threading.Thread(target=robot)
    th.start()
    seen: list = []
    try:
        sender = cc.CommandSender("127.0.0.1", port, cc.load_key(key))
        r = LiveMission(STEPS, sender, on_status=lambda s, i: seen.append((s, i))).run()
    finally:
        done.set()
        th.join(timeout=20)
    assert truth.get("exit_code") == exit_code, truth
    assert sender.status_stats.rejected == sender.status_stats.foreign == 0
    return r, seen, truth


def test_client_and_virtual_robot(tmp_path):
    r, seen, truth = drive(tmp_path, rb.BridgeConfig(gyro_bias=0.01))
    assert r["done"], r["reason"]
    assert truth["passed"], truth["reasons"]
    assert truth["bits_seen"] == 0 and not truth["fell"]
    ch = truth["runtime"]["channel"]
    assert ch["accepted"] >= 20 and ch["unauthenticated"] == ch["malformed"] == 0
    # One status per 20 ms period, in order, with the front sensor on the box.
    steps = [s.step for s, _ in seen]
    assert len(steps) > 100 and steps == sorted(set(steps))
    last, info = seen[-1]
    assert last.time == pytest.approx(0.02 * (last.step - 1), abs=0.021)
    assert last.ranges[1] == pytest.approx(0.8, abs=0.05) and info["front"] == last.ranges[1]
    assert last.torque_enable and last.bits == 0 and 5.0 < last.bus_voltage < 10.0
    assert last.gyro[2] == pytest.approx(0.01, abs=0.02)
    # The gate's output came back: ramped, and never above what was asked.
    vx = [s.command[0] for s, _ in seen]
    assert max(vx) == pytest.approx(0.15) and vx[0] == vx[-1] == 0.0
    # The robot stood still, and only the ground truth knows it.
    assert r["est_end_pose"]["x"] > 0.1 and abs(truth["end_pose"]["x"]) < 0.02
    c = runner.compare_with_truth(r, truth)
    assert c["final_pose_error_m"] == pytest.approx(r["est_end_pose"]["x"], abs=0.03)


def test_estop_ends_the_mission(tmp_path):
    r, seen, truth = drive(tmp_path, rb.BridgeConfig(estop_at=1.5))
    assert not r["done"] and "estop" in r["reason"]
    assert truth["bits_seen"] & rb.FAULT_ESTOP and not truth["passed"]
    assert not seen[-1][0].torque_enable


def test_the_last_status_says_why_the_runtime_stopped(tmp_path):
    # The sim goes silent; the runtime times out (0.5 s, exit 3) and says so before it ends.
    r, seen, _ = drive(tmp_path, rb.BridgeConfig(stall_at=2.0), exit_code=3)
    last, before = seen[-1][0], seen[-2][0]
    assert last.bits & rb.FAULT_STATE_TIMEOUT and not last.torque_enable
    assert before.torque_enable and before.bits == 0 and last.time == before.time
    assert last.command == (0.0, 0.0, 0.0) and all(math.isnan(v) for v in last.ranges)
    assert not r["done"] and "timeout" in r["reason"]


def test_hardware_mode_streams_its_range_sensors():
    port = runner._free_udp_port()
    cal = ROOT / "hardware/calibration/biped_ds3218.hello"
    cmd = [str(BINARY), "--hw-sim", "--servos", "pwm", "--hello", str(cal), "--imu", "upright",
           "--joint-feedback", "commanded", "--torque-fraction", "0.3", "--seconds", "2",
           "--tof", "vl53l0x:sim", "--command-udp", f"127.0.0.1:{port}", "--status"]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    sender = cc.CommandSender("127.0.0.1", port)
    seen = []
    try:
        sender.connect(timeout_s=2.0)
        while proc.poll() is None:
            sender.send(0.0)
            time.sleep(0.02)
            seen += sender.poll_status()
        seen += sender.poll_status()
    finally:
        proc.kill()
        sender.close()
    assert proc.returncode == 0, proc.stderr.read()
    assert len(seen) > 50 and seen[-2].ranges == (0.8, 0.8, 0.8)
    assert math.isnan(seen[-2].max_temperature)  # this servo does not measure it
    assert seen[-2].torque_enable and not seen[-1].torque_enable  # the end of the run


def test_scripts_with_the_live_page(tmp_path):
    """The two commands of the owner's guide, and what the browser would get."""
    port = str(runner._free_udp_port())
    course = tmp_path / "walk.json"
    course.write_text('{"mission": [{"walk": {"vx": 0.15, "wz": 0.0, "seconds": 3}}]}')

    def script(name, *args):
        cmd = [sys.executable, str(ROOT / "scripts" / name), *args]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    robot = script("sim_robot.py", str(course), "--port", port, "--binary", str(BINARY))
    try:
        assert "virtual robot" in robot.stdout.readline()
        mission = script("robot_mission.py", f"127.0.0.1:{port}", str(course), "--dashboard")
        try:
            line = mission.stderr.readline()
            url = re.search(r"http://127\.0\.0\.1:\d+/", line)
            assert url, line + mission.stderr.read()
            samples = []
            with urllib.request.urlopen(url[0] + "events", timeout=15) as page:
                while len(samples) < 50:
                    text = page.readline().decode()
                    if text.startswith("data: ") and "samples" in text:
                        samples += json.loads(text[6:])["samples"]
            out, err = mission.communicate(timeout=30)
        finally:
            mission.kill()
        assert mission.returncode == 0, out + err
        assert samples[-1]["step"] == "Adım 1 / 1"
        assert samples[-1]["torque"] is True and len(samples[-1]["ranges"]) == 3
        robot.send_signal(signal.SIGINT)
        out, err = robot.communicate(timeout=20)
        assert robot.returncode == 0, out + err
        assert json.loads(out)["runtime"]["channel"]["status_sent"] > 100
    finally:
        robot.kill()
