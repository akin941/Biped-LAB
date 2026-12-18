"""WP6-01: the navigator drives the real runtime through the authenticated channel.

The stand controller ignores velocity commands, so this checks the plumbing (the
navigator's requests reach the gate, are clamped and rate-limited there, and never
raise a supervisor bit), not walking; walking runs are MAC-57.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import runner, world
from bipedlab.rl import biped_velocity_env as bve
from bipedlab.telemetry import runtime_log as rl

pytestmark = pytest.mark.runtime

ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("BIPEDLAB_RUNTIME_BIN", rb.DEFAULT_BINARY))


@pytest.fixture(scope="module", autouse=True)
def _binary():
    if not BINARY.exists():
        if os.environ.get("BIPEDLAB_REQUIRE_RUNTIME") == "1":
            pytest.fail(f"runtime binary missing: {BINARY}")
        pytest.skip(f"runtime binary not built: {BINARY}")


def test_navigator_commands_reach_the_gate(tmp_path):
    course = world.load_course(ROOT / "simulation/courses/obstacle.json")
    log = tmp_path / "mission.bplog"
    r = runner.run_course_with_runtime(
        course, bve.DS3218B_HEAVY_SCENE, ["--controller", "stand", "--log", str(log)],
        max_s=3.0, binary=BINARY,
    )  # fmt: skip
    assert r["exit_code"] == 0, r["stderr"]
    ch = r["runtime"]["channel"]
    assert r["connected_at_s"] is not None and r["connected_at_s"] <= 0.1
    assert ch["accepted"] >= 15 and ch["unauthenticated"] == 0 and ch["malformed"] == 0
    assert r["bits_seen"] == 0 and not r["fell"] and r["obstacle_contact_periods"] == 0
    arrays, _ = rl.read(log)
    t, cmd = arrays["time"], arrays["command"]
    # Before the navigator starts (1 s settle) the gate holds zero; afterwards it ramps
    # towards the navigator's forward request at the gate's slew limit, never past it.
    assert np.all(cmd[t < 1.0] == 0.0)
    late = cmd[t > 2.5]
    assert late[:, 0].min() > 0.15 and late[:, 0].max() <= world.GATE_MAX[0]
    assert np.all(np.diff(cmd[:, 0]) <= world.GATE_RATE[0] * 0.02 + 1e-9)
    # The robot stands, so the course is not finished.
    assert not r["done"] and "not finished" in r["failed"]


def test_odometry_follows_the_gate_not_the_robot():
    """With the stand controller the robot stays put, so dead reckoning (which trusts
    the gate's output) runs ahead of the true pose: it shows the estimate is fed from
    the gate mirror and the IMU, not from the simulator's pose."""
    from bipedlab.autonomy.odometry import DeadReckoning

    course = world.load_course(ROOT / "simulation/courses/obstacle.json")
    r = runner.run_course_with_runtime(
        course, bve.DS3218B_HEAVY_SCENE, ["--controller", "stand"], max_s=3.0, binary=BINARY,
        odometry=DeadReckoning(),
    )  # fmt: skip
    assert r["exit_code"] == 0, r["stderr"]
    assert r["pose_source"] == "odometry"
    assert 0.2 < r["est_end_pose"]["x"] < 0.6 and abs(r["end_pose"]["x"]) < 0.02


def test_standing_robot_lets_odometry_measure_the_gyro_bias():
    """WP6-13: on a robot that really stands (here the stand controller, behind
    --hold-still) the MuJoCo gyro is quiet, so the bias is re-estimated."""
    from bipedlab.autonomy import mission as ms
    from bipedlab.autonomy.odometry import DeadReckoning

    steps = [{"stop": {"seconds": 3}}, {"walk": {"vx": 0.1, "wz": 0, "seconds": 0.5}}]
    course = world.Course(ms.parse_mission(steps), [])
    odo = DeadReckoning()
    r = runner.run_course_with_runtime(
        course, bve.DS3218B_HEAVY_SCENE, ["--controller", "stand", "--hold-still", "0.5:0.5"],
        max_s=5.0, binary=BINARY, odometry=odo, gyro_bias=0.005,
    )  # fmt: skip
    assert r["exit_code"] == 0, r["stderr"]
    assert r["gyro_bias_updates"] >= 1
    assert r["gyro_bias_est"] == pytest.approx(0.005, abs=0.002)
