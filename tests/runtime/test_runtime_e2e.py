"""G4.4: the Rust runtime drives the MuJoCo sim through the socket bridge.

Needs the release binary (``cargo build --release`` in ``runtime/``). Without it
the tests skip, unless ``BIPEDLAB_REQUIRE_RUNTIME=1`` (set in CI), where a missing
binary is a failure.
"""

import math
import os
from pathlib import Path

import pytest

from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import runner

pytestmark = pytest.mark.runtime

BINARY = Path(os.environ.get("BIPEDLAB_RUNTIME_BIN", rb.DEFAULT_BINARY))


@pytest.fixture(scope="module", autouse=True)
def _binary():
    if not BINARY.exists():
        if os.environ.get("BIPEDLAB_REQUIRE_RUNTIME") == "1":
            pytest.fail(f"runtime binary missing: {BINARY}")
        pytest.skip(f"runtime binary not built: {BINARY}")


def run(args=(), **cfg):
    r = rb.run_with_runtime(BINARY, list(args), rb.BridgeConfig(**cfg))
    print(r)
    return r


def test_stands_for_ten_seconds_at_50_hz():
    r = run(seconds=10.0)
    sim, rt = r["sim"], r["runtime"]
    assert r["exit_code"] == 0 and rt["exit"] == "sim_closed"
    assert sim["steps"] == rt["periods"] == 500  # 10 s at 50 Hz, lockstep
    assert rt["latched"] == 0 and sim["bits_seen"] == 0
    assert sim["max_tilt_deg"] < 2.0
    # WP4-20 walking metrics: standing still, so no travel and no fall.
    assert not sim["fell"] and abs(sim["vx_body_mean"]) < 0.01
    assert sim["distance_xy_m"] < 0.01


def test_tilt_fault_turns_torque_off_in_the_same_period():
    r = run(seconds=5.0, push_at=2.0, push_dv=(0.0, 1.5, 0.0))
    sim = r["sim"]
    assert sim["first_tilt_over_45_step"] is not None
    assert sim["torque_off_step"] == sim["first_tilt_over_45_step"]
    assert sim["bits_seen"] & rb.FAULT_TILT
    assert r["runtime"]["first_fault_step"]["tilt"] == sim["torque_off_step"]


def test_small_push_does_not_trip():
    r = run(seconds=5.0, push_at=2.0, push_dv=(0.0, 0.5, 0.0))
    assert r["runtime"]["latched"] == 0 and r["sim"]["torque_off_step"] is None
    assert not r["sim"]["fell"]


def test_nonfinite_targets_are_replaced_by_the_last_safe_ones():
    r = run(["--controller", "nan-at:1.0"], seconds=3.0)
    sim, rt = r["sim"], r["runtime"]
    assert rt["events"]["nonfinite_target"] == 100  # every period from t = 1 s
    assert rt["latched"] == 0 and sim["max_tilt_deg"] < 2.0
    assert sim["max_target_dev_rad"] == 0.0


def test_target_jump_is_slew_limited():
    r = run(["--controller", "jump-at:1.0:3:1.0"], seconds=3.0)  # left knee +1 rad
    sim, rt = r["sim"], r["runtime"]
    assert rt["events"]["slew_limit"] == 5  # 1.0 rad at 10 rad/s x 0.02 s per period
    assert sim["max_target_step_rad"] <= 10.0 * 0.02 + 1e-9
    assert math.isclose(sim["max_target_dev_rad"], 1.0)


def test_watchdog_sends_torque_off_when_states_stop():
    r = run(["--state-timeout-ms", "200"], seconds=3.0, stall_at=1.0)
    assert r["exit_code"] == 3 and r["runtime"]["exit"] == "state_timeout"
    assert r["sim"]["after_stall"] == {"torque_enable": False, "bits": rb.FAULT_STATE_TIMEOUT}


def test_realtime_pacing_holds_50_hz():
    r = run(["--realtime"], seconds=5.0)
    rt = r["runtime"]
    assert rt["periods"] == 250
    assert rt["deadline_misses"] <= 2  # <= 1 % of periods on a shared CI runner
    assert 4.9 < r["sim"]["wall_s"] < 5.5


def test_software_estop_turns_torque_off_in_the_same_period():
    r = run(seconds=3.0, estop_at=1.0)
    sim, rt = r["sim"], r["runtime"]
    assert sim["torque_off_step"] == 51  # first state at t >= 1 s
    assert rt["first_fault_step"]["estop"] == 51
    # Limp after the stop, the open-loop robot may then also tip over (tilt bit).
    assert rt["latched"] & rb.FAULT_ESTOP


def test_battery_sag_derates_then_stops():
    # 7.4 V falling 0.5 V/s: derate below 6.8 V (t = 1.2 s), stop below 6.4 V (t = 2 s).
    r = run(seconds=3.0, voltage_drift=-0.5)
    sim, rt = r["sim"], r["runtime"]
    assert rt["latched"] & rb.FAULT_UNDERVOLTAGE
    assert sim["first_bits_step"][str(12)] in (61, 62)  # EVENT_DERATE
    assert rt["first_fault_step"]["undervoltage"] in (101, 102)
    assert sim["torque_off_step"] == rt["first_fault_step"]["undervoltage"]


def test_overtemperature_stops():
    r = run(seconds=3.0, temperature=60.5, temperature_drift=5.0)  # 68 deg C at t = 1.5 s
    rt, sim = r["runtime"], r["sim"]
    assert rt["latched"] & rb.FAULT_OVERTEMPERATURE
    assert rt["events"]["derate"] > 0
    assert sim["torque_off_step"] == rt["first_fault_step"]["overtemperature"]


def test_low_torque_mode_bounds_torque_demand():
    # First power-on mode (S-5): 30 % of the servo torque limit.
    r = run(["--torque-fraction", "0.3", "--controller", "jump-at:1.0:3:1.0"], seconds=3.0)
    sim, rt = r["sim"], r["runtime"]
    assert rt["events"]["torque_clamp"] > 0
    assert sim["max_torque_demand"] <= 0.3 + 1e-9


def test_sit_controller_crouches_without_tripping_the_supervisor():
    import mujoco

    from bipedlab import REPO_ROOT

    heavy = mujoco.MjModel.from_xml_path(
        str(REPO_ROOT / "simulation/custom-biped/biped_ds3218b_heavy.xml")
    )
    cfg = rb.BridgeConfig(seconds=4.0, record=True)
    r = rb.run_with_runtime(BINARY, ["--controller", "sit:1.0:1.0:2.0"], cfg, model=heavy)
    sim = r["sim"]
    assert r["runtime"]["latched"] == 0 and sim["bits_seen"] == 0 and not sim["fell"]
    before = next(s for s in sim["trace"] if s["time"] >= 0.9)
    end = sim["trace"][-1]
    assert before["qpos"][3] < 0.7  # still standing at 0.9 s
    assert list(end["targets"][2:5]) == pytest.approx([-1.0, 2.0, -1.0])
    assert end["qpos"][3] == pytest.approx(2.0, abs=0.05)


def test_sit_controller_refuses_a_knee_outside_the_range():
    r = run(["--controller", "sit:1.0:1.0:3.0"], seconds=1.0)
    assert r["exit_code"] == 2


def test_hold_still_stands_while_nobody_commands():
    """MAC-71: a robot that waits for its client must not drift. ``sit`` stands in for a
    walking policy here: without a command channel it runs, with an idle one it is held."""
    port = runner._free_udp_port()
    args = ["--controller", "sit:0.0:0.1:1.0", "--hold-still", "0.5:0.5"]
    knee = {}
    for name, extra in {"scripted": [], "waiting": ["--command-udp", f"127.0.0.1:{port}"]}.items():
        seen = []
        rb.run_with_runtime(
            BINARY,
            args + extra,
            rb.BridgeConfig(seconds=3.0, on_step=lambda m, d, s=seen: s.append(d.ctrl[3])),
        )
        knee[name] = seen
    stand = knee["waiting"][-1]
    assert knee["waiting"][25] == knee["scripted"][25]  # AFTER = 0.5 s: no difference yet
    assert abs(knee["scripted"][-1] - 1.0) < 1e-6  # the inner controller's knee angle
    assert abs(stand - 1.0) > 0.2 and knee["waiting"][60:] == [stand] * len(knee["waiting"][60:])
