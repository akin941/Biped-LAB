"""WP4-42: the servo supply model at the points a datasheet gives, and the budget."""

import mujoco
import numpy as np
import pytest

from bipedlab.design import power
from bipedlab.rl import biped_velocity_env as bve


def test_stall_no_load_and_back_driven():
    s = power.ServoSupply(idle_a=0.0)
    tau = np.array([s.stall_torque, 0.0, 0.98, 0.98])
    w = np.array([0.0, s.no_load_speed, 3.5, -7.0])
    motor, supply = power.servo_currents(tau, w, s)
    # Stall: the full stall current from the supply. No load: no torque, no current.
    assert supply[0] == pytest.approx(s.stall_current)
    assert supply[1] == 0.0
    # Half torque at half speed is on the 6 V torque-speed line: full duty.
    assert (motor[2], supply[2]) == (pytest.approx(1.25), pytest.approx(1.25))
    # Driven backwards by the load: heat in the winding, nothing drawn or returned.
    assert motor[3] == pytest.approx(1.25)
    assert supply[3] == 0.0


def test_electrical_power_covers_mechanical_power_plus_heat():
    s = power.ServoSupply(idle_a=0.0)
    tau, w = np.array([0.5]), np.array([2.0])
    motor, supply = power.servo_currents(tau, w, s)
    # Back-EMF power V * i * w / w0 is torque * speed only for an ideal motor
    # (V * I_s = T_s * w_0); the seller's numbers put 15 W against 13.7 W.
    back_emf = s.voltage * motor * w / s.no_load_speed
    heat = motor**2 * s.resistance
    assert supply * s.voltage == pytest.approx(back_emf + heat)
    assert back_emf[0] >= (tau * w)[0]


def test_budget_numbers():
    s = power.ServoSupply(idle_a=0.1)
    p = power.Pack(capacity_mah=1000, voltage=7.4, usable=0.8, ubec_efficiency=1.0,
                   electronics_w=0.0)  # fmt: skip
    tau = np.zeros((4, 10))
    r = power.budget(tau, np.zeros_like(tau), [f"j{i}" for i in range(10)], s, p)
    assert r["supply_a_mean"] == pytest.approx(1.0)
    assert r["runtime_min"] == pytest.approx(1.0 * 7.4 * 0.8 / 6.0 * 60)
    assert r["ubec_ok"] and r["all_stalled_a"] == 25.0
    tau[2] = s.stall_torque  # every joint stalled in one period
    r = power.budget(tau, np.zeros_like(tau), [f"j{i}" for i in range(10)], s, p)
    assert r["supply_a_max"] == pytest.approx(26.0)
    assert not r["ubec_ok"]


def test_trace_sees_the_peak_after_a_new_target():
    m = mujoco.MjModel.from_xml_path(str(bve.DS3218B_HEAVY_SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    trace = power.ServoTrace(m, start=0.01)
    before, per_period = [], []
    for period in range(10):
        per_period.append(d.actuator_force.copy())  # what the bridge's on_step would see
        d.ctrl[3] += 0.1 if period % 2 else -0.1
        for _ in range(4):
            before.append(d.qvel[trace.dofs].copy())
            mujoco.mj_step(m, d)
            trace(m, d)
    n = len(trace.torque)
    assert 36 <= n == len(trace.speed) < 40
    np.testing.assert_array_equal(trace.speed, before[-n:])
    assert np.abs(trace.torque)[:, 3].max() > 1.3 * np.abs(per_period)[:, 3].max()
