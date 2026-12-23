"""WP8-02: the training environment for the 1.22 m body; v1's behaviour is untouched."""

import mujoco
import numpy as np
import pytest

from bipedlab import runtime_bridge as rb
from bipedlab.design import biped_v3
from bipedlab.rl import biped_velocity_env as bve
from bipedlab.rl.parallel_env import ParallelBatchEnv

V3 = {"scene": bve.V3_SCENE, "scale": bve.V3_SCALE, "motors": bve.V3_MOTORS}


def test_v1_is_the_default_scale():
    s = bve.Scale()
    assert s.twist_range == tuple(bve.TWIST_RANGE) and s.push_dv == bve.PUSH_DV
    assert s.foot_target_height == bve.FOOT_TARGET_HEIGHT and s.trunk_com == bve.TRUNK_COM
    assert s.slew_weight == bve.WEIGHTS["action_slew"] and s.turn_wz == bve.TURN_WZ
    assert s.air_time_window == bve.AIR_TIME_WINDOW and s.track_lin_std2 == bve.TRACK_LIN_STD2


def test_it_stands_on_zero_action_and_commands_have_its_size():
    env = bve.BipedVelocityEnv(num_envs=4, noise=False, **V3)
    env.freeze_commands(np.zeros(3))
    for _ in range(150):
        out = env.step(np.zeros((4, bve.ACT_DIM)))
        assert not out.terminated.any()
    env = bve.BipedVelocityEnv(num_envs=1, **V3)
    seen = []
    for _ in range(400):
        env._sample_twist(0)
        seen.append(env.twist[0].copy())
    assert 0.7 < np.abs(np.array(seen)[:, 0]).max() <= 0.8


def test_each_joint_has_its_own_motor():
    env = bve.BipedVelocityEnv(num_envs=1, **V3)
    d = env.datas[0]
    knee, ankle = bve.JOINT_INDEX["left_knee"], bve.JOINT_INDEX["left_ankle_pitch"]
    for speed in (0.0, 8.0, 15.0, -15.0, 30.0):
        d.qvel[env.actuator_dof] = speed
        env._motor_limits(d)
        lo, hi = env.model.actuator_forcerange.T
        for j in (knee, ankle):
            motor = bve.V3_MOTORS[j]
            along, against = (hi[j], -lo[j]) if speed >= 0 else (-lo[j], hi[j])
            assert along == pytest.approx(motor.available(speed), abs=1.0)
            assert against == motor.peak_torque
    with pytest.raises(ValueError, match="no other motor limits"):
        bve.BipedVelocityEnv(motor_no_load_speed=7.0, **V3)


def test_workers_give_the_same_as_one_process():
    kw = {"seed": 3, "dr": True, **V3}
    one = bve.BipedVelocityEnv(num_envs=4, **kw)
    many = ParallelBatchEnv(bve.V3_SCENE, 4, 2, env_cls=bve.BipedVelocityEnv, **{
        k: v for k, v in kw.items() if k != "scene"})  # fmt: skip
    try:
        rng = np.random.default_rng(0)
        for _ in range(20):
            a = rng.normal(0, 0.3, (4, bve.ACT_DIM)).astype(np.float32)
            x, y = one.step(a), many.step(a)
            np.testing.assert_array_equal(x.obs, y.obs)
            np.testing.assert_array_equal(x.reward, y.reward)
    finally:
        many.close()


def test_a_lower_supply_scales_torque_and_speed():
    lim = biped_v3.MotorLimits(bve.V3_MOTORS)
    w = np.full(bve.ACT_DIM, 10.0)
    lo, hi = lim.force_range(w * 0.9, 0.9)
    np.testing.assert_allclose(hi, 0.9 * lim.force_range(w)[1])
    np.testing.assert_allclose(lo, -0.9 * lim.peak)


def test_the_bridge_takes_the_motors_and_no_second_limit():
    m = mujoco.MjModel.from_xml_path(str(bve.V3_SCENE))
    rb.SimBridge(model=m, cfg=rb.BridgeConfig(motors=bve.V3_MOTORS))
    with pytest.raises(ValueError, match="own torque and speed limits"):
        rb.SimBridge(model=m, cfg=rb.BridgeConfig(motors=bve.V3_MOTORS, torque_limit=5.0))
    with pytest.raises(ValueError, match="1 motors for 10 joints"):
        rb.SimBridge(model=m, cfg=rb.BridgeConfig(motors=bve.V3_MOTORS[:1]))
