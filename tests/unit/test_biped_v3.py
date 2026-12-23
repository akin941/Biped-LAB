"""WP8-01: the 1.2 m body, its motors and what v1's tools expect of it."""

import mujoco
import numpy as np
import pytest

from bipedlab import REPO_ROOT
from bipedlab.design import biped, biped_v3, sizing

FILE = REPO_ROOT / "simulation/custom-biped/biped_v3.xml"


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(FILE))


def names(m, kind, n):
    return [mujoco.mj_id2name(m, kind, i) for i in range(n)]


def test_committed_model_is_the_generated_one():
    assert FILE.read_text() == biped_v3.to_mjcf()


def test_size_and_mass(model):
    p = biped_v3.V3
    assert 1.0 <= biped_v3.total_height(p) <= 1.3  # G8.1
    total = biped_v3.mass_budget(p)["total"]
    assert float(model.body_subtreemass[1]) == pytest.approx(total)
    assert 18 < total < 30


def test_same_interface_as_v1(model):
    """Joints, actuators, sensors, foot names: what the environment and the runtime use."""
    v1 = mujoco.MjModel.from_xml_string(biped.to_mjcf())
    for kind, count in (
        (mujoco.mjtObj.mjOBJ_JOINT, "njnt"),
        (mujoco.mjtObj.mjOBJ_ACTUATOR, "nu"),
        (mujoco.mjtObj.mjOBJ_SENSOR, "nsensor"),
        (mujoco.mjtObj.mjOBJ_SITE, "nsite"),
        (mujoco.mjtObj.mjOBJ_KEY, "nkey"),
    ):
        assert names(model, kind, getattr(model, count)) == names(v1, kind, getattr(v1, count))
    assert np.array_equal(model.jnt_axis, v1.jnt_axis)


def test_stands_by_itself_with_only_the_feet_on_the_floor(model):
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    for _ in range(int(5 / model.opt.timestep)):
        mujoco.mj_step(model, d)
    assert d.qpos[2] == pytest.approx(biped_v3.stand_height(), abs=0.02)
    assert d.body("trunk").xmat[8] > 0.99
    pairs = {frozenset((model.geom(c.geom1).name, model.geom(c.geom2).name)) for c in d.contact}
    assert pairs == {frozenset(("floor", f"{s}_foot")) for s in biped.SIDES}


def test_motors_give_what_the_maker_says_and_no_more():
    rs04 = biped_v3.RS04
    assert rs04.available(0.0) == rs04.available(-9.9) == 120
    assert rs04.available(150 * biped_v3.RPM) == pytest.approx(78)
    assert rs04.available(200 * biped_v3.RPM) == 0 == rs04.available(40.0)
    line = biped_v3.RS06  # no curve published: the careful straight line
    assert line.available(line.no_load_speed / 2) == pytest.approx(18)
    for m in biped_v3.MOTORS.values():
        speeds = np.linspace(0, 1.2 * m.no_load_speed, 50)
        torque = m.available(speeds)
        assert (np.diff(torque) <= 1e-9).all() and torque.max() <= m.peak_torque
        assert m.rated_torque < m.peak_torque


def test_holding_a_deep_squat_stays_within_the_continuous_torque(model):
    q = np.array(model.key_qpos[0])
    pose = biped.crouch_pose(1.6)
    q[7:] = [pose[j] for j in biped.LEG_JOINTS] * 2
    case = sizing.StaticCase("squat", q, ["left_foot", "right_foot"])
    loads = sizing.by_type(sizing.static_loads(model, case)["torque_nm"])
    motors = biped_v3.V3.motors
    for joint, load in loads.items():
        motor = motors["ankle_pitch" if joint == "ankle" else joint]
        assert load < motor.rated_torque, joint


def test_motors_do_not_sit_inside_each_other(model):
    """Buildable: at least 3 mm between any two motors, standing and at each joint's range ends."""
    d = mujoco.MjData(model)
    motors = [g for g in range(model.ngeom) if model.geom(g).name.endswith("_motor")]
    assert len(motors) == 10
    stand = np.array(model.key_qpos[0])
    poses = [("stand", stand)]
    for j in range(1, model.njnt):
        for end in model.jnt_range[j]:
            q = stand.copy()
            q[model.jnt_qposadr[j]] = end
            poses.append((f"{model.joint(j).name} at {end:.2f}", q))
    close = {}
    for name, q in poses:
        d.qpos[:] = q
        mujoco.mj_forward(model, d)
        for i, a in enumerate(motors):
            for b in motors[:i]:
                gap = mujoco.mj_geomDistance(model, d, a, b, 0.05, None)
                if gap < 0.003:
                    close[model.geom(a).name, model.geom(b).name, name] = round(gap * 1000)
    assert not close


def test_limbs_trunk_and_floor_collide_but_a_standing_robot_only_touches_with_its_feet():
    m = mujoco.MjModel.from_xml_string(biped_v3.to_mjcf())
    d = mujoco.MjData(m)

    def touching():
        return {tuple(sorted(m.geom(int(g)).name for g in c.geom)) for c in d.contact[: d.ncon]}

    mujoco.mj_resetDataKeyframe(m, d, 0)
    for _ in range(200):
        mujoco.mj_step(m, d)
    assert touching() == {("floor", "left_foot"), ("floor", "right_foot")}
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[2] = 0.05
    mujoco.mj_forward(m, d)
    assert {("floor", "trunk"), ("floor", "left_shin"), ("floor", "right_knee_motor")} <= touching()
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[2] = 2.0
    for side, inward in (("left", -0.18), ("right", 0.18)):
        d.joint(f"{side}_hip_roll").qpos = inward
        for j in ("hip_pitch", "knee", "ankle_pitch"):
            d.joint(f"{side}_{j}").qpos = 0.0
    mujoco.mj_forward(m, d)
    assert ("left_shin", "right_shin") in touching()
