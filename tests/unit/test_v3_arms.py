"""WP8-04: v3 with arms. The body without arms and its ten-joint interface stay as they were."""

import mujoco
import numpy as np
import pytest

from bipedlab import REPO_ROOT
from bipedlab.design import biped, biped_v3
from bipedlab.rl import biped_symmetry as sym
from bipedlab.rl import biped_velocity_env as bve

FILE = REPO_ROOT / "simulation/custom-biped/biped_v3_arms.xml"
ARMS = {"scene": bve.V3_ARMS_SCENE, "scale": bve.V3_SCALE, "motors": bve.V3_ARMS_MOTORS}
N = 16


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(FILE))


def test_committed_model_is_the_generated_one_and_its_first_ten_joints_are_the_legs(model):
    assert FILE.read_text() == biped_v3.to_mjcf(biped_v3.V3_ARMS)
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    assert names == biped_v3.joint_names(biped_v3.V3_ARMS) == [*bve.JOINT_INDEX, *bve.ARM_NAMES]
    assert names[:10] == biped_v3.joint_names()
    assert len(biped_v3.joint_motors(biped_v3.V3_ARMS)) == model.nu == N


def test_mass_and_that_it_stands(model):
    total = biped_v3.mass_budget(biped_v3.V3_ARMS)["total"]
    assert float(model.body_subtreemass[1]) == pytest.approx(total)
    assert 3 < total - biped_v3.mass_budget()["total"] < 6
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    for _ in range(int(5 / model.opt.timestep)):
        mujoco.mj_step(model, d)
    assert d.body("trunk").xmat[8] > 0.99
    pairs = {frozenset((model.geom(c.geom1).name, model.geom(c.geom2).name)) for c in d.contact}
    assert pairs == {frozenset(("floor", f"{s}_foot")) for s in biped.SIDES}


def test_the_arms_hang_free_and_their_motors_have_room(model):
    d = mujoco.MjData(model)
    stand = np.array(model.key_qpos[0])
    arm_bodies = {model.body(f"{s}_{b}").id for s in biped.SIDES
                  for b in ("shoulder", "upper_arm", "forearm")}  # fmt: skip
    arm = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in arm_bodies]
    motors = [g for g in range(model.ngeom) if model.geom(g).name.endswith("_motor")]
    assert len(motors) == N
    for name in [None, *bve.ARM_NAMES]:
        for end in (0, 1):
            d.qpos[:] = stand
            if name:
                d.joint(name).qpos = model.joint(name).range[end]
            mujoco.mj_forward(model, d)
            for a in set(arm) & set(motors):
                for b in motors:
                    if a != b:
                        gap = mujoco.mj_geomDistance(model, d, a, b, 0.05, None)
                        assert gap > 0.003, (model.geom(a).name, model.geom(b).name, name)
            touching = {tuple(model.geom(int(g)).name for g in c.geom) for c in d.contact}
            assert not [t for t in touching if "floor" not in t], (name, end)


def test_forwards_is_negative_and_outwards_is_away_from_the_body(model):
    d = mujoco.MjData(model)

    def hand(side, **q):
        mujoco.mj_resetDataKeyframe(model, d, 0)
        for j, v in q.items():
            d.joint(f"{side}_{j}").qpos = v
        mujoco.mj_kinematics(model, d)
        return d.geom(f"{side}_hand").xpos.copy()

    for side, s in (("left", 1), ("right", -1)):
        rest = hand(side)
        assert hand(side, shoulder_pitch=-1.0)[0] > rest[0] + 0.1
        assert hand(side, elbow=-1.5)[0] > rest[0] + 0.05
        assert s * hand(side, shoulder_roll=s * 1.0)[1] > s * rest[1] + 0.1


def test_the_environment_has_sixteen_joints_and_the_same_layout():
    env = bve.BipedVelocityEnv(num_envs=3, noise=False, dr=True, **ARMS)
    out = env.step(np.zeros((3, N)))
    assert env.act_dim == N and out.obs.shape == (3, 57) and out.critic_obs.shape == (3, 66)
    assert out.joint_torque.shape == (3, N)
    env.freeze_commands(np.array([0.3, 0.1, 0.2]))
    out = env.step(np.zeros((3, N)))
    assert out.obs[0, -3:] == pytest.approx([0.3, 0.1, 0.2])
    with pytest.raises(ValueError, match="shape"):
        env.step(np.zeros((3, bve.ACT_DIM)))
    assert bve.BipedVelocityEnv(scene=bve.V3_SCENE, motors=bve.V3_MOTORS).act_dim == bve.ACT_DIM


def test_held_arms_ignore_the_action():
    a, b = (bve.BipedVelocityEnv(num_envs=1, noise=False, hold_arms=True, **ARMS) for _ in "ab")
    action = np.zeros((1, N), dtype=np.float32)
    action[0, 10:] = 1.0
    for _ in range(10):
        x, y = a.step(action), b.step(np.zeros((1, N)))
    np.testing.assert_array_equal(x.obs, y.obs)
    np.testing.assert_array_equal(x.reward, y.reward)
    with pytest.raises(ValueError, match="no arms"):
        bve.BipedVelocityEnv(scene=bve.V3_SCENE, hold_arms=True)


def test_the_mirrored_robot_does_the_mirrored_thing():
    a, b = (bve.BipedVelocityEnv(num_envs=1, noise=False, seed=2, **ARMS) for _ in "ab")
    rng = np.random.default_rng(0)
    for env in (a, b):
        env.freeze_commands(np.zeros(3))
        d = env.datas[0]
        d.qpos[:], d.qvel[:] = env.stand_qpos, 0.0
        mujoco.mj_forward(env.model, d)
        env.prev_joint_vel[:] = 0.0
    for _ in range(15):
        action = rng.uniform(-0.3, 0.3, (1, N)).astype(np.float32)
        x, y = a.step(action), b.step(sym.mirror_actions(action))
    np.testing.assert_allclose(y.obs, sym.mirror_obs(x.obs), atol=2e-3)
    np.testing.assert_allclose(y.critic_obs, sym.mirror_critic(x.critic_obs), atol=2e-3)


REFLEX = np.array([[-1.4, 0.4, -0.2, 0.4, 1.8, -0.7], [-0.5, 0.5, 0, 0.1, -4.4, 0.5],
                   [-0.4, 0.2, 0.1, 0.1, -2.1, 2.6]])  # fmt: skip


def test_the_arm_swing_is_symmetric_and_counts_as_the_policys_own_action():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(5, 57))
    both = np.concatenate([np.zeros((5, 10)), bve.arm_swing(REFLEX, obs)], axis=1)
    other = bve.arm_swing(REFLEX, sym.mirror_obs(obs))
    np.testing.assert_allclose(sym.mirror_actions(both)[:, 10:], other, atol=1e-6)

    a = bve.BipedVelocityEnv(num_envs=1, seed=3, arm_reflex=REFLEX, **ARMS)
    b = bve.BipedVelocityEnv(num_envs=1, seed=3, **ARMS)
    for _ in range(5):
        action = rng.uniform(-0.2, 0.2, (1, N)).astype(np.float32)
        total = action.copy()
        total[:, 10:] += bve.arm_swing(REFLEX, b.obs)
        x, y = a.step(action), b.step(total)
    np.testing.assert_array_equal(x.obs, y.obs)
    np.testing.assert_array_equal(x.reward, y.reward)
    with pytest.raises(ValueError, match="no arms"):
        bve.BipedVelocityEnv(scene=bve.V3_SCENE, arm_reflex=REFLEX)


def test_the_exported_network_contains_the_arm_swing():
    torch = pytest.importorskip("torch")
    pytest.importorskip("rsl_rl")
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("train", REPO_ROOT / "scripts/train_ppo.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    norm = SimpleNamespace(_mean=torch.randn(1, 57), _std=torch.rand(1, 57) + 0.1, eps=0.01)
    sizes = [(57, 32), (32, 24), (24, 16), (16, N)]
    layers = [m for i, o in sizes for m in (torch.nn.Linear(i, o), torch.nn.ELU())][:-1]
    mlp = torch.nn.Sequential(*layers)
    obs = torch.randn(64, 57)
    obs[:, :3] *= 8.0  # rad/s, a fall
    obs[:, 3:6] = torch.nn.functional.normalize(obs[:, 3:6], dim=1)  # gravity: length 1
    x = (obs - norm._mean) / (norm._std + norm.eps)
    want = mlp(x).detach().numpy()
    want[:, 10:] += bve.arm_swing(REFLEX, obs.numpy())
    got = train.with_arm_swing(norm, mlp, REFLEX)(x).detach().numpy()
    np.testing.assert_allclose(got, want, atol=2e-4)


def test_a_grown_policy_moves_the_legs_as_before_and_rests_the_arms():
    torch = pytest.importorskip("torch")
    import importlib.util

    spec = importlib.util.spec_from_file_location("grow", REPO_ROOT / "scripts/grow_policy.py")
    grow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grow)
    net = {
        "obs_normalizer._mean": torch.randn(1, 39),
        "obs_normalizer._var": torch.rand(1, 39) + 0.1,
        "obs_normalizer._std": torch.rand(1, 39) + 0.1,
        "obs_normalizer.count": torch.tensor(5_000_000),
        "distribution.std_param": torch.full((10,), 0.1),
        "mlp.0.weight": torch.randn(8, 39),
        "mlp.0.bias": torch.randn(8),
        "mlp.2.weight": torch.randn(10, 8),
        "mlp.2.bias": torch.randn(10),
    }

    def act(n, x):
        h = (x - n["obs_normalizer._mean"]) / n["obs_normalizer._std"]
        h = torch.tanh(h @ n["mlp.0.weight"].T + n["mlp.0.bias"])
        return h @ n["mlp.2.weight"].T + n["mlp.2.bias"]

    big = grow.grow_net(net, actor=True)
    x = torch.randn(4, 39)
    wide = grow.widen(x, (0.3, -1.0, 2.0))  # whatever the arms do
    assert wide.shape == (4, 57)
    out = act(big, wide)
    torch.testing.assert_close(out[:, :10], act(net, x))
    assert (out[:, 10:] == 0).all() and big["distribution.std_param"].shape == (16,)
