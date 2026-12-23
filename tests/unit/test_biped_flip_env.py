"""WP8-03: the back flip's motion and its training environment."""

import math

import numpy as np
import pytest

from bipedlab.rl import biped_flip_env as flip
from bipedlab.rl import biped_velocity_env as bve


def make(n=2, **kw):
    return flip.BipedFlipEnv(num_envs=n, noise=False, **kw)


@pytest.mark.parametrize(("name", "sign"), [("back-flip", -1), ("front-flip", 1)])
def test_the_motion_turns_once_and_comes_down_on_its_feet(name, sign):
    env = make(motion_file=flip.MOTIONS[name])
    mo = env.motion
    assert 330 < sign * math.degrees(mo.turn[mo.landing - 1]) < 380
    assert sign * env._full_turn == 2 * math.pi
    assert (mo.landing - mo.takeoff) * bve.STEP_DT > 0.45
    assert mo.height[mo.landing - 1] > 0.7 * env.stand_height
    assert mo.on_body == 0  # only the feet touched the floor before


def test_zero_actions_play_the_motion_and_the_clock_runs_in_the_command():
    env = make(start_fraction=1.0)
    mo = env.motion
    assert (env.phase == 0).all()
    for k in range(1, mo.takeoff + 10):
        out = env.step(np.zeros((2, bve.ACT_DIM)))
        assert not out.terminated.any()
        assert out.obs[0, -3:] == pytest.approx([k * bve.STEP_DT, 0, 0], abs=1e-5)
    # Small reset noise, so near the motion and not on it.
    assert env.turn == pytest.approx(mo.turn[mo.takeoff + 9], abs=0.8)
    assert env.motion.turn[mo.takeoff + 9] < -0.5


def test_episodes_start_anywhere_before_the_landing_with_the_state_of_the_motion():
    env = make(64, start_fraction=0.3, seed=1)
    assert 8 < (env.phase == 0).sum() < 32 and env.phase.max() < env.motion.landing
    i = int(np.argmax(env.phase))
    assert env.datas[i].qpos[2] == pytest.approx(env.motion.height[env.phase[i]])
    assert env.turn[i] == env.motion.turn[env.phase[i]]


def test_only_a_whole_turn_on_both_feet_counts_as_landed():
    env = make(1, start_fraction=1.0)
    env.phase[:] = env.motion.landing
    env.turn[:] = -2 * math.pi
    for _ in range(25):  # standing: the state after a landing
        assert not env.step(np.zeros((1, bve.ACT_DIM))).terminated.any()
    s = env._state()
    assert env.standing(s).all()
    env.on_body[:] = True
    assert not env.standing(s).any()
    env.on_body[:] = False
    env.turn[:] = 0.0  # it stands, but it has not turned
    assert not env.standing(s).any() and env._fallen(s).all()


def test_longest_run():
    assert flip.longest_run(np.array([1, 0, 1, 1, 1, 0, 1], dtype=bool)) == (2, 5)
    assert flip.longest_run(np.zeros(3, dtype=bool)) == (0, 0)
