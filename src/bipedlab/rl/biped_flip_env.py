"""Back and front flip of v3, landed and standing (WP8-03, G8.3). Simulation only.

A search found joint targets that turn the body once but land it on its knees
(docs/experiments/2026-12-23-wp8-01-v3-body.md). Here a policy adds corrections to those
targets: ``target = motion(t) + ACTION_SCALE * action``, and after the landing the stand
pose takes the motion's place. The interface is the walking environment's; the command's
first number is the time since the start, so the same network and export are used.

Episodes start anywhere in the motion (reference state initialisation, DeepMimic): a
policy that cannot take off yet still learns to land.

The safety supervisor would stop this motion: it cuts torque beyond 45 deg of tilt and
limits targets to 10 rad/s. A flip on a runtime needs its own safety case first."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from bipedlab import REPO_ROOT
from bipedlab.design import biped, biped_v3
from bipedlab.rl import biped_velocity_env as bve
from bipedlab.rl.velocity_env import rotate_inverse

BACK_FLIP = REPO_ROOT / "simulation/motions/v3_back_flip.json"
FRONT_FLIP = REPO_ROOT / "simulation/motions/v3_front_flip.json"
MOTIONS = {"back-flip": BACK_FLIP, "front-flip": FRONT_FLIP}
# A flip turns on a few milliseconds of contact. At the walking environment's 5 ms the motion
# itself changes with the step (turn, landing); from 2.5 ms down it does not.
SUBSTEPS = 2
FOOT_SOLREF_S = (0.005, 0.02)  # how hard the feet meet the floor (time constant), drawn with dr
EPISODE_S = 4.0
SETTLED_S = 0.3  # the stand keyframe starts 2 mm above the floor: not a take-off
START_FRACTION = 0.4  # share of episodes that start standing; the others anywhere before landing
SETTLE_S = 0.5  # after the landing, until the body should be up again
LOWEST = 0.35  # m, trunk
MOST_OFF_TURN = 1.5  # rad from where the motion is
MOST_SIDE_TILT = 0.6  # sine
WEIGHTS = {
    "turn": 2.0,  # where the motion is in its turn; 360 deg after the landing
    "height": 1.0,
    "motion": 0.5,  # joints near the motion's until the top of the flight
    "stand": 1.5,  # joints near the stand pose after the landing
    "still": 3.0,  # and no speed; wide enough to be felt while it still hops
    "landed": 1.0,  # on a foot after the landing, twice that on both once it should stand
    "hops": -1.0,  # speed (m/s) once it should stand
    "sideways": -1.0,
    "action_rate": -0.02,
    "effort": -0.05,  # (torque / peak)^2
}


@dataclass(frozen=True)
class Motion:
    """What the open-loop targets do, one row per control step (50 Hz)."""

    targets: np.ndarray  # (K, 10) rad
    qpos: np.ndarray
    qvel: np.ndarray
    turn: np.ndarray  # rad about the pitch axis, unwrapped
    height: np.ndarray  # trunk, m
    takeoff: int
    landing: int  # first step with a contact after the flight
    on_body: int  # steps before the landing with something else than a foot on the floor

    @classmethod
    def load(cls, path: Path, model: mujoco.MjModel, motors: tuple[biped_v3.Motor, ...]) -> Motion:
        return cls.play(np.array(json.loads(path.read_text())["targets"]), model, motors)

    @classmethod
    def play(
        cls, rows: np.ndarray, model: mujoco.MjModel, motors: tuple[biped_v3.Motor, ...]
    ) -> Motion:
        """Simulates ``rows`` of hip pitch, knee and ankle targets, both legs alike."""
        d = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, d, 0)
        limits, dof = biped_v3.MotorLimits(motors), model.jnt_dofadr[model.actuator_trnid[:, 0]]
        saved = model.actuator_forcerange.copy()
        targets, qpos, qvel, turn, height, air = [], [], [], [], [], []
        angle, on_body = 0.0, []
        feet = [model.geom(f"{s}_foot").id for s in biped.SIDES]
        for row in rows:
            target = np.array([0.0, 0.0, *row] * 2)
            targets.append(target)
            qpos.append(d.qpos.copy())
            qvel.append(d.qvel.copy())
            angle = unwrap(angle, pitch(d.xmat[1].reshape(3, 3)[2]) if d.time else 0.0)
            turn.append(angle)
            height.append(float(d.qpos[2]))
            air.append(d.ncon == 0 and d.time > SETTLED_S)
            on_body.append(body_on_floor(d, np.array([model.geom("floor").id]), np.array(feet)))
            d.ctrl[:] = target
            for _ in range(round(bve.STEP_DT / model.opt.timestep)):
                lo, hi = limits.force_range(d.qvel[dof])
                model.actuator_forcerange[:, 0], model.actuator_forcerange[:, 1] = lo, hi
                mujoco.mj_step(model, d)
        model.actuator_forcerange[:] = saved
        takeoff, landing = longest_run(np.array(air))
        if takeoff == landing:
            raise ValueError("the motion never leaves the floor")
        return cls(np.array(targets), np.array(qpos), np.array(qvel), np.array(turn),
                   np.array(height), takeoff, landing, sum(on_body[:landing]))  # fmt: skip


def body_on_floor(d: mujoco.MjData, floors: np.ndarray, feet: np.ndarray) -> bool:
    g = d.contact.geom[: d.ncon]
    return bool((np.isin(g, floors).any(axis=1) & ~np.isin(g, feet).any(axis=1)).any())


def longest_run(on: np.ndarray) -> tuple[int, int]:
    """[start, end) of the longest stretch of True; the body also hops a little in its crouch."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
    if not edges.size:
        return 0, 0
    starts, ends = edges[::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def pitch(up: np.ndarray) -> float:
    """Turn about the pitch axis from the world's up in the body frame."""
    return math.atan2(-up[0], up[2])


def unwrap(before: float, now: float) -> float:
    return before + math.remainder(now - before, 2 * math.pi)


def flip_model(scene: str | Path = bve.V3_SCENE) -> mujoco.MjModel:
    """The body with the physics step the motions are searched and played with."""
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.opt.timestep = bve.PHYSICS_DT / SUBSTEPS
    return model


@dataclass
class BipedFlipEnv(bve.BipedVelocityEnv):
    scene: str | Path = bve.V3_SCENE
    episode_s: float = EPISODE_S
    target_slew: float | None = None
    scale: bve.Scale = field(default_factory=lambda: bve.V3_SCALE)
    motors: tuple[biped_v3.Motor, ...] | None = bve.V3_MOTORS
    motion_file: str | Path = BACK_FLIP
    start_fraction: float = START_FRACTION
    substeps: int = SUBSTEPS

    def __post_init__(self) -> None:
        n = self.num_envs
        assert self.motors is not None
        model = flip_model(self.scene)
        self.foot_solref = np.full(n, model.geom("left_foot").solref[0])
        self.motion = Motion.load(Path(self.motion_file), model, self.motors)
        self.phase = np.zeros(n, dtype=np.int64)
        self.turn = np.zeros(n)
        self.on_body = np.zeros(n, dtype=bool)  # something else than a foot on the floor
        self._start_rngs = [
            np.random.default_rng([self.seed, self.first_env + i, 8]) for i in range(n)
        ]
        self._full_turn = 2 * math.pi * float(np.sign(self.motion.turn[self.motion.landing - 1]))
        super().__post_init__()

    # ----- the clock takes the command's place ------------------------------------

    def _clock(self, phase: np.ndarray) -> np.ndarray:
        """Seconds since the start; stops when the body should stand again."""
        end = self.motion.landing + round(SETTLE_S / bve.STEP_DT)
        clock: np.ndarray = np.minimum(phase, end) * bve.STEP_DT
        return clock

    def _sample_twist(self, i: int) -> None:
        self.twist[i] = 0.0
        self.twist[i, 0] = self._clock(self.phase[i : i + 1])[0]
        self.twist_left[i] = np.inf

    def _update_commands(self) -> None:
        super()._update_commands()
        self.twist[:, 0] = self._clock(self.phase)

    def _push(self) -> None:
        """No shoves: the flight itself is the disturbance."""

    def _sample_dr_reset(self, i: int) -> None:
        super()._sample_dr_reset(i)
        self.foot_solref[i] = self._start_rngs[i].uniform(*FOOT_SOLREF_S)

    def _apply_physics(self, i: int) -> None:
        super()._apply_physics(i)
        if self.dr:
            self.model.geom_solref[self.foot_geoms, 0] = self.foot_solref[i]

    # ----- start anywhere in the motion ---------------------------------------------

    def _reset_env(self, i: int) -> None:
        rng = self._start_rngs[i]
        start = 0 if rng.uniform() < self.start_fraction else int(rng.integers(self.motion.landing))
        self.phase[i] = start
        super()._reset_env(i)
        self.turn[i] = 0.0
        self.on_body[i] = False
        if start == 0:
            return
        m, d, mo = self.model, self.datas[i], self.motion
        d.qpos[:], d.qvel[:] = mo.qpos[start], mo.qvel[start]
        noise = 0.5 * bve.RESET_JOINT_NOISE
        d.qpos[self.qpos_idx] += rng.uniform(-noise, noise, bve.ACT_DIM)
        d.qvel[3:6] += rng.uniform(-0.3, 0.3, 3)
        mujoco.mj_forward(m, d)
        self.turn[i] = mo.turn[start]
        self.last_target[i] = mo.targets[start - 1]
        quat = d.xquat[self.trunk_id][None]
        self.prev_gyro[i] = d.sensordata[self.gyro_adr : self.gyro_adr + 3]
        self.prev_gravity[i] = rotate_inverse(quat, np.array([[0.0, 0.0, -1.0]]))[0]
        self.prev_joint_vel[i] = d.qvel[self.qvel_idx]
        self.contact[i] = self._contacts(d)[0]

    # ----- one step -------------------------------------------------------------------

    def _base_targets(self) -> np.ndarray:
        mo = self.motion
        flying = self.phase < mo.landing
        at = np.minimum(self.phase, len(mo.targets) - 1)
        return np.where(flying[:, None], mo.targets[at], self.default_pose)

    def _advance(self, s: dict[str, np.ndarray]) -> None:
        self.phase += 1
        for i, d in enumerate(self.datas):
            self.turn[i] = unwrap(self.turn[i], pitch(-s["gravity"][i]))
            self.on_body[i] = body_on_floor(d, self.floor_geoms, self.foot_geoms)

    def _wanted_turn(self) -> np.ndarray:
        mo = self.motion
        at = np.minimum(self.phase, mo.landing - 1)
        turn: np.ndarray = np.where(self.phase < mo.landing, mo.turn[at], self._full_turn)
        return turn

    def _fallen(self, s: dict[str, np.ndarray]) -> np.ndarray:
        off = np.abs(self.turn - self._wanted_turn()) > MOST_OFF_TURN
        sideways = np.abs(s["gravity"][:, 1]) > MOST_SIDE_TILT
        fallen: np.ndarray = off | sideways | self.on_body | (s["height"] < LOWEST)
        return fallen

    def standing(self, s: dict[str, np.ndarray]) -> np.ndarray:
        """Turned once, upright, on both feet, still: what counts as landed (G8.3)."""
        up = (s["gravity"][:, 2] < -0.95) & (np.abs(self.turn - self._full_turn) < 0.4)
        slow = np.linalg.norm(s["lin_vel_b"], axis=1) < 0.3
        ok: np.ndarray = up & slow & s["contact"].all(axis=1) & ~self.on_body
        return ok

    def _rewards(
        self, s: dict[str, np.ndarray], actions: np.ndarray, cut: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        mo, k, q = self.motion, self.phase, s["joint_pos"]
        settle = round(SETTLE_S / bve.STEP_DT)
        landed, up = k >= mo.landing, k >= mo.landing + settle
        top = (mo.takeoff + mo.landing) // 2
        at = np.minimum(k, mo.landing - 1)
        height = np.where(landed, self.stand_height, mo.height[at])
        near = np.mean(np.square(q - mo.qpos[at][:, self.qpos_idx]), axis=1)
        stand = np.mean(np.square(q - self.default_pose), axis=1)
        speed = np.sum(np.square(s["lin_vel_b"]), axis=1)
        speed += 0.1 * np.sum(np.square(s["ang_vel_b"]), axis=1)
        side = np.square(s["gravity"][:, 1])
        side += 0.02 * (np.square(s["ang_vel_b"][:, 0]) + np.square(s["ang_vel_b"][:, 2]))
        # Before it should be up, one foot is as good as two.
        feet = np.where(up, s["contact"].sum(axis=1), s["contact"].any(axis=1)).astype(float)
        feet = np.where(up & (feet < 2), 0.0, feet)
        values = {
            "turn": np.exp(-np.square(self.turn - self._wanted_turn()) / 0.25),
            "height": np.exp(-np.square(s["height"] - height) / 0.02) * (~landed | up),
            "motion": np.exp(-near / 0.1) * (k < top),
            "stand": np.exp(-stand / 0.1) * landed,
            "still": np.exp(-speed / 1.0) * landed,
            "landed": feet * (~self.on_body & landed),
            "hops": np.minimum(np.linalg.norm(s["lin_vel_b"], axis=1), 2.0) * up,
            "sideways": side,
            "action_rate": np.sum(np.square(actions - self.last_action), axis=1),
            "effort": np.mean(np.square(s["torque"] / self.stall_torque), axis=1),
        }
        return {n: (WEIGHTS[n] * v * bve.STEP_DT).astype(np.float32) for n, v in values.items()}
