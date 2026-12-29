"""Flat velocity task for our own biped, ``biped_v1`` (G4.3 preparation).

``BipedVelocityEnv`` is modelled on ``MicroduckVelocityEnv`` (WP3-02): the same
timing (50 Hz policy, 4 physics steps of 5 ms), random-yaw resets, twist commands
resampled every 3-8 s, actor observation noise with a one-step gyro/gravity lag,
asymmetric actor/critic observations and the same family of reward terms (velocity
tracking, upright, pose, air time, foot clearance/slip, action rate). It drops
everything that only exists on Microduck: the head joints and head/body-pose
commands, and the curricula tied to them.

The model is the generated MJCF of ``bipedlab.design.biped`` (10 position-controlled
joints, primitive geometry); by default the committed ``biped_v1.xml``. Joint order is
the actuator order: per side (left, right) hip_yaw, hip_roll, hip_pitch, knee,
ankle_pitch. Actions are offsets from the stand pose, scaled by ``ACTION_SCALE``.

Observation contract (actor, 39 floats):
    gyro (3) | projected gravity (3) | joint pos - stand pose (10) | joint vel (10) |
    last action (10) | command vx, vy, wz (3)
Critic (48): the clean actor terms, then base linear velocity in the body frame (3),
foot heights (2), feet air time (2), foot contacts (2).

Domain randomization (``dr=True``) uses the WP3-08 ranges where the parts exist on
biped_v1: foot friction, trunk mass and CoM, joint armature, encoder bias, IMU
mounting tilt and random pushes. All envs share one ``MjModel``; with DR each env's
parameters are written into it before that env is reset or stepped.

Target slew limit (WP4-11): the runtime's safety supervisor moves each joint target at
most ``TARGET_SLEW`` rad per period (10 rad/s, ~ the servo's no-load speed). The env
applies the same limit, so a policy trains on what the robot will execute, and the
``action_slew`` term penalises the part of each wanted step that the limit cuts off.
``slew_limited`` in each step result says which envs hit the limit, the metric the
runtime reports. ``target_slew=None`` turns the limit off (the WP4-06 behaviour).

Action delay (WP4-12, G4.3 latency robustness): ``action_delay=k`` applies each policy
action ``k`` control periods (``k`` x 20 ms) after it was produced; the observation's
"last action" stays the policy's own previous output, as on the robot. With DR, each
reset also draws an extra 0-``DR_ACTION_DELAY_MAX`` periods per env (WP4-16: the first
M5 policy halved its speed at 40 ms, MAC-08), from its own random stream so the other
DR draws are unchanged. The DR delay range follows ``DR_DELAY_STAGES`` (WP4-19): with
0-40 ms from the first iteration the policy only learned to stand (MAC-11), while the
same DR without delay walked (MAC-13 run A), so the delay starts at 0 and widens once
a gait exists. ``dr_delay_max`` caps the range.

Joint feedback (G4.5): PWM hobby servos such as the DS3218MG report nothing back, so
the robot cannot measure its joint angles or speeds. ``joint_feedback="commanded"``
fills the actor's joint-position slots with the joint targets the env sent last (after
the slew limit, relative to the stand pose) and the joint-velocity slots with the
change of those targets over the last period divided by the period, both of which the
runtime knows without sensors. The observation keeps its 39-float layout; the critic
keeps the measured values. ``"measured"`` (default) is the bus-servo behaviour.

Servo imperfections (WP4-41, G4.5): ``servo_dr=True`` draws per reset, per joint,
what a cheap PWM servo gets wrong and the runtime cannot see: a residual centre
offset after calibration (``SERVO_OFFSET``, spline and trim error), a deadband
(``SERVO_DEADBAND``: the servo ignores a new target closer than this to the one it
holds) and a stiffness scale (``SERVO_KP_SCALE``, since the DS3218MG's gain is a
guess until the bench measures it). It has its own random stream, so the other DR
draws are unchanged, and works with or without ``dr``. Gear backlash is not modelled.

Arms (WP8-04): a body may have the six joints of ``biped_v3.ARM_JOINTS`` after the legs' ten.
Every joint block of the observation and the action then has 16 entries; the layout is the same.

Each step also reports ``joint_torque``: the absolute actuator force per joint at the
end of the step, so a training or evaluation run can re-check the knee torque
requirement of WP4-01 with a learned gait.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from bipedlab import REPO_ROOT
from bipedlab.design import actuators, biped, biped_v3
from bipedlab.rl.velocity_env import axis_angle_matrix, rotate, rotate_inverse, stage_value

DEFAULT_SCENE = REPO_ROOT / "simulation/custom-biped/biped_v1.xml"
# The DS3218MG build (G4.5): same joints and stand pose, ~1 kg, PWM hobby servos.
DS3218_SCENE = REPO_ROOT / "simulation/custom-biped/biped_ds3218.xml"
# Buildable U-bracket layout of the same servos (WP5-13); needs its own policy (MAC-50).
DS3218B_SCENE = REPO_ROOT / "simulation/custom-biped/biped_ds3218b.xml"
# The same layout with off-the-shelf bracket masses, ~1.17 kg (WP5-15, MAC-51).
DS3218B_HEAVY_SCENE = REPO_ROOT / "simulation/custom-biped/biped_ds3218b_heavy.xml"
# WP8-01: v3, 1.22 m, to be used with V3_SCALE and V3_MOTORS.
V3_SCENE = REPO_ROOT / "simulation/custom-biped/biped_v3.xml"
V3_ARMS_SCENE = REPO_ROOT / "simulation/custom-biped/biped_v3_arms.xml"  # WP8-04
JOINT_FEEDBACK = ("measured", "commanded")

PHYSICS_DT = 0.005
DECIMATION = 4
STEP_DT = PHYSICS_DT * DECIMATION  # 0.02 s, 50 Hz
EPISODE_S = 20.0
ACT_DIM = 2 * len(biped.LEG_JOINTS)  # 10
CMD_DIM = 3
OBS_DIM = 3 + 3 + 3 * ACT_DIM + CMD_DIM  # 39
CRITIC_DIM = OBS_DIM + 3 + 2 + 2 + 2  # 48
OBS_SLICES = {
    "gyro": slice(0, 3),
    "projected_gravity": slice(3, 6),
    "joint_pos": slice(6, 6 + ACT_DIM),
    "joint_vel": slice(6 + ACT_DIM, 6 + 2 * ACT_DIM),
    "last_action": slice(6 + 2 * ACT_DIM, 6 + 3 * ACT_DIM),
    "command": slice(6 + 3 * ACT_DIM, OBS_DIM),
}
ACTION_SCALE = 0.5  # rad per unit action; Microduck uses 1.0 with stiffer servos
JOINT_INDEX = {f"{s}_{j}": k for k, (s, j) in
               enumerate((s, j) for s in biped.SIDES for j in biped.LEG_JOINTS)}  # fmt: skip
ARM_NAMES = [f"{s}_{j}" for s in biped.SIDES for j in biped_v3.ARM_JOINTS]
KNEES = np.array([JOINT_INDEX["left_knee"], JOINT_INDEX["right_knee"]])

# Reset: stand keyframe, random yaw and position, small joint noise.
RESET_XY = 0.5
RESET_JOINT_NOISE = 0.05  # rad
RESET_Z_LIFT = (0.0, 0.01)  # m above the keyframe height
FALL_TILT_DEG = 60.0
FALL_HEIGHT_FRACTION = 0.5  # trunk below this fraction of the stand height = fallen

# Actor observation corruption (WP3-02 values) and lag.
NOISE_WIDTHS = [0.03, 0.01, 0.001, 0.25]  # gyro, gravity, joint position, joint velocity
NOISE_HALF_WIDTH = np.repeat(NOISE_WIDTHS, [3, 3, ACT_DIM, ACT_DIM])
LAG_RESAMPLE_STEPS = 64

# Commands, scaled from Microduck's ranges to a 0.13 m leg.
TWIST_RESAMPLE_S = (3.0, 8.0)
TWIST_RANGE = np.array([0.3, 0.2, 1.0])
FORWARD_FRACTION = 0.20
FORWARD_MIN_VX = 0.15
TURN_FRACTION = 0.15
TURN_WZ = (0.4, 1.0)
STANDING_FRACTION = 0.10
COMMAND_THRESHOLD = 0.01

# Runtime supervisor slew limit (runtime/src/safety.rs, max_target_speed 10 rad/s).
TARGET_SLEW = 10.0 * STEP_DT  # 0.2 rad per period

# Rewards. Weights follow MicroduckVelocityEnv except the action rate. Microduck ramps
# it from -0.1 to -0.6 over 1500 PPO iterations (stages keyed on env steps, 24 per
# iteration); on biped_v1 that let the deterministic policy jitter (WP4-11: after 300
# iterations 99.5 % of its periods hit the runtime slew limit), so it is -0.5 from the
# start. Stages stay a list so a later run can ramp again.
IT = 24
ACTION_RATE_STAGES = [(0, -0.5)]
WEIGHTS = {
    "track_linear_velocity": 2.0,
    "track_angular_velocity": 2.0,
    "upright": 2.0,
    "pose": 1.0,
    "body_ang_vel": -0.05,
    "dof_pos_limits": -1.0,
    "air_time": 3.0,
    "foot_clearance": -2.0,
    "foot_slip": -0.1,
    "feet_collision": -1.0,
    "action_slew": -1.0,  # (rad of wanted target step cut off by the slew limit)^2
    "torque_over": -20.0,  # (N*m above torque_soft)^2, only with torque_soft (WP5-16)
}
TRACK_LIN_STD2 = 0.05
TRACK_ANG_STD2 = 0.5
UPRIGHT_STD2 = 0.05
POSE_STD_STANDING = np.tile([0.1, 0.05, 0.15, 0.15, 0.1], 2)
POSE_STD_WALKING = np.tile([0.3, 0.1, 0.4, 0.4, 0.3], 2)
# Shoulder pitch, shoulder roll, elbow. With the legs' tolerance and action-rate cost the arms
# moved 10 deg at most after a shove: a swing that saves the robot was punished like a jitter.
ARM_POSE_STD = np.tile([1.0, 0.7, 1.0], 2)
ARM_ACTION_RATE = 0.2  # share of the legs' cost per joint
ARM_SLEW = 0.01  # the same for targets the slew limit cuts: a swing may run at full speed
SOFT_LIMIT_FACTOR = 0.9
AIR_TIME_WINDOW = (0.10, 0.30)
FOOT_TARGET_HEIGHT = 0.02

# Domain randomization (WP3-08 ranges).
PUSH_INTERVAL_S = (3.0, 6.0)
PUSH_DV = 0.2  # m/s; Microduck uses 0.3 at a similar size, ours is lighter-footed
FOOT_FRICTION = (0.7, 1.3)
ENCODER_BIAS = 0.015
MASS_SCALE = (0.95, 1.05)
TRUNK_COM = 0.01  # m, uniform per axis
ARMATURE_SCALE = (0.9, 1.1)
IMU_MAX_ANGLE_DEG = 6.0
DR_ACTION_DELAY_MAX = 2  # control periods (0-40 ms), drawn per reset
# Servo imperfections (WP4-41): per-reset, per-joint draws for cheap PWM servos.
SERVO_OFFSET = 0.03  # rad, uniform +-: ~1.7 deg residual centre error after trim
SERVO_DEADBAND = (0.0, 0.008)  # rad: DS3218MG ~3 us deadband = 0.005 rad, with margin
SERVO_KP_SCALE = (0.7, 1.3)  # the servo's stiffness is not measured yet
# Supply sag (WP5-17): DS3218MG is rated 19 kg*cm at 5 V and 21.5 at 6.8 V, so a 6 V UBEC
# sagging to ~5 V under ten loaded servos costs ~5-10 %; 0.85 leaves margin for a tired pack.
SUPPLY_SCALE = (0.85, 1.0)
# Upper end of the DR delay draw over training (env steps, IT per PPO iteration).
DR_DELAY_STAGES = [(0, 0), (1000 * IT, 1), (1500 * IT, 2)]


@dataclass(frozen=True)
class Scale:
    """What depends on the size of the robot (WP8-02). The defaults are v1's (0.13 m legs)."""

    twist_range: tuple[float, float, float] = (0.3, 0.2, 1.0)  # TWIST_RANGE
    forward_min_vx: float = FORWARD_MIN_VX
    turn_wz: tuple[float, float] = TURN_WZ
    turn_fraction: float = TURN_FRACTION
    track_lin_std2: float = TRACK_LIN_STD2
    air_time_window: tuple[float, float] = AIR_TIME_WINDOW
    foot_target_height: float = FOOT_TARGET_HEIGHT
    push_dv: float = PUSH_DV
    trunk_com: float = TRUNK_COM
    slew_weight: float = -1.0  # WEIGHTS["action_slew"]


# v3's legs are four times as long: speeds grow with the square root, 2 times, their squared
# kernel 4 times, step times 2 times, lengths up to 4 times.
V3_SCALE = Scale(
    twist_range=(0.8, 0.4, 1.0),
    forward_min_vx=0.3,
    turn_wz=(0.3, 1.0),
    turn_fraction=0.30,  # with 0.15 it turned 0.15 of 0.8 rad/s after 1,700 iterations
    track_lin_std2=0.2,
    air_time_window=(0.1, 0.5),  # from 0.2 s on it only learned to stand (WP8-02)
    foot_target_height=0.06,
    push_dv=0.4,
    trunk_com=0.02,
    slew_weight=-20.0,  # with -1 the knees asked for up to 17 rad/s, the supervisor allows 10
)
V3_MOTORS = biped_v3.MOTOR_SETS["biped_v3"]
V3_ARMS_MOTORS = biped_v3.MOTOR_SETS["biped_v3_arms"]


def arm_swing(reflex: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Arm actions (N, 6) that answer the body's turning and leaning (WP8-04).

    ``reflex`` is 3 x 6 for the left arm's joints: an offset (rad), then the gains on the gyro
    (rad per rad/s) and on gravity x and y (rad). The right arm does the mirror image.
    """
    signals = obs[:, :5]
    left = reflex[:, 0] + signals @ reflex[:, 1:].T
    right = reflex[:, 0] + (signals * [-1.0, 1.0, -1.0, 1.0, -1.0]) @ reflex[:, 1:].T
    out = np.concatenate([left, right * [1.0, -1.0, 1.0]], axis=1) / ACTION_SCALE
    return out.astype(np.float32)


# Uneven floor (WP4-31/32): a periodic patch of square tiles at random heights. MAC-40
# showed that a MuJoCo height field is not a usable floor here: even 10 um high it gave
# the feet sideways contact normals at the prism edges (~3 % of contacts) and 4/16 falls
# where the plane gave 0. Box tiles of equal height act like the plane. The tile heights
# repeat every ROUGH_PERIOD, and an env that walks past half a period is moved back by
# one period (the floor under it is the same), so no episode can reach an edge.
ROUGH_CELL = 0.1  # m, tile side (about one foot length)
ROUGH_PERIOD = 2.0  # m, the tile pattern repeats this often in x and y
ROUGH_MARGIN = 0.3  # m of tiles beyond half a period on each side (a leg's reach)
ROUGH_TILE_HALF_Z = 0.05  # m, half thickness of a tile


def rough_floor_model(
    scene: str | Path, seed: int
) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray]:
    """The scene with a periodic patch of floor tiles above its ``floor`` plane.

    Returns the model, the tile geom ids and each tile's height fraction u in [0, 1]; a
    tile's top sits at ``-h * u`` for a floor height h (set by the env). The plane drops
    to well below the tiles and only catches an env that leaves them. Tiles copy the
    plane's friction and contact bits.
    """
    spec = mujoco.MjSpec.from_file(str(scene))
    floor = spec.geom("floor")
    floor.pos = [0.0, 0.0, -0.5]
    per = round(ROUGH_PERIOD / ROUGH_CELL)
    rng = np.random.default_rng([seed, 31])
    pattern = rng.uniform(0.0, 1.0, (per, per))
    half = ROUGH_PERIOD / 2 + ROUGH_MARGIN
    k = int(np.ceil(half / ROUGH_CELL))
    names, fractions = [], []
    for ix in range(-k, k):
        for iy in range(-k, k):
            cx, cy = (ix + 0.5) * ROUGH_CELL, (iy + 0.5) * ROUGH_CELL
            g = spec.worldbody.add_geom()
            g.name = f"floor_tile_{ix + k}_{iy + k}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [ROUGH_CELL / 2, ROUGH_CELL / 2, ROUGH_TILE_HALF_Z]
            g.pos = [cx, cy, -ROUGH_TILE_HALF_Z]
            g.friction = floor.friction
            g.contype, g.conaffinity = floor.contype, floor.conaffinity
            g.rgba = [0.3, 0.4, 0.5, 1.0]
            names.append(g.name)
            fractions.append(pattern[ix % per, iy % per])
    m = spec.compile()
    ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names])
    return m, ids, np.array(fractions)


@dataclass
class BipedStepResult:
    obs: np.ndarray  # (N, 39) float32 (57 with arms), after auto-reset
    critic_obs: np.ndarray  # (N, 48) float32 (66 with arms), after auto-reset
    reward: np.ndarray  # (N,) float32
    terminated: np.ndarray  # (N,) bool: fell or non-finite
    truncated: np.ndarray  # (N,) bool: reached the time limit
    final_obs: np.ndarray  # (N, 39) before auto-reset
    terms: dict[str, np.ndarray]  # per-term rewards (N,), x weight x dt
    joint_torque: np.ndarray  # (N, 10) |actuator force| (N*m) at the end of the step
    slew_limited: np.ndarray  # (N,) bool: the slew limit cut a target step this step


@dataclass
class BipedVelocityEnv:
    scene: str | Path = DEFAULT_SCENE
    num_envs: int = 1
    seed: int = 0
    first_env: int = 0
    episode_s: float = EPISODE_S
    noise: bool = True
    # One-period-old joint velocities in the actor observation (as in Microduck).
    # None follows ``noise`` (the training behaviour). WP4-37 / MAC-45: the runtime fed
    # current ones and every policy yawed; it now feeds the lagged ones like training,
    # so ``noise=False, joint_vel_lag=True`` is the runtime's observation.
    joint_vel_lag: bool | None = None
    common_step: int = 0
    dr: bool = False
    target_slew: float | None = TARGET_SLEW
    action_delay: int = 0
    # DR ablation knobs (WP4-18): extra DR delay range and foot friction range.
    dr_delay_max: int = DR_ACTION_DELAY_MAX
    dr_foot_friction: tuple[float, float] = FOOT_FRICTION
    # Yaw-rate part of the angular tracking kernel (WP4-22). Roll/pitch rates keep
    # TRACK_ANG_STD2; the default reproduces the MAC-14 reward exactly.
    track_yaw_std2: float = TRACK_ANG_STD2
    # Actuator force limit override (N*m, WP4-26). None keeps the model's forcerange
    # (the XL330-class 0.52); MAC-35 saw hip roll/pitch and knee sit on that clip.
    torque_limit: float | None = None
    # DC-motor torque-speed curve (WP4-28): with a no-load speed w0 (rad/s) the force a
    # joint can push along its motion falls linearly from the stall (force) limit at
    # rest to 0 at w0; braking against the motion keeps the full limit. None = ideal.
    motor_no_load_speed: float | None = None
    # Uneven floor (WP4-31): peak-to-peak height in m of a patch of random-height tiles
    # (see ROUGH_*; 0 = the committed flat plane). Every tile top lies in [-h, 0], so
    # the reset pose never starts inside the ground.
    rough_floor: float = 0.0
    # Terrain curriculum (WP4-32): env steps over which the tiles' height ramps
    # linearly from 0 to ``rough_floor``, counted from this env's construction (so a
    # fine-tune that resumes a late ``common_step`` still starts flat). 0 = no ramp.
    rough_floor_ramp: int = 0
    # Seed of the tile heights (None = ``seed``). Training uses another floor than the
    # evaluation's, so a score is not on the floor the policy learned.
    rough_floor_seed: int | None = None
    # WP4-33: share of episodes (drawn per env at each reset) that run on flat tiles
    # inside a rough_floor env, so terrain training keeps seeing the flat floor.
    rough_floor_flat_fraction: float = 0.0
    # G4.5: "measured" joint angles/speeds (bus servos) or "commanded" targets (PWM
    # servos without feedback); see the module docstring.
    joint_feedback: str = "measured"
    # WP4-41: per-joint servo offset, deadband and stiffness draws (see the docstring).
    servo_dr: bool = False
    # WP5-16: joint torque above this (N*m) is penalised ("torque_over", squared
    # excess), so a fine-tune can buy margin under the sizing bar; None = off.
    torque_soft: float | None = None
    # WP5-17: per-reset supply sag. A hobby-servo build feeds all ten servos from one
    # UBEC / LiPo; under load the voltage drops and stall torque and no-load speed drop
    # with it (both scaled by one draw from SUPPLY_SCALE per env and reset).
    supply_dr: bool = False
    # WP8-02: sizes of another body, and one torque-speed curve per joint (actuator order)
    # instead of one straight line for all.
    scale: Scale = field(default_factory=Scale)
    motors: Sequence[biped_v3.Motor] | None = None
    # Physics steps per PHYSICS_DT. Walking comes out the same at 5, 2.5 and 1 ms; a flip
    # does not (WP8-03).
    substeps: int = 1
    # WP8-04: keep the arms in their stand pose whatever the action says, to tell what moving
    # them is worth from what their weight costs.
    hold_arms: bool = False
    arm_tolerance: float = 1.0  # times ARM_POSE_STD
    # A swing of the arms that the policy's own arm actions are added to: see arm_swing().
    arm_reflex: np.ndarray | None = None
    act_dim: int = field(init=False)
    model: mujoco.MjModel = field(init=False, repr=False)
    datas: list[mujoco.MjData] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        n = self.num_envs
        if n < 1:
            raise ValueError("num_envs must be at least 1")
        if self.action_delay < 0 or self.dr_delay_max < 0:
            raise ValueError("action_delay and dr_delay_max must be >= 0")
        if self.track_yaw_std2 <= 0:
            raise ValueError("track_yaw_std2 must be > 0")
        if self.rough_floor < 0 or self.rough_floor_ramp < 0:
            raise ValueError("rough_floor and rough_floor_ramp must be >= 0")
        if not 0.0 <= self.rough_floor_flat_fraction <= 1.0:
            raise ValueError("rough_floor_flat_fraction must be in [0, 1]")
        if self.joint_feedback not in JOINT_FEEDBACK:
            raise ValueError(f"joint_feedback must be one of {JOINT_FEEDBACK}")
        field_seed = self.seed if self.rough_floor_seed is None else self.rough_floor_seed
        self.tile_geoms = np.zeros(0, dtype=int)
        self._tile_fraction = np.zeros(0)
        if self.rough_floor > 0:
            m, self.tile_geoms, self._tile_fraction = rough_floor_model(self.scene, field_seed)
        else:
            m = mujoco.MjModel.from_xml_path(str(self.scene))
        if abs(m.opt.timestep - PHYSICS_DT) > 1e-12:
            raise ValueError(f"model timestep must be {PHYSICS_DT}")
        if self.substeps < 1:
            raise ValueError("substeps must be >= 1")
        m.opt.timestep = PHYSICS_DT / self.substeps
        if m.nu not in (ACT_DIM, ACT_DIM + len(ARM_NAMES)):
            raise ValueError(f"model must have {ACT_DIM} actuators, or arms as well; has {m.nu}")
        nu = self.act_dim = int(m.nu)
        if self.hold_arms and nu == ACT_DIM:
            raise ValueError("hold_arms: this body has no arms")
        if self.arm_reflex is not None and nu == ACT_DIM:
            raise ValueError("arm_reflex: this body has no arms")
        arms = nu > ACT_DIM
        self._noise_half_width = np.repeat(NOISE_WIDTHS, [3, 3, nu, nu])
        self._pose_std_standing, self._pose_std_walking = POSE_STD_STANDING, POSE_STD_WALKING
        self._rate_share = np.ones(nu, dtype=np.float32)
        self._slew_share = np.ones(nu, dtype=np.float32)
        if arms:
            self._rate_share[ACT_DIM:] = ARM_ACTION_RATE
            self._slew_share[ACT_DIM:] = ARM_SLEW
            arm_std = self.arm_tolerance * ARM_POSE_STD
            self._pose_std_standing = np.r_[POSE_STD_STANDING, arm_std]
            self._pose_std_walking = np.r_[POSE_STD_WALKING, arm_std]
        if self.torque_limit is not None:
            if self.torque_limit <= 0:
                raise ValueError("torque_limit must be > 0")
            m.actuator_forcerange[:] = [-self.torque_limit, self.torque_limit]
            m.actuator_forcelimited[:] = 1
        if self.motor_no_load_speed is not None and self.motor_no_load_speed <= 0:
            raise ValueError("motor_no_load_speed must be > 0")
        if self.motors is not None:
            if len(self.motors) != nu or self.motor_no_load_speed or self.torque_limit:
                raise ValueError(f"motors: {nu} of them, and no other motor limits")
            self._limits = biped_v3.MotorLimits(self.motors)
        self.model = m
        self.stall_torque = m.actuator_forcerange[:, 1].copy()
        self._kp0 = m.actuator_gainprm[:, 0].copy()
        self.servo_offset = np.zeros((n, self.act_dim))
        self.servo_deadband = np.zeros((n, self.act_dim))
        self.servo_kp_scale = np.ones((n, self.act_dim))
        self.servo_held = np.zeros((n, self.act_dim))
        self.supply_scale = np.ones(n)
        self._supply_rngs = [
            np.random.default_rng([self.seed, self.first_env + i, 6]) for i in range(n)
        ]
        self._supply_k = 1.0
        self._servo_rngs = [
            np.random.default_rng([self.seed, self.first_env + i, 5]) for i in range(n)
        ]
        self.actuator_dof = m.jnt_dofadr[m.actuator_trnid[:, 0]].astype(int)
        self._ids(m)
        self._steps_taken = 0
        self._floor_applied = -1.0
        self.flat_env = np.zeros(n, dtype=bool)
        self._floor_rngs = [
            np.random.default_rng([self.seed, self.first_env + i, 3]) for i in range(n)
        ]
        self._set_floor_height()
        self.datas = [mujoco.MjData(m) for _ in range(n)]
        self.max_episode_steps = round(self.episode_s / STEP_DT)
        self._rngs = [np.random.default_rng([self.seed, self.first_env + i]) for i in range(n)]
        if self.dr:
            self._init_dr()
        z = np.zeros
        self.episode_steps = z(n, dtype=np.int64)
        self.last_action = z((n, self.act_dim), dtype=np.float32)
        self.last_target = np.tile(self.default_pose, (n, 1))
        self.target_rate = z((n, self.act_dim))  # (target - previous target) / STEP_DT
        max_delay = self.action_delay + (self.dr_delay_max if self.dr else 0)
        # history[k] = the action produced k periods ago (0 = this period).
        self.action_history = z((max_delay + 1, n, self.act_dim), dtype=np.float32)
        self.delay = np.full(n, self.action_delay, dtype=np.int64)
        self._delay_rngs = [
            np.random.default_rng([self.seed, self.first_env + i, 2]) for i in range(n)
        ]
        self.twist = z((n, 3))
        self.twist_left = z(n)
        self._frozen: np.ndarray | None = None
        self.lag = z((n, 2), dtype=bool)
        self.lag_left = z(n, dtype=np.int64)
        self.prev_gyro = z((n, 3))
        self.prev_gravity = z((n, 3))
        self.prev_joint_vel = z((n, self.act_dim))
        self.air_time = z((n, 2))
        self.contact = z((n, 2), dtype=bool)
        self._obs = z((n, OBS_DIM + 3 * (nu - ACT_DIM)), dtype=np.float32)
        self._critic = z((n, CRITIC_DIM + 3 * (nu - ACT_DIM)), dtype=np.float32)
        for i in range(n):
            self._reset_env(i)
        self._observe_into(np.arange(n))

    @property
    def floor_height(self) -> float:
        """Peak-to-peak height of the tiles now (m); 0 on the flat floor."""
        if self.rough_floor <= 0:
            return 0.0
        if self.rough_floor_ramp <= 0:
            return self.rough_floor
        return self.rough_floor * min(1.0, self._steps_taken / self.rough_floor_ramp)

    def _set_floor_height(self, flat: bool = False) -> None:
        """Raise the tiles to the current floor height (or lay them flat); the model is
        shared, so this runs before each env's step and only writes on a change."""
        if self.rough_floor <= 0:
            return
        h = 0.0 if flat else self.floor_height
        if h == self._floor_applied:
            return
        top = -h * self._tile_fraction
        self.model.geom_pos[self.tile_geoms, 2] = top - ROUGH_TILE_HALF_Z
        self._floor_applied = h

    def _wrap_xy(self, d: mujoco.MjData) -> None:
        """Move an env back by whole periods once it is past half a period (same floor)."""
        xy = d.qpos[0:2]
        if np.abs(xy).max() > ROUGH_PERIOD / 2:
            xy -= ROUGH_PERIOD * np.round(xy / ROUGH_PERIOD)

    def _ids(self, m: mujoco.MjModel) -> None:
        def get(kind: mujoco.mjtObj, name: str) -> int:
            i = mujoco.mj_name2id(m, kind, name)
            if i < 0:
                raise ValueError(f"model lacks {name!r}")
            return int(i)

        B, G, S = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_SITE
        joints = m.actuator_trnid[:, 0]
        names = [m.joint(int(j)).name for j in joints]
        wanted = [*JOINT_INDEX, *ARM_NAMES][: self.act_dim]
        if names != wanted:
            raise ValueError(f"actuator order {names} differs from {wanted}")
        self.qpos_idx = m.jnt_qposadr[joints].astype(int)
        self.qvel_idx = m.jnt_dofadr[joints].astype(int)
        lo, hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * SOFT_LIMIT_FACTOR
        self.soft_lo, self.soft_hi = mid - half, mid + half
        key = get(mujoco.mjtObj.mjOBJ_KEY, "STAND")
        self.stand_qpos = m.key_qpos[key].copy()
        self.default_pose = self.stand_qpos[self.qpos_idx].copy()
        self.stand_height = float(self.stand_qpos[2])
        self.trunk_id = get(B, "trunk")
        self.site_ids = [get(S, f"{s}_foot") for s in biped.SIDES]
        self.foot_geoms = np.array([get(G, f"{s}_foot") for s in biped.SIDES])
        self.floor_geom = get(G, "floor")
        self.floor_geoms = np.concatenate([[self.floor_geom], self.tile_geoms]).astype(int)
        self.gyro_adr = int(m.sensor_adr[get(mujoco.mjtObj.mjOBJ_SENSOR, "gyro")])
        self.hinge_dofs = np.flatnonzero(m.jnt_type[m.dof_jntid] != mujoco.mjtJoint.mjJNT_FREE)

    # ----- domain randomization -------------------------------------------------

    def _init_dr(self) -> None:
        m, n = self.model, self.num_envs
        self._dr_rngs = [
            np.random.default_rng([self.seed, self.first_env + i, 1]) for i in range(n)
        ]
        t = self.trunk_id
        self._default_ipos = m.body_ipos[t].copy()
        self._default_mass = float(m.body_mass[t])
        self._default_inertia = m.body_inertia[t].copy()
        self._default_armature = m.dof_armature[self.hinge_dofs].copy()
        self.foot_friction = np.zeros(n)
        self.encoder_bias = np.zeros((n, self.act_dim))
        self.mass_scale = np.zeros(n)
        self.imu_rot = np.zeros((n, 3, 3))
        self.trunk_com = np.zeros((n, 3))
        self.armature_scale = np.ones((n, len(self.hinge_dofs)))
        self.push_left = np.zeros(n)
        for i, rng in enumerate(self._dr_rngs):
            self.foot_friction[i] = rng.uniform(*self.dr_foot_friction)
            self.encoder_bias[i] = rng.uniform(-ENCODER_BIAS, ENCODER_BIAS, self.act_dim)
            self.mass_scale[i] = rng.uniform(*MASS_SCALE)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-8
            self.imu_rot[i] = axis_angle_matrix(
                axis, rng.uniform(0.0, math.radians(IMU_MAX_ANGLE_DEG))
            )

    def _sample_dr_reset(self, i: int) -> None:
        rng = self._dr_rngs[i]
        self.trunk_com[i] = rng.uniform(-self.scale.trunk_com, self.scale.trunk_com, 3)
        self.armature_scale[i] = rng.uniform(*ARMATURE_SCALE, len(self.hinge_dofs))
        self.push_left[i] = rng.uniform(*PUSH_INTERVAL_S)

    def _apply_physics(self, i: int) -> None:
        if not self.dr:
            return
        m, t = self.model, self.trunk_id
        m.geom_friction[self.foot_geoms, 0] = self.foot_friction[i]
        m.body_ipos[t] = self._default_ipos + self.trunk_com[i]
        m.body_mass[t] = self._default_mass * self.mass_scale[i]
        m.body_inertia[t] = self._default_inertia * self.mass_scale[i]
        m.dof_armature[self.hinge_dofs] = self._default_armature * self.armature_scale[i]

    def _sample_servo(self, i: int) -> None:
        rng = self._servo_rngs[i]
        self.servo_offset[i] = rng.uniform(-SERVO_OFFSET, SERVO_OFFSET, self.act_dim)
        self.servo_deadband[i] = rng.uniform(*SERVO_DEADBAND, self.act_dim)
        self.servo_kp_scale[i] = rng.uniform(*SERVO_KP_SCALE, self.act_dim)

    def _servo_ctrl(self, i: int, target: np.ndarray) -> np.ndarray:
        """What env ``i``'s servos hold for this target (offset, deadband), and their gain."""
        if not self.servo_dr:
            return target
        kp = self._kp0 * self.servo_kp_scale[i]
        self.model.actuator_gainprm[:, 0] = kp
        self.model.actuator_biasprm[:, 1] = -kp
        want = target + self.servo_offset[i]
        moved = np.abs(want - self.servo_held[i]) > self.servo_deadband[i]
        self.servo_held[i] = np.where(moved, want, self.servo_held[i])
        held: np.ndarray = self.servo_held[i].copy()
        return held

    def _push(self) -> None:
        self.push_left -= STEP_DT
        for i in np.flatnonzero(self.push_left < 1e-6):
            rng = self._dr_rngs[int(i)]
            self.datas[int(i)].qvel[0:2] += rng.uniform(-self.scale.push_dv, self.scale.push_dv, 2)
            self.push_left[i] = rng.uniform(*PUSH_INTERVAL_S)

    # ----- commands -------------------------------------------------------------

    @property
    def obs(self) -> np.ndarray:
        return self._obs.copy()

    @property
    def critic_obs(self) -> np.ndarray:
        return self._critic.copy()

    def _sample_twist(self, i: int) -> None:
        rng = self._rngs[i]
        most = np.array(self.scale.twist_range)
        twist = rng.uniform(-most, most)
        r = rng.uniform()
        if r < FORWARD_FRACTION:
            twist = np.array([max(abs(twist[0]), self.scale.forward_min_vx), 0.0, 0.0])
        elif r < FORWARD_FRACTION + self.scale.turn_fraction:
            twist = np.array([0.0, 0.0, rng.choice([-1.0, 1.0]) * rng.uniform(*self.scale.turn_wz)])
        if rng.uniform() < STANDING_FRACTION:
            twist[:] = 0.0
        self.twist[i] = twist
        self.twist_left[i] = rng.uniform(*TWIST_RESAMPLE_S)

    def _sample_lag(self, i: int) -> None:
        self.lag[i] = self._rngs[i].integers(0, 2, 2).astype(bool) if self.noise else False
        self.lag_left[i] = LAG_RESAMPLE_STEPS

    def freeze_commands(self, twist: np.ndarray) -> None:
        """Hold a fixed (vx, vy, wz) command for evaluation, also after resets."""
        self._frozen = np.asarray(twist, dtype=float).reshape(3)
        self.twist[:] = self._frozen
        self.twist_left[:] = np.inf
        self._observe_into(np.arange(self.num_envs))

    def _update_commands(self) -> None:
        self.twist_left -= STEP_DT
        for i in np.flatnonzero(self.twist_left <= 0.0):
            self._sample_twist(int(i))
        self.lag_left -= 1
        for i in np.flatnonzero(self.lag_left <= 0):
            self._sample_lag(int(i))

    # ----- reset ----------------------------------------------------------------

    def _reset_env(self, i: int) -> None:
        m, d, rng = self.model, self.datas[i], self._rngs[i]
        if self.dr:
            self._sample_dr_reset(i)
            self._apply_physics(i)
        if self.rough_floor > 0:
            frac = self.rough_floor_flat_fraction
            self.flat_env[i] = frac > 0 and self._floor_rngs[i].uniform() < frac
            self._set_floor_height(bool(self.flat_env[i]))
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.stand_qpos
        x, y = rng.uniform(-RESET_XY, RESET_XY, 2)
        yaw = rng.uniform(-math.pi, math.pi)
        d.qpos[0:3] = [x, y, self.stand_height + rng.uniform(*RESET_Z_LIFT)]
        d.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        d.qpos[self.qpos_idx] += rng.uniform(-RESET_JOINT_NOISE, RESET_JOINT_NOISE, self.act_dim)
        d.qvel[:] = 0.0
        if self.servo_dr:
            self._sample_servo(i)
            self.servo_held[i] = self.default_pose + self.servo_offset[i]
        if self.supply_dr:
            self.supply_scale[i] = self._supply_rngs[i].uniform(*SUPPLY_SCALE)
        d.ctrl[:] = self._servo_ctrl(i, self.default_pose)
        mujoco.mj_forward(m, d)
        self.episode_steps[i] = 0
        self.last_action[i] = 0.0
        self.last_target[i] = self.default_pose
        self.target_rate[i] = 0.0
        self.action_history[:, i] = 0.0
        self.delay[i] = self.action_delay
        if self.dr:
            hi = min(self.dr_delay_max, stage_value(DR_DELAY_STAGES, self.common_step))
            self.delay[i] += int(self._delay_rngs[i].integers(0, hi + 1))
        self.air_time[i] = 0.0
        if self._frozen is None:
            self._sample_twist(i)
        else:
            self.twist[i] = self._frozen
            self.twist_left[i] = np.inf
        self._sample_lag(i)
        quat = d.xquat[self.trunk_id][None]
        self.prev_gyro[i] = d.sensordata[self.gyro_adr : self.gyro_adr + 3]
        self.prev_gravity[i] = rotate_inverse(quat, np.array([[0.0, 0.0, -1.0]]))[0]
        self.prev_joint_vel[i] = d.qvel[self.qvel_idx]
        self.contact[i] = self._contacts(d)[0]

    # ----- state ----------------------------------------------------------------

    def _contacts(self, d: mujoco.MjData) -> tuple[np.ndarray, bool]:
        """Feet touching the floor, and whether the two feet touch each other."""
        geom = d.contact.geom[: d.ncon]
        floor = np.isin(geom, self.floor_geoms).any(axis=1)
        on = [(geom == g).any(axis=1) for g in self.foot_geoms]
        feet = np.array([bool((floor & f).any()) for f in on])
        return feet, bool((on[0] & on[1]).any())

    def _state(self) -> dict[str, np.ndarray]:
        ds, m = self.datas, self.model
        quat = np.array([d.xquat[self.trunk_id] for d in ds])
        root_vel = np.array([d.qvel[0:6] for d in ds])
        feet_vel = np.zeros((len(ds), 2, 6))
        for k, d in enumerate(ds):
            for f, sid in enumerate(self.site_ids):
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sid, feet_vel[k, f], 0)
        contacts = [self._contacts(d) for d in ds]
        down = np.broadcast_to([0.0, 0.0, -1.0], (len(ds), 3))
        g = self.gyro_adr
        return {
            "gyro": np.array([d.sensordata[g : g + 3] for d in ds]),
            "gravity": rotate_inverse(quat, down),
            "joint_pos": np.array([d.qpos[self.qpos_idx] for d in ds]),
            "joint_vel": np.array([d.qvel[self.qvel_idx] for d in ds]),
            "lin_vel_b": rotate_inverse(quat, root_vel[:, 0:3]),
            "ang_vel_b": root_vel[:, 3:6],
            "ang_vel_w": rotate(quat, root_vel[:, 3:6]),
            "height": np.array([d.qpos[2] for d in ds]),
            "foot_height": np.array([[d.site_xpos[s][2] for s in self.site_ids] for d in ds]),
            "foot_vel_xy": feet_vel[:, :, 3:5],
            "contact": np.array([c[0] for c in contacts]),
            "feet_touch": np.array([c[1] for c in contacts], dtype=float),
            "torque": np.abs(np.array([d.actuator_force for d in ds])),
            "finite": np.array(
                [bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) for d in ds]
            ),
        }

    def _observe_into(self, envs: np.ndarray, s: dict[str, np.ndarray] | None = None) -> None:
        if s is None:
            s = {k: v[envs] for k, v in self._state().items()}
        cmd = self.twist[envs]
        joint_rel = s["joint_pos"] - self.default_pose
        clean = [s["gyro"], s["gravity"], joint_rel, s["joint_vel"], self.last_action[envs], cmd]
        gyro = np.where(self.lag[envs, 0:1], self.prev_gyro[envs], s["gyro"])
        gravity = np.where(self.lag[envs, 1:2], self.prev_gravity[envs], s["gravity"])
        lagged = self.noise if self.joint_vel_lag is None else self.joint_vel_lag
        joint_vel = self.prev_joint_vel[envs] if lagged else s["joint_vel"]
        actor_joint = joint_rel
        commanded = self.joint_feedback == "commanded"
        if commanded:
            actor_joint = self.last_target[envs] - self.default_pose
            joint_vel = self.target_rate[envs]
        if self.dr:
            gyro = np.einsum("nij,nj->ni", self.imu_rot[envs], gyro)
            gravity = np.einsum("nij,nj->ni", self.imu_rot[envs], gravity)
            if not commanded:
                actor_joint = joint_rel + self.encoder_bias[envs]
        actor = np.concatenate(
            [gyro, gravity, actor_joint, joint_vel, self.last_action[envs], cmd], axis=1
        )
        if self.noise:
            half = self._noise_half_width
            actor[:, : half.size] += np.stack([self._rngs[i].uniform(-half, half) for i in envs])
        extra = [s["lin_vel_b"], s["foot_height"], self.air_time[envs], s["contact"].astype(float)]
        self._obs[envs] = actor.astype(np.float32)
        self._critic[envs] = np.concatenate(clean + extra, axis=1).astype(np.float32)
        self.prev_gyro[envs] = s["gyro"]
        self.prev_gravity[envs] = s["gravity"]
        self.prev_joint_vel[envs] = s["joint_vel"]

    # ----- step -----------------------------------------------------------------

    def _rewards(
        self, s: dict[str, np.ndarray], actions: np.ndarray, cut: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Weighted reward terms; ``cut`` is the target step removed by the slew limit."""
        if cut is None:
            cut = np.zeros_like(actions)
        twist = self.twist
        active = np.linalg.norm(twist[:, :2], axis=1) + np.abs(twist[:, 2]) > COMMAND_THRESHOLD
        lin, ang = s["lin_vel_b"], s["ang_vel_b"]
        lin_err = np.sum(np.square(twist[:, :2] - lin[:, :2]), axis=1) + np.square(lin[:, 2])
        yaw_err = np.square(twist[:, 2] - ang[:, 2])
        tilt_rate = np.sum(np.square(ang[:, :2]), axis=1)
        q = s["joint_pos"]
        std = np.where(active[:, None], self._pose_std_walking, self._pose_std_standing)
        out = np.clip(self.soft_lo - q, 0, None) + np.clip(q - self.soft_hi, 0, None)
        shortest, longest = self.scale.air_time_window
        air = (self.air_time > shortest) & (self.air_time < longest)
        foot_speed = np.linalg.norm(s["foot_vel_xy"], axis=2)
        clearance = s["foot_height"] - s["foot_height"].min(axis=1, keepdims=True)
        values = {
            "track_linear_velocity": np.exp(-lin_err / self.scale.track_lin_std2),
            "track_angular_velocity": np.exp(
                -yaw_err / self.track_yaw_std2 - tilt_rate / TRACK_ANG_STD2
            ),
            "upright": np.exp(-np.sum(np.square(s["gravity"][:, :2]), axis=1) / UPRIGHT_STD2),
            "pose": np.exp(-np.mean(np.square(q - self.default_pose) / np.square(std), axis=1)),
            "body_ang_vel": np.sum(np.square(s["ang_vel_w"][:, :2]), axis=1),
            "dof_pos_limits": np.sum(out, axis=1),
            "action_rate_l2": np.sum(
                self._rate_share * np.square(actions - self.last_action), axis=1
            ),
            # Single-support time only: both feet in the air is not a step.
            "air_time": np.sum(air, axis=1) * s["contact"].any(axis=1) * active,
            "foot_clearance": np.sum(
                np.abs(clearance - self.scale.foot_target_height) * foot_speed, axis=1
            )
            * active,
            "foot_slip": np.sum(np.square(foot_speed) * s["contact"], axis=1),
            "feet_collision": s["feet_touch"],
            "action_slew": np.sum(self._slew_share * np.square(cut), axis=1),
        }
        if self.torque_soft is not None:
            excess = np.clip(s["torque"] - self.torque_soft, 0.0, None)
            values["torque_over"] = np.sum(np.square(excess), axis=1)
        weights = dict(WEIGHTS)
        weights["action_rate_l2"] = stage_value(ACTION_RATE_STAGES, self.common_step)
        weights["action_slew"] = self.scale.slew_weight
        return {k: (weights[k] * v * STEP_DT).astype(np.float32) for k, v in values.items()}

    def _apply_supply(self, i: int) -> None:
        """Env ``i``'s supply scale on stall torque (and, via _motor_limits, speed)."""
        if not self.supply_dr:
            return
        self._supply_k = float(self.supply_scale[i])
        stall = self.stall_torque * self._supply_k
        self.model.actuator_forcerange[:, 0] = -stall
        self.model.actuator_forcerange[:, 1] = stall

    def _motor_limits(self, d: mujoco.MjData) -> None:
        """Set this physics step's force range from the joint speeds (WP4-28)."""
        k = self._supply_k if self.supply_dr else 1.0
        if self.motors is not None:
            lo, hi = self._limits.force_range(d.qvel[self.actuator_dof], k)
            self.model.actuator_forcerange[:, 0] = lo
            self.model.actuator_forcerange[:, 1] = hi
            return
        assert self.motor_no_load_speed is not None
        lo, hi = actuators.motor_force_range(
            self.stall_torque * k, d.qvel[self.actuator_dof], self.motor_no_load_speed * k
        )
        self.model.actuator_forcerange[:, 0] = lo
        self.model.actuator_forcerange[:, 1] = hi

    # What another task on the same body changes (biped_flip_env.py).

    def _base_targets(self) -> np.ndarray:
        """Joint targets of a zero action."""
        pose: np.ndarray = self.default_pose
        return pose

    def _advance(self, s: dict[str, np.ndarray]) -> None:
        """Called once per step with the new state, before the rewards."""

    def _fallen(self, s: dict[str, np.ndarray]) -> np.ndarray:
        tilted = s["gravity"][:, 2] > -math.cos(math.radians(FALL_TILT_DEG))
        low = s["height"] < FALL_HEIGHT_FRACTION * self.stand_height
        fallen: np.ndarray = tilted | low
        return fallen

    def step(self, actions: np.ndarray) -> BipedStepResult:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, self.act_dim):
            raise ValueError(f"actions must have shape {(self.num_envs, self.act_dim)}")
        if not np.all(np.isfinite(actions)):
            raise ValueError("actions must be finite")
        if self.hold_arms:
            actions = actions.copy()
            actions[:, ACT_DIM:] = 0.0
        elif self.arm_reflex is not None:
            # From here on, last_action included, as if the policy had asked for the sum.
            actions = actions.copy()
            actions[:, ACT_DIM:] += arm_swing(self.arm_reflex, self._obs)
        applied = actions
        if len(self.action_history) > 1:
            self.action_history = np.roll(self.action_history, 1, axis=0)
            self.action_history[0] = actions
            applied = self.action_history[self.delay, np.arange(self.num_envs)]
        wanted = self._base_targets() + ACTION_SCALE * applied
        targets = wanted
        if self.target_slew is not None:
            step = np.clip(wanted - self.last_target, -self.target_slew, self.target_slew)
            targets = self.last_target + step
        cut = wanted - targets
        slew_limited = np.any(np.abs(cut) > 1e-9, axis=1)
        self.target_rate = (targets - self.last_target) / STEP_DT
        self.last_target = targets
        for i, d in enumerate(self.datas):
            self._apply_physics(i)
            if self.rough_floor > 0:
                self._set_floor_height(bool(self.flat_env[i]))
                self._wrap_xy(d)
            d.ctrl[:] = self._servo_ctrl(i, targets[i])
            self._apply_supply(i)
            if self.motor_no_load_speed is None and self.motors is None:
                mujoco.mj_step(self.model, d, nstep=DECIMATION * self.substeps)
            else:
                for _ in range(DECIMATION * self.substeps):
                    self._motor_limits(d)
                    mujoco.mj_step(self.model, d)
        self.episode_steps += 1
        self.common_step += 1
        self._steps_taken += 1
        s = self._state()
        finite = s["finite"]
        for value in s.values():
            if value.dtype.kind == "f":
                value[~finite] = 0.0
        contact = s["contact"]
        self.air_time = np.where(contact, 0.0, self.air_time + STEP_DT)
        self._advance(s)
        terms = self._rewards(s, actions, cut)
        self.contact = contact

        terminated = ~finite | self._fallen(s)
        truncated = ~terminated & (self.episode_steps >= self.max_episode_steps)
        reward = np.sum(np.stack(list(terms.values())), axis=0).astype(np.float32)
        reward[~finite] = 0.0
        self.last_action[:] = actions
        torque = s["torque"].astype(np.float32)

        self._update_commands()
        envs = np.arange(self.num_envs)
        self._observe_into(envs, s)
        final_obs = self._obs.copy()
        done = np.flatnonzero(terminated | truncated)
        for j in done:
            self._reset_env(int(j))
        if done.size:
            self._observe_into(done)
        if self.dr:
            self._push()
        return BipedStepResult(
            self.obs,
            self.critic_obs,
            reward,
            terminated,
            truncated,
            final_obs,
            terms,
            torque,
            slew_limited,
        )
