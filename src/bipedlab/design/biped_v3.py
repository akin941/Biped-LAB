# ruff: noqa: E501  (MJCF template lines)
"""WP8-01: v3, a robot of real size (about 1.1 m) for the simulator.

Joints, names, axes and order are those of v1 (``bipedlab.design.biped``): hip yaw, hip roll, hip
pitch, knee, ankle pitch per leg. So the training environment, the runtime, its safety supervisor
and the policy format carry over; only the numbers change. Unlike v1 every joint has its own motor.

Motors are products with a published price. Their masses, torques and speeds are the maker's; the
**reflected inertia is an estimate** (not published), and so are the masses of the structure.
Original primitive geometry only (ADR-0004)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bipedlab.design.biped import LEG_JOINTS, SIDES, crouch_pose

RPM = 2 * math.pi / 60


@dataclass(frozen=True)
class Motor:
    """One joint module at 48 V. ``size``: diameter and thickness, m."""

    name: str
    mass: float  # kg
    rated_torque: float  # N*m, continuous
    peak_torque: float  # N*m
    no_load_speed: float  # rad/s
    size: tuple[float, float]
    price_usd: float  # single unit, before shipping and import tax
    armature: float  # kg*m^2 at the output, estimated
    # Most torque at a speed, (rpm, N*m), from the maker's manual; flat below the first point.
    # Empty = not published: a straight line from the peak at rest to the no-load speed.
    curve: tuple[tuple[float, float], ...] = ()

    def available(self, speed: Any) -> Any:
        """Most torque along the motion at ``speed`` (rad/s)."""
        w = np.abs(speed)
        if not self.curve:
            return self.peak_torque * np.clip(1 - w / self.no_load_speed, 0, 1)
        rpm, torque = zip(*self.curve, strict=True)
        x = [*(r * RPM for r in rpm), self.no_load_speed]
        return np.interp(w, x, [*torque, 0.0])


# https://github.com/RobStride/Product_Information (table of 2026-07-13); prices: seeedstudio.com,
# read 2026-12-23. RS04 is rated 40 N*m only on a large heat sink; 35 is used here.
# Curves: the maker's manuals at 48 V, digitised by actuatorlist.com/benchmarks (2026-12-20); not
# measured by anybody independent.
RS02 = Motor("RobStride 02", 0.380, 6, 17, 410 * RPM, (0.0785, 0.0455), 145, 0.0042)
RS03 = Motor("RobStride 03", 0.900, 20, 60, 195 * RPM, (0.106, 0.056), 225, 0.02, (
    (120, 60), (135, 54.5), (150, 47.3), (165, 38.7), (180, 28.4), (186, 21.8), (188, 10)))  # fmt: skip
RS04 = Motor("RobStride 04", 1.420, 35, 120, 200 * RPM, (0.120, 0.056), 255, 0.04, (
    (95, 120), (110, 109), (130, 95), (150, 78), (170, 52.5), (180, 45), (186, 35.5), (190, 11)))  # fmt: skip
RS06 = Motor("RobStride 06", 0.621, 11, 36, 480 * RPM, (0.088, 0.049), 210, 0.012)
MOTORS = {"RS02": RS02, "RS03": RS03, "RS04": RS04, "RS06": RS06}


@dataclass(frozen=True)
class V3Params:
    name: str = "biped_v3"
    motors: Mapping[str, Motor] = field(
        default_factory=lambda: {
            "hip_yaw": RS03,
            "hip_roll": RS04,  # an RS03 ran at 81-97 % of its continuous torque when walking
            "hip_pitch": RS04,
            "knee": RS04,
            "ankle_pitch": RS03,
        }
    )
    # Trunk: frame, computer, wiring in a 45 cm body with a light head.
    trunk_size: tuple[float, float, float] = (0.16, 0.24, 0.36)
    trunk_mass: float = 2.8
    electronics_mass: float = 0.8  # computer, CAN adapters, IMU, regulator, emergency stop
    battery_mass: float = 2.2  # 13S, about 48 V x 8 Ah
    head_mass: float = 0.4
    head_radius: float = 0.07
    # Legs, m.
    hip_spacing: float = 0.20
    trunk_to_hip: float = 0.19  # trunk centre down to the hip-yaw axis
    yaw_to_roll: float = 0.06
    roll_to_pitch: float = 0.05
    thigh: float = 0.26
    shin: float = 0.26
    ankle_height: float = 0.06
    ankle_motor_up: float = 0.135  # the ankle motor sits this far above the ankle and pulls a rod
    # Machined aluminium parts; between a light guess and the heavier open design JX1 (1.23 m).
    yaw_bracket_mass: float = 0.60
    roll_bracket_mass: float = 0.40
    thigh_mass: float = 0.80
    shin_mass: float = 0.70
    foot_mass: float = 0.40
    foot_size: tuple[float, float, float] = (0.20, 0.09, 0.02)
    foot_forward: float = 0.03
    foot_friction: float = 1.0
    link_width: float = 0.06
    ranges: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "hip_yaw": (-0.7, 0.7),
            "hip_roll": (-0.18, 0.5),  # inwards only until the legs would touch
            "hip_pitch": (-2.3, 1.2),
            "knee": (-0.05, 2.5),
            "ankle_pitch": (-1.1, 0.9),
        }
    )
    stand_knee: float = 0.5
    # Position-loop gains as for robots of this size: a natural frequency of a few Hz at the joint.
    stiffness: Mapping[str, float] = field(
        default_factory=lambda: {
            "hip_yaw": 100.0,
            "hip_roll": 150.0,
            "hip_pitch": 200.0,
            "knee": 200.0,
            "ankle_pitch": 120.0,  # both ankles must beat gravity: m g h is about 160 N*m/rad
        }
    )
    damping_per_stiffness: float = 0.03  # s
    timestep: float = 0.005  # the training environment's


V3 = V3Params()


def stand_height(p: V3Params = V3, knee: float | None = None) -> float:
    """Height of the trunk centre above the floor in the crouch pose."""
    k = p.stand_knee if knee is None else knee
    leg = (p.thigh + p.shin) * math.cos(k / 2)
    return p.trunk_to_hip + p.yaw_to_roll + p.roll_to_pitch + leg + p.ankle_height


def total_height(p: V3Params = V3) -> float:
    """Standing upright with straight legs, to the top of the head."""
    return stand_height(p, 0.0) + p.trunk_size[2] / 2 + 2 * p.head_radius + 0.02


def mass_budget(p: V3Params = V3) -> dict[str, float]:
    rows = {
        "motors (10)": 2 * sum(p.motors[j].mass for j in LEG_JOINTS),
        "trunk structure and covers": p.trunk_mass,
        "battery": p.battery_mass,
        "electronics": p.electronics_mass,
        "head and camera": p.head_mass,
        "leg structure": 2
        * (p.yaw_bracket_mass + p.roll_bracket_mass + p.thigh_mass + p.shin_mass + p.foot_mass),
    }
    rows["total"] = sum(rows.values())
    return rows


def _n(*v: float) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _motor(name: str, m: Motor, axis: str, pos: tuple[float, float, float]) -> str:
    r, half = m.size[0] / 2, m.size[1] / 2
    turn = {"x": "0 1.570796 0", "y": "1.570796 0 0", "z": "0 0 0"}[axis]
    return f'<geom name="{name}" type="cylinder" size="{_n(r, half)}" pos="{_n(*pos)}" euler="{turn}" mass="{m.mass:.6g}" class="motor"/>'


def _box(name: str, size: tuple[float, float, float], pos: tuple[float, float, float], mass: float, cls: str = "") -> str:  # fmt: skip
    c = f' class="{cls}"' if cls else ""
    return f'<geom name="{name}" type="box" size="{_n(*(s / 2 for s in size))}" pos="{_n(*pos)}" mass="{mass:.6g}"{c}/>'


def _leg(p: V3Params, side: str) -> str:
    s = 1.0 if side == "left" else -1.0
    m, w = p.motors, p.link_width

    def joint(j: str, axis: str) -> str:
        lo, hi = p.ranges[j]
        if side == "right" and j in ("hip_yaw", "hip_roll"):
            lo, hi = -hi, -lo
        return f'<joint name="{side}_{j}" axis="{axis}" range="{_n(lo, hi)}" armature="{m[j].armature:.6g}"/>'

    foot_z = -(p.ankle_height - p.foot_size[2] / 2)
    roll_back = m["hip_yaw"].size[0] / 2 + m["hip_roll"].size[1] / 2 + 0.012
    # The hip-pitch motor sits outside the leg, the knee motor at the knee on the inside.
    out = s * (w / 2 + m["hip_pitch"].size[1] / 2)
    knee_y = s * (w / 2 + m["knee"].size[1] / 2) * 0.5
    return f"""
      <body name="{side}_hip_yaw_link" pos="{_n(0, s * p.hip_spacing / 2, -p.trunk_to_hip)}">
        {joint("hip_yaw", "0 0 1")}
        {_box(f"{side}_hip_yaw_bracket", (0.08, w, p.yaw_to_roll), (-0.02, 0, -p.yaw_to_roll / 2), p.yaw_bracket_mass)}
        {_motor(f"{side}_hip_roll_motor", m["hip_roll"], "x", (-roll_back, 0, -p.yaw_to_roll))}
        <body name="{side}_hip_roll_link" pos="{_n(0, 0, -p.yaw_to_roll)}">
          {joint("hip_roll", "1 0 0")}
          {_box(f"{side}_hip_roll_bracket", (0.08, w, p.roll_to_pitch), (0, 0, -p.roll_to_pitch / 2), p.roll_bracket_mass)}
          {_motor(f"{side}_hip_pitch_motor", m["hip_pitch"], "y", (0, out, -p.roll_to_pitch))}
          <body name="{side}_thigh" pos="{_n(0, 0, -p.roll_to_pitch)}">
            {joint("hip_pitch", "0 1 0")}
            {_box(f"{side}_thigh", (w, w, p.thigh), (0, 0, -p.thigh / 2), p.thigh_mass, "frame")}
            {_motor(f"{side}_knee_motor", m["knee"], "y", (0, knee_y, -p.thigh))}
            <body name="{side}_shin" pos="{_n(0, 0, -p.thigh)}">
              {joint("knee", "0 1 0")}
              {_box(f"{side}_shin", (w * 0.8, w * 0.8, p.shin), (0, 0, -p.shin / 2), p.shin_mass, "frame")}
              {_motor(f"{side}_ankle_motor", m["ankle_pitch"], "y", (0, 0, -(p.shin - p.ankle_motor_up)))}
              <body name="{side}_foot" pos="{_n(0, 0, -p.shin)}">
                {joint("ankle_pitch", "0 1 0")}
                {_box(f"{side}_foot", p.foot_size, (p.foot_forward, 0, foot_z), p.foot_mass, "foot")}
                <site name="{side}_foot" pos="{_n(p.foot_forward, 0, -p.ankle_height)}"/>
              </body>
            </body>
          </body>
        </body>
      </body>"""


def to_mjcf(p: V3Params = V3) -> str:
    """MJCF text; the same names, sensors and STAND keyframe as v1's.

    Everything on the outside collides with the floor and with the other limbs: a flip
    that needs a leg inside the trunk is none (WP8-03). MuJoCo leaves out neighbours in
    the chain. The foot's contact is twice as stiff as the default, as stiff as the time
    step allows; with the default the feet sank 4 cm into the floor at the landing."""
    tx, ty, tz = p.trunk_size
    z0 = stand_height(p) + 0.002
    pose = crouch_pose(p.stand_knee)
    q = [pose[j] for j in LEG_JOINTS] * 2
    yaw_z = -p.trunk_to_hip + p.motors["hip_yaw"].size[1] / 2 + 0.005
    actuators = "\n".join(
        f'    <position name="{side}_{j}" joint="{side}_{j}" kp="{p.stiffness[j]:.6g}" '
        f'kv="{p.stiffness[j] * p.damping_per_stiffness:.6g}" '
        f'forcerange="{_n(-p.motors[j].peak_torque, p.motors[j].peak_torque)}"/>'
        for side in SIDES
        for j in LEG_JOINTS
    )
    yaw = "\n".join(
        "      " + _motor(f"{side}_hip_yaw_motor", p.motors["hip_yaw"], "z",
                          (0, s * p.hip_spacing / 2, yaw_z))
        for side, s in (("left", 1), ("right", -1))
    )  # fmt: skip
    parts = ", ".join(f"{j} {p.motors[j].name}" for j in LEG_JOINTS)
    return f"""<!--
  {p.name}: our own {total_height(p):.2f} m biped, generated by bipedlab.design.biped_v3 (WP8-01).
  Do not edit by hand: change V3Params and run `uv run python scripts/gen_biped.py`.
  Original primitive geometry only (ADR-0004). License: Apache-2.0 (this repository).
  Motors: {parts}.
-->
<mujoco model="{p.name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p.timestep:.6g}" integrator="implicitfast"/>

  <default>
    <joint damping="0.2" frictionloss="0.3"/>
    <geom contype="0" conaffinity="0" rgba="0.75 0.75 0.78 1"/>
    <default class="motor">
      <geom contype="2" conaffinity="3" rgba="0.15 0.15 0.15 1"/>
    </default>
    <default class="frame">
      <geom contype="2" conaffinity="3"/>
    </default>
    <default class="foot">
      <geom contype="1" conaffinity="3" priority="1" solref="0.01 1" friction="{p.foot_friction:.6g} 0.005 0.0001" rgba="0.2 0.3 0.6 1"/>
    </default>
  </default>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" contype="1" conaffinity="1" rgba="0.3 0.4 0.5 1"/>

    <body name="trunk" pos="0 0 {z0:.6g}">
      <freejoint name="root"/>
      {_box("trunk", (tx, ty, tz), (0, 0, 0), p.trunk_mass, "frame")}
      {_box("electronics", (tx * 0.6, ty * 0.7, 0.06), (0, 0, tz * 0.3), p.electronics_mass)}
      {_box("battery", (0.09, 0.16, 0.10), (0, 0, -0.02), p.battery_mass)}
      <geom name="head" type="sphere" class="frame" size="{p.head_radius:.6g}" pos="0 0 {tz / 2 + p.head_radius + 0.02:.6g}" mass="{p.head_mass:.6g}"/>
{yaw}
      <site name="imu" pos="0 0 0"/>
{_leg(p, "left")}
{_leg(p, "right")}
    </body>
  </worldbody>

  <actuator>
{actuators}
  </actuator>

  <sensor>
    <framequat name="orientation" objtype="site" objname="imu"/>
    <gyro name="gyro" site="imu"/>
    <accelerometer name="accel" site="imu"/>
  </sensor>

  <keyframe>
    <key name="STAND" qpos="0 0 {z0:.6g} 1 0 0 0  {_n(*q)}" ctrl="{_n(*q)}"/>
  </keyframe>
</mujoco>
"""


class MotorLimits:
    """Force range of each actuator at the joint speeds, from the motors' curves.

    Along the motion a motor gives what its curve leaves; braking keeps the full peak."""

    POINTS = 512  # the curves are read at every physics step, so they are tables here

    def __init__(self, motors: Sequence[Motor]) -> None:
        self.motors = tuple(motors)
        self.peak = np.array([m.peak_torque for m in motors])
        top = 1.1 * max(m.no_load_speed for m in motors)
        self._per_speed = (self.POINTS - 1) / top
        self._table = np.array([m.available(np.linspace(0.0, top, self.POINTS)) for m in motors])
        self._rows = np.arange(len(motors))

    def force_range(self, speed: np.ndarray, supply: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(lower, upper) in N*m; ``supply`` scales torque and speed, as a lower voltage does."""
        # The next faster entry: never more than the curve gives.
        at = np.ceil(np.abs(speed) / supply * self._per_speed)
        at = np.minimum(at, self.POINTS - 1).astype(int)
        drive, peak = supply * self._table[self._rows, at], supply * self.peak
        return -np.where(speed < 0, drive, peak), np.where(speed > 0, drive, peak)


# In actuator order; what a robot package may name as its motors.
MOTOR_SETS = {"biped_v3": tuple(V3.motors[j] for _ in SIDES for j in LEG_JOINTS)}
