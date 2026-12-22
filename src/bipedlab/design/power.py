"""Electrical budget of the DS3218MG build from simulated joint torque and speed (WP4-42, G4.1).

Each servo is a brushed DC gearmotor fed through a PWM bridge from the servo supply
(6 V UBEC). With stall torque T_s, stall current I_s and no-load speed w_0 at the
supply voltage V::

    motor current   i = I_s * |tau| / T_s
    duty            u = tau / T_s + w / w_0          (resistive drop + back-EMF)
    supply current  i_supply = max(sign(tau) * u, 0) * i + i_idle
    winding heat    i^2 * R,  R = V / I_s

A motor that is driven backwards by the load returns nothing here (the energy is not
counted as recovered), so mean power is on the safe side. Stall current and speed are
seller figures, the idle current is an assumption: the bench test replaces both.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class ServoSupply:
    """DS3218MG at 6 V (``actuators.CANDIDATES``); ``idle_a`` is assumed."""

    voltage: float = 6.0  # V
    stall_torque: float = 1.96  # N*m
    stall_current: float = 2.5  # A
    no_load_speed: float = 7.0  # rad/s
    idle_a: float = 0.1  # A per servo: electronics, gearbox drag

    @property
    def resistance(self) -> float:
        return self.voltage / self.stall_current


@dataclass(frozen=True)
class Pack:
    """What feeds the servos and the computers (BOM items 5-7)."""

    capacity_mah: float = 1200.0
    voltage: float = 7.4  # 2S nominal
    usable: float = 0.8
    ubec_limit_a: float = 10.0  # continuous, at 6 V
    ubec_efficiency: float = 0.9  # assumed
    electronics_w: float = 3.0  # Pi Zero 2 W + RP2040 + sensors behind the 5 V regulator, assumed


def servo_currents(
    torque: np.ndarray, speed: np.ndarray, s: ServoSupply
) -> tuple[np.ndarray, np.ndarray]:
    """(motor current, supply current) in A, same shape as ``torque`` (N*m) / ``speed``."""
    motor = s.stall_current * np.abs(torque) / s.stall_torque
    duty = torque / s.stall_torque + speed / s.no_load_speed
    driven = np.clip(np.sign(torque) * duty, 0.0, 1.0)
    return motor, driven * motor + s.idle_a


class ServoTrace:
    """Joint torque and speed at every physics step (``BridgeConfig.on_substep``).

    Once per control period is not enough: a servo pulls hardest in the first
    milliseconds after a new target, and that is over when the next one arrives."""

    def __init__(self, model: mujoco.MjModel, start: float = 0.0) -> None:
        self.dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self.start = start
        self.torque: list[np.ndarray] = []
        self.speed: list[np.ndarray] = []
        self._before: np.ndarray | None = None

    def __call__(self, _m: mujoco.MjModel, d: mujoco.MjData) -> None:
        # After a step, actuator_force is the force that acted during it, computed from
        # the speed before it.
        if self._before is not None and d.time >= self.start:
            self.torque.append(d.actuator_force.copy())
            self.speed.append(self._before)
        self._before = d.qvel[self.dofs].copy()


def budget(
    torque: np.ndarray,
    speed: np.ndarray,
    names: list[str],
    servo: ServoSupply | None = None,
    pack: Pack | None = None,
) -> dict[str, Any]:
    """Supply current, battery time and winding heat for (samples, joints) arrays."""
    s, p = servo or ServoSupply(), pack or Pack()
    motor, supply = servo_currents(torque, speed, s)
    total = supply.sum(axis=1)
    servo_w = float(total.mean()) * s.voltage
    battery_w = servo_w / p.ubec_efficiency + p.electronics_w
    energy_wh = p.capacity_mah / 1000.0 * p.voltage * p.usable
    heat = (motor**2).mean(axis=0) * s.resistance
    return {
        "servo": asdict(s),
        "pack": asdict(p),
        "samples": int(torque.shape[0]),
        "supply_a_mean": float(total.mean()),
        "supply_a_p99": float(np.percentile(total, 99)),
        "supply_a_max": float(total.max()),
        "motor_a_sum_max": float(motor.sum(axis=1).max()),
        "all_stalled_a": s.stall_current * torque.shape[1],
        "ubec_limit_a": p.ubec_limit_a,
        "ubec_ok": bool(total.max() <= p.ubec_limit_a),
        "battery_w_mean": battery_w,
        "battery_a_mean": battery_w / p.voltage,
        "runtime_min": energy_wh / battery_w * 60.0,
        "winding_heat_w": {n: float(h) for n, h in zip(names, heat, strict=True)},
        "rms_over_stall": {
            n: float(r)
            for n, r in zip(names, np.sqrt((torque**2).mean(axis=0)) / s.stall_torque, strict=True)
        },
    }
