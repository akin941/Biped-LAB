"""Pose without the simulator's oracle (WP6-02): what the real robot can know.

The DS3218MG build has no joint feedback and no position sensor, so the robot's own
pose estimate is dead reckoning: heading from the IMU's yaw rate (gyro z, bias
removed at start as the MPU6050 driver does), distance from the forward speed the
gate passed on, times a tracking gain measured in simulation (MAC-54: the policy
walks 0.161 / 0.245 m/s for 0.15 / 0.25 commanded, gain ~1.0). It drifts with
distance; ``scripts/run_mission.py --pose odometry`` measures by how much.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from bipedlab.autonomy.navigator import Pose2D, wrap
from bipedlab.autonomy.world import GATE_MAX, GATE_RATE, GATE_TIMEOUT_S


@dataclass
class GateMirror:
    """Python copy of the runtime's gate for (vx, wz): clamp, slew limit, timeout."""

    out: list[float] = field(default_factory=lambda: [0.0, 0.0])
    _fresh: tuple[float, float, float] | None = None

    def submit(self, t: float, vx: float, wz: float) -> None:
        if math.isfinite(vx) and math.isfinite(wz):
            vx = max(-GATE_MAX[0], min(GATE_MAX[0], vx))
            wz = max(-GATE_MAX[2], min(GATE_MAX[2], wz))
            self._fresh = (t, vx, wz)

    def output(self, t: float, dt: float) -> tuple[float, float]:
        f = self._fresh
        target = (f[1], f[2]) if f is not None and t - f[0] <= GATE_TIMEOUT_S else (0.0, 0.0)
        for i, rate in enumerate((GATE_RATE[0], GATE_RATE[2])):
            self.out[i] += max(-rate * dt, min(rate * dt, target[i] - self.out[i]))
        return self.out[0], self.out[1]


@dataclass
class DeadReckoning:
    """Integrates gated forward speed along the gyro-integrated heading."""

    pose: Pose2D = Pose2D(0.0, 0.0, 0.0)
    vx_gain: float = 1.0
    distance: float = 0.0

    def update(
        self, dt: float, vx_gated: float, gyro_z: float, wz_gated: float | None = None
    ) -> Pose2D:
        """``wz_gated`` (WP6-08): when the gate passes no motion at all, the robot
        stands and the gyro reading is bias, so the heading is held (a zero-velocity
        update); without it the gyro is always integrated."""
        p = self.pose
        if wz_gated is not None and abs(vx_gated) < 1e-3 and abs(wz_gated) < 1e-3:
            gyro_z = 0.0
        yaw = wrap(p.yaw + gyro_z * dt)
        v = self.vx_gain * vx_gated
        mid = wrap(p.yaw + 0.5 * gyro_z * dt)
        self.pose = Pose2D(p.x + v * math.cos(mid) * dt, p.y + v * math.sin(mid) * dt, yaw)
        self.distance += abs(v) * dt
        return self.pose


def pose_error(est: Pose2D, true: Pose2D) -> tuple[float, float]:
    """(position error m, heading error rad) of an estimate."""
    return math.hypot(est.x - true.x, est.y - true.y), abs(wrap(est.yaw - true.yaw))
