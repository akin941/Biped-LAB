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
    """Integrates gated forward speed along the gyro-integrated heading.

    WP6-09: while the robot stands (gate output 0, 0 for longer than ``settle_s``) the
    gyro reads only its bias; after at least ``bias_window_s`` of standing the mean of
    those readings replaces the bias estimate, which is subtracted from then on. On a
    long mission a short stop at each waypoint keeps the heading drift bounded."""

    pose: Pose2D = Pose2D(0.0, 0.0, 0.0)
    vx_gain: float = 1.0
    distance: float = 0.0
    estimate_bias: bool = True
    settle_s: float = 0.5
    bias_window_s: float = 1.0
    gyro_bias_est: float = 0.0
    _still_s: float = 0.0
    _sum: float = 0.0
    _n_s: float = 0.0

    def update(
        self, dt: float, vx_gated: float, gyro_z: float, wz_gated: float | None = None
    ) -> Pose2D:
        """``wz_gated`` (WP6-08): when the gate passes no motion at all, the robot
        stands and the gyro reading is bias, so the heading is held (a zero-velocity
        update); without it the gyro is always integrated."""
        p = self.pose
        still = wz_gated is not None and abs(vx_gated) < 1e-3 and abs(wz_gated) < 1e-3
        if still:
            self._still_s += dt
            if self.estimate_bias and self._still_s > self.settle_s:
                self._sum += gyro_z * dt
                self._n_s += dt
            gyro_z = 0.0
        else:
            if self._n_s >= self.bias_window_s:
                self.gyro_bias_est = self._sum / self._n_s
            self._still_s = self._sum = self._n_s = 0.0
            gyro_z -= self.gyro_bias_est
        yaw = wrap(p.yaw + gyro_z * dt)
        v = self.vx_gain * vx_gated
        mid = wrap(p.yaw + 0.5 * gyro_z * dt)
        self.pose = Pose2D(p.x + v * math.cos(mid) * dt, p.y + v * math.sin(mid) * dt, yaw)
        self.distance += abs(v) * dt
        return self.pose


def pose_error(est: Pose2D, true: Pose2D) -> tuple[float, float]:
    """(position error m, heading error rad) of an estimate."""
    return math.hypot(est.x - true.x, est.y - true.y), abs(wrap(est.yaw - true.yaw))
