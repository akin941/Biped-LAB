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

    The gyro is always integrated: the walking policy keeps stepping and turning for a
    while after the gate reaches (0, 0) (MAC-64: 20 deg net, up to 38 deg/s), so a
    zero gate command is no proof that the robot stands (the WP6-08 heading hold and
    the first WP6-09 bias estimate assumed it was, and failed on the walking robot).

    WP6-09 bias re-estimate: when the gate has passed (0, 0) for longer than
    ``settle_s`` and the last ``bias_window_s`` of gyro readings were quiet (every
    reading within ``quiet_dev`` of their mean, and the mean within ``max_bias``), the
    robot really stands and that mean is the gyro bias; it replaces the estimate when
    the robot moves on and is subtracted from then on. A robot that keeps swaying never
    passes the check and keeps the start-up bias."""

    pose: Pose2D = Pose2D(0.0, 0.0, 0.0)
    vx_gain: float = 1.0
    distance: float = 0.0
    estimate_bias: bool = True
    settle_s: float = 0.5
    bias_window_s: float = 1.0
    quiet_dev: float = 0.02  # rad/s
    max_bias: float = 0.02  # rad/s; MPU6050 after start-up calibration is well inside
    gyro_bias_est: float = 0.0
    bias_updates: int = 0
    _still_s: float = 0.0
    _window: list[tuple[float, float]] = field(default_factory=list)  # (dt, gyro)

    def _quiet_mean(self) -> float | None:
        span = sum(dt for dt, _ in self._window)
        if span < self.bias_window_s - 1e-9:
            return None
        mean = sum(dt * g for dt, g in self._window) / span
        if abs(mean) > self.max_bias or any(
            abs(g - mean) > self.quiet_dev for _, g in self._window
        ):
            return None
        return mean

    def update(
        self, dt: float, vx_gated: float, gyro_z: float, wz_gated: float | None = None
    ) -> Pose2D:
        """``wz_gated``: the gate's yaw-rate output; without it the bias is never
        re-estimated (the robot cannot know it was told to stand)."""
        p = self.pose
        gate_zero = wz_gated is not None and abs(vx_gated) < 1e-3 and abs(wz_gated) < 1e-3
        if gate_zero and self.estimate_bias:
            self._still_s += dt
            if self._still_s > self.settle_s:
                self._window.append((dt, gyro_z))
                while sum(d for d, _ in self._window[1:]) >= self.bias_window_s:
                    self._window.pop(0)
        elif self._window or self._still_s:
            mean = self._quiet_mean()
            if mean is not None:
                self.gyro_bias_est = mean
                self.bias_updates += 1
            self._still_s = 0.0
            self._window.clear()
        rate = gyro_z - self.gyro_bias_est
        yaw = wrap(p.yaw + rate * dt)
        v = self.vx_gain * vx_gated
        mid = wrap(p.yaw + 0.5 * rate * dt)
        self.pose = Pose2D(p.x + v * math.cos(mid) * dt, p.y + v * math.sin(mid) * dt, yaw)
        self.distance += abs(v) * dt
        return self.pose


def pose_error(est: Pose2D, true: Pose2D) -> tuple[float, float]:
    """(position error m, heading error rad) of an estimate."""
    return math.hypot(est.x - true.x, est.y - true.y), abs(wrap(est.yaw - true.yaw))
