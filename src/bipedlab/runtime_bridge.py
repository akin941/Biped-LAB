"""Sim side of the runtime bridge (WP4-04, G4.4).

The Rust runtime (``runtime/``, binary ``biped-runtime``) runs the robot-side loop:
command gate -> controller -> safety supervisor. Here MuJoCo plays the robot: it
serves one TCP client on 127.0.0.1, sends a ``Hello`` (joint ranges and the stand
pose), then, in lockstep at the control period, one ``State`` and waits for the
matching ``Action``. The wire format is documented in ``runtime/src/protocol.rs``
and must stay identical to the encoders here.

``torque_enable = 0`` in an action models the servos going limp: the position
gain is set to zero and only the damping term remains.

Fault-injection hooks for the tests: a velocity kick (``push_at``), a stalled
sim that stops sending states (``stall_at``, exercises the runtime watchdog), a
software e-stop (``estop_at``), and bus voltage / servo temperature that drift
linearly (the sim has no battery or thermal model; these are test inputs).
"""

from __future__ import annotations

import json
import math
import socket
import struct
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from bipedlab.design import actuators, biped, biped_v3

# Same reset ranges as BipedVelocityEnv (kept here to avoid importing the RL env).
RESET_JOINT_NOISE = 0.05  # rad
RESET_Z_LIFT = (0.0, 0.01)  # m

MAGIC = b"BPLB"
VERSION = 2
VERSION_RANGES = 3  # ADR-0016: the hello also says how many ranges each state carries
TAG_STATE = 1
TAG_ACTION = 2
# Mirrors runtime/src/safety.rs.
FAULT_TILT = 1 << 0
FAULT_OVERSPEED = 1 << 1
FAULT_NONFINITE_STATE = 1 << 2
FAULT_STATE_TIMEOUT = 1 << 3
FAULT_ESTOP = 1 << 4
FAULT_UNDERVOLTAGE = 1 << 5
FAULT_OVERTEMPERATURE = 1 << 6
EVENT_NONFINITE_TARGET = 1 << 8
EVENT_POSITION_CLAMP = 1 << 9
EVENT_SLEW_LIMIT = 1 << 10
EVENT_TORQUE_CLAMP = 1 << 11
EVENT_DERATE = 1 << 12

DEFAULT_BINARY = Path(__file__).resolve().parents[2] / "runtime/target/release/biped-runtime"


JOINT_FIELDS = 5  # lower, upper, default, kp, torque_limit


def encode_hello(
    control_dt: float,
    lower: Sequence[float],
    upper: Sequence[float],
    default: Sequence[float],
    kp: Sequence[float],
    torque_limit: Sequence[float],
    n_ranges: int = 0,
) -> bytes:
    """Version 2 without ranges, version 3 with."""
    n = len(default)
    cols = (lower, upper, default, kp, torque_limit)
    rows = [float(c[j]) for j in range(n) for c in cols]
    counts = (VERSION_RANGES, n, n_ranges) if n_ranges else (VERSION, n)
    head = struct.pack(f"<{len(counts)}H", *counts)
    return MAGIC + head + struct.pack(f"<d{JOINT_FIELDS * n}d", control_dt, *rows)


def hello_size(n: int, n_ranges: int = 0) -> int:
    return 4 + 2 + 2 + (2 if n_ranges else 0) + 8 + 8 * JOINT_FIELDS * n


def encode_state(
    step: int,
    t: float,
    quat: Sequence[float],
    gyro: Sequence[float],
    qpos: Sequence[float],
    qvel: Sequence[float],
    bus_voltage: float = 7.4,
    max_temperature: float = 35.0,
    estop: bool = False,
    ranges: Sequence[float] = (),
) -> bytes:
    values = [t, *quat, *gyro, bus_voltage, max_temperature, *qpos, *qvel, *ranges]
    return struct.pack(f"<BQ{len(values)}dB", TAG_STATE, step, *values, int(estop))


def state_size(n: int, n_ranges: int = 0) -> int:
    return 1 + 8 + 8 * (1 + 4 + 3 + 2 + 2 * n + n_ranges) + 1


def action_size(n: int) -> int:
    return 1 + 8 + 1 + 4 + 8 * n


def decode_action(buf: bytes, n: int) -> tuple[int, bool, int, np.ndarray]:
    tag, step, enable, bits = struct.unpack_from("<BQBI", buf)
    if tag != TAG_ACTION or len(buf) != action_size(n):
        raise ValueError("not an action frame")
    targets = np.array(struct.unpack_from(f"<{n}d", buf, 14))
    return step, bool(enable), bits, targets


def tilt_from_quat(q: Sequence[float]) -> float:
    """Tilt of the body z axis from vertical (rad), quaternion (w, x, y, z)."""
    _, x, y, _ = q
    return math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))


def projected_gravity(quat: Sequence[float]) -> np.ndarray:
    """World down (0, 0, -1) in the body frame of ``quat`` (w, x, y, z)."""
    w, u = float(quat[0]), np.asarray(quat[1:4], dtype=float)
    v = np.array([0.0, 0.0, -1.0])
    t = 2.0 * np.cross(u, v)
    return np.asarray(v - w * t + np.cross(u, t))


def policy_observation(
    gyro: Sequence[float],
    quat: Sequence[float],
    qpos: Sequence[float],
    qvel: Sequence[float],
    stand: Sequence[float],
    last_action: Sequence[float],
    command: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """The actor observation the runtime's policy controller builds (WP4-10).

    Mirrors ``runtime/src/policy.rs`` and the clean actor terms of
    ``BipedVelocityEnv``: gyro | projected gravity | qpos - stand | qvel |
    last action | command, as float32. WP4-37: the runtime passes the previous
    period's joint velocities as ``qvel`` (the training lag) unless started with
    ``--no-joint-vel-lag``.
    """
    parts = [gyro, projected_gravity(quat), np.subtract(qpos, stand), qvel, last_action, command]
    return np.concatenate([np.asarray(p, dtype=np.float64) for p in parts]).astype(np.float32)


def body_velocity(d: mujoco.MjData) -> np.ndarray:
    """(vx, vy, wz) of the floating base in its own frame (free joint: world linear velocity)."""
    q = d.qpos[3:7]
    inv = np.empty(4)
    mujoco.mju_negQuat(inv, q)
    v = np.empty(3)
    mujoco.mju_rotVecQuat(v, d.qvel[0:3], inv)
    return np.array([v[0], v[1], d.qvel[5]])


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    chunks, got = [], 0
    while got < size:
        chunk = conn.recv(size - got)
        if not chunk:
            raise ConnectionError("runtime closed the connection")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


@dataclass
class BridgeConfig:
    seconds: float = 10.0
    control_dt: float = 0.02  # 50 Hz
    push_at: float | None = None  # s, add push_dv to the trunk's world velocity
    push_dv: tuple[float, float, float] = (0.0, 1.0, 0.0)
    stall_at: float | None = None  # s, stop sending states (runtime watchdog test)
    estop_at: float | None = None  # s, raise the software e-stop flag from then on
    bus_voltage: float = 7.4  # V at t = 0 (2S LiPo, nominal)
    voltage_drift: float = 0.0  # V/s
    temperature: float = 35.0  # deg C at t = 0, hottest servo
    temperature_drift: float = 0.0  # deg C/s
    action_timeout_s: float = 5.0
    record: bool = False  # keep every state sent and action received in out["trace"]
    measure_from: float = 2.0  # s, start of the window for the walking metrics (WP4-20)
    # Servo model (WP4-30): force limit override (N*m) and DC-motor torque-speed curve
    # (no-load speed, rad/s), as in BipedVelocityEnv. None keeps the ideal 0.52 N*m.
    torque_limit: float | None = None
    motor_no_load_speed: float | None = None
    motors: Sequence[biped_v3.Motor] | None = None  # WP8-02: instead, one curve per joint
    # WP4-36: start from a perturbed keyframe, as the env's reset does (joint noise, yaw,
    # small lift), so one policy can be scored over several runtime trajectories.
    # None keeps the exact keyframe (deterministic, as before).
    init_seed: int | None = None
    # WP6-01: called with (model, data) once per control period before the state is
    # sent (a mission driver reads the pose / ranges and sends commands here); a
    # True return ends the episode after this period.
    on_step: Callable[[mujoco.MjModel, mujoco.MjData], bool | None] | None = None
    # Called after every physics step (``substeps`` per control period), e.g. to see the
    # torque peak right after a new target, which is gone by the next ``on_step``.
    on_substep: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None
    # ADR-0016: range sensors, read once per control period after ``on_step``: exactly
    # ``n_ranges`` values (m, NaN = no reading). None keeps the version 2 frames.
    ranges: Callable[[mujoco.MjModel, mujoco.MjData], Sequence[float]] | None = None
    n_ranges: int = 0
    gyro_bias: float = 0.0  # rad/s added to the yaw rate the runtime sees


class SimBridge:
    def __init__(self, model: mujoco.MjModel | None = None, cfg: BridgeConfig | None = None):
        self.model = model or mujoco.MjModel.from_xml_string(biped.to_mjcf())
        self.cfg = cfg or BridgeConfig()
        m = self.model
        self.joints = m.actuator_trnid[:, 0]
        self.n = len(self.joints)
        self.qadr = m.jnt_qposadr[self.joints]
        self.vadr = m.jnt_dofadr[self.joints]
        self.lower = m.jnt_range[self.joints, 0].copy()
        self.upper = m.jnt_range[self.joints, 1].copy()
        self.default = m.key_ctrl[0].copy()
        self.kp = m.actuator_gainprm[:, 0].copy()
        if self.cfg.torque_limit is not None:
            if self.cfg.torque_limit <= 0:
                raise ValueError("torque_limit must be > 0")
            m.actuator_forcerange[:] = [-self.cfg.torque_limit, self.cfg.torque_limit]
            m.actuator_forcelimited[:] = 1
        if self.cfg.motor_no_load_speed is not None and self.cfg.motor_no_load_speed <= 0:
            raise ValueError("motor_no_load_speed must be > 0")
        self.limits = None
        if self.cfg.motors is not None:
            if self.cfg.torque_limit is not None or self.cfg.motor_no_load_speed is not None:
                raise ValueError("motors come with their own torque and speed limits")
            if len(self.cfg.motors) != self.n:
                raise ValueError(f"{len(self.cfg.motors)} motors for {self.n} joints")
            self.limits = biped_v3.MotorLimits(self.cfg.motors)
        if (self.cfg.ranges is None) != (self.cfg.n_ranges == 0) or self.cfg.n_ranges < 0:
            raise ValueError("ranges and n_ranges go together")
        self.torque_limit = m.actuator_forcerange[:, 1].copy()
        self.substeps = round(self.cfg.control_dt / m.opt.timestep)
        if not math.isclose(self.substeps * m.opt.timestep, self.cfg.control_dt):
            raise ValueError("control_dt must be a multiple of the model timestep")

    def _torque(self, enable: bool) -> None:
        m = self.model
        m.actuator_gainprm[:, 0] = self.kp if enable else 0.0
        m.actuator_biasprm[:, 1] = -self.kp if enable else 0.0

    def _perturb_start(self, d: mujoco.MjData, seed: int) -> None:
        """Joint noise, a random heading and a small lift, with the env's reset ranges."""
        rng = np.random.default_rng([seed, 41])
        d.qpos[self.qadr] += rng.uniform(-RESET_JOINT_NOISE, RESET_JOINT_NOISE, self.n)
        d.qpos[self.qadr] = np.clip(d.qpos[self.qadr], self.lower, self.upper)
        yaw = rng.uniform(-math.pi, math.pi)
        d.qpos[2] += rng.uniform(*RESET_Z_LIFT)
        d.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]

    def hello(self) -> bytes:
        return encode_hello(self.cfg.control_dt, self.lower, self.upper, self.default,
                            self.kp, self.torque_limit, self.cfg.n_ranges)  # fmt: skip

    def serve(self, conn: socket.socket) -> dict[str, Any]:
        """Run one episode with a connected runtime; returns what the sim saw."""
        m, cfg = self.model, self.cfg
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        if cfg.init_seed is not None:
            self._perturb_start(d, cfg.init_seed)
        self._torque(True)
        mujoco.mj_forward(m, d)
        conn.settimeout(cfg.action_timeout_s)
        conn.sendall(self.hello())
        gyro_adr = m.sensor_adr[m.sensor("gyro").id]
        quat_adr = m.sensor_adr[m.sensor("orientation").id]
        out: dict[str, Any] = {
            "steps": 0,
            "max_tilt_deg": 0.0,
            "bits_seen": 0,
            "first_bits_step": {},
            "torque_off_step": None,
            "first_tilt_over_45_step": None,
            "max_target_step_rad": 0.0,
            "max_target_dev_rad": 0.0,
            "max_torque_demand": 0.0,  # max kp*|target - q| / torque_limit, torque on
            "stalled": False,
        }
        trace: list[dict[str, Any]] = []
        if cfg.record:
            out["trace"] = trace
        prev = self.default.copy()
        pushed = False
        # WP4-20 walking metrics over [measure_from, end): mean trunk velocity in the
        # body frame (the frame the command is given in) and distance travelled.
        vel_sum = np.zeros(3)
        vel_n = 0
        start_xy: np.ndarray | None = None
        wall0 = time.perf_counter()
        step = 0
        while d.time < cfg.seconds - 1e-9:
            step += 1
            if cfg.stall_at is not None and d.time >= cfg.stall_at:
                out["stalled"] = True
                try:  # the runtime should time out and send one torque-off action
                    frame = _recv_exact(conn, action_size(self.n))
                    _, enable, bits, _ = decode_action(frame, self.n)
                    out["after_stall"] = {"torque_enable": enable, "bits": bits}
                except (ConnectionError, TimeoutError, ValueError) as e:
                    out["after_stall"] = {"error": str(e)}
                break
            if cfg.on_step is not None and cfg.on_step(m, d):
                out["ended_by_on_step"] = True
                step -= 1
                break
            quat = d.sensordata[quat_adr : quat_adr + 4].copy()
            tilt = tilt_from_quat(quat)
            if tilt > math.radians(45) and out["first_tilt_over_45_step"] is None:
                out["first_tilt_over_45_step"] = step
            out["max_tilt_deg"] = max(out["max_tilt_deg"], math.degrees(tilt))
            estop = cfg.estop_at is not None and d.time >= cfg.estop_at
            volts = cfg.bus_voltage + cfg.voltage_drift * d.time
            temp = cfg.temperature + cfg.temperature_drift * d.time
            gyro = d.sensordata[gyro_adr : gyro_adr + 3].copy()
            if cfg.gyro_bias:
                gyro[2] += cfg.gyro_bias
            ranges = [] if cfg.ranges is None else list(cfg.ranges(m, d))
            if len(ranges) != cfg.n_ranges:
                raise ValueError(f"{len(ranges)} ranges, expected {cfg.n_ranges}")
            q_sent = d.qpos[self.qadr].copy()
            conn.sendall(encode_state(step, d.time, quat, gyro, d.qpos[self.qadr],
                                      d.qvel[self.vadr], volts, temp, estop,
                                      ranges))  # fmt: skip
            got, enable, bits, targets = decode_action(
                _recv_exact(conn, action_size(self.n)), self.n
            )
            if got != step:
                raise ValueError(f"action for step {got}, expected {step}")
            out["bits_seen"] |= bits
            if cfg.record:
                rec: dict[str, Any] = {"time": float(d.time), "quat": quat, "gyro": gyro}
                rec.update(qpos=q_sent, qvel=d.qvel[self.vadr].copy(), torque_enable=enable)
                trace.append({**rec, "bits": bits, "targets": targets})
            for b in range(32):
                if bits & (1 << b) and str(b) not in out["first_bits_step"]:
                    out["first_bits_step"][str(b)] = step
            if not enable and out["torque_off_step"] is None:
                out["torque_off_step"] = step
            self._torque(enable)
            out["max_target_step_rad"] = max(
                out["max_target_step_rad"], float(np.abs(targets - prev).max())
            )
            out["max_target_dev_rad"] = max(
                out["max_target_dev_rad"], float(np.abs(targets - self.default).max())
            )
            if enable:
                demand = self.kp * np.abs(targets - q_sent) / self.torque_limit
                out["max_torque_demand"] = max(out["max_torque_demand"], float(demand.max()))
            prev = targets
            d.ctrl[:] = targets
            if cfg.push_at is not None and not pushed and d.time >= cfg.push_at:
                d.qvel[0:3] += cfg.push_dv
                pushed = True
            for _ in range(self.substeps):
                if cfg.motor_no_load_speed is not None:
                    lo, hi = actuators.motor_force_range(
                        self.torque_limit, d.qvel[self.vadr], cfg.motor_no_load_speed
                    )
                    m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1] = lo, hi
                elif self.limits is not None:
                    lo, hi = self.limits.force_range(d.qvel[self.vadr])
                    m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1] = lo, hi
                mujoco.mj_step(m, d)
                if cfg.on_substep is not None:
                    cfg.on_substep(m, d)
            if d.time >= cfg.measure_from - 1e-9:
                if start_xy is None:
                    start_xy = d.qpos[0:2].copy()
                vel_sum += body_velocity(d)
                vel_n += 1
        if vel_n:
            mean = vel_sum / vel_n
            out["vx_body_mean"], out["vy_body_mean"], out["wz_mean"] = (float(v) for v in mean)
            assert start_xy is not None
            out["distance_xy_m"] = float(np.linalg.norm(d.qpos[0:2] - start_xy))
        out["fell"] = out["first_tilt_over_45_step"] is not None
        out["steps"] = step if not out["stalled"] else step - 1
        out.setdefault("ended_by_on_step", False)
        out["sim_time_s"] = float(d.time)
        out["wall_s"] = time.perf_counter() - wall0
        out["trunk_height_m"] = float(d.qpos[2])
        self._torque(True)
        return out


def run_with_runtime(
    binary: str | Path = DEFAULT_BINARY,
    runtime_args: Sequence[str] = (),
    cfg: BridgeConfig | None = None,
    timeout_s: float = 120.0,
    model: mujoco.MjModel | None = None,
) -> dict[str, Any]:
    """Start ``biped-runtime`` against a fresh sim bridge and return both summaries.

    ``model`` replaces the default biped_v1 model (e.g. the DS3218MG build, G4.5)."""
    bridge = SimBridge(model=model, cfg=cfg)
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(10.0)
        port = server.getsockname()[1]
        cmd = [str(binary), "--connect", f"127.0.0.1:{port}", *runtime_args]
        # Its own session: Ctrl-C in the terminal stops the sim side, which then ends the
        # episode in order (the runtime exits when the connection closes).
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
        )
        try:
            conn, _ = server.accept()
            with conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    sim = bridge.serve(conn)
                except ConnectionError as e:  # the runtime quit early; its stderr says why
                    sim = {"error": str(e)}
            stdout, stderr = proc.communicate(timeout=timeout_s)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    lines = [ln for ln in stdout.splitlines() if ln.startswith("{")]
    return {
        "sim": sim,
        "runtime": json.loads(lines[-1]) if lines else None,
        "exit_code": proc.returncode,
        "stderr": stderr.strip(),
    }
