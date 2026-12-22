# ADR-0016: Status stream and range sensors for missions on the robot

Status: accepted (2026-12-22). Extends ADR-0014 (command channel). Simulation and
simulated chips only so far; first use on hardware follows the Phase 5 plan.

## Context
Missions (WP6-01..14) run inside the simulator's process: the navigator reads the gyro,
the clock and the ranges straight from MuJoCo and mirrors the gate in Python. On the
robot none of that exists. `biped-runtime` owns the IMU, the clock and the gate, the
VL53L0X sensors (BOM item 12) share its I2C bus, and nothing it knows leaves the process
while it runs.

## Decision
- **The runtime owns the range sensors** (`--tof`), as it owns the IMU, and never uses
  them itself: gate, policy and supervisor ignore ranges. A dead range sensor must not
  stop the control loop or trip the supervisor; it is reported as "no reading".
- **Opt-in status stream** (`--status`, needs `--command-udp`): one datagram per control
  period on the command socket, sent after the action, only to the locked peer. Sending
  is best effort and never blocks. No peer, no packet, so it cannot be used as a reflector.
- **Same key, same session**, own magic, so no packet type can pass for another:

```text
status robot -> host  (little-endian), 156 + 8 n bytes
  "BPST" | ver u16 = 2 | session u64 | seq u64 | step u64 | time f64 (s)
  | quat w x y z 4 f64 | gyro x y z 3 f64 (rad/s, body)
  | gated vx vy wz 3 f64 (the gate's output this period)
  | bus_voltage f64 (V) | max_temperature f64 (deg C)
  | bits u32 (the action's fault and event bits) | torque_enable u8 | n u8
  | n x range f64 (m) | tag[16]
```
  `seq` starts at 1 and rises by one per packet; a host drops anything not newer.
- **Temperature:** NaN when the servos do not measure one (the DS3218MG build), so a host
  never shows the runtime's internal placeholder as a healthy servo.
- **Range values:** one per sensor in the order of `RangeFan.tof` (-30, 0, +30 deg, + = left:
  index 0 is the right-hand sensor). Metres; a value at or above the sensor's maximum means nothing in range; NaN means no
  fresh reading (sensor silent or older than 200 ms). NaN is never "free".
- **Sim bridge protocol 3:** `Hello` may carry `n_ranges u16` after `n`, `State` then has
  `n_ranges` f64 after `qvel` (before `estop`). Version 2 frames stay valid and mean no
  ranges, so the committed `.hello` files do not change.
- **The planner side is a separate process** (`bipedlab.autonomy.live`). It stops the robot
  by sending zero and finally by silence (gate timeout); it gives up when status packets
  stop or arrive late (a network that queues them), a fault bit is latched, torque is off, or
  ranges stay unknown.

## Consequences
- The same mission client drives the simulated robot and the real one; only the address
  and the key differ. The simulator's oracle pose is not reachable over this channel.
- Status is authenticated but not encrypted (as ADR-0014): someone on the network can
  read the robot's telemetry, not change it.
- `safety.rs`, `gate.rs` and the MCU firmware are untouched.
