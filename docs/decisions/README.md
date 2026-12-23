# Architecture decision records

Append-only. To change a decision, add a new ADR that supersedes the old one and
update the old one's status line only.

| ADR | Title | Status |
|---|---|---|
| [0001](ADR-0001-record-decisions.md) | Record decisions as ADRs in the repo | accepted |
| [0002](ADR-0002-python-uv-cpu-mujoco.md) | Python 3.12 + uv + CPU MuJoCo 3.10 as the simulation baseline | accepted |
| [0003](ADR-0003-upstream-as-pinned-data.md) | Upstream projects are pinned, untrusted data | accepted |
| [0004](ADR-0004-licensing.md) | Apache-2.0 for this repo; no third-party meshes; original robot design | accepted |
| [0005](ADR-0005-training-on-apple-silicon.md) | RL training path: CPU MuJoCo + PPO first, no CUDA assumption | accepted |
| [0006](ADR-0006-layered-safety.md) | Layered control; AI never commands motors directly | accepted |
| [0007](ADR-0007-rust-scope.md) | Rust only for the on-robot runtime, adopted in Phase 4 | accepted |
| [0008](ADR-0008-evidence-environments.md) | Every result is labelled with the environment that produced it | accepted |
| [0009](ADR-0009-no-ros2-docker-yet.md) | No ROS 2 now; Docker only for reproducible Linux CI if needed | accepted |
| [0010](ADR-0010-bam-actuator-port.md) | BAM XL330 actuator as a reviewed in-repo port, not an installed package | accepted |
| [0011](ADR-0011-g13-and-phase3-entry.md) | G1.3 stays as written; Phase 3 starts on simulator-fidelity evidence | accepted |
| [0012](ADR-0012-ppo-library.md) | PPO library: rsl-rl-lib 5.0.1 (upstream's trainer), torch on CPU | accepted |
| [0013](ADR-0013-runtime-policy-inference.md) | Policy inference in the runtime with a std-only MLP interpreter (amends ADR-0007) | accepted |
| [0014](ADR-0014-command-channel-auth.md) | Command-channel authentication: pre-shared key HMAC-SHA256, session + sequence against replay, keyless only on loopback | accepted |
| [0015](ADR-0015-supervisor-firmware.md) | Supervisor MCU firmware: no_std Rust on the RP2040; host-tested core crate (frames, pulse map, limits, watchdog); PWM servo limits stated | accepted |
| [0016](ADR-0016-robot-status-and-ranges.md) | Missions on the robot: runtime-owned range sensors and an authenticated status stream to a separate mission client | accepted |
| [0017](ADR-0017-g41-servo-margin.md) | Accept the DS3218MG at 1.8–1.9× hip torque and about 1.4× speed margin; G4.1 closed by owner decision, its 2× criterion unchanged | accepted |
| [0018](ADR-0018-robot-packages.md) | One code base, one package per robot (`robots/<id>/`); v1 frozen at c74023e | accepted |
