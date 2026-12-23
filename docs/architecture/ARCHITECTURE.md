# Architecture proposal

Status: section 1 is the Phase 0 target; the component table and the layout were brought up to
date on 2026-12-22. Decisions referenced as ADR-xxxx.

## 1. System view (target, Phase 5+)

```
┌────────────────────── High-level compute (Linux SBC, optional) ─────────────────────┐
│ planner / LLM agent / perception (camera, ToF)        telemetry & logging           │
│        │ typed bounded commands (vx, vy, wz, posture, behaviour)                     │
│        ▼                                                                             │
│ command gate ──► locomotion policy (ONNX, 50 Hz) ──► joint targets                   │
└───────────────────────────────────────┬─────────────────────────────────────────────┘
                                        │ UART/CAN/SPI, framed + CRC, heartbeat
┌───────────────────────────────────────▼──────────── Low-level controller (MCU) ─────┐
│ safety supervisor: joint/vel/torque/temp/voltage limits, tilt, watchdog             │
│ servo bus driver, IMU read, state estimate                                          │
└───────────────────────────────────────┬─────────────────────────────────────────────┘
                                        ▼
                 servos ◄── motor power ◄── hardware e-stop (independent)
```
ADR-0006 governs the layering. In simulation, MuJoCo replaces the MCU + servos and
the same command → policy → actuator interfaces are kept.

## 2. Software components (repo)

| Component | Path | Phase | Language |
|---|---|---|---|
| Upstream pinning/fetch | `upstream.lock.toml`, `src/bipedlab/upstream.py` | 0 | Python |
| Model inspection | `src/bipedlab/sim/model.py`, `bipedlab inspect` | 0–1 | Python |
| Rollouts + stability metrics | `src/bipedlab/sim/rollout.py`, `bipedlab stand` | 1 | Python |
| Microduck policy runner (61/14 contract) | `src/bipedlab/sim/microduck_policy.py`, `bipedlab eval-policy` | 1 | Python |
| Pretrained policy provenance | `learning/policies/*.lock.toml`, `src/bipedlab/policies.py` | 1 | Python |
| BAM actuator port | `src/bipedlab/sim/bam_xl330.py` | 1 | Python |
| Telemetry recorder, HTML reports, sim-vs-real report, live page | `src/bipedlab/telemetry/` | 2, 5 | Python |
| Training envs (batched MuJoCo, DR, servo curves), PPO, evaluation | `src/bipedlab/rl/`, `scripts/train_ppo.py`, `scripts/eval_*.py` | 3 | Python |
| Sizing, actuator survey, electrical budget | `src/bipedlab/design/` | 4 | Python |
| Custom biped models | `simulation/custom-biped/` | 4 | MJCF |
| Robot runtime (gate, controller incl. learned policy, safety supervisor, sensors, servo links) | `runtime/` crate `biped-runtime`; sim side `src/bipedlab/runtime_bridge.py` | 4–6 | Rust + Python |
| Command and status channel (ADR-0014, ADR-0016) | `runtime/src/channel.rs`, `runtime/src/status.rs`, `src/bipedlab/command_channel.py` | 4–6 | Rust + Python |
| Autonomy: mission schema, navigator, odometry, phrases, live client (ADR-0006, ADR-0016) | `src/bipedlab/autonomy/`, `simulation/courses/` | 6 | Python |
| Safety supervisor firmware (RP2040, ADR-0015) | `firmware/supervisor-core/`, `firmware/supervisor-rp2040/` | 5 | Rust |
| BOM, frame, calibration files | `hardware/` | 4–5 | — |
| Brain: spoken Turkish to intents, speech input, lasting robot session, assistant, following, seeing, teaching | `src/bipedlab/brain/`, `scripts/talk.py` | 7 | Python |
| Robot packages: which body, servos, policy and device (ADR-0018) | `robots/<id>/robot.toml`, `src/bipedlab/robots.py` | 7 | TOML + Python |

## 3. Repository layout

```
AGENTS.md  CLAUDE.md  README.md  LICENSE  NOTICE
upstream.lock.toml               pinned upstream shas
pyproject.toml  uv.lock          pinned Python env
src/bipedlab/                    our Python package (sim, policies, cli)
simulation/
  custom-biped/                  our own MJCF models (toy_biped_v0 = CI fixture)
  microduck/                     notes/configs for the upstream model (no meshes)
  courses/                       navigation courses (mission + obstacles)
learning/
  policies/                      policy lockfiles (weights cached, gitignored)
runtime/                         Rust crate biped-runtime (runs on the Pi)
firmware/                        supervisor-core, supervisor-rp2040 (run on the RP2040)
robots/                          one package per robot version (v1 frozen)
hardware/                        bom, calibration
tests/unit  tests/smoke          pytest tiers (see docs/testing)
scripts/                         fetch_upstream.py, fetch_policies.py
docs/
  architecture/ decisions/ research/ roadmap/ testing/ security/
  handoffs/ learning/ (Turkish) experiments/ (evidence)
third_party/                     gitignored pinned checkouts
```
Deviation from the brief's sketch: `roadmap/`, `testing/`, `security/`, `handoffs/`
added under `docs/`; training code lives in `src/bipedlab/rl/`, not under `learning/`.

## 4. Data flow in simulation (Phase 1)

```
pinned MJCF ─► MjModel (dt 0.005) ─► MjData
                    ▲                    │ sensors, qpos/qvel
                    │ ctrl = DEFAULT_POSE + action
              PolicyController ◄─ ObservationBuilder (61) ◄─┘
                    │ ONNX (CPU EP) action (14)
                    ▼
              RolloutResult + metrics (fall, tilt, speed) ─► JSON report
```

## 5. Interfaces to keep stable

- **Policy contract** `obs[1,61] float32 → actions[1,14]`; slices in
  `microduck_policy.OBS_SLICES`. Our own robot defines its own contract
  (likely smaller), versioned in a schema file.
- **Rollout report** JSON: environment label, versions, scenario metrics.
- **Command schema** (Phase 4): typed, bounded high-level commands (ADR-0006).
