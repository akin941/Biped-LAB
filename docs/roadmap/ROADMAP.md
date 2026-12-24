# Roadmap

Each phase has entry criteria, exit gate, and required evidence labels (ADR-0008).
Tasks are in [BACKLOG.md](BACKLOG.md). A phase gate is closed only when every
gate item has evidence in the named environment.

## Phase 0 — Research and foundation  *(status: closed; CI green on main)*
- **Entry:** empty repo.
- **Deliver:** verified research, ADRs, architecture, backlog, CI, security plan, handoff doc.
- **Exit gate:**
  - G0.1 research reports with V/U labels for 15 topics — `cloud` ✅
  - G0.2 CI green on main: static, unit, smoke on `gha-linux` and `gha-macos`, security scan
  - G0.3 owner can read README (Turkish) and know what is next

## Phase 1 — Existing Microduck simulation
- **Entry:** G0.2.
- **Exit gate:**
  - G1.1 official model loads and steps deterministically — `gha-linux`, `gha-macos`, `mac-m5`
  - G1.2 official `alpha_walking`/`alpha_stand` run through our 61/14 runner, contract verified — `gha-linux`
  - G1.3 with the BAM actuator, `alpha_stand` stands ≥ 20 s and `alpha_walking` tracks
    vx = 0.2 m/s within ±30 % over 10 s without falling — `gha-linux` and `mac-m5`
    - Status 2026-10-26 (`gha-linux`): **fails** with the official `alpha_walking`; its own
      upstream sim eval gives 0.4 → 0.17 m/s, which we reproduce (0.155). The gate stays as
      written; it needs a better policy (see `docs/experiments/2026-10-26-wp1-13-walking-command-response.md`).
    - Status 2026-12-22 (`cloud`): **fails** also with `velstand.onnx` v8, the walking policy
      robotd ships: it stands 20 s with 0 falls, but 0.2 m/s gives 0.030–0.034 m/s with BAM
      (WP1-14, `docs/experiments/2026-12-22-wp1-14-velstand.md`). The gate stays as written;
      our `model_19700` meets its thresholds (G3.3).
  - G1.4 walking, turning, sit/stand, recovery behaviours characterized in a report — `gha-linux`
  - G1.5 interactive viewer of the policy on the M5 — `mac-m5`
  - G1.6 cross-check against the official HF Space visually (owner) — `mac-m5`

## Phase 2 — Observability
- **Entry:** G1.2.
- **Exit gate:**
  - G2.1 telemetry recorder: joints, IMU, commanded vs measured velocity, obs/actions,
    control period jitter, falls, actuator effort (Σ|τ·ω|), sim speed — `gha-linux`
  - G2.2 self-contained HTML/plot report per run, readable without code — `gha-linux`, reviewed by owner
  - G2.3 Turkish guide explaining every plot — owner sign-off

## Phase 3 — Reinforcement learning
- **Entry:** G2.1 and simulator fidelity per ADR-0011 (G1.3 fails with the official
  policy for a policy reason; its threshold is the bar for G3.3).
- **Exit gate:**
  - G3.1 gymnasium env reproducing the 61/14 contract, validated by running the official
    policies inside it and reproducing upstream's numbers (stand body tilt ±10°,
    walk 0.4 → 0.17 m/s, ADR-0011) — `gha-linux`
  - G3.2 PPO smoke train (≤ 5 min) in CI-nightly; reward increases — `gha-linux`
  - G3.3 a policy trained from scratch on the M5 (CPU/MPS measured) stands and walks
    forward per G1.3 thresholds — `mac-m5`
    - Met (mac-m5, 2026-11-19, MAC-32): `model_19700` on BAM, 0.2 m/s → 0.168–0.170
      (G1.3 ±30 %), 30 s stand, 0 falls, on consecutive checkpoints. Lineage: MAC-06
      (from scratch on the M5, MJCF actuators), then BAM fine-tunes MAC-15 → MAC-32; no
      upstream weights. Turning on BAM is still open (WP3-20).
  - G3.4 domain-randomization ablation report (with vs without) — `mac-m5`
    - Done (mac-m5, 2026-11-20, MAC-34): model_19700 (trained with DR) vs a no-DR fine-tune.
      Under DR the DR policy keeps 0.2 → 0.171–0.174 with 0 falls; the no-DR one falls 4 of
      24 and its yaw doubles. See 2026-11-20-mac34-microduck-dr-ablation-onnx.md.
  - G3.5 export to ONNX and run in the same runner — `mac-m5` + `gha-linux`
    - `gha-linux` part (WP3-09, 2026-11-06): every nightly `ppo-smoke` policy is exported
      and run through `bipedlab eval-policy` (the official policies' runner, BAM). The
      `mac-m5` part: met (2026-11-20, MAC-34). model_19700's ONNX meets G1.3 through
      `bipedlab eval-policy` on the M5.
  - Every run records config, seed, git sha, metrics, artifact sha256.

## Phase 4 — Original biped in simulation
- **Entry:** G3.3.
- **Exit gate:**
  - G4.1 requirements + engineering calcs: mass budget, CoM, joint torque/speed from
    sim (peak & RMS with margin ≥ 2×), power, battery, thermal — reviewed by owner
  - G4.2 original MJCF (6–10 DoF, 20–30 cm), no third-party geometry — `gha-linux`
  - G4.3 trained policy walks in sim with DR; robustness report (pushes, friction, latency) — `mac-m5`
  - G4.4 Rust runtime drives the sim through a socket bridge at 50 Hz with the safety
    supervisor model — `gha-linux` + `mac-m5`
  - G4.5 BOM draft and actuator selection with cost — owner decision
  - Status (2026-12-22): G4.2, G4.3, G4.4 met; G4.1 closed by owner decision below its 2×
    margin (ADR-0017); G4.5 servo picked (10 × DS3218MG, 2026-11-23), owner decided on 2026-12-22 not to
    buy anything for now, so Phase 5 does not start. Reference policy for that build:
    MAC-76 (MAC-54 averaged with its mirror image) on `biped_ds3218b_heavy` (1.17 kg), 0 falls,
    vx ≥ 87 %, every joint ≤ 1.07 N·m, clean through the runtime (mac-m5). Turkish summary: `docs/learning/06-faz4-durumu.md`.
- **Owner gate:** explicit approval required before any purchase.

## Phase 5 — Physical prototype
- **Entry:** Phase 4 gate + owner purchase approval.
- **Exit gate (all `hw`):** e-stop test, single-joint calibration, suspended motion,
  supported standing, first steps, sim-to-real comparison report.
  Simulation evidence never closes these.

## Phase 6 — Autonomous behaviours
- Obstacle detection, navigation, perception, voice, planner integration via the
  bounded command schema (ADR-0006). Detailed gates defined at Phase 5 exit.
- Sim-only groundwork while parts wait (2026-12-18): WP6-01 bounded mission schema +
  navigator + simulated range fan, driving the runtime through the authenticated command
  channel; walking runs = MAC-57.
- Status 2026-12-22, all in simulation: dead reckoning instead of the oracle pose, three ToF
  sensors, obstacle memory, tours, typed commands (WP6-02 … WP6-13; latest walking evidence
  mac-m5 MAC-63 / 67 / 69). The planner now runs outside the simulator and knows only the
  robot's status stream (ADR-0016, WP6-15 … 17; walking in the cloud with the WP4-43 policy, with
  MAC-54 = MAC-71).
  Weak spot: two moving boxes, 25 / 40 (MAC-66). Open for hardware: the ToF driver has never
  met a real sensor.

## Versions (from 2026-12-23)
Design: `docs/superpowers/specs/2026-12-23-v2-v3-design.md`, ADR-0018. Phases 0-6 above built **v1**, frozen at commit
c74023e. Phase 5 (hardware) waits for a purchase decision and applies to v1 and v2, which share a body.

## Phase 7 — v2: it listens, follows and knows things
- **Entry:** v1 frozen in its own package.
- **Exit gate:** all on the owner's own devices, nothing sent to the internet:
  - G7.1 one code base, packages for each version; v1 loads and behaves as frozen
  - G7.2 spoken Turkish commands move the simulated robot; a misheard or unknown sentence moves nothing; "dur" always works
  - G7.3 "beni takip et": follows a person in simulation with a camera, keeps its distance, stops when it loses them
  - G7.4 names common objects, and recognises an object it was taught by name
- `hw` runs of the same programs wait for the purchase decision.

## Phase 8 — v3: real size and acrobatics, simulation only
- **Entry:** G7.1. It does not wait for the rest of Phase 7.
- **Exit gate:**
  - G8.1 a body of 1.0 m or more with joint torque and speed of motors that exist; sizing and cost reported
  - G8.2 walks through the same runtime and safety supervisor as v1
  - G8.3 jumps and lands; then a back flip and a front flip, landed and standing, within the motor limits
- No purchase is planned for this phase.
- Status (2026-12-23): G8.1 and G8.2 met in the cloud (1.22 m, RobStride 03 / 04, `hardware/bom/biped_v3_bom.md`;
  walks a 1 m square, `docs/experiments/2026-12-23-wp8-02-v3-walks.md`). G8.3 met in the
  training environment, not through the runtime: both flips land and stand (`docs/experiments/2026-12-23-wp8-03-flips.md`).
