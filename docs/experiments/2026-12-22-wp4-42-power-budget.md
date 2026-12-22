# Electrical budget of the DS3218MG build, standing and walking (WP4-42, G4.1)

```
env: cloud (Linux x86_64 container, 4 vCPU, MuJoCo), 2026-12-22; simulation, nothing measured on a servo
model: biped_ds3218b_heavy (1.17 kg), torque limit 1.96 N.m, no-load speed 7.0 rad/s
policy: the WP4-43 cloud policy (sha256 bpml b471fc2b...df4f07), through biped-runtime; not MAC-54
tool: scripts/power_budget.py --seconds 30 (first 2 s skipped, every physics step sampled)
data: docs/experiments/wp4-42/summary.json
```

| run | mean A | p99 A | max A | battery (1200 mAh 2S, 80 % used) | hottest winding |
|---|---|---|---|---|---|
| standing (stand pose) | 1.01 | 1.01 | 1.01 | 43.9 min | 0.02 W |
| walk, 0.15 m/s commanded | 2.51 | 6.49 | 7.22 | 21.6 min | 0.67 W (hip pitch) |
| walk, 0.25 m/s commanded | 3.20 | 6.63 | 7.90 | 17.5 min | 1.08 W (hip pitch) |
| turn in place, 0.8 rad/s commanded | 2.06 | 6.17 | 6.51 | 25.5 min | 0.58 W (hip roll) |
| all ten servos stalled | | | 25.0 | | |

Currents are at 6 V, the sum over ten servos, before the regulator. No fall and no supervisor bit in any run.

- **The 10 A regulator covers the simulated gait, with 21 % to spare at the peak.** That is thin: the
  servo's 2.5 A stall and 0.1 A idle current are seller figures, never measured.
- **It does not cover a stall.** Four stalled servos already take 10 A. A fall, or switching on far from the
  stand pose, can brown out every joint at once (RISKS R-19).
- Joint torque RMS stays below 27 % of stall, so the windings are not the limit in this model. Housing
  temperature is not modelled.
- Earlier intermediate policies peaked at up to 8.9 A, so the peak depends on the gait.
- **Reference policy MAC-54 (mac-m5, MAC-72):** 2.55 / 3.23 A mean and 6.60 / 7.18 A peak at 0.15 / 0.25 m/s,
  21.3 / 17.4 min. The same conclusions hold.

## Method note
The first version sampled once per control period, just before each new target. It missed the current peak right
after the target changes: 2.66 A instead of 5.37 A at the peak of an open-loop march (found in review). It now
samples every physics step, and a unit test covers it.

## For the parts list
- Item 5: ask for the *continuous* rating (>= 10 A) and a short-term peak of 15 A or more.
- Bring-up stage 4 measures the real supply current before the robot carries its own weight.
