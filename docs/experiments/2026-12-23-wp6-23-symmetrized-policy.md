# Removing a policy's drift by averaging it with its mirror image (WP6-23)

```
env: cloud (4 vCPU, CPU only), 2026-12-23; simulation only
source policy: WP4-43 (onnx 0edae5e8...); for MAC-54 see MAC-76
data: docs/experiments/wp6-23/summary.json
```

## Problem
MAC-54 swings 4-8 deg to the right when it starts to walk, which sends the live doorway mission round the wall. The
cloud policy drifts to the left instead, 3.3 deg/s. Two fine-tunes of it with a stronger mirror loss only moved the
drift (about -4 and +4 deg/s after 500 iterations), so they were stopped.

## Method
`scripts/symmetrize_policy.py` writes `(pi(o) + mirror(pi(mirror(o)))) / 2` as one ordinary MLP of twice the width. No
training, no runtime change. A policy that is exactly symmetric has no preferred side; what is left comes from
which foot happens to step first.

## Result (criteria were set before the runs)

| criterion | WP4-43 | symmetrized |
|---|---|---|
| mean yaw in the first second, at most 2 deg | 1.7 to 3.8 | **-0.3 to 0.0**: met |
| steady drift, at most 1.5 deg/s | 3.3 to 4.0 | **0.2**: met |
| 0 falls with servo errors, DR, pushes, friction, 20-60 ms latency | 0 | 0: met |
| vx at least 86 % of the command, DR on | 86-91 % | 87-91 %: met |
| turn 0.8 rad/s gives at least 0.5 | 0.78-0.97 | 0.73-0.87: met |
| live doorway through the gap (< 3.2 m), client after 2 / 6 / 15 s | 2.86 (old runtime) | 2.96 / 3.07 / 3.05 m: met |

Highest joint torque 1.09 N.m (hip pitch). With a supply sag of up to 15 %: 0 falls on the flat, before and after. Uneven floor,
of 8 runs: 5 mm 1 fall before, 0 after; 10 mm 7 and 8; 20 mm 8 and 8.

## What it does not improve

| 3 ToF, odometry | WP4-43 | symmetrized |
|---|---|---|
| static, seeds 0-39 | 40 / 40 | 39 / 40 (one clearance of 0.085 m, no contact) |
| 2 moving boxes, seeds 0-39 | 26 / 40, 1 fall | 23 / 40, 0 falls |
| tour of 3, seeds 0-19 | 20 / 20 | 20 / 20 |

The differences are within what 40 courses can tell apart. The live `crossing` course (moving boxes) failed with 0.051 m
clearance; moving boxes stay the weak spot (MAC-66). The odometry already corrects for drift through the gyro, so
less drift does not show up as more passed courses.

Cost: four times the weights, 0.35 ms per period instead of 0.09 ms here. The Pi Zero 2 W has not been measured.

## Status
Applied to MAC-54 on the owner's Mac (MAC-76, mac-m5): every criterion met, the live doorway goes through the gap
(2.82 / 2.90 m instead of 7.00 / 6.66 m). The result is the new reference policy.
