# ADR-0017: Accept the DS3218MG below G4.1's 2× margin

Status: accepted (owner, 2026-12-22)

## Context
G4.1 asks for a 2× margin on joint torque and speed. For the 1.17 kg build with ten DS3218MG (1.96 N·m and
7 rad/s at 6 V, seller figures), MAC-54 (mac-m5, simulation) measured these walking maxima:

| joint | max torque | margin |
|---|---|---|
| hip pitch | 1.08 N·m | 1.8× |
| hip roll | 1.05 N·m | 1.9× |
| knee | 1.00 N·m | 2.0× |
| ankle pitch | 0.84 N·m | 2.3× |
| hip yaw | 0.42 N·m | 4.7× |

Speed is below 2× as well: hip pitch and knee p95 are 5.1–5.2 rad/s, a margin of about 1.4×. The policy was
trained under the servo's torque-speed curve and walks without falls.

## Options put to the owner
1. Accept it and keep the servo.
2. Make the frame lighter and retrain.
3. Look for a stronger, dearer servo.

## Decision
Option 1. The question of 2026-12-22 named the hip torque margin only. The speed margin was asked separately on
2026-12-23 and accepted as well.

## Consequences
- G4.1 is closed by this decision. **Its 2× criterion is not met, and is not changed** for other builds.
- Before ten servos are bought, one servo's real torque and speed are measured (WP5-11). If it falls clearly short
  of the seller's figures, this decision is reopened.
- Nothing is bought for now (owner, 2026-12-22): Phase 5 stays closed.
