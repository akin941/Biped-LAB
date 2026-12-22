# A walking policy for the DS3218MG build trained in the cloud, and live missions with it (WP4-43, WP6-16)

```
env: cloud (Linux x86_64 container, 4 vCPU, CPU only), 2026-12-22; simulation only
training code: f43926d (worktree); missions: this branch
policy.onnx sha256 0edae5e8...0e3405, policy.bpml sha256 b471fc2b...df4f07 (not in git)
data: docs/experiments/wp4-43/summary.json
```

Purpose: MAC-54 exists only on the owner's Mac, so nothing that walks could run here, and ADR-0016's mission client
had only been tried on a standing robot. **MAC-54 stays the reference policy.** This one is a second, independent
result, and shows that the training can be repeated without the Mac.

## Training
All runs: 256 envs, `--dr`, seed 0, 2 workers. Heavy = `--model biped_ds3218b_heavy --joint-feedback commanded
--torque-limit 1.96 --motor-no-load-speed 7.0 --symmetry loss --mirror-loss-coeff 0.5`.

| run | from | iterations | yaw kernel std2 | result |
|---|---|---|---|---|
| A | scratch, heavy | 0-600 | 0.5 | **failed**: stops stepping (air time 0.0096 -> 0.0001), stands |
| B | scratch, `biped_v1` (MAC-14 recipe) | 0-3000 | 0.5 | walks from ~350; turn 0.8 -> 0.03 rad/s at 3000 |
| C | B at 600, heavy | 600-2100 | 0.25 | walks straight; turn 0.8 -> 0.19 |
| D | C at 1900, heavy | 1900-3300 | 0.5 | turn 0.8 -> 0.46; stopped, E was better |
| E | C at 2100, heavy | 2100-3600 | **1.0** | turn 0.8 -> 0.38 at 3000, 0.70 at 3300, 0.97 at 3600: **kept** |

- The heavy robot did not learn to walk from scratch here; it did when started from a light robot that had
  just begun to step. One seed each.
- Turning came with the widest yaw kernel. With 0.25, a robot that does not turn yet gets
  exp(-0.64 / 0.25) = 8 % of the yaw reward at a 0.8 rad/s command and hardly more for turning a little. This
  agrees with MAC-19 / 53. D and E also started from different checkpoints, so this is not a clean comparison.
- The last checkpoint of E was taken. It was not picked by mission results.

## Evaluation (`eval_biped.py --servo-dr`, 0 falls in every case)

| case | DR off | DR on | runtime observations |
|---|---|---|---|
| 0.15 m/s: vx / wz | 0.162 / +0.084 | 0.137 / +0.045 | 0.164 / +0.085 |
| 0.25 m/s: vx / wz | 0.254 / +0.034 | 0.216 / -0.010 | 0.256 / +0.038 |
| zero command: wz | +0.110 | +0.067 | +0.112 |
| turn 0.8 rad/s: wz | 0.962 | 0.783 | 0.973 |

- No fall with foot friction 0.5 / 1.5, pushes forward and sideways, or 20 / 40 / 60 ms latency (vx at 0.15:
  0.138 / 0.119 / 0.105).
- Highest joint torque 1.05 N.m (ankle pitch) of 1.96.
- **Worse than MAC-54:** the zero-command turn (0.11 rad/s) and the drift at 0.15 (0.084) miss MAC-54's 0.08 bar.
  Uneven floor and supply sag were not tested.

## Live missions: planner in its own process, knows only the status stream (MAC-71's courses)
`sim_robot.py` + `robot_mission.py`, `--hold-still 0.5:0.5`, gyro bias 0.005 rad/s, odometry gain 1.12 (measured as in
MAC-58, before these runs).

| mission | done | falls / bits / contacts | min clearance | position error (allowed) | time |
|---|---|---|---|---|---|
| square | 6/6 | 0 / 0 / 0 | no boxes | 0.085 m (0.473) | 28.2 s |
| obstacle | 2/2 | 0 / 0 / 0 | 0.238 m | 0.047 m (0.260) | 14.3 s |
| doorway | 3/3 | 0 / 0 / 0 | 0.255 m | 0.047 m (0.285) | 18.5 s |
| "2 metre ileri git, sola dön, 1 metre ileri, eve dön" | 5/5 | 0 / 0 / 0 | no boxes | 0.188 m (0.573) | 30.3 s |

0 deadline misses. The live page followed a further doorway run in Chromium without errors.

**Where the error is measured from matters.** `--hold-still` does not act before the first walk (by design,
MAC-68), so this policy had already turned 12-13 deg on the spot in the 2 s before the client connected. The
client's origin is where the robot stands then. Subtracting the two end poses directly gave 0.48 m on the obstacle
course, over the limit, for a run whose odometry was right to 5 cm. `scripts/compare_mission.py` compares both in the
client's frame. The boxes do not turn with the robot, so the client must start within a few seconds.

An earlier checkpoint that turned at only 0.23 rad/s (D at 2600) also finished all three courses, in 56-71 s and with
slew-limit events (0x400) in two of them.

## Random courses (planner in the simulator loop, as MAC-61 to 63)
`nav_benchmark.py --seeds 0:40 --sensor tof3 --pose odometry --odom-vx-gain 1.12`: **40 / 40**, 0 falls, 0 bits, 0
contacts, min clearance 0.118 m, position error at most 0.20 m. No moving boxes, no tours.
