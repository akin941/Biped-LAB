# WP6-01 cloud evidence (env: cloud, 2026-12-18)

Command: the snippet in the PR description re-runs `runner.run_course_kinematic` on the
three courses with yaw bias 0 / +0.06 / -0.06 rad/s and one 3 s
`run_course_with_runtime(..., ["--controller", "stand"])` on `obstacle.json`
(biped_ds3218b_heavy). Tests: `tests/unit/test_autonomy.py`,
`tests/runtime/test_mission_runtime.py`.

Kinematic stand-in only (unicycle behind a gate mirror): this is navigator evidence,
not walking evidence. The stand-controller run only shows the channel and gate
plumbing. Walking: MAC-57.
