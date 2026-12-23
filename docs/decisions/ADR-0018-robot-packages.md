# ADR-0018: One code base, one package per robot; v1 frozen

Status: accepted (2026-12-23; owner's direction, design in `docs/superpowers/specs/2026-12-23-v2-v3-design.md`)

## Context
The model, servo limits, runtime arguments and odometry gain of a robot are typed on every command line, and the list
of models is copied into five scripts. The owner wants v1 kept, v2 and v3 next to it, and to load the one a device needs.

## Decision
- `robots/<id>/robot.toml` describes a robot completely: body, servo, runtime arguments, sensors, policies (by sha256),
  capabilities, devices. `bipedlab.robots` loads and checks it; an unknown key is an error.
- Values in a package have no second source. Tools take `--robot <id>`; single options still override it for experiments.
- `status = "frozen"` pins a robot: its package names the release commit and the sha256 of each file it depends on.
  A test fails when one of them changes. Changing a frozen robot means a new version, not an edit.
- `bipedlab robot pack <id> --device <device>` writes one archive for that device: runtime binary, joint contract, policy,
  description and start script. Policies are not in git; pack refuses a missing or different file.
- v1 = commit c74023e, MAC-76 policy.

## Consequences
- Shared code still changes under v1. Its files are pinned here, its behaviour by the existing tests, and commit c74023e
  is the exact original.
- A pack is untested on hardware until one runs on a real device.
