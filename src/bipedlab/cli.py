"""Command line entry point: ``uv run bipedlab --help``."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from bipedlab import REPO_ROOT, robots, upstream
from bipedlab.sim import model as sim_model
from bipedlab.sim import rollout as sim_rollout

# Named shortcuts so the owner does not need to remember paths.
MODEL_ALIASES = {
    "toy": lambda: Path("simulation/custom-biped/toy_biped_v0.xml"),
    "biped": lambda: Path("simulation/custom-biped/biped_v1.xml"),
    "microduck": lambda: upstream.microduck_scene("scene.xml"),
    # Collision model the walking policy is trained on (MICRODUCK_WALK_ROBOT_CFG).
    "microduck-walk": lambda: upstream.microduck_scene("scene_walk.xml"),
}


def _resolve(model: str) -> Path:
    return MODEL_ALIASES[model]() if model in MODEL_ALIASES else Path(model)


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = _resolve(args.model)
    model, _ = sim_model.load(path)
    info = sim_model.describe(model, path)
    if args.json:
        print(json.dumps(info.to_dict(), indent=2))
        return 0
    print(
        f"{path}\n  timestep {info.timestep} s, mass {info.total_mass:.3f} kg, "
        f"nq {info.nq}, nv {info.nv}, actuators {info.nu}"
    )
    print("  actuators (kp, kv, forcerange):")
    for a in info.actuators:
        print(f"    {a.name:<20} kp={a.kp:<6g} kv={a.kv:<6g} force={a.forcerange}")
    print(f"  sensors: {', '.join(info.sensors)}")
    print(f"  keyframes: {', '.join(info.keyframes)}")
    return 0


def _cmd_stand(args: argparse.Namespace) -> int:
    path = _resolve(args.model)
    model, data = sim_model.load(path)
    result = sim_rollout.rollout(model, data, args.keyframe, args.seconds, args.hz)
    summary = {"model": str(path), "keyframe": args.keyframe, **result.summary()}
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_eval_policy(args: argparse.Namespace) -> int:
    from bipedlab import policies
    from bipedlab.sim import microduck_policy

    path = Path(args.policy)
    if not path.exists():
        path = policies.verified_path(args.policy)
    report = microduck_policy.evaluate(
        _resolve(args.model),
        path,
        init=args.init,
        post=microduck_policy.POSTPROCESS_PRESETS[args.post],
        actuator=args.actuator,
        match=microduck_policy.TrainingMatch(
            bam_delay_steps=args.bam_delay,
            vin=args.vin,
            joint_vel_lag=args.vel_lag,
            bam_kp=args.bam_kp,
        ),
        repeats=args.repeats,
        scenario_set=args.scenarios,
        seconds=args.seconds,
    )
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


def _cmd_eval_behaviours(args: argparse.Namespace) -> int:
    from bipedlab import policies
    from bipedlab.sim import microduck_behaviours

    report = microduck_behaviours.evaluate(
        policies.verified_path, names=args.only or None, actuator=args.actuator
    )
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from bipedlab import bench

    scene = _resolve(args.model)
    report: dict[str, object] = {
        "env_label": args.env_label,
        "environment": bench.environment(),
        "scene": str(scene),
        "physics_steps_per_s": round(bench.physics_steps_per_s(scene, seconds=args.seconds)),
    }
    if args.policy:
        from bipedlab import policies

        path = Path(args.policy)
        if not path.exists():
            path = policies.verified_path(args.policy)
        report["policy"] = path.name
        report["policy_loop_hz"] = round(bench.policy_loop_hz(scene, path, seconds=args.seconds))
    if args.env_workers:
        rates = {
            w: bench.batch_env_steps_per_s(scene, args.num_envs, w, seconds=args.seconds)
            for w in args.env_workers
        }
        serial = rates.get(0)
        report["batch_env"] = [
            {
                "num_envs": args.num_envs,
                "workers": w,
                "env_steps_per_s": round(r),
                "speedup_vs_serial": None if not serial else round(r / serial, 2),
            }
            for w, r in rates.items()
        ]
    print(json.dumps(report, indent=2))
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    """Interactive viewer. On macOS run with `uv run mjpython -m bipedlab.cli view ...`."""
    import time

    import mujoco
    import mujoco.viewer

    scene = _resolve(args.model)
    if args.policy:
        from bipedlab import policies
        from bipedlab.sim import microduck_policy as mp

        path = Path(args.policy)
        if not path.exists():
            path = policies.verified_path(args.policy)
        model, data = mp.load_model_for_policy(scene)
        ctrl = mp.PolicyController(
            policy=mp.OnnxPolicy(path),
            observe=mp.ObservationBuilder(model),
            post=mp.POSTPROCESS_PRESETS[args.post],
        )
        ctrl.command[0:3] = args.twist
        decimation = mp.DECIMATION
    else:
        model, data = sim_model.load(scene)
        ctrl, decimation = None, 1
    mujoco.mj_resetDataKeyframe(model, data, model.key(args.keyframe).id)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            tick = time.perf_counter()
            if ctrl is not None:
                ctrl(model, data)
                ctrl.log.clear()
            mujoco.mj_step(model, data, nstep=decimation)
            viewer.sync()
            budget = decimation * model.opt.timestep - (time.perf_counter() - tick)
            if budget > 0:
                time.sleep(budget)
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    from bipedlab import policies
    from bipedlab.sim import microduck_policy as mp
    from bipedlab.telemetry import recorder as rec

    path = Path(args.policy)
    if not path.exists():
        path = policies.verified_path(args.policy)
    command = np.zeros(mp.CMD_DIM, dtype=np.float32)
    command[0:3] = args.twist
    holder: dict[str, rec.Recorder] = {}

    def wrap(model: mujoco.MjModel, control: rec.ControlFn) -> rec.ControlFn:
        holder["r"] = rec.Recorder(model, control, command=lambda: command)
        return holder["r"]

    mp.run(
        _resolve(args.model),
        mp.OnnxPolicy(path),
        args.seconds,
        twist=tuple(args.twist),
        init=args.init,
        recorder=wrap,
        post=mp.POSTPROCESS_PRESETS[args.post],
        actuator=args.actuator,
    )
    meta = {
        "policy": path.name,
        "twist": args.twist,
        "init": args.init,
        "postprocess": args.post,
        "actuator": args.actuator,
        "env_label": args.env_label,
    }
    out = holder["r"].save(args.out, meta=meta)
    if args.html:
        from bipedlab.telemetry import report

        report.write(out)
    summary = rec.summarize(holder["r"].arrays())
    print(json.dumps({"file": str(out), **meta, "summary": summary}, indent=2))
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    from bipedlab.sim import bam_xl330
    from bipedlab.telemetry import recorder as rec

    arrays, sidecar = rec.load(args.recording)
    limit = bam_xl330.force_limit() if sidecar["meta"].get("actuator") == "bam" else None
    out = rec.profile(arrays, sidecar.get("joint_names"), args.every, limit)
    print(json.dumps({"recording": args.recording, "meta": sidecar["meta"], **out}, indent=1))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from bipedlab.telemetry import report

    print(report.write(args.recording, args.out))
    return 0


def _cmd_runtime_log(args: argparse.Namespace) -> int:
    from bipedlab.design import biped
    from bipedlab.telemetry import recorder as rec
    from bipedlab.telemetry import runtime_log

    names = [f"{s}_{j}" for s in biped.SIDES for j in biped.LEG_JOINTS]
    _, header = runtime_log.read(args.log)
    out = runtime_log.convert(
        args.log,
        args.out or Path(args.log).with_suffix(".npz"),
        joint_names=names if header["n"] == len(names) else None,
        meta={"env_label": args.env_label},
    )
    if args.html:
        from bipedlab.telemetry import report

        report.write(out)
    arrays, sidecar = rec.load(out)
    summary = rec.summarize(arrays)
    print(json.dumps({"file": str(out), "meta": sidecar["meta"], "summary": summary}, indent=2))
    return 0


def _cmd_robot_list(args: argparse.Namespace) -> int:
    for r in map(robots.load, robots.ids()):
        try:
            policy = f"policy {r.policies['walk'].task}: {r.find_policy()}"
        except robots.RobotError as e:
            policy = str(e)
        print(f"{r.id}  {r.name}  [{r.status}]\n    can: {', '.join(r.capabilities)}")
        devices = ", ".join(r.devices) or "no device, simulation only"
        print(f"    loads on: {devices}\n    {policy}")
        if changed := r.changed_files():
            print(f"    CHANGED since it was frozen: {', '.join(changed)}")
    return 0


def _cmd_robot_sim(args: argparse.Namespace) -> int:
    course = REPO_ROOT / f"simulation/courses/{args.course}.json"
    script = REPO_ROOT / "scripts/sim_robot.py"
    port = str(args.port)
    return subprocess.call([sys.executable, str(script), str(course), "--robot", args.robot,
                            "--port", port, "--env-label", args.env_label])  # fmt: skip


def _build_runtime(target: str) -> Path:
    """The runtime for another computer. It has no C code, so Rust's own linker is enough."""
    runtime = REPO_ROOT / "runtime"
    env = {**os.environ, "RUSTFLAGS": "-C linker=rust-lld"}
    subprocess.run(["cargo", "build", "--locked", "--release", "--target", target],
                   cwd=runtime, env=env, check=True)  # fmt: skip
    return runtime / "target" / target / "release/biped-runtime"


def _cmd_robot_pack(args: argparse.Namespace) -> int:
    try:
        r = robots.load(args.robot)
        device = args.device or next(iter(r.devices))
        if device not in r.devices:
            raise robots.RobotError(f"{r.id} has no device {device!r}: {', '.join(r.devices)}")
        r.find_policy()  # before a build that would be for nothing
        binary = args.binary or _build_runtime(r.devices[device].target)
        out = args.out or Path("dist") / f"biped-{r.id}-{device}.tar.gz"
        sums = robots.pack(r, device, binary, out)
    except robots.RobotError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"could not build the runtime: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"file": str(out), "sha256": robots.sha256(out), "contents": sums}, indent=2))
    return 0


POST_HELP = "robot-runtime action stage: none (upstream sim) or robotd-walking (0.9, LPF)"
POST_CHOICES = ["none", "robotd-walking"]
ACTUATOR_HELP = "joint actuator model: mjcf (position actuators) or bam (BAM XL330 M6 port)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bipedlab")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="describe a MuJoCo model (joints, actuators, sensors)")
    p.add_argument("model", help="MJCF path or alias: " + ", ".join(MODEL_ALIASES))
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("stand", help="hold a keyframe pose open-loop and report stability")
    p.add_argument("model", help="MJCF path or alias: " + ", ".join(MODEL_ALIASES))
    p.add_argument("--keyframe", default="STAND")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--hz", type=float, default=50.0)
    p.set_defaults(func=_cmd_stand)

    p = sub.add_parser("eval-policy", help="run a Microduck ONNX policy over fixed scenarios")
    p.add_argument("policy", help="ONNX path, or a file name from the policy lock")
    p.add_argument("--model", default="microduck")
    p.add_argument("--out", help="also write the JSON report here")
    p.add_argument("--init", choices=["upstream", "settle", "straight"], default="upstream")
    p.add_argument("--post", choices=POST_CHOICES, default="none", help=POST_HELP)
    p.add_argument("--actuator", choices=["mjcf", "bam"], default="mjcf", help=ACTUATOR_HELP)
    p.add_argument("--bam-delay", type=int, default=0, help="BAM command delay, physics steps")
    p.add_argument("--vin", type=float, default=7.4, help="BAM supply voltage, V")
    p.add_argument("--vel-lag", type=int, default=0, help="joint_vel observation lag, steps")
    p.add_argument("--bam-kp", type=float, default=200.0, help="BAM firmware P gain (kp_fw)")
    p.add_argument(
        "--repeats", type=int, default=1, help="runs per scenario; >1 adds perturbed starts"
    )
    p.add_argument(
        "--scenarios",
        choices=["walking", "standing", "sweep"],
        default="walking",
        help="walking: twist commands; standing: zero twist + body roll/pitch (alpha_stand); "
        "sweep: commands across the training range",
    )
    p.add_argument("--seconds", type=float, help="run every scenario this long (default: 10 s)")
    p.set_defaults(func=_cmd_eval_policy)

    from bipedlab.sim.microduck_behaviours import BEHAVIOURS

    p = sub.add_parser(
        "eval-behaviours", help="run sit/stand, ground pick, kicks and roulade policies"
    )
    p.add_argument("--only", nargs="+", choices=list(BEHAVIOURS), help="subset to run")
    p.add_argument("--out", help="also write the JSON report here")
    p.add_argument("--actuator", choices=["mjcf", "bam"], default="mjcf", help=ACTUATOR_HELP)
    p.set_defaults(func=_cmd_eval_behaviours)

    p = sub.add_parser("record", help="run a Microduck policy and save per-step telemetry")
    p.add_argument("policy", help="ONNX path, or a file name from the policy lock")
    p.add_argument("--model", default="microduck")
    p.add_argument(
        "--twist", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("VX", "VY", "WZ")
    )
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--init", choices=["upstream", "settle", "straight"], default="upstream")
    p.add_argument("--out", default="runs/record.npz")
    p.add_argument(
        "--env-label",
        default="unlabelled",
        choices=["unlabelled", "cloud", "gha-linux", "gha-macos", "mac-m5", "self-hosted"],
    )
    p.add_argument("--post", choices=POST_CHOICES, default="none", help=POST_HELP)
    p.add_argument("--html", action="store_true", help="also write an HTML report next to it")
    p.add_argument("--actuator", choices=["mjcf", "bam"], default="mjcf", help=ACTUATOR_HELP)
    p.set_defaults(func=_cmd_record)

    p = sub.add_parser("profile", help="print a text profile of a telemetry .npz (for CI logs)")
    p.add_argument("recording")
    p.add_argument("--every", type=float, default=0.5, help="timeline sample period, s")
    p.set_defaults(func=_cmd_profile)

    p = sub.add_parser("report", help="turn a telemetry .npz into a self-contained HTML report")
    p.add_argument("recording")
    p.add_argument("--out")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("runtime-log", help="convert a biped-runtime --log file to telemetry .npz")
    p.add_argument("log")
    p.add_argument("--out", help="output .npz (default: next to the log)")
    p.add_argument("--html", action="store_true", help="also write the HTML report")
    p.add_argument("--env-label", default="unlabelled", help="cloud / gha-linux / mac-m5 / hw")
    p.set_defaults(func=_cmd_runtime_log)

    p = sub.add_parser("bench", help="measure CPU simulation speed (label the environment!)")
    p.add_argument("model", nargs="?", default="microduck")
    p.add_argument("--policy", help="also time the policy-in-the-loop control rate")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument(
        "--env-workers",
        type=int,
        nargs="+",
        help="also time the RL batch env with these worker counts (0 = serial, in-process)",
    )
    p.add_argument("--num-envs", type=int, default=64, help="batch size for --env-workers")
    p.add_argument(
        "--env-label",
        required=True,
        choices=["cloud", "gha-linux", "gha-macos", "mac-m5", "self-hosted"],
    )
    p.set_defaults(func=_cmd_bench)

    p = sub.add_parser(
        "view", help="interactive MuJoCo viewer (needs a display; mjpython on macOS)"
    )
    p.add_argument("model", nargs="?", default="microduck")
    p.add_argument("--policy", help="ONNX path or locked policy name to run live")
    p.add_argument(
        "--twist", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("VX", "VY", "WZ")
    )
    p.add_argument("--post", choices=POST_CHOICES, default="none", help=POST_HELP)
    p.add_argument("--keyframe", default="STAND")
    p.set_defaults(func=_cmd_view)

    robot = sub.add_parser("robot", help="the robot versions: list, simulate, pack for a device")
    rsub = robot.add_subparsers(dest="robot_command", required=True)
    p = rsub.add_parser("list", help="every version, what it can do and where it runs")
    p.set_defaults(func=_cmd_robot_list)
    p = rsub.add_parser("sim", help="start one version as a virtual robot on a UDP port")
    p.add_argument("robot", choices=robots.ids())
    p.add_argument("--course", default="square", help="name in simulation/courses/")
    p.add_argument("--port", type=int, default=9870)
    p.add_argument("--env-label", default="unlabelled", help="cloud / gha-linux / mac-m5")
    p.set_defaults(func=_cmd_robot_sim)
    p = rsub.add_parser("pack", help="write the archive for the robot's own computer")
    p.add_argument("robot", choices=robots.ids())
    p.add_argument("--device", help="default: the first one of the package")
    p.add_argument("--binary", type=Path, help="biped-runtime for that device (default: build it)")
    p.add_argument("--out", type=Path)
    p.set_defaults(func=_cmd_robot_pack)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
