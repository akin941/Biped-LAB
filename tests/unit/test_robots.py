"""ADR-0018: robot packages, the frozen v1, and the archive for a device."""

import argparse
import hashlib
import subprocess
import sys
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

from bipedlab import REPO_ROOT, robots
from bipedlab import cli as main_cli
from bipedlab.autonomy import cli

ARM = b"\x7fELF\x02\x01" + bytes(12) + b"\xb7\x00" + b"program"


@pytest.fixture
def policies(tmp_path, monkeypatch):
    """A stand-in policy file; the packages are made to expect its hash."""
    d = tmp_path / "policies"
    d.mkdir()
    for r in robots.ids():
        (d / f"{r}-walk.bpml").write_bytes(b"weights")
    monkeypatch.setenv(robots.POLICY_DIR_ENV, str(d))
    load = robots.load

    def patched(robot, root=robots.ROBOTS):
        r = load(robot, root)
        walk = r.policies["walk"]
        r.policies["walk"] = replace(walk, sha256=hashlib.sha256(b"weights").hexdigest())
        return r

    monkeypatch.setattr(robots, "load", patched)
    return d


def write(tmp_path, change=lambda s: s, robot="v1"):
    text = (robots.ROBOTS / robot / "robot.toml").read_text()
    new = change(text)
    (tmp_path / robot).mkdir()
    (tmp_path / robot / "robot.toml").write_text(new)
    return tmp_path


def test_every_package_loads_and_v1_is_as_it_was_frozen():
    assert {"v1", "v2", "v3"} <= set(robots.ids())
    for r in map(robots.load, robots.ids()):
        assert r.changed_files() == []
        assert r.range_sensor in cli.SENSORS and r.model in map(Path, cli.MODELS.values())
    v1 = robots.load("v1")
    assert v1.status == "frozen"
    assert v1.release_commit == "c74023e9c4f371235707a6b6d54ed962cf9230dd"
    assert v1.policies["walk"].sha256.startswith("2d57299c953c2a7f")
    assert (v1.torque_limit, v1.no_load_speed) == (1.96, 7.0)
    # The package itself: editing v1 is a decision, not a side effect.
    assert robots.sha256(robots.ROBOTS / "v1/robot.toml") == V1_PACKAGE


def test_the_runtime_gets_the_same_joint_contract_from_the_file_as_from_the_model():
    import mujoco

    from bipedlab import runtime_bridge as rb

    for r in map(robots.load, robots.ids()):
        model = mujoco.MjModel.from_xml_path(str(r.model))
        cfg = rb.BridgeConfig(torque_limit=r.torque_limit)
        assert rb.SimBridge(model=model, cfg=cfg).hello() == r.hello.read_bytes()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("torque_limit = 1.96", "torque_limt = 1.96", "torque_limit is missing"),
        ("camera = false", "camera = false\nlidar = true", "unknown lidar"),
        ("torque_limit = 1.96", "torque_limit = -1", "must be positive"),
        ("camera = false", 'camera = "no"', "must be bool"),
        ('id = "v1"', 'id = "v7"', "id is 'v7'"),
        ('status = "frozen"', 'status = "development"', "only that, has release_commit"),
        ("schema = 1", "schema = 2", "schema 2"),
        ("simulation/custom-biped/biped_ds3218b_heavy.xml", "../../etc/passwd", "outside"),
        ("[policy.walk]", "[policy.run]", r"\[policy.walk\] is missing"),
        ("schema = 1", "schema = ", "Invalid"),
    ],
)
def test_wrong_packages_are_refused(tmp_path, old, new, message):
    root = write(tmp_path, lambda s: s.replace(old, new, 1))
    with pytest.raises(robots.RobotError, match=message):
        robots.load("v1", root)
    with pytest.raises(robots.RobotError, match="no robot 'v9'; there are: v1"):
        robots.load("v9", root)


def test_only_the_named_policy_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv(robots.POLICY_DIR_ENV, str(tmp_path))
    r = robots.load("v2")
    monkeypatch.setattr(robots, "REPO_ROOT", tmp_path)  # no runs/ here
    with pytest.raises(robots.RobotError, match="MAC-76.*not found"):
        r.find_policy()
    (tmp_path / "v2-walk.bpml").write_bytes(b"another policy")
    with pytest.raises(robots.RobotError, match="is not the MAC-76 policy"):
        r.find_policy()


def test_pack_holds_what_the_device_needs_and_is_reproducible(tmp_path, policies):
    (tmp_path / "arm").write_bytes(ARM)
    r = robots.load("v1")
    a, b = tmp_path / "a.tar.gz", tmp_path / "x/b.tar.gz"
    sums = robots.pack(r, "pi-zero-2w", tmp_path / "arm", a)
    robots.pack(r, "pi-zero-2w", tmp_path / "arm", b)
    assert a.read_bytes() == b.read_bytes()
    with tarfile.open(a) as tar:
        got = {m.name.split("/")[1]: (tar.extractfile(m).read(), m.mode) for m in tar}
    assert set(got) == {*sums, "SHA256SUMS"}
    assert got["biped-runtime"] == (ARM, 0o755) and got["walk.bpml"][0] == b"weights"
    for name, h in sums.items():
        assert hashlib.sha256(got[name][0]).hexdigest() == h
        assert f"{h}  {name}\n" in got["SHA256SUMS"][0].decode()
    start = got["start.sh"][0].decode()
    assert "--joint-feedback commanded --hold-still 0.5:0.5" in start
    assert '--torque-fraction "${TORQUE:-0.3}"' in start and "{" not in start.replace("${", "")
    # It asks for what it cannot know, and never listens on the network without a key.
    (tmp_path / "start.sh").write_text(start)
    run = subprocess.run(["sh", str(tmp_path / "start.sh")], capture_output=True, text=True, env={})
    assert run.returncode != 0 and "SERVO_PORT" in run.stderr
    env = {"SERVO_PORT": "/dev/null", "IMU": "upright"}
    run = subprocess.run(
        ["sh", str(tmp_path / "start.sh")], capture_output=True, text=True, env=env
    )
    assert run.returncode != 0 and "COMMAND_KEY" in run.stderr


def test_pack_refuses_the_wrong_device_program_or_a_changed_v1(tmp_path, policies, monkeypatch):
    r = robots.load("v1")
    out = tmp_path / "o.tar.gz"
    with pytest.raises(robots.RobotError, match="no device 'pi-5'"):
        robots.pack(r, "pi-5", tmp_path, out)
    (tmp_path / "x86").write_bytes(ARM.replace(b"\xb7", b"\x3e"))
    with pytest.raises(robots.RobotError, match="not a program for Raspberry Pi"):
        robots.pack(r, "pi-zero-2w", tmp_path / "x86", out)
    r.frozen["hardware/calibration/biped_ds3218.hello"] = "0" * 64
    with pytest.raises(robots.RobotError, match="frozen, but these changed: hardware"):
        robots.pack(r, "pi-zero-2w", tmp_path / "x86", out)
    assert not out.exists()


def parse(monkeypatch, *argv, controller=False):
    p = argparse.ArgumentParser()
    if controller:
        cli.add_robot_arguments(p)
        p.add_argument("--controller", default="stand")
    else:
        cli.add_arguments(p)
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    return cli.parse(p)


def test_robot_option_sets_everything_and_typed_options_win(policies, monkeypatch):
    a = parse(monkeypatch, "--robot", "v1", "--", "--log", "f")
    assert (a.model, a.torque_limit, a.motor_no_load_speed) == ("biped_ds3218b_heavy", 1.96, 7.0)
    assert (a.sensor, a.odom_vx_gain) == ("tof3", 1.07)
    walk = f"policy:{policies / 'v1-walk.bpml'}"
    want = ["--controller", walk, "--joint-feedback", "commanded", "--hold-still", "0.5:0.5"]
    assert a.runtime_args == [*want, "--log", "f"]
    a = parse(monkeypatch, "--robot", "v1", "--torque-limit", "1.5", "--sensor", "fan31")
    assert (a.torque_limit, a.sensor, a.odom_vx_gain) == (1.5, "fan31", 1.07)
    a = parse(monkeypatch, "--robot", "v1", controller=True)  # scripts/sim_robot.py
    assert a.controller == walk and "--controller" not in a.runtime_args
    a = parse(monkeypatch)  # without it nothing changed
    assert a.torque_limit is None and a.runtime_args == [] and a.sensor == "fan31"


def test_a_robot_with_a_motor_per_joint(tmp_path, policies, monkeypatch):
    a = parse(monkeypatch, "--robot", "v3")
    assert (a.model, a.motors, a.torque_limit) == ("biped_v3", "biped_v3", None)
    assert "--hold-still" not in a.runtime_args  # its fixed pose let v3 fall over (WP8-02)
    root = write(tmp_path, lambda s: s.replace('motors = "biped_v3"', 'motors = "x"'), "v3")
    with pytest.raises(robots.RobotError, match="motors must be one of biped_v3"):
        robots.load("v3", root)
    (root / "v3/robot.toml").write_text(
        (robots.ROBOTS / "v3/robot.toml")
        .read_text()
        .replace('motors = "biped_v3"', 'motors = "biped_v3"\ntorque_limit = 1.0')
    )
    with pytest.raises(robots.RobotError, match="unknown torque_limit"):
        robots.load("v3", root)


def test_kinematic_runs_need_no_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(robots.Robot, "find_policy", lambda *_: pytest.fail("not needed"))
    assert parse(monkeypatch, "--robot", "v1", "--kinematic").sensor == "tof3"


def test_command_line_lists_and_packs(tmp_path, policies, capsys):
    assert main_cli.main(["robot", "list"]) == 0
    out = capsys.readouterr().out
    assert "v1  Walker  [frozen]" in out and "v2  Listener  [development]" in out
    (tmp_path / "arm").write_bytes(ARM)
    cmd = ["robot", "pack", "v1", "--binary", str(tmp_path / "arm"), "--out"]
    assert main_cli.main([*cmd, str(tmp_path / "p.tar.gz")]) == 0
    assert tarfile.is_tarfile(tmp_path / "p.tar.gz")
    assert main_cli.main(["robot", "pack", "v2", "--device", "pi-zero-2w"]) == 2
    assert "refused: v2 has no device" in capsys.readouterr().err


def test_scripts_take_the_package():
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/robot_mission.py"), "127.0.0.1:1",
         "--say", "2 metre ileri git", "--package", "v1", "--dry-run"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr


V1_PACKAGE = "33105e197b697f4daceb70c24f1b7c2eb58b60a95723d36d8f90794e54018928"
