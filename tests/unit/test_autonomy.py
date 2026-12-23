"""WP6-01: bounded missions, navigator, range sensing and the kinematic stand-in."""

import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np
import pytest

from bipedlab import command_channel as cc
from bipedlab.autonomy import mission as ms
from bipedlab.autonomy import navigator as nv
from bipedlab.autonomy import runner, world
from bipedlab.rl import biped_velocity_env as bve

ROOT = Path(__file__).resolve().parents[2]
COURSES = sorted((ROOT / "simulation/courses").glob("*.json"))


def _clearance_ok(r: dict) -> bool:
    """Static courses: plain clearance; moving obstacles: clearance while approaching."""
    key = "min_clearance_at_fault_m" if r["moving_obstacles"] else "min_clearance_m"
    return r[key] is None or r[key] >= 0.10


def test_parse_valid_mission():
    steps = ms.parse_mission_json(
        '[{"go_to": {"x": 1, "y": -0.5}}, {"turn_to": {"heading_deg": 90}},'
        ' {"walk": {"vx": 0.15, "wz": 0, "seconds": 2}}, {"stop": {}}]'
    )
    assert steps == [ms.GoTo(1.0, -0.5), ms.TurnTo(90.0), ms.Walk(0.15, 0.0, 2.0), ms.Stop()]


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        "[]",
        '[{"fly": {}}]',
        '[{"go_to": {"x": 1}}]',  # missing y
        '[{"go_to": {"x": 1, "y": 0, "speed": 3}}]',  # unknown field
        '[{"go_to": {"x": true, "y": 0}}]',  # bool is not a number
        '[{"go_to": {"x": "1", "y": 0}}]',
        '[{"go_to": {"x": NaN, "y": 0}}]',
        '[{"go_to": {"x": Infinity, "y": 0}}]',
        '[{"go_to": {"x": 21, "y": 0}}]',
        '[{"walk": {"vx": 0.4, "wz": 0, "seconds": 1}}]',  # faster than the schema allows
        '[{"walk": {"vx": 0.1, "wz": 0, "seconds": -1}}]',
        '[{"stop": {}, "walk": {}}]',
        '[{"joint_targets": {"knee": 1.0}}]',
        "not json",
    ],
)
def test_parse_refuses_anything_outside_the_schema(text):
    with pytest.raises(ms.MissionError):
        ms.parse_mission_json(text)


def test_parse_refuses_long_missions():
    with pytest.raises(ms.MissionError, match="at most"):
        ms.parse_mission([{"stop": {}}] * (ms.MAX_STEPS + 1))


def test_schema_walk_limits_sit_inside_the_gate():
    assert world.GATE_MAX[0] > ms.MAX_WALK_VX and world.GATE_MAX[2] > ms.MAX_WALK_WZ


def test_gate_mirror_matches_runtime_gate():
    src = (ROOT / "runtime/src/gate.rs").read_text()
    block = src[src.index("impl Default for GateLimits") :]

    def fields(name):
        sub = block[block.index(f"{name}: Command") :]
        return tuple(float(re.search(rf"{k}: ([0-9.]+)", sub).group(1)) for k in ("vx", "vy", "wz"))

    assert fields("max") == world.GATE_MAX == cc.MAX
    assert fields("rate") == world.GATE_RATE
    assert float(re.search(r"timeout_s: ([0-9.]+)", block).group(1)) == world.GATE_TIMEOUT_S


def test_wrap():
    assert nv.wrap(3 * math.pi / 2) == pytest.approx(-math.pi / 2)
    assert nv.wrap(-0.1) == pytest.approx(-0.1)


def test_corridor_clearance_sees_only_what_is_in_the_robot_width():
    angles = np.radians([-30.0, 0.0, 30.0])
    ranges = np.array([0.5, 2.0, 2.0])  # one hit 0.25 m to the right, 0.43 m ahead
    assert nv.corridor_clearance(0.0, ranges, angles, 2.0, 0.14) == 2.0
    assert nv.corridor_clearance(0.0, ranges, angles, 2.0, 0.3) == pytest.approx(
        0.5 * math.cos(math.radians(30))
    )


def test_turn_to_turns_the_short_way_and_finishes():
    nav = nv.Navigator([ms.TurnTo(-90.0)])
    vx, wz = nav.update(0.0, nv.Pose2D(0, 0, 0), None)
    assert vx == 0 and wz < 0
    assert nav.update(0.1, nv.Pose2D(0, 0, math.radians(-88)), None) == (0.0, 0.0)
    assert nav.status.done


def test_go_to_slows_near_the_goal_and_stops_inside_tolerance():
    nav = nv.Navigator([ms.GoTo(1.0, 0.0, 0.1)])
    far = nav.update(0.0, nv.Pose2D(0, 0, 0), None)
    near = nav.update(0.1, nv.Pose2D(0.8, 0, 0), None)
    assert far[0] == pytest.approx(nav.lim.vx_max) and 0 < near[0] < far[0]
    assert nav.update(0.2, nv.Pose2D(0.95, 0, 0), None) == (0.0, 0.0) and nav.status.done


def test_go_to_turns_in_place_when_the_goal_is_behind():
    nav = nv.Navigator([ms.GoTo(-1.0, 0.0)])
    vx, wz = nav.update(0.0, nv.Pose2D(0, 0, 0), None)
    assert vx == 0 and abs(wz) == nav.lim.wz_max


def test_walk_refuses_to_walk_into_a_wall():
    fan = nv.RangeFan.default()
    nav = nv.Navigator([ms.Walk(0.15, 0.0, 5.0)], fan=fan)
    blocked = [world.ray_boxes_2d(0, 0, a, [world.Box(0.3, 0, 0.05, 0.5)], 2.0) for a in fan.angles]
    assert nav.update(0.0, nv.Pose2D(0, 0, 0), blocked) == (0.0, 0.0)
    assert nav.status.failed and "blocked" in nav.status.failed


def test_go_to_times_out_instead_of_wandering_forever():
    nav = nv.Navigator([ms.GoTo(1.0, 0.0)], step_timeout_s=1.0)
    nav.update(0.0, nv.Pose2D(0, 0, 0), None)
    assert nav.update(1.5, nv.Pose2D(0, 0, 0), None) == (0.0, 0.0)
    assert "timeout" in (nav.status.failed or "")


def test_ray_boxes_2d_and_clearance():
    box = world.Box(1.0, 0.0, 0.1, 0.2)
    assert world.ray_boxes_2d(0, 0, 0.0, [box], 2.0) == pytest.approx(0.9)
    assert world.ray_boxes_2d(0, 0, math.pi, [box], 2.0) == 2.0
    assert world.ray_boxes_2d(0, 0.5, 0.0, [box], 2.0) == 2.0
    assert world.box_clearance(0.5, 0.0, [box]) == pytest.approx(0.4)
    assert world.box_clearance(1.0, 0.0, [box]) == 0.0


def test_kinematic_robot_stops_when_commands_stop():
    bot = world.KinematicRobot(wz_bias=0.0)
    bot.submit(0.2, 0.0)
    for _ in range(100):  # 2 s; the command went stale after 0.5 s
        bot.step(0.02)
    assert bot._gate == [0.0, 0.0]
    assert bot.pose.x > 0


@pytest.mark.parametrize("course", COURSES, ids=lambda p: p.stem)
@pytest.mark.parametrize("bias", [0.0, 0.06, -0.06])
def test_courses_finish_on_the_kinematic_stand_in(course, bias):
    c = world.load_course(course)
    r = runner.run_course_kinematic(c, robot=world.KinematicRobot(pose=c.start, wz_bias=bias))
    assert r["done"], r
    assert _clearance_ok(r), r
    end = r["end_pose"]
    last_goal = [s for s in c.mission if isinstance(s, ms.GoTo)][-1]
    assert math.hypot(end["x"] - last_goal.x, end["y"] - last_goal.y) <= last_goal.tolerance + 0.05


def test_courses_start_at_the_bridge_keyframe_pose():
    for p in COURSES:
        assert world.load_course(p).start == nv.Pose2D(0.0, 0.0, 0.0), p.name


def test_course_rejects_bad_obstacles():
    with pytest.raises(ms.MissionError):
        world.parse_course(
            {"mission": [{"stop": {}}], "obstacles": [{"x": 0, "y": 0, "hx": 0, "hy": 1}]}
        )
    with pytest.raises(ms.MissionError):
        world.parse_course({"mission": [{"stop": {}}], "robot": "x"})


def test_mujoco_range_sensor_matches_the_2d_geometry():
    c = world.load_course(ROOT / "simulation/courses/doorway.json")
    m = world.add_obstacles(bve.DS3218B_HEAVY_SCENE, c.obstacles)
    assert (
        sum((m.geom(g).name or "").startswith(world.OBSTACLE_PREFIX) for g in range(m.ngeom)) == 2
    )
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    fan = nv.RangeFan.default()
    got = world.MjRangeSensor(m, fan).read(d)
    pose = world.pose_from_data(m, d)
    want = [
        world.ray_boxes_2d(pose.x, pose.y, pose.yaw + a, c.obstacles, fan.max_range)
        for a in fan.angles
    ]
    np.testing.assert_allclose(got, want, atol=2e-3)
    assert min(got) < fan.max_range  # the wall is seen


def test_course_files_are_valid_json_objects():
    for p in COURSES:
        assert isinstance(json.loads(p.read_text()), dict)


def test_gate_mirror_ramps_and_times_out():
    from bipedlab.autonomy.odometry import GateMirror

    g = GateMirror()
    outs = []
    for k in range(1, 40):
        g.submit(0.02 * k, 1.0, 0.0)  # clamped to 0.3
        outs.append(g.output(0.02 * k, 0.02)[0])
    assert outs[0] == pytest.approx(world.GATE_RATE[0] * 0.02)
    assert max(outs) == pytest.approx(world.GATE_MAX[0])
    late = [g.output(1.4 + 0.02 * k, 0.02)[0] for k in range(60)]  # stale: back to zero
    assert late[-1] == 0.0


def test_dead_reckoning_straight_and_turn():
    from bipedlab.autonomy.odometry import DeadReckoning

    dr = DeadReckoning(vx_gain=1.0)
    for _ in range(50):
        dr.update(0.02, 0.2, 0.0)
    assert dr.pose.x == pytest.approx(0.2) and dr.pose.y == pytest.approx(0.0)
    for _ in range(50):
        dr.update(0.02, 0.0, math.pi / 2)
    assert dr.pose.yaw == pytest.approx(math.pi / 2) and dr.distance == pytest.approx(0.2)


@pytest.mark.parametrize("course", COURSES, ids=lambda p: p.stem)
def test_courses_finish_on_odometry_with_gyro_bias(course):
    from bipedlab.autonomy.odometry import DeadReckoning

    c = world.load_course(course)
    r = runner.run_course_kinematic(
        c, robot=world.KinematicRobot(wz_bias=0.06), odometry=DeadReckoning(vx_gain=0.9),
        gyro_bias=0.005,
    )  # fmt: skip
    assert r["done"] and r["pose_source"] == "odometry"
    assert r["final_pose_error_m"] <= max(0.15, 0.1 * r["path_m"])
    assert _clearance_ok(r), r


def test_tof_cones_report_the_nearest_return():
    fan = nv.RangeFan.tof(centers_deg=(0.0,), fov_deg=20.0, rays=3, max_range=1.2)
    assert len(fan.angles) == 3 and fan.cones == ((0, 1, 2),)
    assert fan.apply_cones([1.2, 0.5, 0.9]) == [0.5, 0.5, 0.5]
    assert nv.RangeFan.default().apply_cones([1.0, 2.0]) == [1.0, 2.0]


def test_ranges_per_sensor_and_back():
    fan = nv.RangeFan.tof(rays=3)
    beams = fan.apply_cones([0.9, 0.8, 1.2, 1.2, 1.2, 1.2, 0.4, 1.2, 0.5])
    assert fan.per_sensor(beams) == [0.8, 1.2, 0.4]  # index 0 = right-hand sensor
    assert fan.per_beam([0.8, 1.2, 0.4]) == beams
    with pytest.raises(ValueError):
        fan.per_beam([0.8, 1.2])
    scan = nv.RangeFan.default()
    assert scan.per_beam(scan.per_sensor([1.0] * 31)) == [1.0] * 31


@pytest.mark.parametrize("course", COURSES, ids=lambda p: p.stem)
@pytest.mark.parametrize("bias", [0.06, -0.06])
def test_courses_finish_with_three_tof_sensors_and_odometry(course, bias):
    from bipedlab.autonomy.odometry import DeadReckoning

    c = world.load_course(course)
    r = runner.run_course_kinematic(
        c, robot=world.KinematicRobot(wz_bias=bias), fan=nv.RangeFan.tof(),
        odometry=DeadReckoning(vx_gain=0.9), gyro_bias=0.005,
    )  # fmt: skip
    assert r["done"], r
    assert _clearance_ok(r), r
    assert r["final_pose_error_m"] <= max(0.15, 0.1 * r["path_m"])


def test_mujoco_tof_sensor_matches_the_2d_geometry():
    c = world.load_course(ROOT / "simulation/courses/obstacle.json")
    m = world.add_obstacles(bve.DS3218B_HEAVY_SCENE, c.obstacles)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    fan = nv.RangeFan.tof()
    bot = world.KinematicRobot(pose=world.pose_from_data(m, d))
    np.testing.assert_allclose(
        world.MjRangeSensor(m, fan).read(d), bot.ranges(fan, c.obstacles), atol=2e-3
    )


def test_obstacles_collide_with_the_robot():
    """MAC-59: the boxes had contype 0 and the legs walked through them."""
    box = world.Box(0.0, 0.0, 0.2, 0.2, 0.3)  # right where the robot stands
    m = world.add_obstacles(bve.DS3218B_HEAVY_SCENE, [box])
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    obstacle = m.geom(f"{world.OBSTACLE_PREFIX}0").id
    hits = [c for c in d.contact[: d.ncon] if obstacle in (c.geom1, c.geom2)]
    assert hits, "robot and obstacle overlap but produce no contact"


def test_detour_side_has_hysteresis():
    """Two equally good gaps either side of a blocked goal: once one is taken the
    navigator keeps it instead of flipping every update (MAC-59 dithering)."""
    fan = nv.RangeFan.tof()
    lim = nv.NavLimits()
    r = np.full(len(fan.angles), fan.max_range)
    r[list(fan.cones[1])] = 0.4  # front cone blocked, both sides open
    left, _ = nv.choose_heading(0.0, 2.0, r, fan, lim, side=1.0)
    right, _ = nv.choose_heading(0.0, 2.0, r, fan, lim, side=-1.0)
    assert left is not None and right is not None and left > 0 > right


def test_random_courses_are_seeded_and_solvable():
    a, b = world.random_course(7), world.random_course(7)
    assert a == b and a != world.random_course(8)
    for s in range(20):
        c = world.random_course(s)
        goal = c.mission[0]
        assert isinstance(goal, ms.GoTo) and 2.0 <= goal.x <= 3.0
        assert 1 <= len(c.obstacles) <= 5
        assert world._free_path_exists(c.obstacles, (goal.x, goal.y), 0.2)
        assert world.box_clearance(0, 0, c.obstacles) >= 0.4


def test_free_path_check_sees_a_closed_wall():
    wall = [world.Box(1.0, 0.0, 0.05, 2.0)]
    assert not world._free_path_exists(wall, (2.0, 0.0), 0.2)
    assert world._free_path_exists([world.Box(1.0, 0.0, 0.05, 0.3)], (2.0, 0.0), 0.2)


def test_random_courses_pass_on_the_kinematic_stand_in_most_of_the_time():
    from bipedlab.autonomy.odometry import DeadReckoning

    passed = 0
    for s in range(30):
        r = runner.run_course_kinematic(
            world.random_course(s), max_s=90, robot=world.KinematicRobot(wz_bias=0.06),
            fan=nv.RangeFan.tof(), odometry=DeadReckoning(vx_gain=0.9), gyro_bias=0.005,
        )  # fmt: skip
        passed += runner.verdict(r)[0]
    assert passed >= 27  # 97 / 100 over seeds 0-99 (cloud, 2026-12-18)


def test_remembered_hits_keep_blocking_after_they_leave_the_cones():
    """WP6-06: a box seen once still blocks the corridor once the robot has turned so
    that it lies outside every cone (the cones no longer see it, nor through it)."""
    fan = nv.RangeFan.tof()
    seen = np.full(len(fan.angles), fan.max_range)
    seen[list(fan.cones[1])] = 0.35  # box straight ahead, goal behind it
    blind = np.full(len(fan.angles), fan.max_range)
    turned = nv.Pose2D(0, 0, math.radians(45))  # box now at -45 deg, outside the cones
    out = {}
    for mem in (0.0, 5.0):
        nav = nv.Navigator([ms.GoTo(2.0, 0.0)], nv.NavLimits(memory_s=mem), fan)
        nav.update(0.0, nv.Pose2D(0, 0, 0), seen)
        out[mem] = nav.update(0.1, turned, blind)
    assert out[0.0] == pytest.approx((0.1, -0.6))  # forgot it: turns back at the box
    # Remembering it, the heading it steers to (wz / k_heading) keeps the robot's
    # corridor clear of what is left of the remembered arc (the part inside the right
    # cone, which now reads clear, is forgotten: the box cannot be there).
    heading = out[5.0][1] / nv.NavLimits().k_heading
    arc = np.array(fan.angles)[list(fan.cones[1])] - math.radians(45)
    arc = arc[arc < min(fan.angles)]
    assert len(arc)
    free = nv.corridor_clearance(heading, np.full(len(arc), 0.35), arc, fan.max_range, 0.15)
    assert out[5.0] != out[0.0] and free == fan.max_range


@pytest.mark.parametrize("fan", [nv.RangeFan.default(), nv.RangeFan.tof()], ids=["fan31", "tof3"])
@pytest.mark.parametrize("bias", [0.06, -0.06])
def test_doorway_is_passed_through_the_door(fan, bias):
    """MAC-62: remembered ToF arcs closed the door and the robot walked round the
    2.5 m wall (7.8 m path). Through the door the path is ~2.1 m."""
    from bipedlab.autonomy.odometry import DeadReckoning

    c = world.load_course(ROOT / "simulation/courses/doorway.json")
    r = runner.run_course_kinematic(
        c, robot=world.KinematicRobot(wz_bias=bias), fan=fan,
        odometry=DeadReckoning(vx_gain=0.9), gyro_bias=0.005,
    )  # fmt: skip
    assert r["done"] and r["path_m"] < 3.0, r


def test_memory_forgets_points_a_reading_sees_through():
    fan = nv.RangeFan.tof()
    nav = nv.Navigator([ms.GoTo(2.0, 0.0)], nv.NavLimits(memory_s=5.0), fan)
    pose = nv.Pose2D(0, 0, 0)
    near = np.full(len(fan.angles), fan.max_range)
    near[list(fan.cones[1])] = 0.5
    nav._remember(0.0, pose, near)
    assert nav._memory
    nav._remember(0.1, pose, np.full(len(fan.angles), fan.max_range))  # now clear
    assert not nav._memory


def test_moving_box_goes_back_and_forth():
    b = world.Box(1.0, -1.0, 0.1, 0.1, 0.3, to_x=1.0, to_y=1.0, speed=0.5)
    assert b.at(0.0).y == pytest.approx(-1.0)
    assert b.at(2.0).y == pytest.approx(0.0)
    assert b.at(4.0).y == pytest.approx(1.0)
    assert b.at(6.0).y == pytest.approx(0.0)  # on its way back
    assert world.Box(0, 0, 0.1, 0.1).at(5.0) == world.Box(0, 0, 0.1, 0.1)
    with pytest.raises(ms.MissionError):
        world.parse_course(
            {
                "mission": [{"stop": {}}],
                "obstacles": [{"x": 0, "y": 0, "hx": 1, "hy": 1, "speed": 1}],
            }
        )


def test_moving_obstacle_is_a_colliding_mocap_body_that_follows_its_path():
    c = world.load_course(ROOT / "simulation/courses/crossing.json")
    m = world.add_obstacles(bve.DS3218B_HEAVY_SCENE, c.obstacles)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    world.set_moving_obstacles(m, d, c.obstacles, 10.0)
    mujoco.mj_forward(m, d)
    g = m.geom(f"{world.OBSTACLE_PREFIX}0")
    want = c.obstacles[0].at(10.0)
    np.testing.assert_allclose(d.geom_xpos[g.id][:2], [want.x, want.y], atol=1e-9)
    assert m.geom_contype[g.id] == 3 and m.geom_conaffinity[g.id] == 3
    # The range sensor sees it where it is now.
    bot = world.KinematicRobot(pose=world.pose_from_data(m, d))
    fan = nv.RangeFan.default()
    np.testing.assert_allclose(
        world.MjRangeSensor(m, fan).read(d),
        bot.ranges(fan, world.boxes_at(c.obstacles, 10.0)),
        atol=2e-3,
    )


def test_at_fault_clearance_ignores_a_box_running_into_a_standing_robot():
    track = runner.Track()
    box = world.Box(0.0, 0.5, 0.1, 0.1, 0.3, to_x=0.0, to_y=-0.5, speed=0.2)
    for k in range(40):  # robot stands at the origin, the box passes over it
        track.add(0.1 * k, nv.Pose2D(0, 0, 0), (0.0, 0.0), world.boxes_at([box], 0.1 * k))
    assert track.min_clearance == 0.0 and math.isinf(track.min_clearance_at_fault)
    walk = runner.Track()
    for k in range(40):  # robot walks into a static box
        walk.add(0.1 * k, nv.Pose2D(0.02 * k, 0, 0), (0.2, 0.0), [world.Box(1.0, 0, 0.1, 0.1)])
    assert walk.min_clearance_at_fault == pytest.approx(walk.min_clearance)


def test_odometry_integrates_the_gyro_while_the_gate_is_zero():
    """MAC-64: the walking robot keeps turning after the gate reaches (0, 0)."""
    from bipedlab.autonomy.odometry import DeadReckoning

    dr = DeadReckoning()
    for _ in range(100):
        dr.update(0.02, 0.0, 0.3, wz_gated=0.0)
    assert dr.pose.yaw == pytest.approx(0.6)


def test_random_tour_returns_home_and_keeps_boxes_off_the_waypoints():
    c = world.random_tour(3, legs=4, pause_s=2.0)
    goals = [s for s in c.mission if isinstance(s, ms.GoTo)]
    pauses = [s for s in c.mission if isinstance(s, ms.Walk)]
    assert len(goals) == 5 and (goals[-1].x, goals[-1].y) == (0.0, 0.0)
    assert len(pauses) == 5 and all(p.vx == 0 and p.wz == 0 and p.seconds == 2.0 for p in pauses)
    assert all(world.box_clearance(g.x, g.y, c.obstacles) >= 0.4 for g in goals)
    assert 4 <= len(c.obstacles) <= 8
    assert world.random_tour(3, legs=4) == c
    assert not any(isinstance(s, ms.Walk) for s in world.random_tour(3, pause_s=0).mission)


def test_dead_reckoning_re_estimates_gyro_bias_only_when_really_standing():
    from bipedlab.autonomy.odometry import DeadReckoning

    def run(dr, readings):
        for g in readings:  # gate (0, 0) while these come in
            dr.update(0.02, 0.0, g, 0.0)
        for _ in range(500):  # then 10 s straight with a 0.01 rad/s bias
            dr.update(0.02, 0.2, 0.01, 0.0)
        return dr

    quiet = [0.01] * 100  # 2 s standing: the gyro reads only its bias
    dr = run(DeadReckoning(), quiet)
    assert dr.bias_updates == 1 and dr.gyro_bias_est == pytest.approx(0.01)
    assert dr.pose.yaw == pytest.approx(0.02)  # only the 2 s before the estimate
    off = run(DeadReckoning(estimate_bias=False), quiet)
    assert off.gyro_bias_est == 0.0 and off.pose.yaw == pytest.approx(0.12)
    sway = [0.01 + 0.3 * math.sin(2 * math.pi * 1.8 * 0.02 * k) for k in range(100)]
    swaying = run(DeadReckoning(), sway)  # still stepping: no estimate
    assert swaying.bias_updates == 0 and swaying.gyro_bias_est == 0.0
    big = run(DeadReckoning(), [0.05] * 100)  # a slow steady turn is not a bias
    assert big.bias_updates == 0


def test_stand_in_keeps_turning_after_it_stops():
    bot = world.KinematicRobot(wz_bias=0.0, stop_sway=0.6, stop_drift=0.1)
    for _ in range(50):
        bot.step(0.02)
    assert bot.pose.yaw == 0.0  # has not walked yet: stands still
    bot.submit(0.2, 0.0)
    for _ in range(100):
        bot.step(0.02)
    bot._fresh = None
    rates = []
    for _ in range(150):
        bot.step(0.02)
        rates.append(bot.yaw_rate)
    assert max(abs(r) for r in rates) > 0.3


@pytest.mark.parametrize("seed", [0, 1])
def test_tours_finish_with_three_tof_sensors_and_odometry(seed):
    from bipedlab.autonomy.odometry import DeadReckoning

    c = world.random_tour(seed, legs=3)
    r = runner.run_course_kinematic(
        c, max_s=480.0, robot=world.KinematicRobot(wz_bias=0.06), fan=nv.RangeFan.tof(),
        odometry=DeadReckoning(vx_gain=0.9), gyro_bias=0.005,
    )  # fmt: skip
    assert runner.verdict(r) == (True, []), r
    assert r["final_heading_error_deg"] < 15.0


def test_stand_in_hold_still_fades_the_sway_out():
    bot = world.KinematicRobot(wz_bias=0.0, stop_sway=0.6, stop_drift=0.1, hold_still=(0.5, 0.5))
    for _ in range(100):
        bot.submit(0.2, 0.0)  # fresh every period, or the gate times out after 0.5 s
        bot.step(0.02)
    bot._fresh = None
    rates = []
    for _ in range(200):
        bot.step(0.02)
        rates.append(abs(bot.yaw_rate))
    assert max(rates[:40]) > 0.1  # still stepping just after the stop
    assert max(rates[100:]) < 1e-3  # standing: the gyro sees nothing but its bias


def test_prediction_blocks_where_a_steadily_moving_cluster_is_going():
    nav = nv.Navigator([ms.Stop()], nv.NavLimits(predict_s=1.0))
    out = []
    for k in range(5):  # a 3-point cluster moving +y at 0.1 m/s, read at 10 Hz
        y = 0.01 * k
        out = nav._predict(0.1 * k, [(1.0, y), (1.05, y), (1.1, y)])
    assert out and max(p[1] for p in out) == pytest.approx(0.04 + 0.1, abs=0.02)
    still = nv.Navigator([ms.Stop()], nv.NavLimits(predict_s=1.0))
    assert all(not still._predict(0.1 * k, [(1.0, 0.0), (1.05, 0.0)]) for k in range(5))


def test_sensor_layouts_for_the_wp6_18_study():
    from bipedlab.autonomy import cli

    mz = nv.RangeFan.multizone(centers_deg=(-22.5, 22.5))
    assert len(mz.cones) == 16 and len(mz.angles) == 32
    assert math.degrees(min(mz.angles)) == pytest.approx(-45.0)
    lid = nv.RangeFan.lidar()
    assert len(lid.angles) == 180 and lid.cones is None and lid.max_range == 4.0
    assert len(cli.SENSORS["tof5"]().cones) == 5
    for name, make in cli.SENSORS.items():  # every layout finishes a fixed course
        c = world.load_course(ROOT / "simulation/courses/obstacle.json")
        r = runner.run_course_kinematic(c, fan=make())
        assert runner.verdict(r) == (True, []), name


def test_moving_margin_is_off_by_default_and_widens_only_after_motion():
    """WP6-21: the wider half width applies only after a cross-heading moving cluster."""
    assert nv.NavLimits().moving_half_width == 0.0
    lim = nv.NavLimits(moving_half_width=0.19)
    nav = nv.Navigator([ms.GoTo(2.0, 0.0)], lim, nv.RangeFan.tof())
    # A cluster 0.6 m ahead moving across the heading at 0.1 m/s for 4 readings.
    for k in range(4):
        nav._predict(0.1 * k, [(0.6, -0.2 + 0.01 * k)], 0.0)
    assert nav._moving_seen == pytest.approx(0.3)
    # The same cluster sliding along the heading does not count.
    nav2 = nv.Navigator([ms.GoTo(2.0, 0.0)], lim, nv.RangeFan.tof())
    for k in range(4):
        nav2._predict(0.1 * k, [(0.6 + 0.01 * k, -0.2)], 0.0)
    assert nav2._moving_seen == -math.inf
