"""WP6-12: plain-language commands become bounded missions, or nothing."""

import math

import pytest

from bipedlab.autonomy import mission as ms
from bipedlab.autonomy import navigator as nv
from bipedlab.autonomy import runner, world
from bipedlab.autonomy.phrases import plan_steps, plan_text


def test_turkish_command_chains_relative_moves():
    got = plan_text("2 metre ileri git, sola dön, 1,5 metre ileri, 3 saniye bekle, eve dön")
    assert got == [
        {"go_to": {"x": 2.0, "y": 0.0}},
        {"turn_to": {"heading_deg": 90.0}},
        {"go_to": {"x": 2.0, "y": 1.5}},
        {"stop": {"seconds": 3.0}},
        {"go_to": {"x": 0.0, "y": 0.0}},
        {"stop": {}},
    ]


def test_english_command_with_point_and_turn_angle():
    got = plan_steps("go forward 1.5 m then turn right 45 degrees and go to 2, 1")
    assert got == [ms.GoTo(1.5, 0.0), ms.TurnTo(-45.0), ms.GoTo(2.0, 1.0), ms.Stop()]


def test_words_cm_turkish_capitals_and_start_pose():
    got = plan_text("İKİ METRE İLERİ YÜRÜ sonra arkana dön ve 50 cm ileri",
                    start=nv.Pose2D(1.0, 0.0, math.pi / 2))  # fmt: skip
    assert got[0] == {"go_to": {"x": 1.0, "y": 2.0}}
    assert got[1] == {"turn_to": {"heading_deg": -90.0}}
    assert got[2] == {"go_to": {"x": 1.0, "y": 1.5}}


@pytest.mark.parametrize(
    "text,why",
    [
        ("geri git 1 metre", "backwards"),
        ("ileri git", "how far"),
        ("10 metre ileri", "distance"),
        ("sola dön 270 derece", "degrees"),
        ("1 metre ileri, dans et", "not understood"),
        ("", "empty"),
        ("go to 30, 0", "outside"),  # the schema's goal bound
        (", ".join(["1 metre ileri"] * 40), "steps"),
    ],
)
def test_anything_unclear_or_out_of_bounds_rejects_the_whole_command(text, why):
    with pytest.raises(ms.MissionError, match=why):
        plan_text(text)


def test_planned_mission_runs_on_the_kinematic_stand_in():
    from bipedlab.autonomy.odometry import DeadReckoning

    base = world.load_course(world.Path(__file__).resolve().parents[2]
                             / "simulation/courses/obstacle.json")  # fmt: skip
    course = world.Course(
        plan_steps("2 metre ileri git, sola dön, 1 metre ileri, eve dön"), base.obstacles
    )
    r = runner.run_course_kinematic(
        course, robot=world.KinematicRobot(stop_sway=0.6, stop_drift=0.1),
        fan=nv.RangeFan.tof(), odometry=DeadReckoning(vx_gain=0.9), gyro_bias=0.005,
    )  # fmt: skip
    assert runner.verdict(r) == (True, []), r
