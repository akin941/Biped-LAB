"""WP7-02/03: one conversation, many wishes; and the way from sound to a sentence."""

import importlib.util
import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from test_live_mission import DT, ROOT, FakeRobot, SlowLink, client

from bipedlab import runtime_bridge as rb
from bipedlab.autonomy import world
from bipedlab.autonomy.mission import GoTo, MissionError, Stop, TurnTo
from bipedlab.autonomy.navigator import Pose2D
from bipedlab.autonomy.odometry import DeadReckoning
from bipedlab.brain import speech
from bipedlab.brain.assistant import Assistant
from bipedlab.brain.intents import understand
from bipedlab.brain.session import RobotSession, place

ALL = ("walk", "avoid", "typed-missions")


def converse(robot, script, until, capabilities=ALL):
    """Says each sentence of {time: sentence} at that time; returns (session, answers)."""
    said = []
    s = RobotSession(
        client(robot), say=said.append, odometry=DeadReckoning(vx_gain=0.9),
        clock=robot.clock, sleep=robot.sleep,
    )  # fmt: skip
    brain = Assistant(s, capabilities, say=said.append, battery=lambda: s.status.bus_voltage)
    todo = sorted(script.items())

    def tick():
        while todo and robot.now >= todo[0][0]:
            brain.hear(todo.pop(0)[1])
        if robot.now >= until:
            s.close()

    robot.on_sleep = tick
    s.run()
    return s, said


def test_wishes_one_after_another_on_one_connection():
    robot = FakeRobot()
    s, said = converse(
        robot,
        {2: "bir metre ileri git", 14: "sola dön", 22: "bir metre ileri git", 36: "eve dön"},
        60,
    )
    assert s.reason is None and s.finished == 4
    assert said == [
        "Tamam: 1 metre ileri.", "Bitti.", "Tamam: sola dön.", "Bitti.",
        "Tamam: 1 metre ileri.", "Bitti.", "Tamam: eve dön.", "Bitti.",
    ]  # fmt: skip
    # Relative moves start where the robot stands; home is where the session began.
    assert max(x for _, x, *_ in s.path) > 0.8 and max(y for _, _, y, _ in s.path) > 0.8
    assert math.hypot(robot.bot.pose.x, robot.bot.pose.y) < 0.25
    assert robot.gated[-1][1:] == (0.0, 0.0) and robot.closed_at is not None


def test_it_stands_and_waits_for_as_long_as_nobody_speaks():
    robot = FakeRobot()
    s, said = converse(robot, {}, 200)  # longer than LiveMission's 120 s
    assert s.reason is None and said == [] and s.finished == 0
    assert all(c[1:] == (0.0, 0.0, 0.0) for c in robot.commands)


def test_stop_acts_at_once_and_drops_the_plan():
    robot = FakeRobot()
    s, said = converse(robot, {2: "üç metre ileri git ve sola dön", 6: "dur", 15: "dur"}, 20)
    moving = [t for t, vx, _, wz in robot.commands if vx or wz]
    assert moving[-1] <= 6.0 + 2 * DT  # not one more moving command
    assert robot.bot.pose.x < 1.0 and s.finished == 0
    assert said[1:] == ["Durdum.", "Zaten duruyorum."]


def test_a_new_wish_replaces_the_old_one():
    robot = FakeRobot()
    s, _ = converse(robot, {2: "üç metre ileri git", 6: "eve dön"}, 30)
    assert s.finished == 1 and max(x for _, x, *_ in s.path) < 1.2
    assert math.hypot(robot.bot.pose.x, robot.bot.pose.y) < 0.2


@pytest.mark.parametrize(
    ("sentence", "answer"),
    [
        ("takla at", "Anlamadım."),
        ("ileri gitme", "Anlamadım."),
        ("beni takip et", "Seni takip etmeyi henüz bilmiyorum."),
        ("bu ne", "Henüz göremiyorum."),
        ("bu benim anahtarım", "Eşyaları tanımayı henüz bilmiyorum."),
        ("pilin ne kadar", "Pilim 7.4 volt."),
    ],
)
def test_what_it_cannot_do_is_said_and_moves_nothing(sentence, answer):
    robot = FakeRobot()
    s, said = converse(robot, {2: sentence}, 6)
    assert said == [answer] and s.reason is None
    assert all(c[1:] == (0.0, 0.0, 0.0) for c in robot.commands)


def test_too_far_is_refused_and_the_old_plan_ends_too():
    robot = FakeRobot()
    far = "beş metre ileri git " * 4  # 20 m: the limit, from the start only
    s, said = converse(robot, {2: far, 8: far}, 14)
    assert "Bunu yapamam" in said[-1] and "outside" in said[-1] and s.reason is None
    assert max(t for t, vx, _, wz in robot.commands if vx or wz) <= 8.0 + 2 * DT
    assert converse(FakeRobot(), {2: far + "ileri git beş metre ileri git"}, 4)[1] == ["Anlamadım."]


@pytest.mark.parametrize("sentence", [None, "üç metre ileri git"])
def test_faults_and_silence_end_the_session_also_while_waiting(sentence):
    script = {2: sentence} if sentence else {}
    robot = FakeRobot()
    robot.change = lambda st: replace(st, bits=rb.FAULT_TILT) if st.time >= 5 else st
    s, _ = converse(robot, script, 60)
    assert "tilt" in s.reason and robot.closed_at < 7
    robot = FakeRobot()
    robot.change = lambda st: None if st.time >= 5 else st
    s, _ = converse(robot, script, 60)
    assert "no status" in s.reason and robot.closed_at < 8


def test_a_slow_link_ends_it_too():
    s, _ = converse(
        SlowLink([world.Box(1.6, 0.0, 0.05, 1.0)], rate=30), {2: "üç metre ileri git"}, 60
    )
    assert "late" in s.reason


def test_a_blocked_way_is_said():
    walls = [(0.6, 0.0, 0.05, 1.5), (-0.6, 0.0, 0.05, 1.5), (0.0, 0.6, 0.6, 0.05)]
    robot = FakeRobot([world.Box(*w) for w in [*walls, (0.0, -0.6, 0.6, 0.05)]])
    s, said = converse(robot, {2: "iki metre ileri git"}, 75)
    assert said[-1].startswith("Yapamadım") and s.reason is None and robot.min_clearance > 0.1


def test_plans_are_placed_where_the_robot_is():
    at = Pose2D(1.0, 1.0, math.pi / 2)
    assert place(understand("iki metre ileri git"), at)[0] == GoTo(1.0, 3.0)
    steps = place(understand("sola dön üç saniye bekle bir metre ileri git"), at)
    assert steps == [TurnTo(180.0), Stop(3.0), GoTo(0.0, 1.0), Stop()]
    home = place(understand("eve dön sonra bir metre ileri git"), Pose2D(2.0, 0.0, 0.0))
    assert home[0] == GoTo(0.0, 0.0) and home[1] == GoTo(-1.0, 0.0)  # it arrives facing -x
    with pytest.raises(MissionError):
        place(understand("beş metre ileri git"), Pose2D(18.0, 0.0, 0.0))


# --- sound ------------------------------------------------------------------------------


def tone(seconds, level, rng):
    return level * rng.normal(size=int(seconds * speech.RATE)).astype(np.float32)


def cut(sound):
    u, out = speech.Utterances(), []
    for k in range(0, len(sound) - speech.BLOCK, speech.BLOCK):
        if (got := u.feed(sound[k : k + speech.BLOCK])) is not None:
            out.append(len(got) / speech.RATE)
    return out


@pytest.mark.parametrize("room", [0.0005, 0.01, 0.03])  # quiet, a fan, a walking robot
def test_sentences_are_cut_out_of_the_noise(room):
    rng = np.random.default_rng(0)
    loud = 6 * max(room, 0.004)
    parts = [tone(3, room, rng), tone(0.4, loud, rng), tone(1.5, room, rng), tone(2, loud, rng),
             tone(0.3, room, rng), tone(0.5, loud, rng), tone(2, room, rng)]  # fmt: skip
    got = cut(np.concatenate(parts))
    # "dur" is short; the 0.3 s gap is a breath inside the second sentence.
    assert len(got) == 2
    assert 0.9 < got[0] < 1.6 and 3.3 < got[1] < 4.0


def test_noise_that_stays_is_learnt_and_not_a_sentence():
    rng = np.random.default_rng(1)
    sound = np.concatenate(
        [tone(3, 0.002, rng), tone(20, 0.03, rng), tone(0.5, 0.2, rng), tone(2, 0.03, rng)]
    )
    assert len(cut(sound)) == 1  # only the speech above the new noise
    assert cut(tone(30, 0.02, rng)) == []


def test_from_blocks_to_text():
    class Engine:
        def write(self, sound):
            return " dur " if len(sound) < 2 * speech.RATE else "  "

    rng = np.random.default_rng(2)
    sound = np.concatenate(
        [
            tone(2, 0.002, rng),
            tone(0.4, 0.1, rng),
            tone(2, 0.002, rng),
            tone(3, 0.1, rng),
            tone(1, 0.002, rng),
        ]
    )
    blocks = (sound[k : k + speech.BLOCK] for k in range(0, len(sound), speech.BLOCK))
    assert list(speech.sentences(blocks, Engine())) == ["dur"]


def test_talk_script_refuses_a_robot_on_the_network_without_a_key():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/talk.py"), "192.0.2.1:9870"],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)  # fmt: skip
    assert r.returncode == 2 and "--command-key" in r.stderr
    spec = importlib.util.spec_from_file_location("talk", ROOT / "scripts/talk.py")
    assert spec and spec.loader
