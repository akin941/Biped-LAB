"""WP7-04: following a person who walks, hides, meets others or leaves."""

import json
import math
import socket
import time

import pytest
from test_live_mission import FakeRobot, client

from bipedlab.autonomy import world
from bipedlab.autonomy.navigator import Pose2D
from bipedlab.autonomy.odometry import DeadReckoning
from bipedlab.brain import eyes
from bipedlab.brain.assistant import Assistant
from bipedlab.brain.follow import KEEP_M, Sighting, Tracker
from bipedlab.brain.session import RobotSession
from bipedlab.brain.simeyes import SimEyes, SimPerson

HERE = Pose2D(0.0, 0.0, 0.0)
ALL = ("walk", "avoid", "typed-missions", "voice", "follow")


def follow(people, until, walls=(), script=None, seed=0, camera=True):
    """Runs a session with a camera; returns (robot, answers, [(t, distance to people[0])])."""
    robot = FakeRobot([*walls, *people])
    said, near = [], []
    look = SimEyes(lambda: robot.bot.pose, robot.clock, people, walls, seed=seed)
    s = RobotSession(
        client(robot), say=said.append, odometry=DeadReckoning(vx_gain=0.9),
        clock=robot.clock, sleep=robot.sleep, eyes=look if camera else lambda: None,
    )  # fmt: skip
    brain = Assistant(s, ALL, say=said.append)
    todo = sorted((script or {2: "beni takip et"}).items())

    def tick():
        while todo and robot.now >= todo[0][0]:
            brain.hear(todo.pop(0)[1])
        x, y = people[0].where(robot.now) if people else (0.0, 0.0)
        p = robot.bot.pose
        near.append((robot.now, math.hypot(x - p.x, y - p.y)))
        if robot.now >= until:
            s.close()

    robot.on_sleep = tick
    s.run()
    assert s.reason is None, s.reason
    return robot, said, near


def path_of(robot):
    return [c for c in robot.commands if any(c[1:])]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    "path",
    [
        ((1.2, 0.0), (4.5, 0.0)),  # straight away
        ((1.2, 0.0), (3.0, 0.0), (3.0, 2.0)),  # round a corner
        ((1.2, 0.3), (2.5, 1.5), (4.0, 0.0)),
    ],
)
def test_keeps_its_distance_to_a_slow_walker(path, seed):
    robot, said, near = follow([SimPerson(path, start=4.0)], 45, seed=seed)
    assert said == ["Tamam, seni takip ediyorum."]
    assert min(d for _, d in near) > 0.6 and max(d for t, d in near if t > 4) < 2.2
    assert near[-1][1] == pytest.approx(KEEP_M, abs=0.35)  # and arrives with the person
    assert robot.gated[-1][1:] == (0.0, 0.0)


def test_stands_still_beside_a_person_who_stands():
    robot, _, near = follow([SimPerson(((1.0, 0.0),))], 20)
    assert path_of(robot) == [] and near[-1][1] == pytest.approx(1.0, abs=0.01)


def test_turns_towards_a_person_beside_it_without_walking():
    person = SimPerson(((1.0, 0.0), (0.8, 0.7)), speed=0.2, start=3.0)
    robot, _, near = follow([person], 20)
    assert all(vx == 0.0 for _, vx, _, _ in robot.commands)
    assert robot.bot.pose.yaw == pytest.approx(math.atan2(0.7, 0.8), abs=0.35)


def test_a_person_who_walks_normally_is_lost_and_said_so():
    # 1 m/s; the robot walks 0.2 m/s. Its body sets this limit, not its brain.
    robot, said, _ = follow([SimPerson(((1.2, 0.0), (15.0, 0.0)), speed=1.0, start=4.0)], 40)
    assert said[-1] == "Seni kaybettim, duruyorum."
    assert robot.gated[-1][1:] == (0.0, 0.0)
    assert max(c[0] for c in path_of(robot)) < 25


def test_stands_when_the_person_vanishes_and_goes_on_when_back():
    wall = world.Box(2.2, 0.9, 0.05, 0.5)  # hides the person for a while
    person = SimPerson(((1.2, 0.0), (3.0, 0.0), (3.0, 1.0), (3.0, 0.0)), start=4.0)
    robot, said, near = follow([person], 45, walls=[wall])
    assert said == ["Tamam, seni takip ediyorum."] and robot.min_clearance > 0.1
    assert near[-1][1] < 1.6


@pytest.mark.parametrize("seed", range(6))
def test_does_not_run_after_somebody_else(seed):
    """A stranger in other clothes walks through between them and away to the side."""
    person = SimPerson(((1.6, 0.0), (3.2, 0.0)), start=6.0)
    stranger = SimPerson(((1.0, -3.0), (1.0, 4.0)), speed=0.6, start=6.0, look=(0.0, 1.0, 0.3))
    robot, said, near = follow([person, stranger], 35, seed=seed)
    assert said == ["Tamam, seni takip ediyorum."]
    assert abs(robot.bot.pose.y) < 0.8 and near[-1][1] < 1.5


def test_people_dressed_alike_can_be_mixed_up():
    """The limit, on record: place and colours are all it goes by."""
    person = SimPerson(((1.6, 0.0), (3.2, 0.0)), start=6.0)
    twin = SimPerson(((1.0, -3.0), (1.0, 4.0)), speed=0.6, start=6.0)
    runs = [follow([person, twin], 35, seed=k) for k in range(4)]
    assert any(abs(r.bot.pose.y) > 0.8 for r, _, _ in runs)


def test_stop_and_new_wishes_end_it():
    person = SimPerson(((1.2, 0.0), (4.5, 0.0)), start=3.0)
    for words, answer in (("dur", "Durdum."), ("takip etmeyi bırak", "Durdum.")):
        robot, said, _ = follow([person], 25, script={2: "beni takip et", 12: words})
        assert said[-1] == answer and max(c[0] for c in path_of(robot)) <= 12.05
    robot, said, _ = follow([person], 30, script={2: "beni takip et", 12: "eve dön"})
    assert said[-1] == "Bitti." and math.hypot(robot.bot.pose.x, robot.bot.pose.y) < 0.2


def test_says_why_it_does_not_follow():
    robot, said, _ = follow([SimPerson(((-1.0, 0.0),))], 8)  # behind it
    assert said == ["Seni göremiyorum. Önüme geçer misin?"] and path_of(robot) == []
    two = [SimPerson(((1.5, 0.35),)), SimPerson(((1.5, -0.35),))]
    robot, said, _ = follow(two, 8)
    assert "Birden fazla" in said[0] and path_of(robot) == []
    robot, said, _ = follow([SimPerson(((1.0, 0.0),))], 8, camera=False)
    assert said == ["Kameramdan görüntü gelmiyor."] and path_of(robot) == []


def test_walls_between_are_walked_round_not_into():
    box = world.Box(1.7, 0.45, 0.15, 0.35)
    person = SimPerson(((1.2, 0.0), (1.7, -0.4), (3.4, 0.4)), start=4.0)
    for seed in range(4):
        robot, _, _ = follow([person], 45, walls=[box], seed=seed)
        assert robot.min_clearance > 0.1, seed


def test_tracker_takes_only_who_it_can_be():
    t = Tracker.choose(0.0, HERE, [Sighting(0.0, 1.5)])
    assert isinstance(t, Tracker)
    assert not t.see(0.2, HERE, [Sighting(0.8, 2.5)])  # 1.8 m in 0.2 s: somebody else
    assert (t.x, t.y, t.seen) == (1.5, 0.0, 0.0)
    assert t.see(0.4, HERE, [Sighting(0.8, 2.5), Sighting(0.1, 1.7)]) and t.x == pytest.approx(
        1.5 + 0.4 * 0.1915, abs=0.01
    )
    assert not t.see(0.6, HERE, [Sighting(0.05, 1.7), Sighting(0.15, 1.7)])  # which one?
    assert not t.see(0.8, HERE, [])
    red, blue = (1.0, 0.1, 0.0), (0.0, 0.1, 1.0)
    t = Tracker.choose(0.0, HERE, [Sighting(0.0, 1.5, red)])
    assert not t.see(0.2, HERE, [Sighting(0.0, 1.5, blue)])
    assert t.see(0.4, HERE, [Sighting(0.0, 1.5, blue), Sighting(0.1, 1.6, (0.9, 0.2, 0.1))])
    assert t.see(0.6, HERE, [Sighting(0.1, 1.6)])  # no look: judged by place alone
    assert Tracker.choose(0.0, HERE, [Sighting(0.0, 4.5)]) == "Seni göremiyorum. Önüme geçer misin?"


def test_sightings_cross_the_socket_and_nonsense_does_not():
    seen = [Sighting(0.1234, 1.5, (0.1, 0.9)), Sighting(-0.5, 3.25)]
    assert eyes.decode(eyes.encode(seen)) == seen
    texts = ("", "{}", "[[1]]", "[[0,-1,[]]]", "[[9,1,[]]]", "[[0,NaN,[]]]", '[["a",1,[]]]')
    many = json.dumps([[0, 1, []]] * 99)
    for bad in (*texts, "[[0,1,[Infinity]]]", many):
        with pytest.raises(ValueError):
            eyes.decode(bad.encode())
    e = eyes.UdpEyes(0)
    try:
        assert e() is None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for data in (eyes.encode([]), b"nonsense", eyes.encode(seen)):
                s.sendto(data, ("127.0.0.1", e.port))
        got, end = None, time.monotonic() + 2.0
        while got != seen and time.monotonic() < end:  # macOS delivers a moment later
            got = e() or got
            time.sleep(0.002)
        assert got == seen and e.bad == 1 and e() is None
    finally:
        e.close()
