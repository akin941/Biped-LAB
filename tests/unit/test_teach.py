"""WP7-05: teaching by name and knowing again. No model and no network: looks are made up."""

import json
import stat
import threading

import numpy as np
import pytest

from bipedlab.brain import vision as v
from bipedlab.brain.assistant import Assistant, yours
from bipedlab.brain.intents import understand
from bipedlab.brain.teach import LOOKS, MAX_LOOKS_EACH, Memory, Teacher, held

CUP = v.NAMES.index("bardak")


def unit(*x):
    a = np.array(x, dtype=np.float32)
    return a / np.linalg.norm(a)


KEY, KEY2, PEN = unit(1, 0.2, 0, 0), unit(1, 0.5, 0, 0), unit(0, 0, 1, 0.1)


def test_knows_again_and_says_no(tmp_path):
    m = Memory(tmp_path / "t.json")
    assert m.recognise([KEY]) is None
    m.teach("senin anahtarın", [KEY])
    m.teach("kalem", [PEN])
    got = m.recognise([KEY2, KEY])
    assert got.name == "senin anahtarın" and got.sure
    assert m.recognise([unit(0, 0, 0, 1)]) is None
    half = m.recognise([unit(0.6, 0, 0, 0.8)])  # likeness ~0.59
    assert half is not None and not half.sure


def test_two_good_pictures_are_enough_and_one_is_not(tmp_path):
    m = Memory(tmp_path / "t.json")
    m.teach("kalem", [PEN])
    assert m.recognise([PEN, KEY, KEY, KEY]) is None
    assert m.recognise([PEN, KEY, PEN, KEY]).sure


def test_it_remembers_after_a_restart_and_only_for_its_owner(tmp_path):
    path = tmp_path / "a/t.json"
    Memory(path).teach("kırmızı bardak", [KEY])
    assert Memory(path).recognise([KEY]).name == "kırmızı bardak"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert set(json.loads(path.read_text())) == {"model", "things"}  # numbers, no pictures
    m = Memory(path)
    for _ in range(20):
        m.teach("kırmızı bardak", [KEY] * 4)
    assert len(m.looks["kırmızı bardak"]) == MAX_LOOKS_EACH
    path.write_text(json.dumps({"model": "other", "things": {}}))
    with pytest.raises(ValueError, match="another model"):
        Memory(path)


def test_the_held_thing_is_cut_out_and_people_are_not():
    picture = np.zeros((480, 640, 3), np.uint8)
    picture[200:260, 300:340] = 255
    me = v.Thing(v.PERSON, 0.9, (100, 0, 400, 480))
    part = held(picture, [me, v.Thing(CUP, 0.45, (300, 200, 40, 60))])
    assert part.shape == (90, 90, 3) and part.mean() == pytest.approx(255 * 2400 / 8100, rel=0.05)
    fridge = v.Thing(72, 0.95, (0, 0, 640, 400))  # behind it, and seen more clearly
    assert held(picture, [fridge, v.Thing(CUP, 0.45, (300, 200, 40, 60))]).shape == (90, 90, 3)
    assert held(picture, [fridge]) is None
    corner = held(picture, [v.Thing(CUP, 0.9, (600, 440, 40, 40))])
    assert corner.shape == (60, 60, 3)  # moved into the picture, still a square
    assert held(picture, [me]) is None and held(picture, []) is None
    assert held(picture, [v.Thing(CUP, 0.9, (0, 0, 9, 9))]) is None


class Scene:
    """What the camera shows now; a look is told from the grey value of the picture."""

    def __init__(self):
        self.show(None)

    def show(self, look):
        self.now, self.asked = look, 0

    def look(self):
        self.asked += 1
        if self.now is None:
            return np.zeros((480, 640, 3), np.uint8), []
        return np.zeros((480, 640, 3), np.uint8), [v.Thing(CUP, 0.9, (300, 200, 60, 60))]

    def embed(self):
        return lambda _: self.now


def conversation(tmp_path, scene, **kw):
    said = []
    teacher = Teacher(scene.look, scene.embed, Memory(tmp_path / "t.json"))
    brain = Assistant(
        None, ("look", "teach"), say=said.append, look=scene.look, teacher=teacher, **kw
    )
    return brain, said


def test_the_conversation_from_the_first_look_to_knowing(tmp_path):
    scene = Scene()
    brain, said = conversation(tmp_path, scene)
    brain.hear("bu benim anahtarım")
    assert said.pop() == "Göremedim. Kameraya yakın, ortada tutar mısın?"
    scene.show(KEY)
    brain.hear("bu ne")
    assert said.pop() == "Bu bir bardak."  # what the detector takes it for
    scene.show(KEY)
    brain.hear("Bu benim anahtarım.")
    assert scene.asked == LOOKS and said.pop().startswith("Tamam, öğrendim: senin anahtarın.")
    brain.hear("bu ne")
    assert said.pop() == "Bu senin anahtarın."
    scene.show(PEN)
    brain.hear("bu ne")
    assert said.pop() == "Bu bir bardak."
    scene.show(KEY2)
    brain.hear("bu benim anahtarım")
    assert "yeni görüntüler ekledim" in said.pop()


@pytest.mark.parametrize(
    ("said", "name"),
    [
        ("bu benim anahtarım", "senin anahtarın"),
        ("bu benim arabam", "senin araban"),
        ("bu benim kırmızı topum", "senin kırmızı topun"),
        ("bunun adı pamuk", "pamuk"),
        ("bu bir kalem", "kalem"),  # ends in m, but is not mine
    ],
)
def test_mine_becomes_yours(said, name):
    assert yours(understand(said)) == name


def test_stop_does_not_wait_for_a_slow_look(tmp_path):
    gate, stopped = threading.Event(), []

    class Body:
        def stop(self):
            stopped.append(True)

    scene = Scene()

    def slow():
        gate.wait(5)
        return Scene.look(scene)

    said = []
    jobs = []

    def later(job):
        jobs.append(threading.Thread(target=job))
        jobs[-1].start()

    brain = Assistant(Body(), ("look",), say=said.append, look=slow, later=later)
    brain.hear("bu ne")
    brain.hear("dur")
    assert stopped == [True] and said == []
    gate.set()
    jobs[0].join(5)
    assert said == ["Bunu bilmiyorum."]


def test_a_failing_model_is_said_not_swallowed(tmp_path):
    def broken():
        raise RuntimeError("not the pinned file")

    said = []
    Assistant(None, ("look",), say=said.append, look=broken).hear("bu ne")
    assert said == ["Bakamadım: not the pinned file"]
