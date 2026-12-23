"""WP7-04/05: from detector output to people and names. No network and no model needed."""

import math
import time
import tomllib

import numpy as np
import pytest

from bipedlab.brain import vision as v
from bipedlab.brain.assistant import Assistant
from bipedlab.brain.follow import alike

cv2 = pytest.importorskip("cv2")
from bipedlab.brain.camera import CameraEyes  # noqa: E402

CUP, CHAIR = v.NAMES.index("bardak"), v.NAMES.index("sandalye")
CAM = v.Camera()


def test_eighty_names_and_pinned_models():
    assert len(v.NAMES) == 80 == len(set(v.NAMES))
    assert (v.NAMES[0], v.NAMES[39], v.NAMES[56], v.NAMES[79]) == (
        "insan", "şişe", "sandalye", "diş fırçası")  # fmt: skip
    for m in tomllib.loads(v.LOCK.read_text()).values():
        assert len(m["sha256"]) == 64 and len(m["revision"]) == 40
        assert m["license"] == "Apache-2.0"  # no AGPL models in this repository


def test_only_the_pinned_file_is_accepted(tmp_path, monkeypatch):
    lock = tmp_path / "l.toml"
    text = '[m]\nrepo="a/b"\nrevision="r"\nfile="f.onnx"\nsha256="%s"\n'
    good = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"  # b"test"
    source = tmp_path / "source"
    source.write_bytes(b"test")
    asked = []

    def opened(url, timeout):
        asked.append(url)
        return source.open("rb")

    monkeypatch.setattr(v.urllib.request, "urlopen", opened)
    lock.write_text(text % good)
    f = v.model_file("m", lock, tmp_path / "cache")
    assert f.read_bytes() == b"test" and asked == ["https://huggingface.co/a/b/resolve/r/f.onnx"]
    assert v.model_file("m", lock, tmp_path / "cache") == f and len(asked) == 1  # offline now
    f.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="was changed"):
        v.model_file("m", lock, tmp_path / "cache")
    lock.write_text(text % ("0" * 64))
    with pytest.raises(RuntimeError, match="not the pinned file"):
        v.model_file("m", lock, tmp_path / "cache2")
    assert not list((tmp_path / "cache2").glob("*")) if (tmp_path / "cache2").exists() else True


def test_yolox_output_becomes_boxes_in_the_picture():
    y = v.Yolox.__new__(v.Yolox)
    cells = [(k, i, j) for k in (8, 16, 32) for j in range(416 // k) for i in range(416 // k)]
    grid = np.array(cells, dtype=np.float32)
    y.stride, y.corner = grid[:, :1], grid[:, 1:]
    raw = np.zeros((len(cells), 85), dtype=np.float32)
    # A person at (208, 104), 64 x 128 in the 416 square; found by two neighbouring cells.
    for cell, sure in (((32, 6, 3), 0.9), ((32, 7, 3), 0.7)):
        n = cells.index(cell)
        raw[n, :2] = (208 / 32 - cell[1], 104 / 32 - cell[2])
        raw[n, 2:4] = np.log((64 / 32, 128 / 32))
        raw[n, 4], raw[n, 5 + v.PERSON] = sure, 1.0
    raw[5, 4], raw[5, 5 + CUP] = 0.3, 1.0  # too unsure
    (t,) = y.read(raw, 416 / 832, 832, 600, 0.4)  # the picture was twice as large
    assert t.name == "insan" and t.score == pytest.approx(0.9)
    assert t.box == pytest.approx((352, 80, 128, 256), abs=0.01)


def test_dfine_output_becomes_boxes_in_the_picture():
    logits, boxes = np.full((300, 80), -6.0), np.zeros((300, 4))
    logits[3, CUP], boxes[3] = 3.0, (0.5, 0.5, 0.2, 0.4)
    logits[4, CUP], boxes[4] = 2.0, (0.51, 0.5, 0.2, 0.4)  # the same cup again
    logits[5, CHAIR], boxes[5] = 2.0, (0.95, 0.9, 0.3, 0.4)  # half outside
    cup, chair = v.Dfine.read(logits, boxes, 1000, 500, 0.6)
    assert (cup.name, chair.name) == ("bardak", "sandalye")
    assert cup.box == pytest.approx((400, 150, 200, 200))
    assert chair.box == pytest.approx((800, 350, 200, 150))


@pytest.mark.parametrize("distance", [0.8, 1.0, 1.5, 2.5, 4.0])
def test_distance_from_the_feet(distance):
    """Project a standing 1.7 m person into the robot's camera and measure them again."""

    def row(z):
        up = math.atan2(z - CAM.height, distance) - CAM.tilt
        return 0.5 - math.tan(up) / (2 * math.tan(CAM.half_view_up))

    bottom, top = row(0.0), max(0.0, row(1.7))
    assert bottom < 0.98
    assert CAM.distance(bottom, top) == pytest.approx(distance, rel=0.01)
    # A trunk leaning 2 deg forward, as it does while walking: corrected when known.
    lean = math.radians(2)
    v_bottom = 0.5 - math.tan(math.atan2(-CAM.height, distance) - CAM.tilt + lean) / (
        2 * math.tan(CAM.half_view_up)
    )
    assert CAM.distance(v_bottom, top, lean) == pytest.approx(distance, rel=0.02)


def test_somebody_too_near_for_their_feet_is_never_taken_for_far():
    assert CAM.distance(1.0, 0.0) < 1.6


def test_bearing_is_positive_to_the_left():
    picture = np.zeros((400, 800, 3), np.uint8)
    left = v.Thing(v.PERSON, 0.9, (100, 100, 100, 200))
    (s,) = v.people(picture, [left, v.Thing(CUP, 0.9, (0, 0, 99, 200))], CAM)
    assert s.bearing == pytest.approx(math.atan((1 - 2 * 150 / 800) * math.tan(CAM.half_view)))
    assert v.people(picture, [v.Thing(v.PERSON, 0.9, (0, 0, 5, 20))], CAM) == []  # tiny


def person(shirt, light=1.0, noise=0):
    p = np.full((300, 200, 3), 200, np.uint8)
    p[20:260, 50:150] = np.clip(np.array(shirt) * light, 0, 255)
    rng = np.random.default_rng(noise)
    return np.clip(p + rng.normal(0, 8, p.shape), 0, 255).astype(np.uint8)


def test_clothes_tell_people_apart():
    box = (50, 20, 100, 260)
    red, blue, black = (40, 40, 200), (190, 60, 30), (25, 25, 25)  # BGR
    look = {n: v.colours(person(c), box) for n, c in (("r", red), ("b", blue), ("k", black))}
    for n, c in (("r", red), ("b", blue), ("k", black)):
        for m, other in look.items():
            again = v.colours(person(c, light=0.85, noise=1), box)
            assert alike(again, other) == (m == n), (n, m)
    assert v.colours(person(red), (0, 0, 3, 3)) == ()


def test_what_is_shown_is_the_large_thing_in_the_middle_not_the_hand():
    me = v.Thing(v.PERSON, 0.95, (100, 0, 500, 480))
    cup, chair = v.Thing(CUP, 0.7, (260, 180, 120, 140)), v.Thing(CHAIR, 0.9, (0, 300, 90, 170))
    assert v.shown([me, cup, chair], 640, 480) is cup
    assert v.shown([me], 640, 480) is me and v.shown([], 640, 480) is None


def test_it_says_what_it_sees_in_turkish():
    cup, chair = v.Thing(CUP, 0.9, (0, 0, 9, 9)), v.Thing(CHAIR, 0.9, (0, 0, 5, 5))
    assert v.describe([cup]) == "Bir bardak görüyorum."
    assert v.describe([chair, cup, chair]) == "İki sandalye ve bir bardak görüyorum."
    assert v.describe([]) == "Tanıdığım bir şey görmüyorum."


def wait(condition, seconds=3.0):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.005)
    return condition()


def test_camera_eyes_give_each_picture_once_and_answer_questions():
    picture = person((40, 40, 200))
    cup = v.Thing(CUP, 0.7, (80, 100, 40, 40))
    left = [2]

    def grab():
        left[0] -= 1
        return picture if left[0] >= 0 else None

    now = [0.0]
    found = [v.Thing(v.PERSON, 0.9, (50, 20, 100, 260))]
    e = CameraEyes(grab, lambda _: found, lambda: lambda _p, _s: [cup], clock=lambda: now[0])
    said = []
    brain = Assistant(None, ("look",), say=said.append, look=e.look)  # type: ignore[arg-type]
    brain.hear("bu ne")
    e.start()
    try:
        assert wait(lambda: e.pictures == 2)
        assert len(e()) == 1 and e() is None
        brain.hear("bu ne")
        brain.hear("ne görüyorsun")
        now[0] = 5.0  # an old picture is no answer
        brain.hear("bu ne")
    finally:
        e.close()
    none = "Kameramdan görüntü gelmiyor."
    assert said == [none, "Sanırım bu bir bardak.", "Bir bardak görüyorum.", none]


def test_a_broken_camera_is_not_an_empty_room():
    def grab():
        raise OSError("unplugged")

    e = CameraEyes(grab, lambda _: [], lambda: lambda _p, _s: []).start()
    assert wait(lambda: e.error is not None)
    assert e() is None
    said = []
    Assistant(None, ("look",), say=said.append, look=e.look).hear("bu ne")  # type: ignore
    assert said == ["Bakamadım: OSError: unplugged"]
