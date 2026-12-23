"""WP7-02/03: spoken Turkish to intents; doubt moves nothing."""

import pytest

from bipedlab.autonomy import phrases
from bipedlab.brain.intents import VOCABULARY, readings, understand


def mission(text):
    return ("mission", tuple(phrases.plan_text(text)))


@pytest.mark.parametrize(
    ("said", "typed"),
    [
        ("iki metre ileri git", "2 metre ileri"),
        ("İki metre ileri git.", "2 metre ileri"),
        ("bir buçuk metre ileri git", "1.5 metre ileri"),
        ("1,5 metre ileri git", "1.5 metre ileri"),
        ("yarım metre ilerle", "0.5 metre ileri"),
        ("elli santim ileri", "50 cm ileri"),
        ("yüz elli santim yürü", "150 cm ileri"),
        ("sola kırk beş derece dön", "sola 45 derece dön"),
        ("sağa yüz yirmi derece dön", "sağa 120 derece dön"),
        ("arkana dön", "arkana dön"),
        ("eve dön", "eve dön"),
        ("geri gel", "geri gel"),
        ("üç saniye bekle", "3 saniye bekle"),
        ("robot lütfen sağa dön", "sağa dön"),
        ("iki metre ileri git sonra sola dön", "2 metre ileri, sola dön"),
        ("bir metre ileri git sola dön bir metre ileri", "1 metre ileri, sola dön, 1 metre ileri"),
        ("üç metre ileri git ve eve dön", "3 metre ileri, eve dön"),
        # What recognisers really wrote for these sentences.
        ("sol a kırk beş derece dön", "sola 45 derece dön"),
        ("sağ otuz derece dön", "sağa 30 derece dön"),
        ("arkan a dön", "arkana dön"),
        ("i ki metre ileri git", "2 metre ileri"),
        ("bir mete ileri", "1 metre ileri"),
    ],
)  # fmt: skip
def test_moves(said, typed):
    got = understand(said)
    assert (got.kind, got.steps) == mission(typed), got


@pytest.mark.parametrize(
    ("said", "kind"),
    [
        ("dur", "stop"), ("DUR!", "stop"), ("dur dur dur", "stop"), ("hemen dur", "stop"),
        ("hem andur", "stop"), ("ııı şey dur", "stop"),
        ("beni takip et", "follow"), ("peşimden gel", "follow"), ("pişimden gel", "follow"),
        ("beni takip etme", "unfollow"), ("takip etmeyi bırak", "unfollow"),
        ("bu ne", "look"), ("bu ne?", "look"), ("ne görüyorsun", "look"),
        ("pilin ne kadar", "battery"),
    ],
)  # fmt: skip
def test_other_wishes(said, kind):
    assert understand(said).kind == kind


@pytest.mark.parametrize(
    ("said", "name"),
    [("bu benim anahtarım", "anahtarım"), ("Bunun adı kırmızı bardak.", "kırmızı bardak"),
     ("bu bir kalem", "kalem")],
)  # fmt: skip
def test_teaching_keeps_the_name_as_it_was_said(said, name):
    got = understand(said)
    assert (got.kind, got.name) == ("teach", name)


@pytest.mark.parametrize(
    "said",
    [
        "", "   ", "...",
        "ileri gitme", "sola dönme", "iki metre ileri gitme", "durma", "eve gelme",  # don't
        "ileri git",  # how far?
        "geri git", "iki metre geri git",  # cannot walk backwards
        "on metre ileri git", "yüz metre ileri git",  # too far
        "beş iki metre ileri git", "buçuk metre ileri git",  # no number
        "sola iki yüz derece dön",
        "iki metre ileri git ve dans et", "bugün hava çok güzel", "takla at",
        # Heard for "sağa dön", "yarım metre ...", "eve dön", "geri dön" and "dur".
        "sadı", "yarım mese ileri git", "ereden", "eydan", "dört",
        "iki metre eve ileri git", "sola eve dön", "bir metre", "dön", "git",
        "bu dizinin betimlemesi trt tarafından sesli betimleme derneğine yaptırılmıştır",
        "git" * 60,
    ],
)  # fmt: skip
def test_doubt_moves_nothing(said):
    got = understand(said)
    assert got.kind == "unknown" and not got.steps and got.why, got


def test_no_vocabulary_word_is_mistaken_for_another():
    for w in VOCABULARY:
        found = readings(w)
        assert found[0] == (0.0, (w,)), (w, found[:2])
        assert all(c >= 0.75 for c, words in found[1:] if len(words) == 1), (w, found[:4])


def test_one_wrong_letter_never_turns_a_move_into_another_move():
    """Every single-letter slip of these sentences is understood right, or not at all."""
    letters = "abcdefghijklmnoprstuvyz"
    for said in ("iki metre ileri git", "sola don", "saga otuz derece don", "uc metre ileri git",
                 "ileri gitme", "eve don", "saga don", "geri gel"):  # fmt: skip
        want = understand(said)
        for i, ch in enumerate(said):
            if ch == " ":
                continue
            slips = [said[:i] + x + said[i + 1 :] for x in letters] + [said[:i] + said[i + 1 :]]
            for s in slips:
                got = understand(s)
                if got.kind != "unknown" and (got.kind, got.steps) != (want.kind, want.steps):
                    pytest.fail(f"{said!r} heard as {s!r} became {got}")
