"""WP7-02: from a sentence to a deed, or to an honest answer.

The assistant knows the robot's capabilities (ADR-0018): what the robot cannot do is said, not
tried. Sentences are Turkish because the owner is."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any, Protocol

from bipedlab.brain import vision
from bipedlab.brain.intents import Intent, understand
from bipedlab.brain.teach import Teacher

# intent -> the capability a robot needs for it
NEEDS = {"mission": "walk", "follow": "follow", "look": "look", "teach": "teach"}
_CANNOT = {
    "follow": "Seni takip etmeyi henüz bilmiyorum.",
    "look": "Henüz göremiyorum.",
    "teach": "Yeni eşya öğrenmeyi bilmiyorum.",
    "mission": "Yürüyemiyorum.",
}


class Body(Protocol):
    def ask(self, intent: Intent) -> None: ...
    def stop(self) -> None: ...


class Assistant:
    def __init__(
        self,
        body: Body,
        capabilities: Collection[str],
        say: Callable[[str], None] = print,
        battery: Callable[[], float | None] = lambda: None,
        look: Callable[[], tuple[Any, list[vision.Thing]] | None] = lambda: None,
        teacher: Teacher | None = None,
        later: Callable[[Callable[[], None]], object] = lambda job: job(),
    ) -> None:
        """``later`` runs slow looking elsewhere, so that "dur" never waits for it."""
        self.body, self.capabilities, self.say, self.battery = body, capabilities, say, battery
        self.look, self.teacher, self.later = look, teacher, later

    def hear(self, sentence: str) -> Intent:
        wish = understand(sentence)
        if wish.kind in ("stop", "unfollow"):
            self.body.stop()  # needs no capability and no answer first
        elif wish.kind == "unknown":
            if sentence.strip():
                self.say("Anlamadım.")
        elif wish.kind == "battery":
            volts = self.battery()
            self.say("Pilimi bilmiyorum." if volts is None else f"Pilim {volts:.1f} volt.")
        elif NEEDS[wish.kind] not in self.capabilities:
            self.say(_CANNOT[wish.kind])
        elif wish.kind in ("look", "teach"):
            self.later(lambda: self._answer(wish))
        else:
            if wish.kind == "mission":
                self.say(f"Tamam: {spoken(wish)}.")
            self.body.ask(wish)
        return wish

    def _answer(self, wish: Intent) -> None:
        try:
            self.say(self._see(wish) if wish.kind == "look" else self._learn(wish))
        except Exception as e:  # e.g. a model that cannot be downloaded
            self.say(f"Bakamadım: {e}")

    def _learn(self, wish: Intent) -> str:
        if self.teacher is None:
            return "Kameram olmadan öğrenemem."
        return self.teacher.teach(yours(wish))

    def _see(self, wish: Intent) -> str:
        seen = self.look()
        if seen is None:
            return "Kameramdan görüntü gelmiyor."
        picture, things = seen
        if "goruyorsun" in wish.heard:
            return vision.describe(things)
        known = self.teacher.recognise() if self.teacher else None
        if known is not None:
            return vision.capital(f"{'' if known.sure else 'sanırım '}bu {known.name}.")
        thing = vision.shown(things, picture.shape[1], picture.shape[0])
        if thing is None:
            return "Bunu bilmiyorum."
        sure = "" if thing.score >= 0.8 else "Sanırım "
        return vision.capital(f"{sure}bu bir {thing.name}.")


def yours(wish: Intent) -> str:
    """ "bu benim anahtarım" is "senin anahtarın" when the robot says it."""
    if wish.heard.startswith("bu benim ") and wish.name.endswith("m"):
        return f"senin {wish.name[:-1]}n"
    return wish.name


_SPOKEN = {"don": "dön", "geri": "geri", "derece": "derece", "saga": "sağa", "sag": "sağa",
           "sol": "sola", "cm": "santim"}  # fmt: skip


def spoken(wish: Intent) -> str:
    """The plan in the robot's words, so that a mistake can be heard before it is walked."""
    text = " ".join(_SPOKEN.get(w, w) for w in wish.heard.replace(",", " ,").split())
    return text.replace(" ,", ",").replace(".", ",")
