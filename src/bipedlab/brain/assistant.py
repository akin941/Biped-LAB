"""WP7-02: from a sentence to a deed, or to an honest answer.

The assistant knows the robot's capabilities (ADR-0018): what the robot cannot do is said, not
tried. Sentences are Turkish because the owner is."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Protocol

from bipedlab.brain.intents import Intent, understand

# intent -> the capability a robot needs for it
NEEDS = {"mission": "walk", "follow": "follow", "look": "look", "teach": "teach"}
_CANNOT = {
    "follow": "Seni takip etmeyi henüz bilmiyorum.",
    "look": "Henüz göremiyorum.",
    "teach": "Eşyaları tanımayı henüz bilmiyorum.",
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
    ) -> None:
        self.body, self.capabilities, self.say, self.battery = body, capabilities, say, battery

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
        else:
            if wish.kind == "mission":
                self.say(f"Tamam: {spoken(wish)}.")
            self.body.ask(wish)
        return wish


_SPOKEN = {"don": "dön", "geri": "geri", "derece": "derece", "saga": "sağa", "sag": "sağa",
           "sol": "sola", "cm": "santim"}  # fmt: skip


def spoken(wish: Intent) -> str:
    """The plan in the robot's words, so that a mistake can be heard before it is walked."""
    text = " ".join(_SPOKEN.get(w, w) for w in wish.heard.replace(",", " ,").split())
    return text.replace(" ,", ",").replace(".", ",")
