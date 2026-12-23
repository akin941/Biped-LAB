"""WP7-02/03: what a spoken Turkish sentence asks for, or an honest "I did not get that".

:func:`understand` turns a transcript into one :class:`Intent`. Speech recognisers make small
mistakes ("sol a kirk bes derece don"), so words are matched against the command vocabulary
with a few wrong letters and ignoring where the spaces are. The rule that matters more than
hearing everything: **a doubtful sentence moves nothing.**

- Every part of the sentence must be explained by known words, or it is refused as a whole.
- If a second reading that asks for something else is nearly as good, it is refused.
- "gitme", "dönme" (don't) are words of their own and never become "git", "dön".
- A sentence with "dur" and no plan around it is a stop, however badly the rest was heard.

Movement goes through :func:`bipedlab.autonomy.phrases.plan_text`, so its limits hold."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from bipedlab.autonomy import phrases
from bipedlab.autonomy.mission import MissionError


@dataclass(frozen=True)
class Intent:
    """``kind``: stop, mission, follow, unfollow, look, teach, battery, unknown."""

    kind: str
    heard: str = ""  # the sentence as it was understood
    steps: tuple[dict[str, Any], ...] = field(default=())  # mission
    name: str = ""  # teach
    why: str = ""  # unknown


_ONES = {"bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8,
         "dokuz": 9}  # fmt: skip
_TENS = {"on": 10, "yirmi": 20, "otuz": 30, "kirk": 40, "elli": 50, "altmis": 60, "yetmis": 70,
         "seksen": 80, "doksan": 90}  # fmt: skip
_NUMBERS = {*_ONES, *_TENS, "yuz", "bucuk", "yarim"}
_MOVE = {"metre", "santim", "santimetre", "ileri", "git", "ilerle", "yuru", "sola", "saga", "sol",
         "sag", "don", "derece", "arkana", "eve", "basa", "geri", "gel", "saniye", "bekle", "dur",
         "sonra", "ve"}  # fmt: skip
_NOT = {"gitme", "donme", "durma", "bekleme", "yurume", "gelme", "ilerleme"}
_OTHER = {"beni", "takip", "et", "etme", "etmeyi", "birak", "pesimden", "pesimi", "ne", "bu",
          "goruyorsun", "nedir", "pilin", "kadar", "sarjin", "hemen", "simdi", "lutfen",
          "robot"}  # fmt: skip
_FILLER = {"hemen", "simdi", "lutfen", "robot"}  # only before or after a request
VOCABULARY = tuple(sorted(_NUMBERS | _MOVE | _NOT | _OTHER))

MARGIN = 0.75  # a different reading this close to the best one: refuse
FIRST_COST = 0.4  # extra for a wrong first letter
SPACE_COST = 0.2  # a word that begins where the recogniser heard no space
_TEACH = re.compile(r"^(?:bu benim|bunun ad[ıi]|bu bir)\s+(.+)$")


def _norm(text: str) -> str:
    text = re.sub(r"(?<=\d)[.,](?=\d)", "_", phrases._norm(text))
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _allowed(word: str) -> int:
    """How many wrong letters a word may have and still count."""
    return 0 if len(word) <= 2 else 1 if len(word) <= 6 else 2


def _distance(a: str, b: str, limit: int) -> int:
    """Edit distance, or ``limit + 1`` if it is more than ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
        if min(row) > limit:
            return limit + 1
    return min(row[-1], limit + 1)


def readings(text: str, keep: int = 12) -> list[tuple[float, tuple[str, ...]]]:
    """The cheapest ways to read ``text`` as vocabulary words and numbers: (cost, words)."""
    spaced = _norm(text)
    s = spaced.replace(" ", "")
    if not s or len(s) > 160:
        return []
    begins, k = set(), 0
    for token in spaced.split():
        begins.add(k)
        k += len(token)
    best: list[dict[tuple[str, ...], float]] = [{} for _ in range(len(s) + 1)]
    best[0][()] = 0.0
    for i in range(len(s)):
        if not best[i]:
            continue
        here = sorted(best[i].items(), key=lambda r: r[1])[:keep]
        found: dict[tuple[int, str], float] = {}
        digits = re.match(r"\d+(?:_\d+)?", s[i:])
        if digits:
            found[i + digits.end(), digits.group().replace("_", ".")] = 0.0
        else:
            for w in VOCABULARY:
                n = _allowed(w)
                for j in range(max(i + 1, i + len(w) - n), min(len(s), i + len(w) + n) + 1):
                    d = _distance(s[i:j], w, n)
                    if d <= n:  # a wrong first letter is the rarer slip
                        found[j, w] = d + (0.0 if s[i] == w[0] else FIRST_COST)
        for (j, w), slips in found.items():
            cost = slips + (0.0 if i in begins else SPACE_COST)
            for words, c in here:
                new, total = (*words, w), c + cost
                if total < best[j].get(new, 1e9):
                    best[j][new] = total
    most = max(1.0, 0.2 * len(s))
    out = [(c, w) for w, c in best[-1].items() if c <= most]
    return sorted(out, key=lambda r: (r[0], len(r[1])))[:keep]


def _numbers(words: tuple[str, ...]) -> list[str] | None:
    """Number words to digits ("kirk bes" -> "45", "bir bucuk" -> "1.5"); None if it is no
    number a person would say ("bes iki")."""
    out: list[str] = []
    i = 0
    while i < len(words):
        if words[i] not in _NUMBERS:
            out.append(words[i])
            i += 1
            continue
        v: float = 0.0
        j = i
        if words[j] == "yarim":
            v, j = 0.5, j + 1
        else:
            if j + 1 < len(words) and words[j] in _ONES and words[j + 1] == "yuz":
                v, j = 100.0 * _ONES[words[j]], j + 2
            elif words[j] == "yuz":
                v, j = 100.0, j + 1
            if j < len(words) and words[j] in _TENS:
                v, j = v + _TENS[words[j]], j + 1
            if j < len(words) and words[j] in _ONES:
                v, j = v + _ONES[words[j]], j + 1
            if j < len(words) and j > i and words[j] == "bucuk":
                v, j = v + 0.5, j + 1
        if j == i or (j < len(words) and words[j] in _NUMBERS):
            return None
        out.append(f"{v:g}")
        i = j
    return out


_FIXED = {
    ("beni", "takip", "et"): "follow",
    ("takip", "et"): "follow",
    ("pesimden", "gel"): "follow",
    ("takip", "etme"): "unfollow",
    ("beni", "takip", "etme"): "unfollow",
    ("pesimden", "gelme"): "unfollow",
    ("takip", "etmeyi", "birak"): "unfollow",
    ("beni", "takip", "etmeyi", "birak"): "unfollow",
    ("pesimi", "birak"): "unfollow",
    ("bu", "ne"): "look",
    ("bu", "nedir"): "look",
    ("ne", "goruyorsun"): "look",
    ("pilin", "ne", "kadar"): "battery",
    ("sarjin", "ne", "kadar"): "battery",
}


def _meaning(words: tuple[str, ...]) -> Intent | None:
    """The intent of one reading; None if these words ask for nothing we know."""
    core = words
    while core and core[0] in _FILLER:
        core = core[1:]
    while core and core[-1] in _FILLER:
        core = core[:-1]
    if core and set(core) == {"dur"}:
        return Intent("stop", "dur")
    if core in _FIXED:
        return Intent(_FIXED[core], " ".join(core))
    if any(w in _NOT for w in core) or any(w in _OTHER for w in core):
        return None
    said = _numbers(core)
    if said is None:
        return None
    clauses = _clauses(" ".join(said))
    if not clauses:
        return None
    text = ", ".join(clauses)
    try:
        steps = phrases.plan_text(text)
    except MissionError:
        return None
    return Intent("mission", text, steps=tuple(steps))


_N = r"(\d+(?:\.\d+)?)"
# Every word of a clause has its place; ``phrases`` alone would skip words it does not need.
_CLAUSES = [
    (re.compile(p), typed)
    for p, typed in (
        (rf"{_N} metre (?:ileri(?: git)?|ilerle|yuru|git)", r"\1 metre ileri"),
        (rf"{_N} santim(?:etre)? (?:ileri(?: git)?|ilerle|yuru|git)", r"\1 cm ileri"),
        (rf"ileri {_N} metre(?: git)?", r"\1 metre ileri"),
        (rf"ileri {_N} santim(?:etre)?(?: git)?", r"\1 cm ileri"),
        (rf"(sola?|saga?) {_N} derece don", r"\1 \2 derece don"),
        (rf"{_N} derece (sola?|saga?) don", r"\2 \1 derece don"),
        (r"(sola?|saga?) don", r"\1 don"),
        (r"arkana don", r"arkana don"),
        (r"(?:eve|basa) (?:don|git|gel)|geri (?:don|gel)", r"eve don"),
        (rf"{_N} saniye (?:bekle|dur)", r"\1 saniye bekle"),
        (r"dur", r"dur"),
    )
]


def _clauses(text: str) -> list[str] | None:
    """The sentence as typed clauses (people do not say commas), or None if any word is
    left over."""
    out: list[str] = []
    for part in re.split(r"\s*\b(?:sonra|ve)\b\s*", text):
        while part:
            # Longest first: "2 metre ileri git" before "2 metre ileri".
            hits = [(m, t) for p, t in _CLAUSES if (m := re.match(p.pattern + r"(?:\s+|$)", part))]
            if not hits:
                return None
            m, typed = max(hits, key=lambda h: h[0].end())
            out.append(m.expand(typed))
            part = part[m.end() :]
    return out


def understand(text: str) -> Intent:
    plain = " ".join(re.sub(r"[^\w\s]", " ", text.replace("İ", "i").lower()).split())
    if not plain:
        return Intent("unknown", why="nothing was said")
    m = _TEACH.match(plain)
    if m and len(m.group(1).split()) <= 3:
        return Intent("teach", plain, name=m.group(1))
    found = readings(text)
    options = [(c, i) for c, w in found if (i := _meaning(w)) is not None]
    # The words fit something we refuse ("iki yüz derece", "gitme") better than any wish we
    # could grant: do not grant the poorer match.
    if options and options[0][0] >= found[0][0] + MARGIN:
        options = []
    if not options:
        # Better to stop once too often: "dur" said clearly wins over an unclear rest.
        if "dur" in _norm(text).split() and not set(_norm(text).split()) & _MOVE - {"dur"}:
            return Intent("stop", "dur")
        return Intent("unknown", plain, why="not understood")
    cost, best = options[0]
    same = (best.kind, best.steps)
    for c, other in options[1:]:
        if (other.kind, other.steps) != same and c < cost + MARGIN:
            return Intent("unknown", plain, why=f"{best.heard!r} or {other.heard!r}?")
    return best
