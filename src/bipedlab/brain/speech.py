"""WP7-03: from a microphone to sentences, on this computer only (nothing is uploaded).

:class:`Utterances` cuts the sound into sentences by loudness, :class:`Whisper` writes them
down (engine picked in ``docs/experiments/2026-12-23-wp7-03-speech-engine.md``). Both work on
16 kHz mono float samples, so tests and recordings go the same way as the microphone. Sound is
kept in memory only until it is written down."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

RATE = 16000
BLOCK = 480  # 30 ms
PROMPT = "Robota komutlar: iki metre ileri git, sola dön, dur, eve dön, beni takip et."


class Utterances:
    """Speech is what is clearly louder than the room has been lately.

    ``feed`` takes one block and returns a sentence when one has ended. A robot walks and
    hums: the room level follows slow changes, also while nobody speaks for long."""

    def __init__(
        self,
        factor: float = 3.0,  # times louder than the room
        floor: float = 0.004,  # never below this RMS (a silent room)
        start_blocks: int = 4,  # 0.12 s of speech begins a sentence
        pause_blocks: int = 20,  # 0.6 s of quiet ends it
        max_s: float = 12.0,
    ) -> None:
        self.factor, self.floor = factor, floor
        self.start_blocks, self.pause_blocks = start_blocks, pause_blocks
        self.max_blocks = int(max_s * RATE / BLOCK)
        self.room = floor
        self._first: list[float] = []  # the first half second is taken to be the room
        self._before: deque[np.ndarray] = deque(maxlen=start_blocks + 10)  # 0.3 s of lead-in
        self._now: list[np.ndarray] = []
        self._loud = self._quiet = 0

    def feed(self, block: np.ndarray) -> np.ndarray | None:
        level = float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))
        if len(self._first) < 16:
            self._first.append(level)
            self.room = float(np.median(self._first))
            return None
        loud = level > max(self.floor, self.factor * self.room)
        if not self._now:
            # Down fast, up slowly: speech must not become the room.
            self.room += (0.2 if level < self.room else 0.01) * (level - self.room)
            self._before.append(block)
            self._loud = self._loud + 1 if loud else 0
            if self._loud >= self.start_blocks:
                self._now, self._quiet = list(self._before), 0
                self._before.clear()
            return None
        self._now.append(block)
        self._quiet = 0 if loud else self._quiet + 1
        if self._quiet < self.pause_blocks and len(self._now) < self.max_blocks:
            return None
        too_long = len(self._now) >= self.max_blocks
        out, self._now, self._loud = np.concatenate(self._now), [], 0
        if too_long:  # not a sentence but a new noise: learn it
            self.room = max(self.room, level)
            return None
        return out


class Whisper:
    """faster-whisper; the model is downloaded once and then runs offline."""

    def __init__(self, model: str = "small", threads: int = 4) -> None:
        from faster_whisper import WhisperModel

        self.model: Any = WhisperModel(
            model, device="cpu", compute_type="int8", cpu_threads=threads
        )

    def write(self, sound: np.ndarray) -> str:
        parts, _ = self.model.transcribe(
            sound.astype(np.float32),
            language="tr",
            beam_size=1,
            initial_prompt=PROMPT,
            condition_on_previous_text=False,
        )
        return " ".join(p.text.strip() for p in parts if p.no_speech_prob < 0.6)


def microphone(device: str | int | None = None) -> Iterator[np.ndarray]:
    """Blocks from the default microphone; macOS asks the owner for permission once."""
    import queue

    import sounddevice as sd

    blocks: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
    with sd.InputStream(
        samplerate=RATE, channels=1, blocksize=BLOCK, dtype="float32", device=device,
        callback=lambda data, *_: blocks.put(data[:, 0].copy()),
    ):  # fmt: skip
        while True:
            yield blocks.get()


def sentences(blocks: Iterable[np.ndarray], engine: Any) -> Iterator[str]:
    cutter = Utterances()
    for block in blocks:
        if (sound := cutter.feed(block)) is not None and (text := engine.write(sound).strip()):
            yield text
