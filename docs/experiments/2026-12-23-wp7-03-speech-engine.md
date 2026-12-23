# Which offline speech engine for Turkish commands? (WP7-03)

```
env: cloud (4 vCPU Xeon), 2026-12-23
speech: SYNTHETIC, one Piper voice, 30 sentences, clean and with hum + noise at 10 dB and 3 dB SNR
data: docs/experiments/wp7-03/summary.json (every transcript)
```

Scored by what the robot would do after `bipedlab.brain.intents.understand`: right, refused ("not understood", nothing moves),
or wrong. 4 of the 30 sentences ask for things we do not offer (sit, stand up, slower, where are you), where refusing is right.

| engine | clean | 10 dB | 3 dB | wrong | time per command (cloud) |
|---|---|---|---|---|---|
| **Whisper small** | 29 / 30 | 26 / 30 | 23 / 30 | 0 | 1.8 s |
| Whisper base | 27 / 30 | 26 / 30 | 16 / 30 | 0 | 0.8 s |
| Vosk small-tr | 26 / 30 | 18 / 30 | 10 / 30 | 1 | 0.4 s |
| Vosk, command words only | 23 / 30 | 19 / 30 | 9 / 30 | 0 | 0.04 s |

- The understanding layer matters as much as the engine: exact transcripts were only 24 (small) and 21 (base) of 30.
- Vosk hears "dur" as "dört" on clean speech. That rules it out for a robot.
- Vosk's one wrong action: a three-part mission in heavy noise became "geri döndü" and so "go home".

## Choice
Whisper: **small** on the owner's Mac, **base** as the candidate for the Raspberry Pi 5 (speed there not measured).

## The whole chain (cloud, simulation)
`scripts/talk.py`'s microphone path, fed with recordings in real time over a constant hum: sound, Whisper small, intent,
`RobotSession`, biped-runtime, walking robot (WP4-43 policy, symmetrized). Seven sentences in 86 s: walk 2 m, turn left,
turn 30 degrees right, "otur" (refused, as it should be), walk 2 m, "hemen dur" while walking, go home. All seven as asked;
0 falls, 0 supervisor bits, 0 deadline misses. Writing a sentence down took 1.2-1.4 s, after a 0.6 s pause that ends it: **a
spoken "dur" takes about two seconds to act.** It is no emergency stop.

## What this does not show
One synthetic voice is easier than people. The real test is the owner's voice through a real microphone (MAC-79).
