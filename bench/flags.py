"""The singer's flags as checks: what they heard to be right or wrong, tested on songs/generated.

Each check comes from a flag raised in the karaoke and what the singer said about it, and
holds what is known to be true (a line starts around a time, notes are there or are not).

    uv run python bench/flags.py            # pass or fail per check, and the count
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

GENERATED = Path(__file__).parent.parent / "songs" / "generated"


@dataclass(frozen=True)
class LineStarts:
    """The `nth` line (from 1) whose text starts with `text` starts between lo and hi."""

    song: str
    text: str
    nth: int
    lo: float
    hi: float
    said: str

    def check(self, lines, notes) -> tuple[bool, str]:
        found = [ws for ws in lines if " ".join(w for _, w in ws).lower().startswith(self.text)]
        if len(found) < self.nth:
            return False, f"only {len(found)} such lines"
        t = found[self.nth - 1][0][0]
        return self.lo <= t <= self.hi, f"starts at {t:.2f}"


@dataclass(frozen=True)
class WordStarts:
    """The word `word` of the `nth` line starting with `text` starts between lo and hi."""

    song: str
    text: str
    nth: int
    word: str
    lo: float
    hi: float
    said: str

    def check(self, lines, notes) -> tuple[bool, str]:
        found = [ws for ws in lines if " ".join(w for _, w in ws).lower().startswith(self.text)]
        if len(found) < self.nth:
            return False, f"only {len(found)} such lines"
        t = next((s for s, w in found[self.nth - 1] if w.lower().strip(",.") == self.word), None)
        if t is None:
            return False, "word not in the line"
        return self.lo <= t <= self.hi, f"at {t:.2f}"


@dataclass(frozen=True)
class NotesCover:
    """Notes sound for at least `least` (or at most `most`) of the time between lo and hi."""

    song: str
    lo: float
    hi: float
    said: str
    least: float = 0.0
    most: float = 1.0
    pitch_min: int = 0  # only notes from this pitch (MIDI) up count

    def check(self, lines, notes) -> tuple[bool, str]:
        covered = sum(
            max(0.0, min(b, self.hi) - max(a, self.lo)) for a, b, p in notes if p >= self.pitch_min
        )
        share = covered / (self.hi - self.lo)
        return self.least <= share <= self.most, f"notes over {share:.0%} of it"


@dataclass(frozen=True)
class NoteStarts:
    """A note starts between lo and hi."""

    song: str
    lo: float
    hi: float
    said: str

    def check(self, lines, notes) -> tuple[bool, str]:
        first = next((a for a, _, _ in notes if a >= self.lo - 0.5), None)
        ok = first is not None and self.lo <= first <= self.hi
        return ok, f"first note from {self.lo - 0.5:.1f} s at {first:.2f}" if first else "none"


OW, VI = "Ordinary World", "Virtual Insanity (Remastered 2006)"
LIH, DD = "01. Legendary Iron Hood", "06. Daydreaming in the Projects"
BHS = "Black Hole Sun"
CHECKS = [
    LineStarts(OW, "gone away", 1, 68.5, 69.6, "1:09 'Gone away' is too early"),
    LineStarts(OW, "gone away", 2, 144.0, 145.5, "2:25 'Gone away' is too early"),
    LineStarts(OW, "(just blown away)", 1, 239.5, 240.6, "4:00-4:02 is 'just blown away'"),
    LineStarts(OW, "and i don't", 1, 254.8, 256.2, "'And I don't' starts around 4:15"),
    NoteStarts(OW, 103.9, 104.45, "1:45 delayed notes ('Passion' sung from 1:44.15)"),
    NotesCover(OW, 144.4, 145.7, "2:25 'Gone away' is missing its notes", least=0.5),
    NotesCover(OW, 240.0, 242.0, "3:40 '(just blown away)' notes missing", least=0.3),
    NotesCover(OW, 256.0, 262.0, "4:16 'But I won't...' notes missing", least=0.5),
    NotesCover(OW, 262.0, 268.0, "4:21 more notes missing", least=0.5),
    NotesCover(OW, 269.5, 275.0, "4:30 'And as I...' notes missing", least=0.5),
    NotesCover(
        VI, 217.0, 222.0, "flagged 3:40, 'Yeah the world is all I have' sung softly", least=0.4
    ),
    NotesCover(VI, 169.4, 170.2, "flagged 2:48, the held 'now'", least=0.5),
    # Asked about "long held notes far above the rap" (around E4; the rap is G2 to F3).
    NotesCover(
        LIH, 199.0, 207.0, "3:19-3:26 high notes: 'That's a guitar'", most=0.1, pitch_min=58
    ),
    # Flagged during instrumentals: no lyric there (Ordinary World's .txt goes from "survive",
    # held to 2:55, to "Papers", 3:20; Black Hole Sun's downloaded .lrc marks 2:49-3:27 as "...").
    NotesCover(OW, 176.0, 199.6, "flagged 3:17, a held note in the instrumental", most=0.05),
    NotesCover(BHS, 172.0, 204.0, "flagged 2:58, notes in the guitar solo", most=0.05),
    # The rap is G#2 to D#3 there; C#4 and D4 notes came from all voices, the lead stem silent.
    NotesCover(
        LIH, 102.5, 104.5, "1:42 a high background voice heard as notes", most=0.1, pitch_min=58
    ),
    # Sung from about 1.4 s ("da da da..."); the notes started at 6.3 s.
    NotesCover(DD, 1.4, 6.3, "0:04 the intro is sung, its notes missing", least=0.4),
    WordStarts(
        DD,
        "in the projects around",
        2,
        "around",
        77.6,
        78.2,
        "flagged 1:18; the repeats of this line were right",
    ),
]


def read_lines(path: Path):
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        ws = [
            (int(m) * 60 + float(s), w) for m, s, w in re.findall(r"<(\d+):(\d+\.\d+)>(\S+)", raw)
        ]
        if ws:
            lines.append(ws)
    return lines


def read_notes(path: Path):
    import pretty_midi

    tracks = pretty_midi.PrettyMIDI(str(path)).instruments
    return sorted((n.start, n.end, n.pitch) for n in (tracks[0].notes if tracks else []))


def run(generated: Path = GENERATED) -> int:
    passed = 0
    for c in CHECKS:
        lrc, mid = generated / f"{c.song}.lrc", generated / f"{c.song}.mid"
        if not lrc.is_file() or not mid.is_file():
            print(f"  ?    {c.song}: not prepared")
            continue
        ok, detail = c.check(read_lines(lrc), read_notes(mid))
        passed += ok
        print(f"  {'pass' if ok else 'FAIL'} {c.song[:22]:22} {c.said[:58]:58} {detail}")
    print(f"{passed} of {len(CHECKS)} pass")
    return passed


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else GENERATED)
