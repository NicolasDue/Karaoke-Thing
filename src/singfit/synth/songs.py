"""Demo material: what the synthetic singer sings, and demo songs with known difficulty.

Everything is built relative to the default SyntheticSinger (A2..F4, comfortable D3..C4) and
to the timing the voice material demonstrates (DEMO_* constants below).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..songs.midi import write_midi
from ..songs.model import Note
from ..songs.ultrastar import write_ultrastar
from .voice import SyntheticSinger

NOTE_GAP_S = 0.06  # rest between notes inside a phrase
PHRASE_REST_S = 0.7  # rest between phrases

# Timing the voice material demonstrates.
DEMO_FAST_IOI_S = 0.18  # two fast runs: 0.12 s notes + 0.06 s gaps
DEMO_LONGEST_PHRASE_S = 8.0  # one sustained phrase
DEMO_LARGEST_LEAP_ST = 7  # fifths in the arpeggios


def phrases_to_notes(
    phrases: Sequence[tuple[Sequence[int], Sequence[float] | float]],
    *,
    start_s: float = 0.3,
    gap_s: float = NOTE_GAP_S,
    rest_s: float = PHRASE_REST_S,
) -> list[Note]:
    """Lay phrases out in time. Each phrase is (pitches, durations-or-one-duration)."""
    notes: list[Note] = []
    t = start_s
    for pitches, durs in phrases:
        ds = [durs] * len(pitches) if isinstance(durs, (int, float)) else list(durs)
        for p, d in zip(pitches, ds, strict=True):
            notes.append(Note(round(t, 6), d, int(p)))
            t += d + gap_s
        t += rest_s - gap_s
    return notes


# ---- voice material -------------------------------------------------------------------------


def voice_material(s: SyntheticSinger) -> list[list[Note]]:
    """Three recordings' worth of exercises: about 70% of sung time inside the comfortable range,
    the rest spread over the low and high edges, plus long holds, a long phrase, fast runs and
    arpeggios with fifths. Returns one note list per recording."""
    lo, hi = int(s.lowest), int(s.highest)
    cl, ch = int(s.comfort_low), int(s.comfort_high)
    mid = (cl + ch) // 2

    low_edge = list(range(cl - 1, lo - 1, -1))  # 49..45
    high_edge = list(range(ch + 1, hi + 1))  # 61..65

    rec1 = [
        (low_edge, 0.6),
        (low_edge[::-1], 0.6),
        (low_edge[2:] + low_edge[2:][::-1][1:], 0.6),
        ([cl, cl + 2, cl + 4, cl + 5, cl + 7, cl + 5, cl + 4, cl + 2, cl], 0.5),
        ([mid], 3.0),  # long hold
        ([cl, cl + 4, cl + 7, cl + 4, cl, cl + 7, cl], 0.45),  # arpeggio with fifths
        ([cl + 2, cl + 3, cl + 5, cl + 7, cl + 5, cl + 3, cl + 2], 0.5),
    ]
    rec2 = [
        (high_edge, 0.6),
        (high_edge[::-1], 0.6),
        (high_edge[2:] + high_edge[2:][::-1][1:], 0.6),
        ([ch, ch - 2, ch - 3, ch - 5, ch - 7, ch - 5, ch - 3, ch - 2, ch], 0.5),
        ([mid + 2], 3.0),  # long hold
        ([ch - 7, ch - 3, ch, ch - 3, ch - 7, ch, ch - 7], 0.45),  # arpeggio with fifths
        ([ch - 2, ch - 4, ch - 5, ch - 7, ch - 5, ch - 4, ch - 2], 0.5),
    ]
    run = [cl + 2, cl + 3, cl + 5, cl + 7, cl + 8, cl + 7, cl + 5, cl + 3] * 2
    long_phrase = [
        cl + 2,
        cl + 3,
        cl + 5,
        cl + 7,
        cl + 5,
        cl + 3,
        cl + 2,
        cl + 3,
        cl + 5,
        cl + 7,
        cl + 8,
        cl + 7,
        cl + 5,
        cl + 3,
    ]
    rec3 = [
        (run, 0.12),  # fast run (IOI 0.18 s)
        (long_phrase, 0.52),  # ~8 s phrase
        ([cl + 1, cl + 3, cl + 5, cl + 6, cl + 5, cl + 3, cl + 1], 0.5),
        (run[::-1], 0.12),  # second fast run
        ([mid - 1, mid, mid + 2, mid, mid - 1, mid - 3, mid - 1], 0.55),
        ([cl, cl + 7, cl + 4, cl + 7, cl + 9, cl + 7, cl + 4], 0.45),
        ([ch, ch - 1, ch - 3, ch - 1, ch], 0.6),
        ([cl, cl + 1, cl + 3, cl + 1, cl], 0.6),
    ]
    return [phrases_to_notes(r) for r in (rec1, rec2, rec3)]


# ---- demo songs -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DemoSong:
    slug: str
    title: str
    format: str  # "midi" | "ultrastar"
    notes: list[Note]
    expect: str  # human description of the expected outcome
    weakest: str | None  # component expected to be lowest, None for easy songs

    @property
    def filename(self) -> str:
        # MIDI titles come from the file name, so name files by title.
        return self.title + (".mid" if self.format == "midi" else ".txt")


def _ballad(shift: int = 0) -> list[Note]:
    cl = 50
    phrases = [
        [cl, cl + 2, cl + 3, cl + 5, cl + 3, cl + 2],
        [cl + 5, cl + 7, cl + 8, cl + 10, cl + 8, cl + 7],
        [cl + 7, cl + 5, cl + 3, cl + 2, cl, cl + 2],
        [cl + 3, cl + 5, cl + 7, cl + 8, cl + 10, cl + 7],
        [cl + 5, cl + 3, cl + 2, cl, cl + 2, cl],
        [cl + 10, cl + 8, cl + 7, cl + 5, cl + 7, cl + 10],
    ]
    durs = [0.6, 0.4, 0.4, 0.8, 0.4, 0.8]
    return phrases_to_notes(
        [([p + shift for p in ph], durs) for ph in phrases], start_s=0.5, gap_s=0.05, rest_s=0.8
    )


def _wide_range() -> list[Note]:
    up = list(range(44, 69, 2))  # 44..68: 24 semitones (two octaves), 4 more than the singer's 20
    durs_up = [1.5] + [0.5] * (len(up) - 2) + [1.5]
    down = up[::-1]
    durs_down = [1.5] + [0.5] * (len(down) - 2) + [1.5]
    return phrases_to_notes(
        [
            (up[:7], durs_up[:7]),
            (up[7:], durs_up[7:]),
            (down[:7], durs_down[:7]),
            (down[7:], durs_down[7:]),
        ],
        gap_s=0.05,
        rest_s=0.8,
    )


def _fast_patter() -> list[Note]:
    # IOI 0.10 s, about half the demonstrated 0.18 s. Written on a BPM 600 grid (0.025 s beats).
    pattern = [52, 53, 55, 57, 58, 57, 55, 53] * 2
    return phrases_to_notes([(pattern, 0.075)] * 4, start_s=0.5, gap_s=0.025, rest_s=0.5)


def _long_phrases() -> list[Note]:
    # Two phrases of ~16 s, twice the demonstrated 8 s.
    line = [52, 53, 55, 57, 55, 53, 52, 53, 55, 57, 58, 57, 55, 53, 52]
    return phrases_to_notes([(line * 2, 0.5)] * 2, start_s=0.5, gap_s=0.05, rest_s=1.0)


def _leaps() -> list[Note]:
    # Octave-plus leaps (12-14 st) inside the singer's range; demonstrated leaps are fifths.
    phrase = [48, 62, 50, 62, 48, 61, 50, 63]
    return phrases_to_notes([(phrase, 0.5)] * 4, start_s=0.5, gap_s=0.05, rest_s=0.8)


def demo_songs() -> list[DemoSong]:
    return [
        DemoSong(
            "easy_ballad", "Easy Ballad", "midi", _ballad(0), "top of the list, shift 0", None
        ),
        DemoSong(
            "easy_ballad_high",
            "Easy Ballad (High Key)",
            "ultrastar",
            _ballad(7),
            "same score as Easy Ballad, shift -7",
            None,
        ),
        DemoSong(
            "wide_range",
            "Wide Range",
            "midi",
            _wide_range(),
            "low range ease at every shift",
            "range",
        ),
        DemoSong(
            "fast_patter", "Fast Patter", "ultrastar", _fast_patter(), "low speed ease", "speed"
        ),
        DemoSong(
            "long_phrases", "Long Phrases", "midi", _long_phrases(), "low breath ease", "breath"
        ),
        DemoSong("leaps", "Big Leaps", "ultrastar", _leaps(), "low leaps ease", "leaps"),
    ]


_ULTRASTAR_BPM = {"fast_patter": 600.0}


def write_demo_song(song: DemoSong, directory: Path) -> Path:
    path = directory / song.filename
    if song.format == "midi":
        write_midi(path, [("Vocals", song.notes)])
    else:
        write_ultrastar(
            path, song.notes, title=song.title, bpm=_ULTRASTAR_BPM.get(song.slug, 300.0)
        )
    return path


def write_demo_songs(
    directory: Path,
    songs: Sequence[DemoSong] | None = None,
    writer: Callable[[DemoSong, Path], Path] = write_demo_song,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return [writer(s, directory) for s in (songs or demo_songs())]
