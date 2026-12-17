"""Song data model: a monophonic vocal melody with phrases."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import SongsConfig
from ..errors import SongParseError


@dataclass(frozen=True, slots=True)
class Note:
    start_s: float
    dur_s: float
    pitch: int  # MIDI

    @property
    def end_s(self) -> float:
        return self.start_s + self.dur_s


@dataclass(frozen=True, slots=True)
class Song:
    title: str
    artist: str | None
    path: str
    format: str  # "midi" | "ultrastar"
    notes: tuple[Note, ...]
    phrases: tuple[tuple[int, int], ...]  # half-open index ranges into notes
    warnings: tuple[str, ...] = ()

    @property
    def pitches(self) -> np.ndarray:
        return np.array([n.pitch for n in self.notes], dtype=int)

    @property
    def durations(self) -> np.ndarray:
        return np.array([n.dur_s for n in self.notes], dtype=float)

    @property
    def low(self) -> int:
        return min(n.pitch for n in self.notes)

    @property
    def high(self) -> int:
        return max(n.pitch for n in self.notes)

    def phrase_length_s(self, phrase: tuple[int, int]) -> float:
        a, b = phrase
        return self.notes[b - 1].end_s - self.notes[a].start_s


@dataclass(frozen=True, slots=True)
class ParseOptions:
    config: SongsConfig = field(default_factory=SongsConfig)
    track: str | None = None  # MIDI only: track index or name


class SongParser(Protocol):
    extensions: tuple[str, ...]

    def parse(self, path: Path, options: ParseOptions) -> Song: ...


def group_phrases(
    starts: Sequence[float], ends: Sequence[float], breath_gap_s: float
) -> tuple[tuple[int, int], ...]:
    """Split a note sequence into phrases wherever the rest before a note is >= breath_gap_s."""
    n = len(starts)
    if n == 0:
        return ()
    phrases = []
    begin = 0
    for i in range(1, n):
        if starts[i] - ends[i - 1] >= breath_gap_s - 1e-9:
            phrases.append((begin, i))
            begin = i
    phrases.append((begin, n))
    return tuple(phrases)


def clean_vocal_line(
    notes: Sequence[Note], config: SongsConfig, name: str
) -> tuple[list[Note], list[str]]:
    """Check that parsed notes are a plausible sung melody; drop rare stray notes.

    Song files in the wild contain "melody" tracks that are a single repeated note, or that
    mix in a few bass notes. Returns (notes, warnings); raises SongParseError when the line
    cannot be a vocal melody.
    """
    notes = list(notes)
    warnings: list[str] = []
    if not notes:
        return notes, warnings

    def span(ns: Sequence[Note]) -> int:
        return max(n.pitch for n in ns) - min(n.pitch for n in ns)

    if span(notes) > config.max_span_st:
        pitches = np.array([n.pitch for n in notes], dtype=float)
        durs = np.array([max(n.dur_s, 1e-9) for n in notes], dtype=float)
        order = np.argsort(pitches)
        cum = np.cumsum(durs[order]) / durs.sum()
        # The 10th-90th percentile band (by sung time) is safely inside the real melody as long
        # as strays are rare; notes far outside it are strays.
        i_low = min(np.searchsorted(cum, 0.10), len(cum) - 1)
        i_high = min(np.searchsorted(cum, 0.90), len(cum) - 1)
        low = pitches[order][i_low] - config.stray_margin_st
        high = pitches[order][i_high] + config.stray_margin_st
        body = [n for n in notes if low <= n.pitch <= high]
        strays = len(notes) - len(body)
        stray_time = sum(n.dur_s for n in notes) - sum(n.dur_s for n in body)
        rare = stray_time <= config.max_stray_share * sum(n.dur_s for n in notes)
        if strays > 0 and body and rare and span(body) <= config.max_span_st:
            warnings.append(f"dropped {strays} stray note(s) far outside the melody's range")
            notes = body
        else:
            raise SongParseError(
                f"{name}: melody spans {span(notes)} semitones, more than one voice sings; "
                "probably not a vocal line"
            )
    distinct = len({n.pitch for n in notes})
    if distinct < config.min_distinct_pitches:
        raise SongParseError(f"{name}: only {distinct} distinct pitch(es); not a sung melody")
    return notes, warnings


def build_song(
    *,
    title: str,
    artist: str | None,
    path: str,
    format: str,
    notes: Sequence[Note],
    config: SongsConfig,
    warnings: Sequence[str] = (),
) -> Song:
    """Validate notes, compute phrases and return a Song. Raises SongParseError on violations."""
    notes = sorted(notes, key=lambda n: (n.start_s, n.pitch))
    if len(notes) < config.min_notes:
        raise SongParseError(
            f"{Path(path).name}: only {len(notes)} usable notes (need {config.min_notes})"
        )
    for i, n in enumerate(notes):
        if not n.dur_s > 0:
            raise SongParseError(f"{Path(path).name}: note {i} has non-positive duration")
        if not 0 <= n.pitch <= 127:
            raise SongParseError(f"{Path(path).name}: note {i} has pitch {n.pitch} outside 0..127")
        if i > 0 and n.start_s < notes[i - 1].end_s - 1e-6:
            raise SongParseError(
                f"{Path(path).name}: notes overlap at {n.start_s:.3f}s (melody is not monophonic)"
            )
    phrases = group_phrases(
        [n.start_s for n in notes], [n.end_s for n in notes], config.breath_gap_s
    )
    return Song(
        title=title,
        artist=artist,
        path=str(path),
        format=format,
        notes=tuple(notes),
        phrases=phrases,
        warnings=tuple(warnings),
    )
