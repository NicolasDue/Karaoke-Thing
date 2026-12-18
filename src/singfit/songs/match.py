"""Fit a given melody (a MIDI someone made) to the melody heard in the recording.

A given melody has clean notes but its own clock, and often its own key, extra parts (a solo
played on the melody track) or missing ones. What was heard in the recording is on the right
clock but has mistakes. The two are combined phrase by phrase: a given phrase is used where,
moved in time, it agrees with what was heard; elsewhere the heard notes stay.

Only melodies that keep the recording's tempo can be fitted: each phrase is moved, not
stretched.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate

from .model import Note, group_phrases

STEP_S = 0.05  # time grid on which the two melodies are compared
TOLERANCE_ST = 1  # pitch classes this close count as the same note
MAX_OFFSET_S = 90.0  # how far the given melody's clock may be from the recording's
# Agreement is counted where both melodies sound (held notes and breaths differ too much to
# count silence), and only when they overlap for this share of the given melody.
MIN_OVERLAP = 0.5
MIN_OVERALL = 0.55  # agreement the given melody must reach at its best key and single offset,
MIN_STANDOUT = 0.2  # and by how much that must beat its typical agreement in the other keys...
PHRASE_GAP_S = 1.0  # ...then phrases (split at rests this long) are placed one by one,
PHRASE_DRIFT_S = 2.0  # each within this of the one before it,
MIN_PHRASE = 0.7  # and used when this share of it agrees with what was heard
MIN_PHRASE_S = 1.5  # phrases with less singing than this are too short to tell
EDGE_S = 0.1  # heard notes this close to a used phrase are replaced by it


@dataclass(frozen=True, slots=True)
class Fit:
    notes: tuple[Note, ...]  # the combined melody, on the recording's clock
    used_s: float  # sung seconds taken from the given melody
    given_s: float  # sung seconds in the given melody
    overall: float  # agreement at the best key and single offset, where both sound
    standout: float  # how far that is above the median over all twelve keys
    key_shift: int  # semitones the given melody was moved to the recording's key and octave
    offset_s: float  # seconds the given melody as a whole sits from the recording

    @property
    def usable(self) -> bool:
        return self.used_s > 0


def _grid(notes: Sequence[Note], start: float, frames: int) -> np.ndarray:
    """Pitch class per STEP_S frame from `start`, -1 where nothing sounds."""
    grid = np.full(frames, -1, dtype=np.int16)
    for n in notes:
        a = int(round((n.start_s - start) / STEP_S))
        b = max(int(round((n.end_s - start) / STEP_S)), a + 1)
        grid[max(a, 0) : max(min(b, frames), 0)] = n.pitch % 12
    return grid


def _classes(grid: np.ndarray, widen: int) -> np.ndarray:
    """(12, frames) of 0/1: which pitch classes a frame counts as, `widen` semitones around."""
    out = np.zeros((12, len(grid)), dtype=np.float32)
    voiced = np.flatnonzero(grid >= 0)
    for d in range(-widen, widen + 1):
        out[(grid[voiced] + d) % 12, voiced] = 1.0
    return out


def fit_melody(given: Sequence[Note], heard: Sequence[Note]) -> Fit:
    """The given melody laid over what was heard, where the two agree."""
    given_s = sum(n.dur_s for n in given)
    if not given or not heard:
        return Fit(tuple(heard), 0.0, given_s, 0.0, 0.0, 0, 0.0)
    pad = int(MAX_OFFSET_S / STEP_S)
    g0 = given[0].start_s
    g = _grid(given, g0, int((given[-1].end_s - g0) / STEP_S) + 1)
    h0 = heard[0].start_s - MAX_OFFSET_S
    h = _grid(heard, h0, int((max(n.end_s for n in heard) - h0) / STEP_S) + 1 + pad)
    if len(h) < len(g):
        h = np.concatenate([h, np.full(len(g) - len(h), -1, dtype=np.int16)])
    exact, same, near = _classes(g, 0), _classes(h, 0), _classes(h, TOLERANCE_ST)
    sounding_g, sounding_h = (g >= 0).astype(np.float32), (h >= 0).astype(np.float32)
    overlap = correlate(sounding_h, sounding_g, "valid", "fft")
    enough = overlap >= MIN_OVERLAP * sounding_g.sum()

    # Every key and every single offset. A note a semitone off counts half, so the key itself
    # is not blurred by the tolerance.
    per_key = []
    for key in range(12):
        hits = sum(
            correlate(same[(pc + key) % 12] + near[(pc + key) % 12], exact[pc], "valid", "fft")
            for pc in range(12)
            if exact[pc].any()
        )
        score = np.where(enough, hits / np.maximum(overlap, 1.0) / 2.0, 0.0)
        per_key.append((float(score.max()), key, int(np.argmax(score))))
    overall, key, lag = max(per_key)
    standout = overall - float(np.median([score for score, _, _ in per_key]))
    whole = h0 + lag * STEP_S - g0
    if overall < MIN_OVERALL or standout < MIN_STANDOUT:
        return Fit(tuple(heard), 0.0, given_s, overall, standout, 0, whole)

    def agreement(a: int, b: int, at: int) -> float:
        """Agreement of the given frames a..b, placed at heard frame `at`, where both sound."""
        part = g[a:b]
        if at < 0 or at + len(part) > len(h):
            return 0.0
        there = h[at : at + len(part)]
        both = (part >= 0) & (there >= 0)
        if both.sum() < MIN_OVERLAP * (part >= 0).sum():
            return 0.0
        diff = np.abs((part + key - there + 6) % 12 - 6)
        return float((both & (diff <= TOLERANCE_ST)).sum() / both.sum())

    median = lambda ns: float(np.median([n.pitch for n in ns]))  # noqa: E731
    shift = key + 12 * round((median(heard) - median(given) - key) / 12)
    drift = int(PHRASE_DRIFT_S / STEP_S)
    placed: list[Note] = []
    spans: list[tuple[float, float]] = []
    phrases = group_phrases([n.start_s for n in given], [n.end_s for n in given], PHRASE_GAP_S)
    for first, last in phrases:
        notes = given[first:last]
        a = int(round((notes[0].start_s - g0) / STEP_S))
        b = int(round((notes[-1].end_s - g0) / STEP_S)) + 1
        if sum(n.dur_s for n in notes) < MIN_PHRASE_S:
            continue
        tries = [(agreement(a, b, a + lag + d), -abs(d), d) for d in range(-drift, drift + 1)]
        share, _, d = max(tries)
        if share < MIN_PHRASE:
            continue
        lag += d  # the next phrase is looked for from here
        move = h0 + lag * STEP_S - g0
        if spans and notes[0].start_s + move < spans[-1][1]:
            continue  # would land on the phrase before it
        placed += [Note(n.start_s + move, n.dur_s, n.pitch + shift) for n in notes]
        spans.append((notes[0].start_s + move, notes[-1].end_s + move))
    if not placed:
        return Fit(tuple(heard), 0.0, given_s, overall, standout, shift, whole)
    kept = [
        n
        for n in heard
        if not any(n.start_s < b + EDGE_S and n.end_s > a - EDGE_S for a, b in spans)
    ]
    notes = sorted(placed + kept, key=lambda n: n.start_s)
    return Fit(tuple(notes), sum(n.dur_s for n in placed), given_s, overall, standout, shift, whole)
