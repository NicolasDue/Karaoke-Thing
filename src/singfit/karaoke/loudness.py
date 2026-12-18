"""How loud the original singer sings each note, for scoring whether you follow their dynamics.

A continuous target, not soft/loud classes: for each note, the singer's level in dB relative to
their usual level in the song (0 is their median; +4 is 4 dB louder than usual). Only the
ups and downs count, so the microphone's gain and your distance from it do not matter.

Loudness is measured as broadcast loudness meters do (ITU-R BS.1770 "K" weighting: a high-pass
at 38 Hz and a +4 dB shelf above 1.5 kHz, where the ear is most sensitive), every 50 ms. The
page measures the microphone the same way, with Web Audio's biquad filters, which follow the
same formulas (see `page.html`, "loudness"); keep the two in step.

Each note's level is the mean power of the frames inside it. Smoothing is left to the page,
which smooths the targets and your own levels the same way (over the notes centred within
SMOOTH_S of each note, weighted by how long you sang them): sung into the page, the original
voice then follows its own targets with a correlation of 0.96 to 1.00 on the nine songs
prepared here, where a target smoothed differently got 0.59 to 0.97. Why smooth at all: on
those songs, once smoothed this much a singer's repeated lines follow the same loudness shape
(correlation 0.32, against 0.07 for unrelated lines), while frame by frame they hardly do
(0.12): what is left there is consonants and vowels, not dynamics. The separated voice keeps
about 10 dB between soft and loud notes (10th to 90th percentile).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..songs.model import Note

SR = 16000
HOP_S = 0.05
WINDOW_S = 0.064
SMOOTH_S = 0.5
# Levels are kept within this of the usual level: further is a breath or a bit of another sound
# left by the separation, not dynamics, and alone it would sway the comparison.
CLIP_DB = 12.0
# K weighting, as two biquads (the RBJ cookbook formulas Web Audio's BiquadFilterNode uses)
HIGHPASS_HZ, HIGHPASS_Q = 38.0, 0.5
SHELF_HZ, SHELF_DB = 1500.0, 4.0


def _biquad(kind: str, f0: float, sr: int, q: float = 0.7071, gain_db: float = 0.0):
    w0 = 2 * np.pi * f0 / sr
    cos, sin = np.cos(w0), np.sin(w0)
    if kind == "highpass":
        alpha = sin / (2 * q)
        b = [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2]
        a = [1 + alpha, -2 * cos, 1 - alpha]
    else:  # highshelf with shelf slope 1, as Web Audio's
        big = 10 ** (gain_db / 40)
        alpha = sin / 2 * np.sqrt(2)
        root = 2 * np.sqrt(big) * alpha
        b = [
            big * ((big + 1) + (big - 1) * cos + root),
            -2 * big * ((big - 1) + (big + 1) * cos),
            big * ((big + 1) + (big - 1) * cos - root),
        ]
        a = [
            (big + 1) - (big - 1) * cos + root,
            2 * ((big - 1) - (big + 1) * cos),
            (big + 1) - (big - 1) * cos - root,
        ]
    return np.array(b) / a[0], np.array(a) / a[0]


def weighted(mono: np.ndarray, sr: int) -> np.ndarray:
    """The signal through the K weighting filters."""
    from scipy.signal import lfilter

    x = np.asarray(mono, dtype=np.float64)
    for b, a in (
        _biquad("highpass", HIGHPASS_HZ, sr, q=HIGHPASS_Q),
        _biquad("highshelf", SHELF_HZ, sr, gain_db=SHELF_DB),
    ):
        x = lfilter(b, a, x)
    return x


def loudness(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(frame centres in seconds, loudness in dB) every HOP_S."""
    x = weighted(mono, sr)
    hop, win = int(HOP_S * sr), int(WINDOW_S * sr)
    count = max(0, (len(x) - win) // hop + 1)
    power = np.array([np.mean(np.square(x[i * hop : i * hop + win])) for i in range(count)])
    times = (np.arange(count) * hop + win / 2) / sr
    return times, 10 * np.log10(power + 1e-12)


def note_levels(times: np.ndarray, db: np.ndarray, notes: Sequence[Note]) -> list[float | None]:
    """Each note's level (the mean power of its frames) in dB relative to the singer's median
    over the notes, within CLIP_DB of it (None for a note no frame falls in). Not smoothed:
    the page smooths it as it smooths yours (SMOOTH_S)."""
    power = 10 ** (np.asarray(db) / 10)
    levels: list[float | None] = []
    for n in notes:
        inside = (times >= n.start_s) & (times < n.end_s)
        levels.append(float(10 * np.log10(power[inside].mean())) if inside.any() else None)
    known = np.array([v for v in levels if v is not None])
    if not len(known):
        return levels
    durs = np.array([n.dur_s for n, v in zip(notes, levels, strict=True) if v is not None])
    order = np.argsort(known)
    cum = np.cumsum(durs[order])
    middle = float(known[order][np.searchsorted(cum, cum[-1] / 2)])
    return [
        None if v is None else round(float(np.clip(v - middle, -CLIP_DB, CLIP_DB)), 1)
        for v in levels
    ]


def levels_of_file(path: str | Path, notes: Sequence[Note]) -> list[float | None]:
    """`note_levels` of the original singer's isolated voice, from its audio file."""
    from ..audio.separate import load_stereo

    mono = load_stereo(path, SR).mean(axis=0)
    return note_levels(*loudness(mono, SR), notes)
