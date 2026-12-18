"""Syllable onsets of a voice: where each new sound starts, for scoring timing in the karaoke.

The page runs the same detector on the microphone (see `page.html`, "onset detection"), so the
original singer and the person at the microphone are measured the same way. Keep the two in step.

Method: short-time spectrum, loudness-normalised rise in energy from one frame to the next
(spectral flux), then peaks that stand out from the last moments.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 44100
WINDOW_S = 0.023  # analysis window; rounded to a power of two in samples
HOPS_PER_WINDOW = 4
LAG = 3  # frames between the two spectra compared
BAND_HZ = (150.0, 8000.0)
GATE_DB = -32.0  # frames this far below the recent peak level are silence
ABS_GATE = 0.004  # and so are frames below this level, whatever came before
PEAK_HALF_LIFE_S = 2.0
THRESHOLD = 0.12  # least normalised flux for an onset
RISE = 1.6  # and it must be this many times the average of the last moments
AVERAGE_S = 0.12
NEIGHBOUR_S = 0.035  # an onset is the largest value within this time on both sides
REFRACTORY_S = 0.07


def window_size(sr: int) -> int:
    return 1 << round(np.log2(WINDOW_S * sr))


def onset_strength(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    """(strength per frame, level per frame, seconds per frame). Frame i ends at (i+1)·hop."""
    n = window_size(sr)
    hop = n // HOPS_PER_WINDOW
    x = np.concatenate([np.zeros(n - hop, dtype=np.float32), np.asarray(audio, dtype=np.float32)])
    count = (len(x) - n) // hop + 1
    if count <= 0:
        return np.zeros(0), np.zeros(0), hop / sr
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    frames = x[idx]
    level = np.sqrt(np.mean(frames**2, axis=1))
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    mag = np.abs(np.fft.rfft(frames * win, axis=1))
    lo, hi = (int(round(f * n / sr)) for f in BAND_HZ)
    mag = mag[:, lo : hi + 1]
    prev = np.vstack([np.zeros((LAG, mag.shape[1])), mag[:-LAG]])
    rise = np.maximum(mag - prev, 0).sum(axis=1)
    total = mag.sum(axis=1) + prev.sum(axis=1)
    strength = np.where(total > 0, rise / np.maximum(total, 1e-12), 0.0)
    return strength, level, hop / sr


def pick_onsets(strength: np.ndarray, level: np.ndarray, frame_s: float) -> list[float]:
    """Onset times in seconds, from the per-frame strength. Causal apart from a short look-ahead."""
    decay = 0.5 ** (frame_s / PEAK_HALF_LIFE_S)
    near = max(1, round(NEIGHBOUR_S / frame_s))
    avg_n = max(1, round(AVERAGE_S / frame_s))
    gate = 10 ** (GATE_DB / 20)
    out: list[float] = []
    peak = 0.0
    last = -1e9
    loud = np.zeros(len(level), dtype=bool)
    for i, v in enumerate(level):
        peak = max(peak * decay, float(v))
        loud[i] = v >= ABS_GATE and v >= peak * gate
    for i in range(len(strength) - near):
        s = strength[i]
        if s < THRESHOLD or not loud[min(i + LAG, len(loud) - 1)]:
            continue
        a = max(0, i - near)
        if s < strength[a : i + near + 1].max() or (i > a and s <= strength[a:i].max()):
            continue
        before = strength[max(0, i - avg_n - near) : a]
        if len(before) and s < RISE * before.mean():
            continue
        t = (i + 1) * frame_s - (LAG * frame_s) / 2
        if t - last < REFRACTORY_S:
            continue
        out.append(round(float(t), 4))
        last = t
    return out


def detect_onsets(audio: np.ndarray, sr: int) -> list[float]:
    strength, level, frame_s = onset_strength(audio, sr)
    return pick_onsets(strength, level, frame_s)


STEADY_SHIFTS = (0.25, 0.5, 0.75)  # of a hop
STEADY_RATE = 48000  # the other usual microphone rate
STEADY_S = 0.035  # the page's FULL_S: found again within the time that earns full marks


def _moved(audio: np.ndarray, sr: int, share: float) -> np.ndarray:
    """Onsets of the sound with its start moved by `share` of a hop, on the sound's own clock."""
    k = round(share * (window_size(sr) // HOPS_PER_WINDOW))
    found = detect_onsets(np.concatenate([np.zeros(k, np.float32), audio]), sr)
    return np.array(found) - k / sr


def steady_onsets(
    audio: np.ndarray, sr: int, other: np.ndarray | None = None, other_sr: int = STEADY_RATE
) -> tuple[list[float], list[float]]:
    """(steady onsets, the other onsets). Steady: those of `detect_onsets` found again, within
    `STEADY_S`, wherever the analysis frames fall: with the sound moved by each of
    `STEADY_SHIFTS`, and in `other`, the same sound at another sample rate, moved or not.
    The others are every onset found in any of those that is not near a steady one.

    A tenth of the onsets are borderline: found or not, or tens of milliseconds elsewhere,
    according to where the frames fall, and the microphone's frames fall anywhere, at its own
    rate. A singer cannot be marked on those: they are neither asked for nor counted against
    whoever makes them (the page's `matchScore`).
    """
    audio = np.asarray(audio, dtype=np.float32)
    base = detect_onsets(audio, sr)
    again = [_moved(audio, sr, share) for share in STEADY_SHIFTS]
    if other is not None:
        other = np.asarray(other, dtype=np.float32)
        again += [_moved(other, other_sr, share) for share in (0.0, 0.5)]
    steady = [t for t in base if all(len(f) and np.min(np.abs(f - t)) <= STEADY_S for f in again)]
    kept = np.array(steady)
    rest: list[float] = []
    for t in sorted([*base, *(float(t) for f in again for t in f)]):
        if len(kept) and np.min(np.abs(kept - t)) <= STEADY_S:
            continue
        if rest and t - rest[-1] <= STEADY_S:
            continue
        rest.append(float(t))
    return steady, rest


def marks_of_file(path: str | Path) -> tuple[list[float], list[float]]:
    """`steady_onsets` of an audio file (any format ffmpeg reads), mixed to mono."""
    from ..audio.separate import load_stereo

    return steady_onsets(
        load_stereo(path, SR).mean(axis=0), SR, load_stereo(path, STEADY_RATE).mean(axis=0)
    )


def onsets_of_file(path: str | Path) -> list[float]:
    """Onsets of an audio file (any format ffmpeg reads), mixed to mono."""
    from ..audio.separate import load_stereo

    return detect_onsets(load_stereo(path, SR).mean(axis=0), SR)
