"""Unit conversions and small numeric helpers.

Pitch is always MIDI semitones (float for sung pitch, int for song notes).
Time is always seconds. All conversions live here.
"""

from __future__ import annotations

import math

import numpy as np

A4_MIDI = 69
A4_HZ = 440.0

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def hz_to_midi(hz):
    """Frequency in Hz to MIDI pitch (float). Works on scalars and arrays; non-positive -> NaN."""
    arr = np.asarray(hz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = A4_MIDI + 12.0 * np.log2(arr / A4_HZ)
    out = np.where(arr > 0, out, np.nan)
    return float(out) if out.ndim == 0 else out


def midi_to_hz(midi):
    """MIDI pitch to frequency in Hz. Works on scalars and arrays."""
    arr = np.asarray(midi, dtype=float)
    out = A4_HZ * 2.0 ** ((arr - A4_MIDI) / 12.0)
    return float(out) if out.ndim == 0 else out


def note_name(midi: float) -> str:
    """Nearest note name in scientific pitch notation, e.g. 60 -> 'C4', 69 -> 'A4'."""
    if midi is None or (isinstance(midi, float) and math.isnan(midi)):
        return "?"
    n = int(round(midi))
    return f"{_NOTE_NAMES[n % 12]}{n // 12 - 1}"


def note_to_midi(name: str) -> int:
    """Parse a note name like 'C4', 'F#3' or 'Bb2' into a MIDI number."""
    s = name.strip()
    if not s:
        raise ValueError("empty note name")
    letter = s[0].upper()
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}.get(letter)
    if base is None:
        raise ValueError(f"bad note name: {name!r}")
    rest = s[1:]
    acc = 0
    while rest and rest[0] in "#b":
        acc += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    try:
        octave = int(rest)
    except ValueError as e:
        raise ValueError(f"bad note name: {name!r}") from e
    return (octave + 1) * 12 + base + acc


def cents(semitones):
    """Semitones to cents."""
    return np.asarray(semitones, dtype=float) * 100.0


def ramp(x, a: float, b: float):
    """Linear ramp: 0 at or below a, 1 at or above b. Requires b > a."""
    if b <= a:
        raise ValueError("ramp requires b > a")
    out = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return float(out) if out.ndim == 0 else out


def saturate(x, full_at: float):
    """x / full_at clipped to [0, 1]. Requires full_at > 0."""
    if full_at <= 0:
        raise ValueError("saturate requires full_at > 0")
    out = np.clip(np.asarray(x, dtype=float) / full_at, 0.0, 1.0)
    return float(out) if out.ndim == 0 else out


def weighted_percentile(values, weights, q: float) -> float:
    """Weighted percentile (q in 0..100) using the midpoint-of-cumulative-weight rule."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if v.size == 0:
        raise ValueError("weighted_percentile of empty input")
    if v.shape != w.shape:
        raise ValueError("values and weights must have the same shape")
    order = np.argsort(v)
    v, w = v[order], w[order]
    total = w.sum()
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    cum = (np.cumsum(w) - 0.5 * w) / total
    return float(np.interp(q / 100.0, cum, v))
