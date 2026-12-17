"""Comfort table: how comfortable each integer MIDI pitch is for this voice, 0..1."""

from __future__ import annotations

import numpy as np

from ..config import ScoringConfig
from ..voice.profile import PitchFeatures


def trapezoid(p: np.ndarray, pitch: PitchFeatures) -> np.ndarray:
    """1 inside [comfort_low, comfort_high], 0 at or beyond lowest-1 / highest+1, linear between."""
    xs = [pitch.lowest - 1.0, pitch.comfort_low, pitch.comfort_high, pitch.highest + 1.0]
    # Guard degenerate profiles so np.interp gets non-decreasing xs.
    for i in range(1, 4):
        xs[i] = max(xs[i], xs[i - 1])
    return np.interp(p, xs, [0.0, 1.0, 1.0, 0.0], left=0.0, right=0.0)


def control_factors(pitch: PitchFeatures, cfg: ScoringConfig) -> dict[int, float]:
    """Per-semitone control factor in [control_floor, 1], from relative pitch instability."""
    measured = [b for b in pitch.bins if b.instability_cents is not None and b.seconds > 0]
    if not measured:
        return {}
    values = np.array([b.instability_cents for b in measured], dtype=float)
    weights = np.array([b.seconds for b in measured], dtype=float)
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    median = float(values[order][np.searchsorted(cum, 0.5 * cum[-1])])
    ref = cfg.control_ref_factor * median
    out = {}
    for b in measured:
        if b.instability_cents <= 0:
            out[b.midi] = 1.0
        else:
            out[b.midi] = float(np.clip(ref / b.instability_cents, cfg.control_floor, 1.0))
    return out


def usage_factors(pitch: PitchFeatures, cfg: ScoringConfig) -> dict[int, float] | None:
    """Per-semitone comfort from how much was actually sung there, in [0, 1].

    Time per semitone is lightly smoothed (songs in one key leave gaps between scale tones),
    then compared with the median inside the comfortable range. Singers choosing their own key
    spend their time where singing is easy, so rarely visited pitches count as less comfortable.
    Returns None when the profile has no per-semitone data.
    """
    bins = {b.midi: b.seconds for b in pitch.bins}
    if not bins or max(bins.values()) <= 0:
        return None
    lo, hi = min(bins), max(bins)
    midis = np.arange(lo - 1, hi + 2)
    raw = np.array([bins.get(int(m), 0.0) for m in midis], dtype=float)
    smooth = np.convolve(raw, [0.25, 0.5, 0.25], mode="same")
    core = (midis >= round(pitch.comfort_low)) & (midis <= round(pitch.comfort_high))
    typical = float(np.median(smooth[core])) if core.any() else float(np.median(smooth))
    if typical <= 0:
        return None
    ratio = np.clip(smooth / (cfg.usage_ref_share * typical), 0.0, 1.0)
    return {int(m): float(r**cfg.usage_exponent) for m, r in zip(midis, ratio, strict=True)}


def comfort_table(pitch: PitchFeatures, cfg: ScoringConfig) -> np.ndarray:
    """128-entry comfort table: usage(p) x control(p), zero beyond the measured range.

    Usage comes from the time sung per semitone. With comfort_from_usage off, or for profiles
    without that data, the trapezoid over the measured range is used instead.
    """
    usage = usage_factors(pitch, cfg) if cfg.comfort_from_usage else None
    if usage is None:
        table = trapezoid(np.arange(128, dtype=float), pitch)
    else:
        table = np.zeros(128, dtype=float)
        for midi, u in usage.items():
            if 0 <= midi < 128:
                table[midi] = u
        # Nothing is comfortable beyond the measured range (smoothing must not leak past it).
        xs = [pitch.lowest - 1.0, pitch.lowest, max(pitch.highest, pitch.lowest), 0.0]
        xs[3] = xs[2] + 1.0
        table *= np.interp(np.arange(128, dtype=float), xs, [0.0, 1.0, 1.0, 0.0])
    for midi, factor in control_factors(pitch, cfg).items():
        if 0 <= midi < 128:
            table[midi] *= factor
    return table
