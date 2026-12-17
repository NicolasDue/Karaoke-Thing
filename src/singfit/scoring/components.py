"""Score components. Each turns (profile, song, shift) into a cost in 0..1.

Add a component by writing a class with `name`, `requires`, `shift_dependent` and `cost`, and
decorating it with @register_component. Give it a weight in ScoringConfig.weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..config import Config
from ..songs.model import Song
from ..units import ramp, saturate, weighted_percentile
from ..voice.profile import TimingFeatures, VoiceProfile
from .results import ComponentScore


@dataclass(frozen=True, slots=True)
class ScoreContext:
    profile: VoiceProfile
    song: Song
    config: Config
    comfort: np.ndarray | None  # (128,) comfort table; None when the profile has no pitch group
    weights: np.ndarray  # (len(notes),) dur_s / sum(dur_s)
    pitches: np.ndarray  # (len(notes),) int MIDI pitches


class ScoreComponent(Protocol):
    name: str
    requires: tuple[str, ...]
    shift_dependent: bool

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore: ...


COMPONENTS: dict[str, ScoreComponent] = {}


def register_component(cls):
    instance = cls()
    COMPONENTS[instance.name] = instance
    return cls


def _score(name: str, cost: float, **detail: float) -> ComponentScore:
    # Weight is filled in by the engine after renormalisation.
    return ComponentScore(name=name, cost=float(cost), weight=0.0, detail=detail)


# ---- effective capabilities (floors applied at scoring time) -------------------------------


def fast_note_eff(t: TimingFeatures, cfg: Config) -> float:
    return min(t.fast_note_s, cfg.scoring.fast_note_floor_s)


def large_leap_eff(t: TimingFeatures, cfg: Config) -> float:
    return max(t.large_leap_st, cfg.scoring.large_leap_floor_st)


def breath_eff(t: TimingFeatures, cfg: Config) -> float:
    return max(t.longest_phrase_s, cfg.scoring.breath_floor_s)


# ---- components ----------------------------------------------------------------------------


@register_component
class RangeComponent:
    """Duration-weighted share of singing outside the absolute range."""

    name = "range"
    requires = ("pitch",)
    shift_dependent = True

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore:
        pf = ctx.profile.pitch
        sc = ctx.config.scoring
        p = ctx.pitches + shift
        dist = np.maximum(pf.lowest - p, 0.0) + np.maximum(p - pf.highest, 0.0)
        out = ramp(dist, 0.0, sc.range_ramp_st)
        share = float(np.sum(ctx.weights * out))
        return _score(
            self.name,
            saturate(share, sc.range_full_at),
            notes_out_of_range=float(np.count_nonzero(out > 0)),
            weighted_out=share,
        )


@register_component
class TessituraComponent:
    """Duration-weighted discomfort, from the comfort table."""

    name = "tessitura"
    requires = ("pitch",)
    shift_dependent = True

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore:
        p = ctx.pitches + shift
        inside = (p >= 0) & (p < 128)
        comfort = np.zeros(len(p), dtype=float)
        comfort[inside] = ctx.comfort[p[inside]]
        cost = float(np.sum(ctx.weights * (1.0 - comfort)))
        return _score(self.name, cost, mean_comfort=1.0 - cost)


@register_component
class HoldsComponent:
    """Time spent in long notes at uncomfortable pitches.

    Tessitura counts all time equally; a long held note where the voice is uneasy is harder
    than the same time spread over passing notes.
    """

    name = "holds"
    requires = ("pitch",)
    shift_dependent = True

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore:
        sc = ctx.config.scoring
        p = ctx.pitches + shift
        inside = (p >= 0) & (p < 128)
        comfort = np.zeros(len(p), dtype=float)
        comfort[inside] = ctx.comfort[p[inside]]
        durs = ctx.song.durations
        held = ramp(durs, sc.hold_min_s, sc.hold_full_s)
        strain = (1.0 - comfort) * held
        share = float(np.sum(ctx.weights * strain))
        return _score(
            self.name,
            saturate(share, sc.holds_full_at),
            hard_holds=float(np.count_nonzero(strain > 0.25)),
            weighted_strain=share,
        )


@register_component
class SpanComponent:
    """How wide the melody is, against the singer's comfortable and full ranges.

    A melody no wider than the comfortable range costs nothing; one as wide as the whole
    measured range costs everything. Width is measured between duration-weighted percentiles
    so a few stray notes do not count.
    """

    name = "span"
    requires = ("pitch",)
    shift_dependent = False

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore:
        sc = ctx.config.scoring
        pf = ctx.profile.pitch
        p = ctx.pitches.astype(float)
        span = weighted_percentile(p, ctx.weights, sc.span_high_pct) - weighted_percentile(
            p, ctx.weights, sc.span_low_pct
        )
        easy = max(pf.comfort_high - pf.comfort_low, 0.0)
        hard = max(pf.highest - pf.lowest, easy + 1.0)
        return _score(self.name, ramp(span, easy, hard), span_st=float(span))


def _within_phrase_pairs(song: Song):
    """Yield (i, i+1) index pairs of consecutive notes inside the same phrase."""
    for a, b in song.phrases:
        for i in range(a, b - 1):
            yield i, i + 1


@register_component
class LeapsComponent:
    """Share of intervals larger than the singer's demonstrated leaps."""

    name = "leaps"
    requires = ("timing",)
    shift_dependent = False

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore:
        sc = ctx.config.scoring
        leap = large_leap_eff(ctx.profile.timing, ctx.config)
        intervals = np.array(
            [
                abs(int(ctx.pitches[j]) - int(ctx.pitches[i]))
                for i, j in _within_phrase_pairs(ctx.song)
            ],
            dtype=float,
        )
        if intervals.size == 0:
            return _score(self.name, 0.0, hard_leaps=0.0, largest_leap_st=0.0)
        excess = ramp(intervals, leap, leap + sc.leap_ramp_st)
        return _score(
            self.name,
            saturate(float(np.mean(excess)), sc.leaps_full_at),
            hard_leaps=float(np.count_nonzero(excess > 0)),
            largest_leap_st=float(intervals.max()),
        )


@register_component
class SpeedComponent:
    """Share of notes faster than the singer's demonstrated note rate."""

    name = "speed"
    requires = ("timing",)
    shift_dependent = False

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore:
        sc = ctx.config.scoring
        fast = fast_note_eff(ctx.profile.timing, ctx.config)
        notes = ctx.song.notes
        iois = []
        for a, b in ctx.song.phrases:
            for i in range(a, b):
                if i + 1 < b:
                    iois.append(notes[i + 1].start_s - notes[i].start_s)
                else:
                    iois.append(notes[i].dur_s)
        # Round to microseconds so accumulated float error at the threshold doesn't count.
        ioi = np.round(np.array(iois, dtype=float), 6)
        too_fast = 1.0 - ramp(ioi, sc.speed_low_factor * fast, fast)
        return _score(
            self.name,
            saturate(float(np.mean(too_fast)), sc.speed_full_at),
            fast_notes=float(np.count_nonzero(too_fast > 0)),
            shortest_ioi_s=float(ioi.min()),
        )


@register_component
class BreathComponent:
    """Time spent in phrases longer than the singer's demonstrated breath."""

    name = "breath"
    requires = ("timing",)
    shift_dependent = False

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore:
        sc = ctx.config.scoring
        breath = breath_eff(ctx.profile.timing, ctx.config)
        lengths = np.array([ctx.song.phrase_length_s(ph) for ph in ctx.song.phrases], dtype=float)
        over = ramp(lengths, sc.breath_low_factor * breath, sc.breath_high_factor * breath)
        total = float(lengths.sum())
        share = float(np.sum(lengths * over) / total) if total > 0 else 0.0
        return _score(
            self.name,
            saturate(share, sc.breath_full_at),
            long_phrases=float(np.count_nonzero(over > 0)),
            longest_phrase_s=float(lengths.max()) if lengths.size else 0.0,
        )
