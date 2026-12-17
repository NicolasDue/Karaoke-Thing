"""Feature extractors: recordings -> one feature group of the VoiceProfile each.

Add a group (e.g. timbre) by writing a class with `group` and `extract`, decorating it with
@register_extractor, and giving VoiceProfile a field for it (until then it is kept in `extra`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from ..audio.segment import RecordingAnalysis, SungNote
from ..config import Config
from ..units import weighted_percentile
from .profile import PitchBin, PitchFeatures, TimingFeatures


class FeatureExtractor(Protocol):
    group: str

    def extract(self, recordings: Sequence[RecordingAnalysis], config: Config) -> Any: ...


EXTRACTORS: dict[str, FeatureExtractor] = {}


def register_extractor(cls):
    instance = cls()
    EXTRACTORS[instance.group] = instance
    return cls


def pooled_notes(recordings: Sequence[RecordingAnalysis]) -> list[SungNote]:
    return [n for r in recordings for n in r.notes]


def within_phrase_pairs(recordings: Sequence[RecordingAnalysis]):
    """Consecutive (note, next_note) pairs inside the same phrase; phrases never span files."""
    for r in recordings:
        for a, b in r.phrases:
            for i in range(a, b - 1):
                yield r.notes[i], r.notes[i + 1]


@register_extractor
class PitchExtractor:
    group = "pitch"

    def extract(self, recordings: Sequence[RecordingAnalysis], config: Config) -> PitchFeatures:
        cfg = config.profile
        notes = pooled_notes(recordings)
        pitches = np.array([n.pitch for n in notes], dtype=float)
        durs = np.array([n.dur_s for n in notes], dtype=float)

        def pct(q: float) -> float:
            return weighted_percentile(pitches, durs, q)

        lowest, highest = pct(cfg.lowest_pct), pct(cfg.highest_pct)
        comfort_low, comfort_high = pct(cfg.comfort_low_pct), pct(cfg.comfort_high_pct)

        rounded = np.rint(pitches).astype(int)
        insts = np.array([n.instability_cents for n in notes], dtype=float)
        bins = []
        for m in range(math.floor(lowest), math.ceil(highest) + 1):
            here = rounded == m
            seconds = float(durs[here].sum())
            measurable = here & ~np.isnan(insts)
            evidence = float(durs[measurable].sum())
            inst = None
            if evidence >= cfg.min_bin_evidence_s:
                inst = float(np.average(insts[measurable], weights=durs[measurable]))
            bins.append(PitchBin(midi=m, seconds=seconds, instability_cents=inst))
        return PitchFeatures(
            lowest=lowest,
            highest=highest,
            comfort_low=comfort_low,
            comfort_high=comfort_high,
            bins=tuple(bins),
        )


@register_extractor
class TimingExtractor:
    group = "timing"

    def extract(self, recordings: Sequence[RecordingAnalysis], config: Config) -> TimingFeatures:
        cfg = config.profile
        notes = pooled_notes(recordings)
        phrase_lengths = [
            r.notes[b - 1].end_s - r.notes[a].start_s for r in recordings for a, b in r.phrases
        ]
        pairs = list(within_phrase_pairs(recordings))
        iois = np.array([b.start_s - a.start_s for a, b in pairs], dtype=float)
        leaps = np.array([abs(b.pitch - a.pitch) for a, b in pairs], dtype=float)
        few = len(pairs) < cfg.min_notes_for_percentiles

        if iois.size == 0:
            # No two notes ever share a phrase: the fastest evidence is the shortest note.
            fast = min(n.dur_s for n in notes)
            leap = 0.0
        elif few:
            fast, leap = float(iois.min()), float(leaps.max())
        else:
            fast = float(np.percentile(iois, cfg.fast_note_pct))
            leap = float(np.percentile(leaps, cfg.large_leap_pct))
        return TimingFeatures(
            longest_note_s=max(n.dur_s for n in notes),
            longest_phrase_s=max(phrase_lengths),
            fast_note_s=fast,
            large_leap_st=leap,
        )
