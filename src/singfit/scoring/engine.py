"""Scoring engine: evaluate every transposition, pick the best, rank songs."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from ..config import Config
from ..errors import SingfitError
from ..songs.model import Song
from ..voice.profile import VoiceProfile
from .comfort import comfort_table
from .components import COMPONENTS, ScoreComponent, ScoreContext
from .results import ComponentScore, ShiftScore, SongResult


def active_components(profile: VoiceProfile, config: Config) -> list[tuple[ScoreComponent, float]]:
    """Registered components whose required profile groups are present and whose weight is > 0,
    with weights renormalised to sum to 1."""
    weights = config.scoring.weights
    chosen = [
        (comp, float(weights.get(name, 0.0)))
        for name, comp in COMPONENTS.items()
        if all(profile.has(g) for g in comp.requires) and weights.get(name, 0.0) > 0
    ]
    total = sum(w for _, w in chosen)
    if not chosen or total <= 0:
        raise SingfitError(
            "no score component can run: the profile lacks the needed feature groups "
            "or all weights are zero"
        )
    return [(comp, w / total) for comp, w in chosen]


def make_context(profile: VoiceProfile, song: Song, config: Config) -> ScoreContext:
    durations = song.durations
    return ScoreContext(
        profile=profile,
        song=song,
        config=config,
        comfort=comfort_table(profile.pitch, config.scoring) if profile.pitch else None,
        weights=durations / durations.sum(),
        pitches=song.pitches,
    )


def _choose_best(scores: Sequence[ShiftScore], tolerance: float) -> ShiftScore:
    top = max(s.total for s in scores)
    tied = [s for s in scores if s.total >= top - tolerance]
    # Smallest |shift| first, then prefer the negative (lower) shift.
    return min(tied, key=lambda s: (abs(s.shift), s.shift))


def score_song(profile: VoiceProfile, song: Song, config: Config | None = None) -> SongResult:
    config = config or Config()
    comps = active_components(profile, config)
    ctx = make_context(profile, song, config)

    fixed: dict[str, ComponentScore] = {}
    for comp, w in comps:
        if not comp.shift_dependent:
            fixed[comp.name] = dataclasses.replace(comp.cost(ctx, 0), weight=w)

    max_shift = config.scoring.max_shift
    by_shift: list[ShiftScore] = []
    for k in range(-max_shift, max_shift + 1):
        parts: list[ComponentScore] = []
        for comp, w in comps:
            if comp.shift_dependent:
                parts.append(dataclasses.replace(comp.cost(ctx, k), weight=w))
            else:
                parts.append(fixed[comp.name])
        total = 100.0 * (1.0 - sum(c.weight * c.cost for c in parts))
        by_shift.append(ShiftScore(shift=k, total=total, components=tuple(parts)))

    best = _choose_best(by_shift, config.scoring.tie_tolerance)
    shifted = ctx.pitches + best.shift
    out_of_range = 0
    if profile.pitch is not None:
        out_of_range = int(
            np.count_nonzero((shifted < profile.pitch.lowest) | (shifted > profile.pitch.highest))
        )
    # Original key: only whole-octave shifts, i.e. singing along with the record.
    octaves = [s for s in by_shift if s.shift % 12 == 0]
    original = _choose_best(octaves, config.scoring.tie_tolerance)
    return SongResult(
        song=song,
        best=best,
        original=original,
        by_shift=tuple(by_shift),
        sung_low=int(shifted.min()),
        sung_high=int(shifted.max()),
        notes_out_of_range=out_of_range,
    )


def rank_songs(
    profile: VoiceProfile,
    songs: Sequence[Song],
    config: Config | None = None,
    by: str = "best",
) -> list[SongResult]:
    """Score and sort songs, easiest first.

    by="best": ease in each song's best key. by="original": ease in the original key
    (whole-octave shifts only).
    """
    if by not in ("best", "original"):
        raise SingfitError(f"cannot sort by {by!r}; use 'best' or 'original'")
    config = config or Config()
    results = [score_song(profile, s, config) for s in songs]
    results.sort(
        key=lambda r: (
            -(r.best.total if by == "best" else r.original.total),
            r.song.title.lower(),
            r.song.path,
        )
    )
    return results
