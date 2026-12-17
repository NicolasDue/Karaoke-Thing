"""Result types produced by the scoring engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..songs.model import Song


@dataclass(frozen=True, slots=True)
class ComponentScore:
    name: str
    cost: float  # 0 (effortless) .. 1 (worst)
    weight: float  # after renormalisation
    detail: Mapping[str, float]

    @property
    def ease(self) -> float:
        """0..100, higher is easier."""
        return 100.0 * (1.0 - self.cost)


@dataclass(frozen=True, slots=True)
class ShiftScore:
    shift: int
    total: float  # 0..100, higher is easier
    components: tuple[ComponentScore, ...]

    def component(self, name: str) -> ComponentScore:
        for c in self.components:
            if c.name == name:
                return c
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class SongResult:
    song: Song
    best: ShiftScore  # best over every transposition
    original: ShiftScore  # best over whole-octave shifts only (the song's own key)
    by_shift: tuple[ShiftScore, ...]
    sung_low: int
    sung_high: int
    notes_out_of_range: int

    def to_dict(self, include_shifts: bool = True) -> dict[str, Any]:
        def shift_dict(s: ShiftScore) -> dict[str, Any]:
            return {
                "shift": s.shift,
                "total": round(s.total, 2),
                "components": {
                    c.name: {
                        "ease": round(c.ease, 2),
                        "cost": round(c.cost, 4),
                        "weight": round(c.weight, 4),
                        "detail": {k: round(float(v), 4) for k, v in c.detail.items()},
                    }
                    for c in s.components
                },
            }

        out: dict[str, Any] = {
            "title": self.song.title,
            "artist": self.song.artist,
            "path": self.song.path,
            "format": self.song.format,
            "score": round(self.best.total, 2),
            "shift": self.best.shift,
            "sung_low": self.sung_low,
            "sung_high": self.sung_high,
            "notes_out_of_range": self.notes_out_of_range,
            "warnings": list(self.song.warnings),
            "original_key_score": round(self.original.total, 2),
            "original_key_octaves": self.original.shift // 12,
            "best": shift_dict(self.best),
            "original_key": shift_dict(self.original),
        }
        if include_shifts:
            out["by_shift"] = [shift_dict(s) for s in self.by_shift]
        return out
