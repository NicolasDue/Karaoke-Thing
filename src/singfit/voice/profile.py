"""VoiceProfile: what was measured from the recordings, stored as versioned JSON.

The profile is factual. Floors, thresholds and weights are applied at scoring time.
Unknown feature groups (e.g. a future "timbre") are kept in `extra` and written back on save.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ..errors import ProfileFormatError

SCHEMA_VERSION = 1
KNOWN_GROUPS = ("pitch", "timing", "accuracy")


@dataclass(frozen=True, slots=True)
class PitchBin:
    midi: int
    seconds: float
    instability_cents: float | None  # None when evidence is below the minimum


@dataclass(frozen=True, slots=True)
class PitchFeatures:
    lowest: float
    highest: float
    comfort_low: float
    comfort_high: float
    bins: tuple[PitchBin, ...]


@dataclass(frozen=True, slots=True)
class TimingFeatures:
    longest_note_s: float
    longest_phrase_s: float
    fast_note_s: float
    large_leap_st: float


@dataclass(frozen=True, slots=True)
class AccuracyBin:
    """How well notes at one pitch were sung, measured against known melodies."""

    midi: int  # the pitch as sung (target melody placed in the octave the singer used)
    seconds: float  # target time at this pitch
    score: float  # 0..1 duration-weighted note score (sung at all, and how close in pitch)
    mean_abs_cents: float | None  # mean pitch error of the notes that were sung


@dataclass(frozen=True, slots=True)
class SongAccuracy:
    """One recording measured against one melody file."""

    title: str
    recording: str
    key_offset: int  # semitones (mod 12, -6..5) the recording sits above the melody file
    octave: int  # typical octave the singer used relative to the melody file
    tuning_cents: float  # overall offset removed (records are not always at A = 440 Hz)
    matched_share: float  # share of target time the alignment could match: its quality
    score: float  # 0..1 duration-weighted note score
    mean_abs_cents: float | None
    notes: int


@dataclass(frozen=True, slots=True)
class AccuracyFeatures:
    bins: tuple[AccuracyBin, ...]
    songs: tuple[SongAccuracy, ...]


@dataclass(frozen=True, slots=True)
class Evidence:
    voiced_seconds: float
    note_count: int
    recordings: tuple[str, ...]
    warnings: tuple[str, ...] = ()


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    evidence: Evidence
    pitch: PitchFeatures | None = None
    timing: TimingFeatures | None = None
    accuracy: AccuracyFeatures | None = None
    extra: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    schema_version: int = SCHEMA_VERSION
    created: str = field(default_factory=_now_iso)

    def has(self, group: str) -> bool:
        if group in KNOWN_GROUPS:
            return getattr(self, group) is not None
        return group in self.extra

    # ---- JSON -----------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        features: dict[str, Any] = {}
        if self.pitch is not None:
            features["pitch"] = _clean(asdict(self.pitch))
        if self.timing is not None:
            features["timing"] = _clean(asdict(self.timing))
        if self.accuracy is not None:
            features["accuracy"] = _clean(asdict(self.accuracy))
        for key, value in self.extra.items():
            features[key] = value
        return {
            "schema_version": self.schema_version,
            "created": self.created,
            "evidence": _clean(asdict(self.evidence)),
            "features": features,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VoiceProfile:
        try:
            version = int(data["schema_version"])
        except (KeyError, TypeError, ValueError) as e:
            raise ProfileFormatError("profile has no valid schema_version") from e
        if version > SCHEMA_VERSION:
            raise ProfileFormatError(
                f"profile schema_version {version} is newer than supported ({SCHEMA_VERSION})"
            )
        try:
            ev = data["evidence"]
            evidence = Evidence(
                voiced_seconds=float(ev["voiced_seconds"]),
                note_count=int(ev["note_count"]),
                recordings=tuple(ev.get("recordings", ())),
                warnings=tuple(ev.get("warnings", ())),
            )
            features = dict(data.get("features", {}))
            pitch = None
            if "pitch" in features:
                p = features.pop("pitch")
                pitch = PitchFeatures(
                    lowest=float(p["lowest"]),
                    highest=float(p["highest"]),
                    comfort_low=float(p["comfort_low"]),
                    comfort_high=float(p["comfort_high"]),
                    bins=tuple(
                        PitchBin(
                            midi=int(b["midi"]),
                            seconds=float(b["seconds"]),
                            instability_cents=(
                                None
                                if b.get("instability_cents") is None
                                else float(b["instability_cents"])
                            ),
                        )
                        for b in p.get("bins", ())
                    ),
                )
            timing = None
            if "timing" in features:
                t = features.pop("timing")
                timing = TimingFeatures(
                    longest_note_s=float(t["longest_note_s"]),
                    longest_phrase_s=float(t["longest_phrase_s"]),
                    fast_note_s=float(t["fast_note_s"]),
                    large_leap_st=float(t["large_leap_st"]),
                )
            accuracy = None
            if "accuracy" in features:
                a = features.pop("accuracy")

                def opt(v):
                    return None if v is None else float(v)

                accuracy = AccuracyFeatures(
                    bins=tuple(
                        AccuracyBin(
                            midi=int(b["midi"]),
                            seconds=float(b["seconds"]),
                            score=float(b["score"]),
                            mean_abs_cents=opt(b.get("mean_abs_cents")),
                        )
                        for b in a.get("bins", ())
                    ),
                    songs=tuple(
                        SongAccuracy(
                            title=str(x["title"]),
                            recording=str(x["recording"]),
                            key_offset=int(x["key_offset"]),
                            octave=int(x["octave"]),
                            tuning_cents=float(x["tuning_cents"]),
                            matched_share=float(x["matched_share"]),
                            score=float(x["score"]),
                            mean_abs_cents=opt(x.get("mean_abs_cents")),
                            notes=int(x["notes"]),
                        )
                        for x in a.get("songs", ())
                    ),
                )
        except (KeyError, TypeError, ValueError) as e:
            raise ProfileFormatError(f"malformed profile: {e!r}") from e
        return cls(
            evidence=evidence,
            pitch=pitch,
            timing=timing,
            accuracy=accuracy,
            extra=MappingProxyType(features),
            schema_version=version,
            created=str(data.get("created", "")),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> VoiceProfile:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise ProfileFormatError(f"profile not found: {path}") from e
        except json.JSONDecodeError as e:
            raise ProfileFormatError(f"{path} is not valid JSON: {e}") from e
        if not isinstance(data, dict):
            raise ProfileFormatError(f"{path} does not contain a profile object")
        return cls.from_dict(data)


def _clean(obj: Any) -> Any:
    """Make dataclass dicts JSON-safe: tuples -> lists, NaN -> None, round floats."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, 4)
    return obj
