"""Configuration: every threshold and weight, with defaults, optionally overlaid from TOML.

Example TOML (any subset of keys):

    [scoring]
    max_shift = 7

    [scoring.weights]
    range = 0.5
"""

from __future__ import annotations

import dataclasses
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .errors import ConfigError


@dataclass(frozen=True, slots=True)
class PitchTrackingConfig:
    sample_rate: int = 22050
    fmin_note: str = "C2"
    fmax_note: str = "C6"
    frame_length: int = 2048
    hop_length: int = 256
    # Frames quieter than this, relative to the 95th-percentile frame energy, are unvoiced.
    # Stops pYIN from "hearing" pitches in room noise during rests.
    silence_gate_db: float = -30.0
    # The gate measures energy above this frequency only, so low room rumble counts as silence.
    gate_highpass_hz: float = 150.0
    # Pitches this close to fmin/fmax are discarded: the tracker pins there when the real
    # candidate lies outside the range.
    edge_margin_st: float = 0.5


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    bridge_frames: int = 3  # unvoiced gaps up to this many frames are interpolated
    median_frames: int = 5  # median filter window
    init_frames: int = 4  # frames used to initialise a note's centre
    split_threshold_st: float = 0.6  # deviation from centre that counts as off-pitch
    split_frames: int = 4  # consecutive off-pitch frames that start a new note
    min_note_s: float = 0.08
    min_stable_note_s: float = 0.20  # shorter notes get no instability measure
    stable_core: float = 0.70  # middle share of a note used for instability


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    lowest_pct: float = 1.0
    comfort_low_pct: float = 15.0
    comfort_high_pct: float = 85.0
    highest_pct: float = 99.0
    min_bin_evidence_s: float = 1.0
    fast_note_pct: float = 10.0
    large_leap_pct: float = 95.0
    min_notes_for_percentiles: int = 20
    min_voiced_s: float = 5.0
    min_notes: int = 10
    thin_voiced_s: float = 60.0
    thin_range_st: float = 7.0


@dataclass(frozen=True, slots=True)
class SongsConfig:
    min_notes: int = 8
    breath_gap_s: float = 0.25
    min_midi_note_s: float = 0.03
    # Plausibility of a parsed vocal line (songs.model.clean_vocal_line).
    min_distinct_pitches: int = 4  # fewer is a drone or a rhythm part, not a melody
    max_span_st: int = 24  # wider than two octaves is not one voice
    stray_margin_st: float = 6.0  # notes this far outside the 10-90% pitch band are strays...
    max_stray_share: float = 0.05  # ...and are dropped when they take up this little sung time
    max_dropped_share: float = 0.30
    # Notes of a separated voice: "some", the trained note extractor (singfit.audio.some), when
    # its model is installed; otherwise, or with "pyin", pitch tracking cut into notes.
    note_model: str = "some"
    # Notes the sound classifier (singfit.audio.sounds) hears as not sung are dropped; two
    # tests, 0 turns one off, and without the classifier's model neither runs:
    # - the learned gate's chance that lyrics are sung there (0..1), below this: solos, breaks
    #   (0.1 loses no sung time on JamendoLyrics; 0.3 also clears quieter breaks, but loses
    #   1.4% of the sung time there, and lines rapped under a loud instrument);
    min_sung_chance: float = 0.1
    # - the share of voice classes over instrument classes (0..1), below this: an instrument
    #   far louder than any voice heard, whose pitch the note finder took for the voice.
    min_voice_share: float = 0.5
    # Of the notes left, which are the lead singing words and which are "soft" (kept later only
    # under clearly heard words): true, the learned note filter (singfit.songs.sung: weighs
    # level, how much of the note the lead stem carries, pitch, the classifier's view); false,
    # or without its file, a fixed level threshold. On JamendoLyrics, songs left out of
    # training, it hears far less false voice (146 s against 187 s) for a little more missed
    # (118 s against 112 s): F1 0.943 against 0.936.
    note_filter: bool = True
    # Move notes to the pitch heard in the voice where two unrelated pitch trackers agree it
    # is elsewhere (`songs.retune`). On nine songs it moved 1 to 3% of the sung time.
    retune: bool = True
    # A song given as a recording only: hear its lyrics in the voice (Whisper), then time each
    # word as given lyrics are. Needs the `ml` extra and Whisper's weights.
    transcribe: bool = True
    # Ask a language model for each song's colours, emoji and visualizer mood (`prepare
    # --theme` does it once). Sends the song's name and its first lyric lines. Provider
    # "anthropic" (Claude; `ant auth login` or ANTHROPIC_API_KEY; the `theme` extra) or
    # "mistral" (MISTRAL_API_KEY); an empty model means the provider's default (songs/theme.py).
    theme: bool = False
    theme_provider: str = "anthropic"
    theme_model: str = ""
    # MIDI track names, matched case-insensitively (see songs.midi.vocal_name_tier).
    vocal_track_pattern: str = r"voc|voice|vox|melod|sing|voz|chant|lyric"
    choir_track_pattern: str = r"oo+hs|aa+hs|choir"
    min_lyric_alignment: float = 0.6  # karaoke files: share of lyrics on the vocal's onsets
    min_vocal_monophony: float = 0.75  # a track picked by name must be mostly one note at a time
    min_vocal_span: float = 0.5  # ...and span at least this share of the song
    non_vocal_track_pattern: str = (
        r"guitar|gtr|chord|synth|bass|piano|keys|organ|string|pad|drum|brass|sax|horn|"
        r"flute|backing|back|harmony|harm|bgv|bkg|vocoder"
    )


def _default_weights() -> Mapping[str, float]:
    return MappingProxyType(
        {
            "range": 0.25,
            "tessitura": 0.30,
            "holds": 0.10,
            "span": 0.10,
            "speed": 0.10,
            "leaps": 0.10,
            "breath": 0.05,
        }
    )


@dataclass(frozen=True, slots=True)
class ScoringConfig:
    # MIDI and UltraStar files store melodies in arbitrary octaves, so allow two octaves.
    max_shift: int = 24
    tie_tolerance: float = 0.5
    # comfort table
    control_ref_factor: float = 1.25
    control_floor: float = 0.5
    # Comfort from time sung per pitch. Right when the recordings were sung in keys the singer
    # chose; set false when they sang along with the original records (time per pitch then
    # reflects those songs' keys), which uses the range trapezoid instead.
    comfort_from_usage: bool = True
    # Usage: a pitch is fully comfortable when the time sung there reaches this share of the
    # median time per semitone inside the comfortable range; below that, (ratio ** exponent).
    usage_ref_share: float = 0.5
    usage_exponent: float = 0.5
    # effective capability floors
    fast_note_floor_s: float = 0.20
    large_leap_floor_st: float = 7.0
    breath_floor_s: float = 5.0
    # component shapes
    range_ramp_st: float = 2.0
    range_full_at: float = 0.10
    leap_ramp_st: float = 5.0
    leaps_full_at: float = 0.10
    speed_low_factor: float = 0.5
    speed_full_at: float = 0.25
    breath_low_factor: float = 0.8
    breath_high_factor: float = 1.5
    breath_full_at: float = 0.50
    # holds: uncomfortable notes count from hold_min_s, fully from hold_full_s
    hold_min_s: float = 0.4
    hold_full_s: float = 1.5
    holds_full_at: float = 0.08
    # span: melody width between these duration-weighted percentiles of pitch
    span_low_pct: float = 5.0
    span_high_pct: float = 95.0
    weights: Mapping[str, float] = field(default_factory=_default_weights)


@dataclass(frozen=True, slots=True)
class AccuracyConfig:
    """Measuring sing-along recordings against their melodies (voice/accuracy.py)."""

    align_hop_s: float = 0.05  # grid for matching recording and melody
    # A sing-along follows the record, so melody time maps to recording time by one tempo
    # factor and one start offset; both are searched.
    tempo_min: float = 0.90
    tempo_max: float = 1.10
    tempo_step: float = 0.005
    min_fit_ratio: float = 1.5  # the best key must fit this much better than the next key
    section_s: float = 15.0  # the melody is then checked section by section...
    section_band_s: float = 3.0  # ...allowing each this much local timing slack
    anchor_ratio: float = 2.0  # a section is anchored when it fits this much better than in
    min_anchor_match: float = 0.15  # wrong keys, and at least this share of it matches
    min_anchored_sections: int = 3  # fewer anchored sections: the file does not fit the record
    min_attempt_share: float = 0.2  # sections with less singing than this were not attempted
    note_slack_s: float = 0.05  # timing tolerance around each note
    min_coverage: float = 0.3  # a note counts as sung when this share of it is voiced
    full_coverage: float = 0.6  # ...and gets full credit from this share
    full_score_cents: float = 35.0  # pitch error up to here is a full hit
    zero_score_cents: float = 100.0  # ...and from here it is a miss


@dataclass(frozen=True, slots=True)
class Config:
    pitch_tracking: PitchTrackingConfig = field(default_factory=PitchTrackingConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    songs: SongsConfig = field(default_factory=SongsConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    accuracy: AccuracyConfig = field(default_factory=AccuracyConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        """Defaults, overlaid with the TOML file at `path` if given. Unknown keys are rejected."""
        if path is None:
            return cls()
        try:
            data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise ConfigError(f"config file not found: {path}") from e
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"invalid TOML in {path}: {e}") from e
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        return _overlay(cls(), data, "")

    def with_scoring(self, **changes: Any) -> Config:
        return dataclasses.replace(self, scoring=dataclasses.replace(self.scoring, **changes))


def _overlay(obj: Any, data: Mapping[str, Any], prefix: str) -> Any:
    if not isinstance(data, Mapping):
        raise ConfigError(f"expected a table at '{prefix or '<root>'}'")
    fields = {f.name: f for f in dataclasses.fields(obj)}
    changes: dict[str, Any] = {}
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if key not in fields:
            raise ConfigError(f"unknown config key: {dotted}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            changes[key] = _overlay(current, value, dotted + ".")
        elif key == "weights":
            if not isinstance(value, Mapping):
                raise ConfigError(f"{dotted} must be a table of name = weight")
            merged = dict(current)
            for name, w in value.items():
                if not isinstance(w, (int, float)) or w < 0:
                    raise ConfigError(f"{dotted}.{name} must be a non-negative number")
                merged[name] = float(w)
            changes[key] = MappingProxyType(merged)
        else:
            changes[key] = _coerce(current, value, dotted)
    return dataclasses.replace(obj, **changes)


def _coerce(current: Any, value: Any, dotted: str) -> Any:
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{dotted} must be true or false")
        return value
    if isinstance(current, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{dotted} must be an integer")
        return value
    if isinstance(current, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{dotted} must be a number")
        return float(value)
    if isinstance(current, str):
        if not isinstance(value, str):
            raise ConfigError(f"{dotted} must be a string")
        return value
    raise ConfigError(f"{dotted} cannot be set")
