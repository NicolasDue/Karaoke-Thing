"""Build a VoiceProfile from recordings."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from types import MappingProxyType

from ..audio.pitch import PitchTracker, PyinTracker
from ..audio.segment import RecordingAnalysis, analyze_recording
from ..config import Config
from ..errors import InsufficientVoiceData
from .features import EXTRACTORS
from .profile import KNOWN_GROUPS, Evidence, VoiceProfile


def build_profile(
    paths: Sequence[str | Path],
    config: Config | None = None,
    tracker: PitchTracker | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> VoiceProfile:
    """Analyse recordings from disk and build a profile."""
    config = config or Config()
    tracker = tracker or PyinTracker(config.pitch_tracking)
    recordings = []
    for p in paths:
        if on_progress:
            on_progress(str(p))
        recordings.append(analyze_recording(p, config, tracker))
    return profile_from_recordings(recordings, config)


def profile_from_recordings(
    recordings: Sequence[RecordingAnalysis], config: Config | None = None
) -> VoiceProfile:
    """Pure part of profile building: analysed recordings -> profile."""
    config = config or Config()
    cfg = config.profile
    notes = [n for r in recordings for n in r.notes]
    voiced = sum(n.dur_s for n in notes)
    if voiced < cfg.min_voiced_s or len(notes) < cfg.min_notes:
        raise InsufficientVoiceData(
            f"found {voiced:.1f} s of sung notes in {len(notes)} notes; need at least "
            f"{cfg.min_voiced_s:g} s and {cfg.min_notes} notes. Record more singing."
        )

    groups = {name: ex.extract(recordings, config) for name, ex in EXTRACTORS.items()}

    warnings = []
    for r in recordings:
        if not r.notes:
            warnings.append(f"{Path(r.path).name}: no sung notes detected")
    if voiced < cfg.thin_voiced_s:
        warnings.append(
            f"only {voiced:.0f} s of singing; rankings will lean on default assumptions "
            f"(aim for {cfg.thin_voiced_s:g} s or more)"
        )
    pitch = groups.get("pitch")
    if pitch is not None and pitch.highest - pitch.lowest < cfg.thin_range_st:
        warnings.append(
            f"recordings span only {pitch.highest - pitch.lowest:.1f} semitones; sing your "
            "lowest and highest comfortable notes so the range is measured"
        )

    return VoiceProfile(
        evidence=Evidence(
            voiced_seconds=voiced,
            note_count=len(notes),
            recordings=tuple(Path(r.path).name for r in recordings),
            warnings=tuple(warnings),
        ),
        pitch=groups.get("pitch"),
        timing=groups.get("timing"),
        extra=MappingProxyType({k: v for k, v in groups.items() if k not in KNOWN_GROUPS}),
    )
