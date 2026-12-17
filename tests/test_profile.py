import json
from types import MappingProxyType

import numpy as np
import pytest

from singfit.audio.segment import analyze_audio
from singfit.errors import InsufficientVoiceData, ProfileFormatError
from singfit.songs.model import Note
from singfit.voice.build import build_profile, profile_from_recordings
from singfit.voice.profile import VoiceProfile

from .conftest import SR


@pytest.fixture(scope="module")
def synth_profile(demo_analyses):
    return profile_from_recordings(demo_analyses)


def test_recovers_range(synth_profile, singer):
    p = synth_profile.pitch
    assert abs(p.lowest - singer.lowest) <= 1.0
    assert abs(p.highest - singer.highest) <= 1.0
    assert p.lowest < p.comfort_low < p.comfort_high < p.highest
    assert abs(p.comfort_low - singer.comfort_low) <= 1.5
    assert abs(p.comfort_high - singer.comfort_high) <= 1.5


def test_instability_higher_at_edges(synth_profile, singer):
    bins = {b.midi: b.instability_cents for b in synth_profile.pitch.bins}
    middle = [bins[m] for m in range(52, 59) if bins.get(m) is not None]
    edges = [bins[m] for m in (46, 47, 63, 64) if bins.get(m) is not None]
    assert middle and edges
    assert np.mean(edges) > 1.3 * np.mean(middle)


def test_timing_features(synth_profile):
    t = synth_profile.timing
    assert 2.8 < t.longest_note_s < 3.4  # 3 s holds
    assert 7.5 < t.longest_phrase_s < 9.0  # the ~8 s phrase
    assert 0.14 < t.fast_note_s < 0.22  # fast runs at 0.18 s
    assert 2.0 <= t.large_leap_st <= 8.0


def test_evidence(synth_profile):
    ev = synth_profile.evidence
    assert ev.voiced_seconds > 60
    assert ev.note_count > 100
    assert ev.warnings == ()


def test_json_round_trip_is_lossless(synth_profile, tmp_path):
    f = tmp_path / "voice.json"
    synth_profile.save(f)
    loaded = VoiceProfile.load(f)
    assert loaded.to_dict() == synth_profile.to_dict()
    # saving again produces identical bytes
    g = tmp_path / "again.json"
    loaded.save(g)
    assert f.read_text() == g.read_text()


def test_unknown_group_survives_round_trip(synth_profile, tmp_path):
    from dataclasses import replace

    timbre = {"embedding": [0.1, 0.2, 0.3], "model": "future"}
    p = replace(synth_profile, extra=MappingProxyType({"timbre": timbre}))
    f = tmp_path / "voice.json"
    p.save(f)
    loaded = VoiceProfile.load(f)
    assert loaded.has("timbre")
    assert loaded.extra["timbre"] == timbre
    assert json.loads(f.read_text())["features"]["timbre"] == timbre


def test_newer_schema_rejected(tmp_path):
    f = tmp_path / "v.json"
    f.write_text(json.dumps({"schema_version": 99, "evidence": {}, "features": {}}))
    with pytest.raises(ProfileFormatError, match="newer"):
        VoiceProfile.load(f)


def test_malformed_profile(tmp_path):
    f = tmp_path / "v.json"
    f.write_text("{not json")
    with pytest.raises(ProfileFormatError):
        VoiceProfile.load(f)
    f.write_text(json.dumps({"schema_version": 1, "features": {}}))
    with pytest.raises(ProfileFormatError):
        VoiceProfile.load(f)


def test_too_little_audio(singer):
    y = singer.render([Note(0.2, 0.5, 55), Note(1.0, 0.5, 57)], sr=SR)
    with pytest.raises(InsufficientVoiceData):
        profile_from_recordings([analyze_audio(y, SR)])


def test_thin_profile_warns(singer):
    notes = [Note(0.3 + i * 0.7, 0.6, 55 + (i % 3)) for i in range(20)]
    profile = profile_from_recordings([analyze_audio(singer.render(notes, sr=SR), SR)])
    joined = " ".join(profile.evidence.warnings)
    assert "only" in joined and "semitones" in joined


def test_build_from_disk(demo_wavs, singer):
    p = build_profile(demo_wavs)
    assert abs(p.pitch.lowest - singer.lowest) <= 1.0
    assert p.evidence.recordings == tuple(w.name for w in demo_wavs)
