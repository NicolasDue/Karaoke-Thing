import json

import numpy as np
import pytest

from singfit.config import Config, SongsConfig
from singfit.songs import from_audio, sung
from singfit.songs.from_audio import VoiceTrack
from singfit.songs.model import Note

SR = 1000


def stems():
    """Four seconds: the lead sings the first two, then only backing voices (as loud)."""
    loud = np.full(4 * SR, 0.3, dtype=np.float32)
    lead = loud.copy()
    lead[2 * SR :] = 0.0
    return loud, lead, loud  # the filled voice track, the lead stem, all voices


def track():
    times = np.arange(0.25, 4.0, 0.5)
    return VoiceTrack(times, np.ones(len(times)), np.full(len(times), 0.9))


NOTES = [Note(0.2, 0.6, 50), Note(0.9, 0.6, 50), Note(1.5, 0.4, 50), Note(2.5, 1.0, 62)]


def test_the_features_tell_the_lead_from_backing_voices_alone():
    vocals, lead, voices = stems()
    X = sung.note_features(NOTES, track(), vocals, lead, voices, SR)
    col = {name: X[:, i] for i, name in enumerate(sung.FEATURES)}
    assert col["lead over voices"][0] == pytest.approx(0.0, abs=0.01)
    assert col["lead over voices"][3] == pytest.approx(-4.0)  # clipped at 40 dB below
    assert col["lead level"][3] == pytest.approx(-6.0)
    assert col["level"][3] == pytest.approx(0.0, abs=1e-6)
    assert col["pitch from the song's"][3] == pytest.approx(1.0)  # an octave over the middle
    assert col["sung chance"][0] == pytest.approx(0.9)
    assert sung.note_features([], track(), vocals, lead, voices, SR).shape == (0, 10)


def write_filter(path, coef, keep=0.5, features=sung.FEATURES):
    path.write_text(
        json.dumps(
            {
                "features": list(features),
                "mean": [0.0] * len(coef),
                "scale": [1.0] * len(coef),
                "coef": coef,
                "intercept": 0.0,
                "keep": keep,
            }
        )
    )


def test_a_filter_for_other_features_is_not_used(tmp_path):
    write_filter(tmp_path / "f.json", [0.0] * 10, features=["something else"] * 10)
    assert sung.load_filter(tmp_path / "f.json") is None
    assert sung.load_filter(tmp_path / "missing.json") is None
    write_filter(tmp_path / "g.json", [0.0] * 10, keep=0.2)
    assert sung.load_filter(tmp_path / "g.json")["keep"] == 0.2


def test_notes_the_filter_doubts_are_kept_aside_as_soft(monkeypatch, tmp_path):
    vocals, lead, voices = stems()
    coef = [0.0] * 10
    coef[sung.FEATURES.index("lead level")] = 3.0  # the lead stem silent: not the lead singing
    write_filter(tmp_path / "f.json", coef)
    monkeypatch.setattr(sung, "FILTER", tmp_path / "f.json")
    monkeypatch.setattr(from_audio, "voice_track", lambda mono, sr: track())
    monkeypatch.setattr(from_audio, "sung_notes", lambda mono, sr, config: list(NOTES))
    kept, soft = from_audio.melody_with_soft(vocals, SR, Config(), lead=lead, voices=voices)
    assert [n.pitch for n in kept] == [50, 50, 50] and [n.pitch for n in soft] == []  # 62 > band
    # Without the filter the level decides, and the backing voices are as loud as the lead.
    level_only = Config(songs=SongsConfig(note_filter=False))
    kept, soft = from_audio.melody_with_soft(vocals, SR, level_only, lead=lead, voices=voices)
    assert [n.pitch for n in kept] == [50, 50, 50, 62]
