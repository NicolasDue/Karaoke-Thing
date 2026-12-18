"""The trained models' surroundings: decoding, chunking and gating, without the weights."""

import numpy as np
import pytest
import torch

from singfit.audio import some, sounds
from singfit.config import Config, SongsConfig
from singfit.songs import from_audio
from singfit.songs.model import Note

CFG = {"midi_min": 0, "midi_max": 127, "midi_prob_deviation": 1.0, "rest_threshold": 0.1}


def test_some_outputs_decode_to_notes_rests_and_lengths():
    probs = torch.zeros(1, 30, 128)
    probs[0, :10, 60] = 0.9  # a note on 60
    probs[0, 10:20, 62], probs[0, 10:20, 63] = 0.6, 0.6  # between 62 and 63
    # frames 20..29 stay below the rest threshold: a rest
    bounds = torch.zeros(1, 30)
    bounds[0, 0], bounds[0, 10], bounds[0, 20] = 1.0, 1.0, 1.0
    notes = some._decode(probs, bounds, CFG)
    assert [d for _, d, _ in notes] == [10, 10, 10]
    assert [s for _, _, s in notes] == [True, True, False]
    assert notes[0][0] == pytest.approx(60.0) and notes[1][0] == pytest.approx(62.5)


def test_long_voice_recordings_are_cut_in_quiet_places():
    sr = 1000
    wave = np.ones(sr * 70, dtype=np.float32)
    wave[sr * 20 : sr * 21] = 0.0  # a rest within the first chunk's second half
    chunks = some._chunks(wave, sr)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(wave)
    assert all(b - a <= some.CHUNK_S * sr for a, b in chunks)
    assert 20 * sr <= chunks[0][1] <= 21 * sr
    assert all(a2 == b1 for (_, b1), (a2, _) in zip(chunks, chunks[1:], strict=False))


def test_voice_share_weighs_voices_against_instruments():
    names = list(sounds.VOICE) + list(sounds.INSTRUMENT) + ["Music"]
    probs = np.zeros((2, len(names)))
    probs[0, names.index("Singing")] = 0.8
    probs[0, names.index("Guitar")] = 0.2
    probs[1, names.index("Rapping")] = 0.1
    probs[1, names.index("Electric guitar")] = 0.9
    probs[:, names.index("Music")] = 1.0  # says nothing either way
    assert sounds.voice_share(probs, names).tolist() == pytest.approx([0.8, 0.1])


def test_notes_where_an_instrument_is_heard_are_dropped(monkeypatch, tmp_path):
    (tmp_path / sounds.CHECKPOINT).touch()
    monkeypatch.setattr(sounds, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(sounds, "GATE", tmp_path / "no-gate.json")  # the hand-made share
    monkeypatch.setattr(sounds, "labels", lambda *a: ["Singing", "Guitar"])
    monkeypatch.setattr(sounds, "VOICE", ("Singing",))
    monkeypatch.setattr(sounds, "INSTRUMENT", ("Guitar",))
    starts = np.arange(0, 10, sounds.STEP_S)
    guitar = (starts >= 4.5) & (starts < 7.5)  # a guitar from 5 to 8 s (window centres)
    probs = np.stack([np.where(guitar, 0.1, 0.9), np.where(guitar, 0.9, 0.1)], axis=1)
    monkeypatch.setattr(sounds, "classify", lambda mono, sr: (starts, probs))
    notes = [Note(1.0, 1.0, 60), Note(5.5, 1.5, 62), Note(8.5, 0.5, 64)]
    kept = from_audio.drop_instrument_notes(notes, np.zeros(10), 1, 0.5)
    assert [n.pitch for n in kept] == [60, 64]
    assert from_audio.drop_instrument_notes(notes, np.zeros(10), 1, 0.0) == notes


def test_the_learned_gate_weighs_every_class_and_the_level(monkeypatch, tmp_path):
    import json

    # A gate on two classes and the level: singing counts for, guitar against, and quiet
    # windows against. Standardisation is left neutral (mean 0, scale 1).
    gate = {"mean": [0, 0, 0], "scale": [1, 1, 1], "coef": [2.0, -2.0, 1.0], "intercept": 0.0}
    (tmp_path / "gate.json").write_text(json.dumps(gate))
    loaded = sounds.load_gate(tmp_path / "gate.json")
    probs = np.array([[0.9, 0.01], [0.01, 0.9], [0.9, 0.01]])
    level = np.array([0.0, 0.0, -40.0])  # dB below the loud level
    chance = sounds.sung_chance(probs, level, loaded)
    assert chance[0] > 0.99 and chance[1] < 0.01 and chance[2] < chance[0]
    assert sounds.load_gate(tmp_path / "missing.json") is None


def test_window_levels_are_relative_to_the_loud_part():
    sr = 1000
    wave = np.concatenate([np.full(5 * sr, 0.5), np.full(5 * sr, 0.005)]).astype(np.float32)
    level = sounds.window_levels(wave, sr, np.arange(0, 9.5, 0.5))
    assert level[0] == pytest.approx(0.0, abs=0.1)
    assert level[-1] == pytest.approx(-40.0, abs=0.1)


def test_the_note_model_falls_back_to_pitch_tracking(monkeypatch, tmp_path):
    monkeypatch.setattr(some, "MODEL_DIR", tmp_path)
    assert from_audio.note_model(Config()) == "pyin"  # not installed
    (tmp_path / some.CHECKPOINT).touch()
    assert from_audio.note_model(Config()) == "some"
    assert from_audio.note_model(Config(songs=SongsConfig(note_model="pyin"))) == "pyin"
