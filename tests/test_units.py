import math

import numpy as np
import pytest

from singfit.config import Config
from singfit.errors import ConfigError
from singfit.units import (
    hz_to_midi,
    midi_to_hz,
    note_name,
    note_to_midi,
    ramp,
    saturate,
    weighted_percentile,
)


def test_a4_reference():
    assert hz_to_midi(440.0) == pytest.approx(69.0)
    assert midi_to_hz(69) == pytest.approx(440.0)


def test_hz_midi_round_trip_array():
    midi = np.linspace(30, 90, 61)
    np.testing.assert_allclose(hz_to_midi(midi_to_hz(midi)), midi)


def test_hz_to_midi_nonpositive_is_nan():
    assert math.isnan(hz_to_midi(0.0))
    out = hz_to_midi(np.array([0.0, 220.0]))
    assert math.isnan(out[0]) and out[1] == pytest.approx(57.0)


@pytest.mark.parametrize(
    "midi,name", [(60, "C4"), (69, "A4"), (57, "A3"), (66, "F#4"), (36, "C2"), (59.6, "C4")]
)
def test_note_name(midi, name):
    assert note_name(midi) == name


@pytest.mark.parametrize("name,midi", [("C4", 60), ("A4", 69), ("F#3", 54), ("Bb2", 46)])
def test_note_to_midi(name, midi):
    assert note_to_midi(name) == midi


def test_ramp_edges():
    assert ramp(0.0, 1.0, 3.0) == 0.0
    assert ramp(1.0, 1.0, 3.0) == 0.0
    assert ramp(2.0, 1.0, 3.0) == pytest.approx(0.5)
    assert ramp(3.0, 1.0, 3.0) == 1.0
    assert ramp(9.0, 1.0, 3.0) == 1.0
    with pytest.raises(ValueError):
        ramp(1.0, 2.0, 2.0)


def test_saturate_edges():
    assert saturate(-1.0, 0.5) == 0.0
    assert saturate(0.25, 0.5) == pytest.approx(0.5)
    assert saturate(2.0, 0.5) == 1.0
    with pytest.raises(ValueError):
        saturate(1.0, 0.0)


def test_weighted_percentile_uniform_matches_median():
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert weighted_percentile(v, np.ones(5), 50) == pytest.approx(3.0)


def test_weighted_percentile_respects_weights():
    v = np.array([1.0, 10.0])
    assert weighted_percentile(v, np.array([9.0, 1.0]), 50) < 5.0


def test_config_overlay_and_unknown_key(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[scoring]\nmax_shift = 5\n[scoring.weights]\nrange = 0.5\n")
    cfg = Config.load(f)
    assert cfg.scoring.max_shift == 5
    assert cfg.scoring.weights["range"] == 0.5
    assert cfg.scoring.weights["tessitura"] == 0.30

    bad = tmp_path / "bad.toml"
    bad.write_text("[scoring]\nmax_shfit = 5\n")
    with pytest.raises(ConfigError, match="scoring.max_shfit"):
        Config.load(bad)


def test_config_type_check():
    with pytest.raises(ConfigError):
        Config.from_dict({"scoring": {"max_shift": "lots"}})
