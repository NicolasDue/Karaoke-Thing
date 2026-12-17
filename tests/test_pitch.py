import numpy as np
import pytest

from singfit.audio.io import load_audio, write_wav
from singfit.audio.pitch import PyinTracker
from singfit.errors import AudioLoadError

SR = 22050


def tone(hz, seconds=1.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    y = sum(np.sin(2 * np.pi * hz * h * t) / h for h in range(1, 5))
    return (0.3 * y / np.max(np.abs(y))).astype(np.float32)


def test_steady_tone_is_recovered():
    track = PyinTracker().track(tone(220.0), SR)
    assert track.voiced.mean() > 0.8
    median = np.nanmedian(track.midi)
    assert abs(median - 57.0) * 100 < 10  # within 10 cents of A3


def test_silence_is_unvoiced():
    track = PyinTracker().track(np.zeros(SR, dtype=np.float32), SR)
    assert not track.voiced.any()


def test_quiet_noise_after_singing_is_gated():
    rng = np.random.default_rng(0)
    y = np.concatenate([tone(220.0), 0.003 * rng.standard_normal(SR).astype(np.float32)])
    track = PyinTracker().track(y, SR)
    tail = track.times > 1.2
    assert not track.voiced[tail].any()


def test_resamples_other_rates():
    track = PyinTracker().track(tone(330.0, sr=44100), 44100)
    assert abs(np.nanmedian(track.midi) - 64.0) < 0.1


def test_load_audio_round_trip(tmp_path):
    p = tmp_path / "a.wav"
    write_wav(p, tone(220.0), SR)
    y = load_audio(p, SR)
    assert y.dtype == np.float32 and len(y) == SR


def test_load_audio_errors(tmp_path):
    with pytest.raises(AudioLoadError, match="not found"):
        load_audio(tmp_path / "missing.wav", SR)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"this is not audio")
    with pytest.raises(AudioLoadError):
        load_audio(bad, SR)


def test_low_rumble_between_phrases_is_gated():
    # Real-recording failure: a 50-100 Hz hum about 20 dB below the voice, audible whenever
    # the singer pauses, was tracked as notes around C2-E2.
    rng = np.random.default_rng(1)
    t = np.arange(4 * SR) / SR
    hum = 0.03 * np.sin(2 * np.pi * 70.0 * t) + 0.01 * np.sin(2 * np.pi * 75.0 * t)
    hum += 0.002 * rng.standard_normal(len(t))
    voice = np.zeros_like(t)
    voice[SR : 2 * SR] = tone(220.0)  # sing during second 1-2 only
    track = PyinTracker().track((voice + hum).astype(np.float32), SR)
    sung = (track.times > 1.1) & (track.times < 1.9)
    pause = (track.times > 2.3) | (track.times < 0.8)
    assert track.voiced[sung].mean() > 0.8
    assert abs(np.nanmedian(track.midi[sung]) - 57.0) < 0.2
    assert track.voiced[pause].mean() < 0.05


def test_pitches_pinned_at_the_range_edge_are_discarded():
    from singfit.config import PitchTrackingConfig
    from singfit.units import note_to_midi

    cfg = PitchTrackingConfig(fmin_note="F2")
    low_hum = tone(65.4, seconds=2.0)  # C2: below the F2 floor
    track = PyinTracker(cfg).track(low_hum, SR)
    floor = note_to_midi("F2") + cfg.edge_margin_st
    assert not np.any(track.midi[track.voiced] < floor)
