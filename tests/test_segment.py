import numpy as np
import pytest

from singfit.audio.pitch import PitchTrack
from singfit.audio.segment import (
    analyze_audio,
    bridge_gaps,
    segment_notes,
    sung_phrases,
    voiced_runs,
)
from singfit.songs.model import Note
from singfit.synth.voice import SyntheticSinger

HOP = 256 / 22050


def make_track(values):
    midi = np.array(values, dtype=float)
    return PitchTrack(
        times=np.arange(len(midi)) * HOP + HOP / 2,
        midi=midi,
        voiced_prob=np.where(np.isnan(midi), 0.0, 1.0),
        hop_s=HOP,
    )


def frames(seconds):
    return int(round(seconds / HOP))


def test_voiced_runs_and_bridge():
    x = np.array([np.nan, 60, 60, np.nan, np.nan, 62, np.nan, np.nan, np.nan, np.nan, 64])
    assert voiced_runs(~np.isnan(x)) == [(1, 3), (5, 6), (10, 11)]
    b = bridge_gaps(x, max_gap=3)
    np.testing.assert_allclose(b[3:5], [60 + 2 / 3, 60 + 4 / 3])
    assert np.isnan(b[6:10]).all()  # gap of 4 is not bridged


def test_three_notes_from_synthetic_audio():
    singer = SyntheticSinger(seed=1)
    truth = [Note(0.3, 0.6, 55), Note(1.3, 0.6, 59), Note(2.3, 0.8, 52)]
    r = analyze_audio(singer.render(truth), 22050)
    assert len(r.notes) == 3
    for got, want in zip(r.notes, truth, strict=True):
        assert abs(got.pitch - want.pitch) < 0.2
        assert abs(got.start_s - want.start_s) < 0.05
    assert len(r.phrases) == 3  # rests of 0.4 s are breaths


def test_vibrato_does_not_split():
    t = np.arange(frames(1.0)) * HOP
    track = make_track(60 + 0.25 * np.sin(2 * np.pi * 5.5 * t))
    notes = segment_notes(track)
    assert len(notes) == 1
    assert notes[0].pitch == pytest.approx(60, abs=0.1)
    assert 10 < notes[0].instability_cents < 25


def test_short_blip_dropped():
    vals = [np.nan] * 5 + [60.0] * frames(0.5) + [np.nan] * 10 + [67.0] * frames(0.04)
    vals += [np.nan] * 10 + [62.0] * frames(0.5)
    notes = segment_notes(make_track(vals))
    assert [round(n.pitch) for n in notes] == [60, 62]


def test_legato_pitch_change_splits():
    vals = [60.0] * frames(0.4) + [63.0] * frames(0.4)
    notes = segment_notes(make_track(vals))
    assert [round(n.pitch) for n in notes] == [60, 63]
    assert notes[1].start_s == pytest.approx(0.4, abs=0.03)


def test_wobble_returning_to_same_pitch_stays_one_note():
    vals = [60.0] * frames(0.3) + [60.8] * 6 + [60.0] * frames(0.3)
    notes = segment_notes(make_track(vals))
    assert len(notes) == 1


def test_octave_spike_filtered():
    vals = [57.0] * frames(0.5)
    vals[20] = 69.0
    vals[21] = 69.0
    notes = segment_notes(make_track(vals))
    assert len(notes) == 1 and notes[0].pitch == pytest.approx(57.0)


def test_short_note_has_no_instability():
    notes = segment_notes(make_track([60.0] * frames(0.15)))
    assert len(notes) == 1 and np.isnan(notes[0].instability_cents)


def test_sung_phrases_from_rests():
    vals = [60.0] * frames(0.5) + [np.nan] * frames(0.1) + [62.0] * frames(0.5)
    vals += [np.nan] * frames(0.5) + [64.0] * frames(0.5)
    notes = segment_notes(make_track(vals))
    assert sung_phrases(notes, 0.25) == ((0, 2), (2, 3))
