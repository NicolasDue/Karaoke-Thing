import numpy as np
import pytest

from singfit.audio.pitch import PitchTrack
from singfit.config import AccuracyConfig
from singfit.voice.accuracy import fold, measure_song, pool_accuracy
from tests.conftest import make_song

CFG = AccuracyConfig()
HOP = 256 / 22050


def melody(seed: int, n: int = 150, low: int = 55, high: int = 67):
    """A random-walk melody of n notes with a rest every eighth note; about 80 s long."""
    rng = np.random.default_rng(seed)
    pitches, durs, pitch = [], [], (low + high) // 2
    for _ in range(n):
        pitch = int(np.clip(pitch + rng.integers(-4, 5), low, high))
        pitches.append(pitch)
        durs.append(float(rng.choice([0.25, 0.5, 0.75])))
    return make_song(pitches, dur=durs, gap=0.0, phrase_every=8, breath=0.6)


def sing(song, *, start=0.0, tempo=1.0, shift=-12.0, error_cents=None, total_s=None):
    """A pitch track of someone singing the song: `shift` semitones away, delayed by `start`.

    error_cents maps a note index to that note's pitch error.
    """
    end = (total_s or song.notes[-1].end_s * tempo + start) + 3.0
    times = np.arange(0.0, end, HOP)
    midi = np.full(times.size, np.nan)
    for i, n in enumerate(song.notes):
        a, b = tempo * n.start_s + start, tempo * n.end_s + start
        err = (error_cents or {}).get(i, 0.0) / 100.0
        midi[(times >= a) & (times < b)] = n.pitch + shift + err
    return PitchTrack(
        times=times, midi=midi, voiced_prob=(~np.isnan(midi)).astype(float), hop_s=HOP
    )


def test_fold():
    np.testing.assert_allclose(fold([0, 12, -12, 13, 5.5, 7]), [0, 0, 0, 1, 5.5, -5])


def test_perfect_sing_along_is_found_and_scores_high():
    song = melody(1)
    m = measure_song(sing(song, start=7.3, tempo=1.03), song, CFG)
    assert m.usable, m.reason
    assert m.tempo == pytest.approx(1.03, abs=0.011)
    assert m.start_s == pytest.approx(7.3, abs=0.5)
    assert m.summary.key_offset == 0 and m.summary.octave == -1
    assert m.summary.score > 0.9


def test_sung_in_another_key_is_detected():
    song = melody(2)
    m = measure_song(sing(song, start=4.0, shift=-12 + 3), song, CFG)
    assert m.usable and m.summary.key_offset == 3 and m.summary.score > 0.9


def test_wrong_song_is_rejected():
    m = measure_song(sing(melody(3), start=5.0), melody(4), CFG)
    assert not m.usable and m.reason


def test_missed_high_notes_show_up_per_pitch():
    song = melody(5)
    # Every note above the middle of the range is sung a whole tone flat.
    errors = {i: -200.0 for i, n in enumerate(song.notes) if n.pitch >= 63}
    m = measure_song(sing(song, start=3.0, error_cents=errors), song, CFG)
    assert m.usable, m.reason
    bins = {b.midi: b for b in pool_accuracy([m]).bins}
    high = [b.score for p, b in bins.items() if p >= 63 - 12]
    low = [b.score for p, b in bins.items() if p < 63 - 12]
    assert max(high) < 0.2 and min(low) > 0.8
    assert 0.2 < m.summary.score < 0.9


def test_sections_not_sung_are_left_out():
    song = melody(6)
    track = sing(song, start=2.0)
    track.midi[track.times > 45.0] = np.nan  # stopped singing after 45 s
    m = measure_song(track, song, CFG)
    assert m.usable, m.reason
    assert any(not s.attempted for s in m.sections)
    assert m.summary.score > 0.8  # the silent part is not counted as missed


def test_unusable_songs_are_not_pooled():
    m = measure_song(sing(melody(3), start=5.0), melody(4), CFG)
    acc = pool_accuracy([m])
    assert acc.bins == () and acc.songs == ()
