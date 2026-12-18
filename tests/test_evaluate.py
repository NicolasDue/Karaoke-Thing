import numpy as np
import pytest

from singfit.audio import rmvpe
from singfit.evaluate import match_words, onset_errors
from singfit.karaoke.transcribe import Heard, line_hints, to_lyrics


def test_words_are_matched_in_order_despite_spelling_and_missing_words():
    assert match_words(["Hello,", "World!"], ["hello", "world"]) == [(0, 0), (1, 1)]
    pairs = match_words(["oh", "hello", "there", "world"], ["hello", "big", "world"])
    assert pairs == [(1, 0), (3, 2)]


def test_onset_errors_measure_words_and_line_starts():
    ref = [("a", 1.0), ("b", 2.0), ("c", 3.0), ("d", 4.0)]
    got = [("a", 1.1), ("b", 2.5), ("c", 3.0), ("d", 6.0)]
    err = onset_errors(got, ref, line_starts=[0, 2])
    assert err.words == pytest.approx([0.1, 0.5, 0.0, 2.0])
    assert err.aae == pytest.approx(0.65) and err.pco == pytest.approx(0.5)
    assert err.lines == pytest.approx([0.1, 0.0])


def test_whisper_words_time_the_lyrics_and_the_rest_is_spread_between_them():
    heard = [Heard("came in", 10.0, 11.0), Heard("rainy", 12.0, 12.5), Heard("avenue", 15.0, 16.0)]
    lines = [["Came", "in", "from", "a", "rainy"], ["on", "the", "avenue"]]
    timed, share = to_lyrics(heard, lines)
    assert share == pytest.approx(4 / 8)
    flat = [w for line in timed for w in line]
    assert [w.score for w in flat] == [1, 1, 0, 0, 1, 0, 0, 1]
    assert (flat[0].start_s, flat[1].start_s) == pytest.approx((10.0, 10.5))  # split chunk
    assert 11.0 <= flat[2].start_s < flat[3].start_s < 12.0  # between "in" and "rainy"
    hints = line_hints(timed)
    assert hints[0] == pytest.approx(10.0) and 12.5 < hints[1] < 15.0
    assert line_hints([[w] for w in flat[::-1]]) == sorted(line_hints([[w] for w in flat[::-1]]))


def test_rmvpe_salience_decodes_to_pitch_and_voicing():
    sal = np.zeros((3, 360), dtype=np.float32)
    sal[0, 100] = 0.9  # a clear peak
    sal[1, 100], sal[1, 101] = 0.5, 0.5  # between two bins: 10 cents up
    sal[2, 200] = 0.01  # too weak: no voice
    f0, conf = rmvpe.decode(sal)
    cents = 20 * 100 + 1997.3794084376191
    assert f0[0] == pytest.approx(10 * 2 ** (cents / 1200))
    assert f0[1] == pytest.approx(10 * 2 ** ((cents + 10) / 1200))
    assert f0[2] == 0 and conf.tolist() == pytest.approx([0.9, 0.5, 0.01])


def test_words_are_matched_as_many_as_can_be_in_order():
    # difflib's matcher pairs the first "na" with the last and stops at one pair.
    heard = ["na", "hey", "you", "na"]
    lyrics = ["you", "you", "hey", "na"]
    pairs = match_words(heard, lyrics)
    assert len(pairs) == 2
    assert all(heard[i] == lyrics[j] for i, j in pairs)
    assert all(i1 < i2 and j1 < j2 for (i1, j1), (i2, j2) in zip(pairs, pairs[1:], strict=False))
