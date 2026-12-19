"""Lyrics made from what Whisper hears, for songs given without lyrics."""

from singfit.karaoke.align import Word
from singfit.karaoke.transcribe import Heard, available, heard_lines, split_at_rests


def test_lines_end_at_sentences_pauses_and_length_and_skip_words_over_silence():
    heard = [
        Heard("one two", 1.0, 1.6),  # two words in one piece
        Heard("three.", 1.6, 2.0),  # a sentence ends
        Heard("four", 2.1, 2.3),
        Heard("five", 3.2, 3.4),  # after a pause
        Heard("ghost", 10.0, 10.2),  # over silence: Whisper's invention
    ] + [Heard(f"w{i}", 4.0 + 0.2 * i, 4.2 + 0.2 * i) for i in range(14)]
    silent = lambda a, b: not (a < 10.2 and b > 10.0)  # noqa: E731
    lines, starts = heard_lines(heard, silent)
    assert lines[:3] == [["one", "two", "three."], ["four"], ["five"]]
    assert starts[:3] == [1.0, 2.1, 3.2] and abs(starts[0] - 1.0) < 1e-9
    assert all("ghost" not in line for line in lines)
    assert [len(line) for line in lines[3:]] == [12, 2]  # 14 words after a pause: 12, then 2


def test_timed_lines_split_where_the_singer_rests():
    def w(t, start):
        return Word(t, start, start + 0.3, 0.5)

    lines = [[w("a", 0.0), w("b", 0.4), w("c", 2.0), w("d", 2.4)]]  # a 1.3 s rest after "b"
    assert [[x.text for x in ws] for ws in split_at_rests(lines)] == [["a", "b"], ["c", "d"]]
    long = [[w(str(i), 0.35 * i) for i in range(30)]]  # no rest, too long
    assert all(len(ws) <= 12 for ws in split_at_rests(long))
    assert sum(len(ws) for ws in split_at_rests(long)) == 30


def test_whisper_is_unavailable_without_its_weights(tmp_path):
    assert not available(tmp_path)
