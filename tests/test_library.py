import json

import pytest

from singfit.config import Config
from singfit.songs.library import find_given, made_paths, timing_of
from singfit.songs.match import fit_melody
from singfit.songs.midi import write_midi
from singfit.songs.model import Note
from singfit.songs.prepare import is_current, prepare_song

TUNE = [60, 62, 64, 65, 67, 65, 64, 62, 60, 67, 72, 71, 69, 67, 65, 64]


def phrase(start, pitches, shift=0, step=0.5):
    return [Note(start + i * step, step * 0.9, p + shift) for i, p in enumerate(pitches)]


def test_a_song_is_every_source_file_with_the_same_name(tmp_path):
    for name in ("B.flac", "B.txt", "B.lrc", "B.mid", "A.mp3", "C.txt", ".DS_Store", "x.pdf"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "folder").mkdir()
    a, b, c = find_given(tmp_path)
    assert (a.name, list(a.files())) == ("A", ["audio"])
    assert list(b.files()) == ["audio", "words", "timed", "melody"]
    assert (c.name, list(c.files())) == ("C", ["words"])
    assert b.signature()["melody"]["file"] == "B.mid"


def test_how_finely_lyrics_are_timed_is_read_from_the_text():
    assert timing_of("one line\\nanother") == "none"
    assert timing_of("[00:12.50]one line\\n[00:15.00]another") == "lines"
    assert timing_of("[00:12.50]<00:12.50>one <00:13.10>line") == "words"


def test_a_given_melody_replaces_the_heard_one_where_they_agree():
    # Heard on the record's clock: two phrases, the second with mistakes in it.
    first, second = phrase(30.0, TUNE), phrase(50.0, TUNE[::-1])
    wrong = [Note(n.start_s, n.dur_s, n.pitch + (i % 4 == 0) * 5) for i, n in enumerate(second)]
    heard = first + wrong + phrase(70.0, [55, 57, 59, 60])
    # Given: the same two phrases, 12.3 s earlier, a fourth lower; then a solo not on the record.
    given = phrase(17.7, TUNE, -5) + phrase(37.7, TUNE[::-1], -5) + phrase(90.0, [40, 47] * 8, -5)
    fit = fit_melody(given, heard)
    assert fit.usable and fit.key_shift == 5 and fit.offset_s == pytest.approx(12.3, abs=0.06)
    by_start = {round(n.start_s, 1): n.pitch for n in fit.notes}
    assert [by_start[round(n.start_s, 1)] for n in first] == TUNE  # the given notes, moved
    assert by_start[70.0] == 55  # nothing was given here: what was heard stays
    assert max(n.start_s for n in fit.notes) < 75  # the solo found no place
    # A quarter of the second phrase was heard wrong: it still agrees, and the given notes win.
    assert [by_start[round(n.start_s, 1)] for n in second] == TUNE[::-1]
    assert fit.used_s == pytest.approx(sum(n.dur_s for n in first + second))


def test_a_melody_of_another_song_is_not_used():
    heard = phrase(30.0, TUNE) + phrase(50.0, TUNE[::-1])
    other = phrase(10.0, [60, 61, 60, 61, 66, 66, 66, 61] * 4)
    fit = fit_melody(other, heard)
    assert not fit.usable and list(fit.notes) == heard


def test_without_a_recording_the_given_files_are_passed_on(tmp_path):
    source, generated = tmp_path / "source", tmp_path / "generated"
    source.mkdir()
    write_midi(source / "Song.mid", [("Vocals", phrase(1.0, TUNE))])
    (source / "Song.lrc").write_text("[00:01.00]la la la\\n")
    (source / "Words.txt").write_text("only words\\n")
    song, words = find_given(source)
    assert not is_current(song, generated)
    out = prepare_song(song, generated, Config())
    made = made_paths(generated, "Song")
    assert out.status == "made" and made.melody.is_file() and made.lyrics.is_file()
    record = json.loads(made.record.read_text())
    assert record["melody"] == "the given MIDI, as it is" and record["made"] == [
        "Song.mid",
        "Song.lrc",
    ]
    assert is_current(song, generated)
    (source / "Song.lrc").write_text("[00:02.00]changed words\\n")  # a source file changed
    assert not is_current(find_given(source)[0], generated)
    assert prepare_song(words, generated, Config()).status == "skipped"
    assert sorted(p.name for p in source.iterdir()) == ["Song.lrc", "Song.mid", "Words.txt"]
