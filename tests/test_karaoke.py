import json
import threading
import urllib.error
import urllib.request

from singfit.karaoke.lyrics import lines_from_events, load_lyrics
from singfit.karaoke.server import PLACEHOLDER, build_page, make_server, song_payload
from tests.conftest import make_profile, make_song


def text(lines):
    return ["".join(s for _, s in line) for line in lines]


def test_lyric_events_with_line_marks():
    events = [
        (0.0, "@TTitle"),
        (1.0, "\\Hel"),
        (1.5, "lo "),
        (2.0, "world"),
        (3.0, "/Bye "),
        (3.5, "now"),
    ]
    assert text(lines_from_events(events)) == ["Hello world", "Bye now"]


def test_lyric_events_with_carriage_returns_and_padding():
    events = [(1.0, "You \x00\x00"), (1.5, "know\r"), (3.0, "this "), (3.4, "boo"), (3.8, "gie\n")]
    assert text(lines_from_events(events)) == ["You know", "this boogie"]


def test_unmarked_lyrics_break_at_silences_and_long_lines():
    events = [(i * 0.3, "la ") for i in range(40)] + [(20.0, "end")]
    lines = lines_from_events(events)
    assert text(lines)[-1] == "end"
    assert all(len(t) <= 51 for t in text(lines)) and len(lines) > 2


def test_ultrastar_lyrics(tmp_path):
    f = tmp_path / "song.txt"
    f.write_text(
        "#TITLE:T\n#BPM:60\n#GAP:1000\n: 0 2 0 Hel\n: 2 2 2 lo~\n- 5\n: 8 2 4 world\nE\n",
        encoding="utf-8",
    )
    lines = load_lyrics(f)
    assert text(lines) == ["Hello", "world"]
    assert lines[0][0][0] == 1.0 and lines[1][0][0] == 3.0  # beat = 0.25 s, gap = 1 s


def test_payload_attaches_syllables_and_drops_credits():
    song = make_song([60, 62, 64, 65, 67, 65, 64, 62], dur=0.5, gap=0.0)
    notes = song.notes
    lines = [[(-9.0, "credits")], [(notes[0].start_s + 0.02, "one "), (notes[2].start_s, "two")]]
    data = song_payload(song, lines=lines)
    assert [n[3] for n in data["notes"]][:4] == ["one ", "", "two", ""]
    assert ["".join(s for _, s in line) for line in data["lines"]] == ["one two"]
    assert data["shift_original"] is None


def test_payload_with_profile_offers_keys():
    song = make_song([72, 74, 76, 77, 79, 77, 76, 74] * 3)
    data = song_payload(song, lines=[], profile=make_profile())
    assert data["shift_original"] % 12 == 0 and data["shift_original"] < 0
    assert isinstance(data["shift_best"], int)


def test_page_embeds_songs_safely_and_is_served():
    song = make_song([60, 62, 64, 65, 67, 65, 64, 62])
    data = song_payload(song, lines=[[(0.0, "</script><b>x")]])
    html = build_page([data])
    assert PLACEHOLDER not in html and "</script><b>x" not in html
    start = html.index("const DATA = ") + len("const DATA = ")
    embedded = json.loads(html[start : html.index(";\n", start)].replace("<\\/", "</"))
    assert embedded["songs"][0]["lines"][0][0][1] == "</script><b>x"

    server = make_server(html)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        assert urllib.request.urlopen(url).read().decode("utf-8") == html
    finally:
        server.shutdown()
        server.server_close()


def test_instrumental_is_found_next_to_the_melody_and_served(tmp_path):
    from singfit.songs.from_audio import INSTRUMENTAL_SUFFIX, instrumental_for

    melody = tmp_path / "Song.mid"
    melody.write_bytes(b"")
    assert instrumental_for(melody) is None
    backing = tmp_path / f"Song{INSTRUMENTAL_SUFFIX}"
    backing.write_bytes(b"not really audio")
    assert instrumental_for(melody) == backing

    server = make_server("<html></html>", audio_files=[backing])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert urllib.request.urlopen(base + "/audio/0").read() == b"not really audio"
        for bad in ("/audio/1", "/audio/x", "/../secret"):
            try:
                urllib.request.urlopen(base + bad)
                raise AssertionError(f"{bad} was served")
            except urllib.error.HTTPError as e:
                assert e.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_melody_from_vocals_recovers_sung_notes(demo_audio):
    import numpy as np

    from singfit.config import Config
    from singfit.songs.from_audio import melody_from_vocals
    from tests.conftest import SR

    stereo = np.stack([demo_audio[0], demo_audio[0]])  # a separated vocal is stereo
    notes = melody_from_vocals(stereo, SR, Config())
    assert len(notes) >= 8 and all(isinstance(n.pitch, int) and n.dur_s > 0 for n in notes)


def test_lrc_sidecar_lyrics(tmp_path):
    song = tmp_path / "Song.mid"
    song.write_bytes(b"")
    (tmp_path / "Song.lrc").write_text(
        "[ar:Someone]\n[00:12.50]First line\n[00:20.00][01:05.00]Chorus here\n"
        "[00:30.00]<00:30.00>Word <00:30.80>by <00:31.50>word\n[00:40.00]\n",
        encoding="utf-8",
    )
    lines = load_lyrics(song)
    assert text(lines) == ["First line", "Chorus here", "Word by word", "Chorus here"]
    assert [line[0][0] for line in lines] == [12.5, 20.0, 30.0, 65.0]
    assert [t for t, _ in lines[2]] == [30.0, 30.8, 31.5]


def test_read_lyrics_plain_text_and_lrc_hints():
    from singfit.karaoke.align import read_lyrics

    lines, hints = read_lyrics("First line here\n\n  Second line\n")
    assert lines == [["First", "line", "here"], ["Second", "line"]] and hints is None
    lrc = "[ar:Someone]\n[00:01.50]First <00:02.00>line\n[01:05.00]Second line\n"
    lines, hints = read_lyrics(lrc)
    assert lines == [["First", "line"], ["Second", "line"]] and hints == [1.5, 65.0]
    # One untimed line: the times are not trusted as hints.
    assert read_lyrics("[00:01.00]A line\nAnother line\n")[1] is None


def test_aligned_words_round_trip_through_lrc(tmp_path):
    from singfit.karaoke.align import Word, line_confidence, to_lrc

    words = [
        [Word("Hello", 1.5, 1.9, 0.5), Word("there,", 2.25, 2.8, 0.3)],
        [Word("you", 65.0, 65.2, 0.05)],
    ]
    song = tmp_path / "Song.mid"
    song.write_bytes(b"")
    (tmp_path / "Song.lrc").write_text(to_lrc(words), encoding="utf-8")
    lines = load_lyrics(song)
    assert text(lines) == ["Hello there,", "you"]
    assert [t for t, _ in lines[0]] == [1.5, 2.25] and lines[1][0][0] == 65.0
    assert line_confidence(words[0]) == 0.4 and line_confidence([]) == 0.0


def test_lyrics_sheets_in_a_folder_are_not_taken_for_songs(tmp_path):
    from singfit.songs.loader import discover_songs

    (tmp_path / "a.txt").write_text("first line of words\nsecond line\n")
    (tmp_path / "b.txt").write_text("#TITLE:B\n#BPM:120\n: 0 4 60 la\nE\n")
    assert [p.name for p in discover_songs([tmp_path])] == ["b.txt"]


def test_quiet_leakage_in_the_separated_vocal_is_not_taken_for_notes():
    import numpy as np

    from singfit.songs.from_audio import drop_quiet_notes
    from singfit.songs.model import Note

    sr = 22050
    t = np.arange(sr * 4) / sr
    tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    mono = np.where(t < 1.0, 0.03 * tone, 0.5 * tone)  # a faint guitar, then the voice
    mono[int(2.0 * sr) : int(2.3 * sr)] *= 0.4  # a softer syllable, still the voice
    notes = [Note(0.2, 0.5, 61), Note(1.2, 0.5, 46), Note(2.0, 0.3, 45), Note(3.0, 0.5, 46)]
    assert [n.start_s for n in drop_quiet_notes(notes, mono, sr)] == [1.2, 2.0, 3.0]


def test_backing_voices_and_octave_slips_outside_the_lead_are_dropped():
    from singfit.songs.from_audio import keep_one_voice
    from singfit.songs.model import Note

    lead = [Note(float(i), 0.8, 54 + (i * 5) % 20) for i in range(40)]  # F#3..C#5
    low = [Note(i + 0.5, 0.3, 42) for i in range(0, 40, 4)]  # a voice an octave below
    high = [Note(20.2 + i * 0.25, 0.2, 81) for i in range(4)]  # a slip far above
    kept = keep_one_voice(lead + low + high, 24)
    assert kept == lead
