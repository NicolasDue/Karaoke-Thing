import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from singfit.karaoke.lyrics import lines_from_events, load_lyrics
from singfit.karaoke.server import PLACEHOLDER, build_page, make_server, song_payload
from singfit.songs.model import Note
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


def test_notes_without_lyrics_under_them_are_dropped():
    from singfit.karaoke.align import Word, sung_spans
    from singfit.songs.from_audio import keep_worded_notes

    lines = [
        [Word("one", 10.0, 10.4, 0.9), Word("two", 11.0, 11.5, 0.9)],
        [Word("lost", 30.0, 30.2, 0.01)],  # not heard clearly: anywhere up to the next line
        [Word("three", 40.0, 40.5, 0.9)],
    ]
    spans = sung_spans(lines)
    assert spans == [(9.5, 12.0), (11.5, 40.0), (39.5, 41.0)]
    notes = [Note(start_s=t, dur_s=0.5, pitch=60) for t in (2.0, 9.8, 11.2, 20.0, 40.1, 50.0)]
    kept = keep_worded_notes(notes, spans, max_dropped_share=0.5)
    assert [n.start_s for n in kept] == [9.8, 11.2, 20.0, 40.1]
    # Lyrics that would remove too much are not trusted.
    assert keep_worded_notes(notes, spans[:1], max_dropped_share=0.3) == notes


def test_a_word_held_past_its_aligned_end_keeps_its_notes():
    from singfit.songs.from_audio import keep_worded_notes

    spans = [(9.5, 11.0)]
    held = [Note(start_s=t, dur_s=0.4, pitch=60) for t in (10.0, 10.5, 11.0, 11.5, 12.0)]
    stray = [Note(start_s=13.0, dur_s=0.3, pitch=60)]  # after a break: not the same word
    far = [Note(start_s=t, dur_s=0.45, pitch=60) for t in (20.0, 20.5, 21.0, 21.5, 22.0, 22.5)]
    kept = keep_worded_notes(held + stray + [Note(14.0, 0.4, 60)], spans, max_dropped_share=0.9)
    assert [n.start_s for n in kept] == [10.0, 10.5, 11.0, 11.5, 12.0]
    # It goes on for at most HELD_MAX_S after the span.
    kept = keep_worded_notes([Note(10.5, 0.45, 60)] + far, [(10.0, 20.2)], max_dropped_share=0.9)
    assert [n.start_s for n in kept] == [10.5, 20.0, 20.5, 21.0, 21.5, 22.0]


def test_soft_notes_are_taken_back_where_words_are_clearly_sung(tmp_path):
    from singfit.config import Config
    from singfit.karaoke.align import Word
    from singfit.songs.from_audio import read_melody, refine_melody
    from singfit.songs.midi import write_midi

    loud = [Note(start_s=t, dur_s=0.4, pitch=60) for t in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5)]
    soft = [Note(start_s=8.0, dur_s=0.4, pitch=62), Note(start_s=15.0, dur_s=0.4, pitch=62)]
    melody = tmp_path / "song.mid"
    write_midi(melody, [("Vocals", loud)])
    lines = [
        [Word("loud", 1.0, 4.9, 0.9)],
        [Word("softly", 8.0, 8.4, 0.9)],  # clearly heard, sung softly
        [Word("guess", 15.0, 15.3, 0.01)],  # not heard clearly: no proof of singing
    ]
    dropped, moved, back = refine_melody(melody, lines, Config(), soft)
    assert back == 1 and moved == 0
    assert [n.start_s for n in read_melody(melody)][-1] == pytest.approx(8.0)
    assert 15.0 not in [round(n.start_s, 2) for n in read_melody(melody)]


def test_notes_found_late_start_with_their_word():
    from singfit.songs.from_audio import start_on_words

    notes = [
        Note(start_s=10.5, dur_s=0.5, pitch=60),  # word at 10.0: found 0.5 s late
        Note(start_s=11.2, dur_s=0.5, pitch=62),  # word at 11.1, previous note ends 11.0
        Note(start_s=13.0, dur_s=0.5, pitch=64),  # word at 12.0: too far, another sound
        Note(start_s=14.03, dur_s=0.5, pitch=65),  # word at 14.0: close enough already
        Note(start_s=15.0, dur_s=1.0, pitch=67),  # word at 15.5 inside a note: left alone
    ]
    out, moved = start_on_words(notes, [10.0, 11.1, 12.0, 14.0, 15.5])
    assert [n.start_s for n in out] == [10.0, 11.1, 13.0, 14.03, 15.0]
    assert [n.end_s for n in out] == [n.end_s for n in notes] and moved == 2


def test_letters_cannot_fall_where_the_voice_is_silent():
    from singfit.karaoke.align import IMPOSSIBLE, forbid_letters, silent_frames

    sr = 16000
    voice = np.zeros(sr * 3, dtype=np.float32)
    voice[sr : 2 * sr] = 0.5 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    silent = silent_frames(voice, sr, 150)
    assert silent[:40].all() and silent[110:].all()  # padded by 0.15 s around the voice
    assert not silent[45:105].any()
    em = np.zeros((150, 5), dtype=np.float32)
    masked = forbid_letters(em, silent, keep=(0, 4))
    assert (masked[10, 1:4] == IMPOSSIBLE).all() and masked[10, 0] == 0 and masked[10, 4] == 0
    assert (masked[75] == 0).all()


def test_a_passage_the_lead_model_lost_is_taken_from_all_voices():
    from singfit.audio.separate import fill_lead, lead_gone

    sr = 8000
    t = np.arange(sr * 30) / sr
    voices = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    voices[sr * 26 :] = 0.0  # the song ends in silence
    lead = voices.copy()
    lead[sr * 5 : int(sr * 5.5)] *= 0.01  # a dip shorter than a second: left alone
    lead[sr * 7 : int(sr * 8.5)] *= 0.01  # a line only the backing voices sing: filled
    lead[sr * 10 : sr * 20] *= 0.01  # ten seconds given to the backing voices: filled
    gone = lead_gone(lead, voices, sr)
    assert not gone[:14].any() and gone[14:17].all() and not gone[17:20].any()
    assert gone[20:40].all() and not gone[40:].any()
    filled, seconds = fill_lead(lead, voices, sr)
    assert seconds == 11.5
    assert np.allclose(filled[sr * 12 : sr * 18], voices[sr * 12 : sr * 18], atol=1e-6)
    assert np.allclose(filled[sr * 5 + 2000 : sr * 5 + 2001], lead[sr * 5 + 2000 : sr * 5 + 2001])
    same, none = fill_lead(voices, voices, sr)
    assert none == 0.0 and np.array_equal(same, voices)


def test_an_unclear_lyric_line_is_placed_again_as_one_compact_unit():
    from singfit.karaoke.align import FRAME_S, place_unclear

    lines = [["one", "two"], ["lost", "line"], ["six", "ten"]]
    spans = {
        (0, 0): [0.0, 1.0, 9.0, 10.0],
        (0, 1): [1.0, 2.0, 9.0, 10.0],
        (1, 0): [3.0, 3.2, 0.1, 10.0],  # stretched over 15 s and barely heard
        (1, 1): [18.0, 18.2, 0.1, 10.0],
        (2, 0): [20.0, 21.0, 9.0, 10.0],
        (2, 1): [21.0, 22.0, 9.0, 10.0],
    }

    def align(first, last, f0, f1):
        assert first == last == 1 and 2.0 / FRAME_S <= f0 and f1 <= 20.0 / FRAME_S
        heard = f0 * FRAME_S <= 10.0 and 11.0 <= f1 * FRAME_S  # the line is sung at 10-11 s
        at, score = (10.0, 8.0) if heard else (f0 * FRAME_S, 0.2)
        return {(1, 0): [at, at + 0.5, score, 10.0], (1, 1): [at + 0.5, at + 1.0, score, 10.0]}

    placed = place_unclear(lines, spans, 1200, align, lambda li: 6)
    assert placed[(1, 0)][:2] == [10.0, 10.5] and placed[(1, 1)][:2] == [10.5, 11.0]
    assert placed[(0, 0)] == spans[(0, 0)] and placed[(2, 1)] == spans[(2, 1)]

    def worse(first, last, f0, f1):
        at = f0 * FRAME_S
        return {(1, 0): [at, at + 0.5, 0.01, 10.0], (1, 1): [at + 0.5, at + 1.0, 0.01, 10.0]}

    assert place_unclear(lines, spans, 1200, worse, lambda li: 6) == spans


def test_a_line_not_heard_clearly_is_put_at_its_given_time():
    from singfit.karaoke.align import Word, settle_on_hints

    lines = [
        [Word("clear", 10.1, 10.6, 0.9), Word("line", 10.6, 11.0, 0.9)],  # 0.1 s per letter
        [Word("lost", 17.0, 17.1, 0.01), Word("words", 19.5, 19.6, 0.01)],
        [Word("crowded", 21.9, 22.0, 0.01), Word("in", 22.0, 22.1, 0.01)],
        [Word("after", 21.0, 21.5, 0.9)],
        [Word("repeat", 33.0, 33.6, 0.9)],  # heard well, but 3 s late: the next repeat of it
    ]
    settled = settle_on_hints(lines, [10.0, 12.0, 20.0, 20.55, 30.0])
    assert settled[0] == lines[0] and settled[3] == lines[3]  # heard: left where they were
    assert (settled[4][0].start_s, settled[4][0].end_s) == (30.0, pytest.approx(30.6))
    assert [(w.start_s, round(w.end_s, 2)) for w in settled[1]] == [(12.0, 12.4), (12.4, 12.9)]
    # No room for the pace of the clear line: squeezed in before the next line's time.
    assert settled[2][0].start_s == 20.0 and settled[2][-1].end_s == pytest.approx(20.45)
    assert [w.score for w in settled[1]] == [0.01, 0.01]  # still marked as not heard


def test_a_barely_heard_line_squeezed_onto_held_singing_moves_to_the_next_phrase():
    from singfit.karaoke.align import FRAME_S, Word, start_at_phrases

    sounding = np.zeros(int(20 / FRAME_S), bool)
    sounding[int(1 / FRAME_S) : int(6 / FRAME_S)] = True  # a line, its last word held to 6 s
    sounding[int(7 / FRAME_S) : int(9 / FRAME_S)] = True  # the next phrase, after a breath
    sounding[int(12 / FRAME_S) : int(15 / FRAME_S)] = True
    lines = [
        [Word("where", 1.0, 1.4, 0.8), Word("is", 1.4, 1.8, 0.8), Word("most", 1.8, 2.2, 0.8)],
        [Word("gone", 4.0, 4.3, 0.01), Word("away", 4.3, 4.6, 0.01)],  # on the held vowel
        [Word("next", 12.0, 12.4, 0.8), Word("line", 12.4, 12.8, 0.8)],
    ]
    out = start_at_phrases(lines, [1.0, 7.0, 12.0], sounding)
    assert out[0] == lines[0] and out[2] == lines[2]
    assert out[1][0].start_s == pytest.approx(7.0) and out[1][1].start_s > out[1][0].start_s
    assert out[1][-1].end_s < 12.0
    # Heard well, or not mid-phrase: left where it is.
    sure = [lines[0], [Word("gone", 4.0, 4.3, 0.5), Word("away", 4.3, 4.6, 0.5)], lines[2]]
    assert start_at_phrases(sure, [1.0, 7.0, 12.0], sounding) == sure
    fresh = [lines[0], [Word("gone", 1.1, 1.3, 0.01), Word("away", 1.3, 1.5, 0.01)], lines[2]]
    assert start_at_phrases(fresh, [1.0, 7.0, 12.0], sounding) == fresh
    assert start_at_phrases(lines[:2], [1.0, 7.0, 12.0], sounding) == lines[:2]  # no next line
