import pytest

from singfit.errors import SongParseError
from singfit.songs.loader import load_song
from singfit.songs.model import Note
from singfit.songs.ultrastar import write_ultrastar


def body(n=10, typ=":", start=0, length=4, gap=2, pitch0=0):
    lines = []
    beat = start
    for i in range(n):
        lines.append(f"{typ} {beat} {length} {pitch0 + i % 5} la")
        beat += length + gap
    return lines


def write(tmp_path, lines, name="s.txt", header=None, encoding="utf-8"):
    header = header if header is not None else ["#TITLE:Song", "#ARTIST:Someone", "#BPM:300"]
    f = tmp_path / name
    f.write_bytes(("\n".join(header + lines + ["E"]) + "\n").encode(encoding))
    return f


def test_beats_gap_and_pitch(tmp_path):
    f = write(
        tmp_path,
        body(),
        header=["#TITLE:Song", "#ARTIST:Someone", "#BPM:150,5", "#GAP:1000"],
    )
    song = load_song(f)
    beat_s = 60 / (150.5 * 4)
    assert song.title == "Song" and song.artist == "Someone"
    assert song.notes[0].start_s == pytest.approx(1.0)
    assert song.notes[0].dur_s == pytest.approx(4 * beat_s)
    assert song.notes[1].start_s == pytest.approx(1.0 + 6 * beat_s)
    assert song.notes[0].pitch == 60  # UltraStar 0 == C4


def test_negative_pitch(tmp_path):
    song = load_song(write(tmp_path, body(pitch0=-12)))
    assert song.notes[0].pitch == 48


def test_freestyle_and_rap_dropped_with_warning(tmp_path):
    lines = body(n=10) + ["F 200 4 0 x", "R 210 4 0 x", "G 220 4 0 x", "F 230 4 0 x", "F 240 4 0 x"]
    song = load_song(write(tmp_path, lines))
    assert len(song.notes) == 10
    assert any("freestyle" in w for w in song.warnings)


def test_duet_keeps_p1(tmp_path):
    lines = ["P1"] + body(n=10, pitch0=0) + ["P2"] + body(n=10, pitch0=12)
    song = load_song(write(tmp_path, lines))
    assert len(song.notes) == 10
    assert song.high < 72
    assert any("duet" in w for w in song.warnings)


def test_relative_mode_rejected(tmp_path):
    f = write(tmp_path, body(), header=["#TITLE:x", "#BPM:300", "#RELATIVE:yes"])
    with pytest.raises(SongParseError, match="relative"):
        load_song(f)


def test_malformed_line_reports_line_number(tmp_path):
    lines = body(n=10)
    lines.insert(3, ": 12 four 0 la")
    with pytest.raises(SongParseError, match="line 7"):
        load_song(write(tmp_path, lines))


def test_missing_bpm(tmp_path):
    with pytest.raises(SongParseError, match="BPM"):
        load_song(write(tmp_path, body(), header=["#TITLE:x"]))


def test_cp1252_fallback(tmp_path):
    f = write(tmp_path, body(), header=["#TITLE:Canción ñ", "#BPM:300"], encoding="cp1252")
    assert load_song(f).title == "Canción ñ"


def test_utf8_bom(tmp_path):
    f = write(tmp_path, body(), header=["#TITLE:Bom", "#BPM:300"], encoding="utf-8-sig")
    assert load_song(f).title == "Bom"


def test_phrases_from_rests(tmp_path):
    # BPM 300 -> beat = 0.05 s. Gap of 2 beats = 0.1 s (same phrase); 10 beats = 0.5 s (new phrase)
    lines = body(n=5, start=0) + body(n=5, start=100)
    song = load_song(write(tmp_path, lines))
    assert song.phrases == ((0, 5), (5, 10))


def test_writer_round_trip(tmp_path):
    beat = 60 / (300 * 4)
    notes = [Note(i * 8 * beat, 6 * beat, 55 + i) for i in range(10)]
    f = tmp_path / "w.txt"
    write_ultrastar(f, notes, title="W", bpm=300)
    song = load_song(f)
    assert [n.pitch for n in song.notes] == [n.pitch for n in notes]
    for got, want in zip(song.notes, notes, strict=True):
        assert got.start_s == pytest.approx(want.start_s)
        assert got.dur_s == pytest.approx(want.dur_s)


def test_single_pitch_file_is_rejected(tmp_path):
    lines = [f": {i * 6} 4 0 la" for i in range(20)]
    with pytest.raises(SongParseError, match="distinct pitch"):
        load_song(write(tmp_path, lines))
