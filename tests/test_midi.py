import pytest

from singfit.errors import SongParseError
from singfit.songs.loader import load_song
from singfit.songs.midi import monophony_ratio, skyline, write_midi
from singfit.songs.model import Note, ParseOptions


def melody(base=60, n=10, step=0.5, dur=0.4, start=0.0):
    pitches = [base + (i % 5) for i in range(n)]
    return [Note(start + i * step, dur, p) for i, p in enumerate(pitches)]


def test_round_trip(tmp_path):
    notes = melody()
    f = tmp_path / "m.mid"
    write_midi(f, [("Vocals", notes)])
    song = load_song(f)
    assert song.format == "midi"
    assert song.title == "m"
    assert [n.pitch for n in song.notes] == [n.pitch for n in notes]
    for got, want in zip(song.notes, notes, strict=True):
        assert got.start_s == pytest.approx(want.start_s, abs=0.01)
        assert got.dur_s == pytest.approx(want.dur_s, abs=0.01)


def test_skyline_keeps_highest_and_truncates():
    raw = [(0.0, 1.0, 60), (0.0, 1.0, 64), (0.5, 1.5, 62), (1.5, 1.51, 70)]
    out = skyline(raw, min_dur=0.03)
    assert [(n.start_s, round(n.end_s, 6), n.pitch) for n in out] == [
        (0.0, 0.5, 64),
        (0.5, 1.5, 62),
    ]


def test_monophony_ratio():
    assert monophony_ratio([(0, 1), (1, 2)]) == pytest.approx(1.0)
    assert monophony_ratio([(0, 2), (1, 2)]) == pytest.approx(0.5)


def test_drum_track_ignored(tmp_path):
    f = tmp_path / "d.mid"
    drums = [Note(i * 0.25, 0.1, 36) for i in range(40)]
    write_midi(f, [("Lead", melody())], drum_track=drums)
    song = load_song(f)
    assert all(n.pitch != 36 for n in song.notes)


def test_heuristic_prefers_named_vocal_track(tmp_path):
    f = tmp_path / "two.mid"
    piano = melody(base=40, n=20, step=0.3)
    vocal = melody(base=65, n=10)
    write_midi(f, [("Piano", piano), ("Lead Vocal", vocal)])
    song = load_song(f)
    assert song.low >= 65
    assert any("by name" in w for w in song.warnings)


def test_heuristic_prefers_monophonic_track(tmp_path):
    f = tmp_path / "chords.mid"
    chords = []
    for i in range(10):
        for p in (48, 52, 55):
            chords.append(Note(i * 0.5, 0.45, p))
    line = melody(base=67, n=10)
    write_midi(f, [("Keys", chords), ("Synth", line)])
    song = load_song(f)
    assert song.low >= 67
    assert any("most monophonic" in w for w in song.warnings)


def test_track_override_by_index_and_name(tmp_path):
    f = tmp_path / "o.mid"
    write_midi(f, [("A", melody(base=50)), ("B", melody(base=70))])
    assert load_song(f, ParseOptions(track="1")).low >= 70
    assert load_song(f, ParseOptions(track="a")).low < 60
    with pytest.raises(SongParseError, match="no track named"):
        load_song(f, ParseOptions(track="zzz"))
    with pytest.raises(SongParseError, match="out of range"):
        load_song(f, ParseOptions(track="5"))


def test_too_few_notes(tmp_path):
    f = tmp_path / "short.mid"
    write_midi(f, [("Vocals", melody(n=3))])
    with pytest.raises(SongParseError):
        load_song(f)


def test_corrupt_file(tmp_path):
    f = tmp_path / "bad.mid"
    f.write_bytes(b"not a midi file")
    with pytest.raises(SongParseError, match="cannot read"):
        load_song(f)


@pytest.mark.parametrize(
    "name,tier",
    [
        ("Lead Vocal", 3),
        ("MELODY", 3),
        ("Voice Oohs", 2),
        ("Choir Aahs", 2),
        ("Lead", 1),
        ("Lead guitar", 0),
        ("Bass&Lead Chords", 0),
        ("Backing Vocals", 0),
        ("Piano", 0),
        ("", 0),
    ],
)
def test_vocal_name_tier(name, tier):
    from singfit.config import SongsConfig
    from singfit.songs.midi import vocal_name_tier

    assert vocal_name_tier(name, SongsConfig()) == tier


def test_lead_guitar_does_not_beat_lead_vocal(tmp_path):
    f = tmp_path / "band.mid"
    write_midi(
        f,
        [
            ("Lead Guitar", melody(base=70, n=20, step=0.3)),
            ("Backing Vocals", melody(base=50, n=10)),
            ("Lead Vocal", melody(base=62, n=10)),
        ],
    )
    song = load_song(f)
    assert song.low == 62


def test_karaoke_lyrics_identify_unnamed_vocal_track(tmp_path):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    vocal = melody(base=62, n=12, step=0.5)
    # An unnamed, very monophonic synth line that would win the fallback heuristic.
    synth = [Note(0.25 + i * 0.25, 0.2, 72 + i % 3) for i in range(24)]
    for notes in (synth, vocal):
        inst = pretty_midi.Instrument(program=80, name="")
        inst.notes = [pretty_midi.Note(90, n.pitch, n.start_s, n.end_s) for n in notes]
        pm.instruments.append(inst)
    pm.lyrics = [pretty_midi.Lyric("la", n.start_s) for n in vocal]
    f = tmp_path / "karaoke.mid"
    pm.write(str(f))
    song = load_song(f)
    assert song.low == 62 and song.high < 70
    assert any("by lyrics" in w for w in song.warnings)


def test_lyric_alignment_values():
    import pretty_midi

    from singfit.songs.midi import lyric_alignment

    inst = pretty_midi.Instrument(0)
    inst.notes = [pretty_midi.Note(90, 60, t, t + 0.4) for t in (0.0, 0.5, 1.0, 1.5)]
    assert lyric_alignment(inst, [0.0, 0.5, 1.02, 1.5]) == 1.0
    assert lyric_alignment(inst, [0.25, 0.75]) == 0.0
    assert lyric_alignment(inst, []) == 0.0
    single = pretty_midi.Instrument(0)
    single.notes = [pretty_midi.Note(90, 60, 1.0, 1.4)]
    assert lyric_alignment(single, [1.0, 3.0]) == 0.5


@pytest.mark.parametrize("name,tier", [("Ld Voc", 3), ("Voc Harm", 0), ("Voice Oooooohs", 2)])
def test_more_track_names(name, tier):
    from singfit.config import SongsConfig
    from singfit.songs.midi import vocal_name_tier

    assert vocal_name_tier(name, SongsConfig()) == tier


def test_named_choir_pad_is_not_taken_for_the_vocal(tmp_path):
    # A chordal "Choir Aahs" pad in one section must not be picked; the lead line is.
    pad = [Note(0.0 + k * 2.0, 1.9, p) for k in range(4) for p in (60, 64, 67)]
    lead = melody(base=55, n=30, step=0.5)
    f = tmp_path / "pad.mid"
    write_midi(f, [("Choir Aahs", pad), ("Synth", lead)])
    song = load_song(f)
    assert song.low == 55
    assert not any("by name" in w for w in song.warnings)


# ---- plausibility of the parsed vocal line ---------------------------------------------------


def test_single_note_melody_is_rejected(tmp_path):
    f = tmp_path / "drone.mid"
    write_midi(f, [("Melody", [Note(i * 0.5, 0.4, 57) for i in range(40)])])
    with pytest.raises(SongParseError, match="distinct pitch"):
        load_song(f)


def test_stray_notes_are_dropped_with_a_warning(tmp_path):
    body = melody(base=62, n=60, step=0.5)  # 62..66
    strays = [Note(40.0 + i, 0.2, 31) for i in range(2)]  # two bass blips, 31 st below
    f = tmp_path / "strays.mid"
    write_midi(f, [("Melody", body + strays)])
    song = load_song(f)
    assert song.low == 62
    assert any("stray" in w for w in song.warnings)


def test_melody_wider_than_a_voice_is_rejected(tmp_path):
    wide = [Note(i * 0.5, 0.4, 40 + (i * 7) % 40) for i in range(60)]  # spread over 39 st
    f = tmp_path / "wide.mid"
    write_midi(f, [("Melody", wide)])
    with pytest.raises(SongParseError, match="more than one voice"):
        load_song(f)


def test_two_octave_melody_is_still_accepted(tmp_path):
    steps = [0, 4, 7, 12, 16, 19, 24, 19, 16, 12]  # arpeggio over exactly 24 st
    notes = [Note(i * 0.5, 0.4, 48 + steps[i % 10]) for i in range(50)]
    f = tmp_path / "two_octaves.mid"
    write_midi(f, [("Melody", notes)])
    song = load_song(f)
    assert song.high - song.low == 24
