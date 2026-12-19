"""Make one song ready for karaoke from whatever was given for it (see `library`).

    recording            -> the lead voice and the instrumental; the melody heard in the voice;
                            the lyrics heard in the voice (Whisper), every word timed
    + lyrics (.txt)      -> a time for every word, found in the voice
    + timed lyrics (.lrc)-> per word: used as they are; per line: each line is looked for near
                            its own time, if the times fit where the lines are heard
    + melody (.mid)      -> its phrases replace the heard ones where the two agree
    melody, no recording -> the melody as given, with the timed lyrics if there are any

Nothing in the source folder is changed; everything made goes to the generated folder, with
a record of what it was made from.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Config
from ..errors import SingfitError
from .library import HEARD_LYRICS_SUFFIX, Given, made_paths, read_record, timing_of, write_record
from .midi import write_midi
from .model import Note, ParseOptions

RECORD_VERSION = 8  # raise when prepare changes in a way that old results should be redone
# A MIDI track with no name can only be the vocal if it is a tune of some length.
MIN_TRACK_NOTES = 30
MIN_TRACK_CLASSES = 5
# Given line times fit when this share of the clearly heard lines is near them.
HINTS_FIT_SHARE = 0.6


@dataclass(slots=True)
class Outcome:
    name: str
    status: str  # "made" | "current" | "skipped"
    notes: int = 0
    lines: int = 0
    remarks: list[str] = field(default_factory=list)


def is_current(given: Given, generated: Path) -> bool:
    made = made_paths(generated, given.name)
    record = read_record(made.record)
    return (
        record.get("version") == RECORD_VERSION
        and record.get("given") == given.signature()
        and all((generated / f).is_file() for f in record.get("made", []))
    )


def _given_melodies(given: Given, config: Config) -> list[tuple[str, list[Note]]]:
    """The tracks of the given MIDI that may be the vocal, each as (what it is, notes).

    A track named as the vocal, or carrying the lyrics, is the only candidate. Otherwise every
    track that could be a tune is one, and the recording decides (see `prepare_song`).
    """
    import pretty_midi

    from .loader import load_song
    from .midi import skyline

    try:
        song = load_song(given.melody, ParseOptions(config=config.songs))
        if not any("most monophonic" in w for w in song.warnings):
            return [("its vocal track", list(song.notes))]
    except SingfitError:
        pass
    try:
        tracks = pretty_midi.PrettyMIDI(str(given.melody)).instruments
    except Exception as e:  # pretty_midi/mido raise many exception types
        raise SingfitError(f"{given.melody.name}: cannot read MIDI file ({e})") from e
    found = []
    for i, track in enumerate(tracks):
        if track.is_drum:
            continue
        notes = skyline([(n.start, n.end, n.pitch) for n in track.notes], 0.03)
        if (
            len(notes) >= MIN_TRACK_NOTES
            and len({n.pitch % 12 for n in notes}) >= MIN_TRACK_CLASSES
        ):
            found.append(
                (
                    f"track {i + 1}" + (f" ({track.name.strip()})" if track.name.strip() else ""),
                    notes,
                )
            )
    return found


def _time_lyrics(given: Given, vocals: Path, out: Path) -> tuple[list | None, str]:
    """Write the timed lyrics; return the timed words (None when not aligned) and what was done."""
    from ..audio.io import load_audio
    from ..karaoke.align import (
        HINT_SLACK_S,
        UNSURE_SCORE,
        align_words,
        line_confidence,
        read_lyrics,
        settle_on_hints,
        to_lrc,
    )
    from .repeats import place_repeats, retime_repeats

    timed = given.timed.read_text(encoding="utf-8-sig", errors="replace") if given.timed else ""
    if timing_of(timed) == "words":
        out.write_text(timed, encoding="utf-8")
        return None, "the given word-timed lyrics, as they are"
    source = given.timed if timing_of(timed) == "lines" else given.words or given.timed
    if source is None:
        return None, ""
    text = timed if source == given.timed else source.read_text("utf-8-sig", errors="replace")
    lines, hints = read_lyrics(text)
    if not lines:
        raise SingfitError(f"{source.name}: no lyrics found")
    voice = load_audio(vocals, 16000)

    # First without the given times: where the lines are heard shows whether the times fit.
    words = align_words(voice, 16000, lines, None)
    done = f"{source.name}, every word timed in the voice"
    if hints is not None:
        apart = [
            w[0].start_s - hint
            for w, hint in zip(words, hints, strict=True)
            if line_confidence(w) >= UNSURE_SCORE
        ]
        shift = float(np.median(apart)) if apart else 0.0
        fitting = sum(abs(d - shift) <= HINT_SLACK_S for d in apart)
        if not apart or fitting >= HINTS_FIT_SHARE * len(apart):
            # The times fit (a different release may be shifted as a whole): each line is
            # now looked for near its own time, which holds the unclear ones in place.
            moved = [h + shift for h in hints]
            words = settle_on_hints(align_words(voice, 16000, lines, moved), moved)
            done += (
                f", each line near its given time (the times moved {shift:+.1f} s); "
                "lines not heard clearly, or heard over a second away, are put at their given times"
            )
        else:
            done += "; its line times did not fit this recording and were not used"
    words, retimed = retime_repeats(words)
    if retimed:
        done += f"; {retimed} repeated lines timed like their other repeats"
    words, placed = place_repeats(words)
    if placed:
        done += f"; {placed} repeated lines moved to where their section puts them"
    out.write_text(to_lrc(words), encoding="utf-8")
    return words, done


def _transcribe_lyrics(vocals: Path, out: Path, text_out: Path) -> tuple[list | None, str]:
    """Lyrics heard in the voice, for a song given without them: Whisper's words made into
    lines, each word then timed by forced alignment as given lyrics are, the lines split where
    the singer rests. Writes the timed lyrics, and the plain lines (`text_out`) to correct and
    give back as the song's lyrics. Returns the timed words (None when none were heard) and
    what was done."""
    from ..audio.io import load_audio
    from ..karaoke import transcribe
    from ..karaoke.align import align_words, settle_on_hints, to_lrc
    from .repeats import place_repeats, retime_repeats

    voice = load_audio(vocals, 16000)
    lines, starts = transcribe.heard_lines(transcribe.hear(voice), _heard_in(vocals))
    if not lines:
        return None, "no words heard in the voice"
    words = settle_on_hints(align_words(voice, 16000, lines, starts), starts)
    words = transcribe.split_at_rests(words)
    words, _ = retime_repeats(words)
    words, _ = place_repeats(words)
    out.write_text(to_lrc(words), encoding="utf-8")
    text_out.write_text("\n".join(" ".join(w.text for w in ws) for ws in words) + "\n", "utf-8")
    return words, "heard in the voice (Whisper, no lyrics given), every word timed in the voice"


HEARD_DB = 25.0  # the voice counts as heard within this of its loud level


def _heard_in(vocals: Path, min_sung: float = 0.0, min_share: float = 0.0):
    """A test of whether the voice in `vocals` sounds between two times (seconds).

    Loud enough, and heard as lyrics being sung (the learned gate, `min_sung`), the test that
    keeps notes copied from repeats out of solos and breaks. Without the learned gate's file,
    heard as a voice rather than an instrument (`min_share`) instead. Not both: a line rapped
    under a loud guitar is sung, and its notes may come from its repeats where the guitar's
    were dropped.
    """
    from ..audio.io import load_audio
    from ..audio.sounds import SAMPLE_RATE as CLASSIFIER_RATE
    from .from_audio import voice_track

    sr, frame = 16000, 800  # 50 ms frames
    mono = load_audio(vocals, sr)
    usable = len(mono) - len(mono) % frame
    rms = np.sqrt(np.mean(np.square(mono[:usable].reshape(-1, frame)), axis=1))
    floor = float(np.percentile(rms, 95)) * 10 ** (-HEARD_DB / 20) if len(rms) else 0.0

    track = None
    if min_sung > 0 or min_share > 0:
        track = voice_track(load_audio(vocals, CLASSIFIER_RATE), CLASSIFIER_RATE)
    share = min_share if track is not None and track.sung is None else 0.0

    def heard(start: float, end: float) -> bool:
        piece = rms[
            int(start * sr / frame) : max(int(start * sr / frame) + 1, int(end * sr / frame))
        ]
        loud = bool(len(piece)) and float(np.sqrt(np.mean(np.square(piece)))) >= floor
        return loud and (track is None or track.passes(start, end, share, min_sung))

    return heard


def prepare_song(given: Given, generated: Path, config: Config) -> Outcome:
    """Make (again) everything for one song. Raises SingfitError when it cannot be done."""
    from ..karaoke.align import UNSURE_SCORE, line_confidence
    from .from_audio import extract_song, note_model, read_melody, refine_melody
    from .match import fit_melody
    from .repeats import fill_from_repeats

    generated.mkdir(parents=True, exist_ok=True)
    made = made_paths(generated, given.name)
    out = Outcome(given.name, "made")
    record = {"version": RECORD_VERSION, "given": given.signature(), "made": []}

    if given.audio is None:
        if given.melody is None:
            out.status = "skipped"
            out.remarks.append("lyrics only: add the recording or a MIDI of the melody")
            return out
        shutil.copyfile(given.melody, made.melody)
        record["melody"] = "the given MIDI, as it is"
        record["made"].append(made.melody.name)
        if given.timed:
            shutil.copyfile(given.timed, made.lyrics)
            record["lyrics"] = "the given timed lyrics, as they are"
            record["made"].append(made.lyrics.name)
        elif given.words:
            out.remarks.append("plain lyrics cannot be timed without the recording; left out")
        out.remarks.append("no recording: the karaoke plays a guide tone, not the music")
        write_record(made.record, record)
        return out

    got = extract_song(given.audio, generated, config)
    finder = {"some": "by the trained note extractor", "pyin": "by pitch tracking"}
    record["melody"] = f"heard in the recording's lead voice ({finder[note_model(config)]})"
    record["made"] += [made.melody.name, made.vocals.name, made.voices.name, made.lead.name]
    record["made"].append(made.instrumental.name)
    if got.lead_filled_s:
        out.remarks.append(
            f"lead singer not told apart for {got.lead_filled_s:.0f} s; all voices used there"
        )

    from ..karaoke import transcribe

    heard_text = generated / f"{given.name}{HEARD_LYRICS_SUFFIX}"
    words, done = None, ""
    if given.words or given.timed:
        words, done = _time_lyrics(given, made.vocals, made.lyrics)
    elif config.songs.transcribe and transcribe.available():
        words, done = _transcribe_lyrics(made.vocals, made.lyrics, heard_text)
        if words is not None:
            record["made"].append(heard_text.name)
            out.remarks.append(
                f"lyrics heard in the recording, no lyrics given: they may have mistakes; "
                f"correct {heard_text.name} and put it in the source folder as {given.name}.txt"
            )
    elif config.songs.transcribe:
        out.remarks.append(
            "no lyrics given, and Whisper is not installed to hear them "
            "(`uv sync --extra ml` and its weights)"
        )
    if heard_text.is_file() and heard_text.name not in record["made"]:
        heard_text.unlink()  # from before lyrics were given
    if words is not None or given.words or given.timed:
        record["lyrics"] = done
        if made.lyrics.is_file():
            record["made"].append(made.lyrics.name)
        if words is not None:
            out.lines = len(words)
            unsure = sum(line_confidence(line) < UNSURE_SCORE for line in words)
            if unsure:
                out.remarks.append(f"{unsure} of {len(words)} lyric lines not heard clearly")
            dropped, moved, back = refine_melody(made.melody, words, config, got.soft)
            if back:
                record["melody"] += f"; {back} soft notes kept where words are sung"
            if dropped:
                record["melody"] += f"; {dropped} notes with no lyrics under them removed"
            if moved:
                record["melody"] += f"; {moved} late notes moved to the start of their word"
            filled, added = fill_from_repeats(
                read_melody(made.melody),
                words,
                _heard_in(made.vocals, config.songs.min_sung_chance, config.songs.min_voice_share),
            )
            if added:
                write_midi(made.melody, [("Vocals", filled)])
                record["melody"] += f"; {added} notes filled in from other repeats of their line"
        if given.timed and "not used" in done:
            out.remarks.append(f"the line times of {given.timed.name} did not fit; not used")
    elif made.lyrics.is_file():
        made.lyrics.unlink()  # from lyrics that are no longer given

    if given.melody:
        heard = read_melody(made.melody)
        fits = [(fit_melody(notes, heard), what) for what, notes in _given_melodies(given, config)]
        usable = [(fit.overall, n, fit, what) for n, (fit, what) in enumerate(fits) if fit.usable]
        if usable:
            _, _, fit, what = max(usable)
            write_midi(made.melody, [("Vocals", list(fit.notes))])
            share = fit.used_s / max(fit.given_s, 1e-9)
            record["melody"] = (
                f"{what} of {given.melody.name} where it agrees with the recording "
                f"({fit.used_s:.0f} s, {share:.0%} of it; agreement {fit.overall:.0%}; moved "
                f"{fit.offset_s:+.1f} s and {fit.key_shift:+d} semitones), "
                "heard in the lead voice elsewhere"
            )
            out.remarks.append(
                f"{what} of {given.melody.name} matches the voice: "
                f"{fit.used_s:.0f} s of the melody taken from it"
            )
        else:
            best = max((fit.overall for fit, _ in fits), default=0.0)
            out.remarks.append(
                f"no track of {given.melody.name} follows the voice in this recording "
                f"(best agreement {best:.0%}); the heard melody is used"
            )

    out.notes = len(read_melody(made.melody))
    record["remarks"] = out.remarks
    write_record(made.record, record)
    _warm_karaoke(made.melody, made.vocals, config)
    return out


def _warm_karaoke(melody: Path, vocals: Path, config: Config) -> None:
    """Work out now what the karaoke measures the singer against in the original voice (its
    pitch line, syllables and loudness, 20-45 s a song), so the karaoke opens at once: it is
    cached under the notes the karaoke will load."""
    from ..karaoke.heard import original_targets
    from .loader import load_song

    try:
        original_targets(vocals, load_song(melody, ParseOptions(config=config.songs)).notes)
    except SingfitError:
        pass  # the karaoke reports it, and works it out there

