"""Turn a recorded song into karaoke material: its sung melody and its instrumental."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Config
from ..errors import SingfitError
from .library import (
    AUDIO_EXTENSIONS,
    INSTRUMENTAL_SUFFIX,
    LEAD_SUFFIX,
    VOCALS_SUFFIX,
    VOICES_SUFFIX,
)
from .midi import write_midi
from .model import Note

# The separated vocal is never clean: a guitar or synth leaks into it, quietly. A note this far
# below the loud level of the voice is taken for leakage and dropped.
QUIET_DB = 14.0
LOUD_PERCENTILE = 95.0
LEVEL_FRAME_S = 0.05
__all__ = ["AUDIO_EXTENSIONS", "INSTRUMENTAL_SUFFIX", "VOCALS_SUFFIX"]


@dataclass(frozen=True, slots=True)
class Extracted:
    melody: Path  # MIDI file with the sung melody, on the record's own timeline
    instrumental: Path  # the record without the lead vocal
    vocals: Path  # the isolated lead vocal
    notes: int
    sung_seconds: float
    low: int
    high: int
    lead_filled_s: float = 0.0  # passages where the lead model failed and all voices were used
    # Notes too soft to be trusted on their own: kept later only where lyrics are sung.
    soft: list[Note] = field(default_factory=list)


def instrumental_for(song_path: str | Path) -> Path | None:
    """The instrumental that `extract` wrote next to a melody file, if there is one."""
    p = Path(song_path)
    candidate = p.with_name(p.stem + INSTRUMENTAL_SUFFIX)
    return candidate if candidate.is_file() else None


def vocals_for(song_path: str | Path) -> Path | None:
    """The isolated vocal that `extract` wrote next to a melody file, if there is one."""
    p = Path(song_path)
    candidate = p.with_name(p.stem + VOCALS_SUFFIX)
    return candidate if candidate.is_file() else None


def drop_quiet_notes(notes: list[Note], mono, sr: int, quiet_db: float = QUIET_DB) -> list[Note]:
    """The notes whose level is within `quiet_db` of the voice's loud level."""
    import numpy as np

    frame = max(1, int(LEVEL_FRAME_S * sr))
    usable = len(mono) - len(mono) % frame
    if not notes or usable == 0:
        return notes
    rms = np.sqrt(np.mean(np.square(mono[:usable].reshape(-1, frame)), axis=1))
    floor = float(np.percentile(rms, LOUD_PERCENTILE)) * 10 ** (-quiet_db / 20)

    def level(n: Note) -> float:
        piece = mono[int(n.start_s * sr) : max(int(n.start_s * sr) + 1, int(n.end_s * sr))]
        return float(np.sqrt(np.mean(np.square(piece)))) if len(piece) else 0.0

    return [n for n in notes if level(n) >= floor]


def keep_one_voice(notes: list[Note], span_st: int) -> list[Note]:
    """The notes inside the `span_st`-semitone band that holds the most sung time.

    The separated vocal also carries backing voices, octave slips of the pitch tracker and
    leaking instruments, mostly well above or below the lead. One voice fits in the band.
    """
    if not notes:
        return notes
    pitches = sorted({n.pitch for n in notes})

    def sung(low: int) -> float:
        return sum(n.dur_s for n in notes if low <= n.pitch <= low + span_st)

    low = max(pitches, key=sung)
    return [n for n in notes if low <= n.pitch <= low + span_st]


HELD_GAP_S = 0.25  # a note this close after a kept one goes on with the same word...
HELD_MAX_S = 2.0  # ...up to this long after the word's span ends


def keep_worded_notes(
    notes: list[Note], spans: list[tuple[float, float]], max_dropped_share: float
) -> list[Note]:
    """The notes that sound while lyrics are sung (`spans`, from the timed lyrics).

    What the voice separation lets through between the lines (an instrument, a breath, a
    backing voice) has no words under it. If that would remove more than `max_dropped_share`
    of the sung time, the lyrics are taken to be incomplete or mistimed and nothing is removed.
    """
    ordered = sorted(notes, key=lambda n: n.start_s)
    inside = [any(n.start_s < end and n.end_s > start for start, end in spans) for n in ordered]
    # A word held or sung on past where the aligner ends it (a melisma, a long last word)
    # goes on in notes that follow without a break: they belong to that word.
    span_end = 0.0
    last_end = -1.0
    for i, n in enumerate(ordered):
        if inside[i]:
            span_end = max(end for start, end in spans if n.start_s < end and n.end_s > start)
        elif n.start_s - last_end <= HELD_GAP_S and n.start_s <= span_end + HELD_MAX_S:
            inside[i] = True
        if inside[i]:
            last_end = n.end_s
    kept = [n for n, keep in zip(ordered, inside, strict=True) if keep]
    total = sum(n.dur_s for n in notes)
    if not spans or total - sum(n.dur_s for n in kept) > max_dropped_share * total:
        return notes
    return kept


def read_melody(melody: str | Path) -> list[Note]:
    """The notes of a melody file written by `extract_song`."""
    import pretty_midi

    tracks = pretty_midi.PrettyMIDI(str(melody)).instruments
    return [
        Note(start_s=n.start, dur_s=n.end - n.start, pitch=n.pitch)
        for n in sorted(tracks[0].notes if tracks else [], key=lambda n: n.start)
    ]


WORD_LEAD_MIN_S = 0.08  # a note starting this much after its word, or more, starts late...
WORD_LEAD_MAX_S = 0.6  # ...up to this; further away it is not taken to be the word's note


def start_on_words(notes: list[Note], word_starts: list[float]) -> tuple[list[Note], int]:
    """Notes that start late, moved back to the start of their word; and how many were moved.

    A sung word is heard from its first sound, but its pitch can only be read once the voice
    is clearly voiced: after a breathy or soft start, or a consonant, the note is found up to
    half a second late. Where a word starts with no note sounding and a note begins shortly
    after, that note starts at the word (never before the previous note ends).
    """
    out = sorted(notes, key=lambda n: n.start_s)
    moved = 0
    for w in sorted(word_starts):
        i = next((k for k, n in enumerate(out) if n.end_s > w), None)
        if i is None:
            break
        late = out[i].start_s - w
        if not WORD_LEAD_MIN_S <= late <= WORD_LEAD_MAX_S:
            continue
        start = max(w, out[i - 1].end_s) if i else w
        if start < out[i].start_s:
            out[i] = Note(start_s=start, dur_s=out[i].end_s - start, pitch=out[i].pitch)
            moved += 1
    return out, moved


def refine_melody(
    melody: str | Path, lines: list, config: Config, soft: Sequence[Note] = ()
) -> tuple[int, int, int]:
    """Use the timed lyrics (lines of `align.Word`) to clean a melody written by `extract_song`.

    Soft notes (`melody_with_soft`) that sound while the words of a clearly heard line are
    sung are taken back. Notes with no lyrics under them are dropped, and notes that start
    late are moved back to the start of their word (clearly heard lines only).
    Returns (dropped, moved, soft notes taken back); the file is rewritten if anything changed.
    """
    from ..karaoke.align import UNSURE_SCORE, line_confidence, sung_spans

    notes = read_melody(melody)
    clear = [ln for ln in lines if ln and line_confidence(ln) >= UNSURE_SCORE]
    words = [(w.start_s - 0.1, w.end_s + 0.3) for ln in clear for w in ln]
    taken = [n for n in soft if any(n.start_s < b and n.end_s > a for a, b in words)]
    candidates = sorted(notes + taken, key=lambda n: n.start_s)
    kept = keep_worded_notes(candidates, sung_spans(lines), config.songs.max_dropped_share)
    if len(kept) < config.songs.min_notes:
        kept = candidates
    kept, moved = start_on_words(kept, [w.start_s for ln in clear for w in ln])
    taken_set = set(taken)
    back = sum(n in taken_set for n in kept)
    dropped = len(candidates) - len(kept)
    if dropped or moved or taken:
        write_midi(melody, [("Vocals", kept)])
    return dropped, moved, back


def melody_from_vocals(vocals, sr: int, config: Config) -> list[Note]:
    """Notes sung in an isolated vocal track of shape (2, samples) or (samples,)."""
    return melody_with_soft(vocals, sr, config)[0]


def note_model(config: Config) -> str:
    """The note extractor that will be used: "some" if chosen and installed, else "pyin"."""
    if config.songs.note_model == "some":
        from ..audio import some

        if (some.MODEL_DIR / some.CHECKPOINT).is_file():
            return "some"
    return "pyin"


def sung_notes(mono, sr: int, config: Config) -> list[Note]:
    """Every note sung in a voice recording (mono), by the extractor `note_model` picks.

    SOME was trained on annotated singing to find where notes start and end; pYIN tracks
    the pitch, and `segment_notes` cuts it into notes by rules.
    """
    if note_model(config) == "some":
        from ..audio import some

        return some.transcribe(mono, sr)
    import librosa

    from ..audio.segment import analyze_audio

    target = config.pitch_tracking.sample_rate
    if sr != target:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target)
    analysis = analyze_audio(mono, target, config=config, keep_audio=False)
    return [
        Note(start_s=n.start_s, dur_s=n.end_s - n.start_s, pitch=int(round(n.pitch)))
        for n in analysis.notes
    ]


@dataclass(frozen=True)
class VoiceTrack:
    """What the sound classifier (`audio.sounds`) hears in a voice track, every half second."""

    times: np.ndarray  # window centres, seconds
    share: np.ndarray  # voice classes over instrument classes, 0..1 (`sounds.voice_share`)
    sung: np.ndarray | None  # chance lyrics are sung, 0..1 (`sounds.sung_chance`); None
    # without the learned gate's file

    def mean(self, values: np.ndarray, start: float, end: float) -> float:
        ts = np.linspace(start, end, max(2, int((end - start) / 0.1)))
        return float(np.interp(ts, self.times, values).mean())

    def passes(self, start: float, end: float, min_share: float, min_sung: float) -> bool:
        """Heard as a voice between two times: share and chance on average at least these."""
        if min_share > 0 and self.mean(self.share, start, end) < min_share:
            return False
        return min_sung <= 0 or self.sung is None or self.mean(self.sung, start, end) >= min_sung


def voice_track(mono, sr: int) -> VoiceTrack | None:
    """The sound classifier's view of a voice track; None without the classifier's model."""
    from ..audio import sounds

    if not (sounds.MODEL_DIR / sounds.CHECKPOINT).is_file():
        return None
    mono = np.asarray(mono, dtype=np.float32)
    starts, probs = sounds.classify(mono, sr)
    gate = sounds.load_gate()
    sung = None
    if gate is not None:
        sung = sounds.sung_chance(probs, sounds.window_levels(mono, sr, starts), gate)
    times = starts + sounds.WINDOW_S / 2
    return VoiceTrack(times, sounds.voice_share(probs, sounds.labels()), sung)


def drop_instrument_notes(
    notes: list[Note],
    mono,
    sr: int,
    min_share: float,
    min_sung: float = 0.0,
    track: VoiceTrack | None = None,
) -> list[Note]:
    """The notes where a voice, not an instrument leaking into the voice track, is heard.

    A separated voice track still carries bits of instruments (a guitar solo with a voice-like
    tone, say), and a pitch tracker hears a pitch in them as in a voice. A sound classifier
    trained on AudioSet tells them apart, in two ways (`VoiceTrack`): whether lyrics are being
    sung there at all (`min_sung`, the learned gate: catches solos and instrumental breaks),
    and whether an instrument is heard far more than any voice (`min_share`: catches a loud
    instrument over a voice the classifier cannot hear, whose pitch the tracker follows).
    A note goes when its span fails either. Without the classifier's model, all are kept.
    `track` is the classifier's view of `mono` when already worked out.
    """
    if (min_share <= 0 and min_sung <= 0) or not notes:
        return notes
    if track is None:
        track = voice_track(mono, sr)
    if track is None:
        return notes
    return [n for n in notes if track.passes(n.start_s, n.end_s, min_share, min_sung)]


def melody_with_soft(
    vocals, sr: int, config: Config, lead=None, voices=None
) -> tuple[list[Note], list[Note]]:
    """(notes, soft notes) sung in an isolated vocal track.

    Soft notes may not be the lead singing words: a leaking instrument, a breath, a backing
    voice where the lead was lost; or a line sung softly. Alone they cannot be told apart, so
    they are kept aside; `refine_melody` takes back those that sound while words are clearly
    sung. The learned note filter (`sung`) picks them, given the lead stem as the lead model
    gave it (`lead`) and all voices (`voices`), each of shape (2, samples) at `sr` like
    `vocals`; without them, or without the filter, the quiet notes are (`drop_quiet_notes`).
    Both lists hold only notes inside the band of the lead voice (`keep_one_voice`).
    """
    import librosa

    from .sung import load_filter, note_features, sung_chances

    def as_mono(x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x.mean(axis=0) if x.ndim == 2 else x

    mono = as_mono(vocals)
    songs = config.songs
    track = voice_track(mono, sr)
    notes = drop_instrument_notes(
        sung_notes(mono, sr, config),
        mono,
        sr,
        songs.min_voice_share,
        songs.min_sung_chance,
        track=track,
    )
    model = load_filter() if songs.note_filter else None
    if model is not None and track is not None and track.sung is not None and notes:
        lead_mono = as_mono(lead) if lead is not None else mono
        voices_mono = as_mono(voices) if voices is not None else mono
        chances = sung_chances(note_features(notes, track, mono, lead_mono, voices_mono, sr), model)
        loud = [n for n, c in zip(notes, chances, strict=True) if c >= model["keep"]]
    else:
        target = config.pitch_tracking.sample_rate
        resampled = mono if sr == target else librosa.resample(mono, orig_sr=sr, target_sr=target)
        loud = drop_quiet_notes(notes, resampled, target)
    kept = keep_one_voice(loud, songs.max_span_st)
    if not kept:
        return kept, []
    low, high = min(n.pitch for n in kept), max(n.pitch for n in kept)
    loud_set = set(loud)
    soft = [n for n in notes if n not in loud_set and low <= n.pitch <= high]
    return kept, soft


def extract_song(path: str | Path, out_dir: str | Path, config: Config | None = None) -> Extracted:
    """Separate the voices of an audio file; write `<name>.mid`, the instrumental and the stems.

    The separation (slow) is stored: the lead as the model gave it, all voices, and the
    instrumental. Everything after it is worked out again from those on every run: the lead
    with lost passages filled in from all voices (`fill_lead`, written as the vocals file
    that lyrics are aligned to), and its notes.
    """
    from ..audio.separate import (
        SAMPLE_RATE,
        fill_lead,
        load_stereo,
        separate_vocals,
        write_compressed,
    )

    config = config or Config()
    src = Path(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    melody = out / f"{src.stem}.mid"
    backing = out / f"{src.stem}{INSTRUMENTAL_SUFFIX}"
    voice = out / f"{src.stem}{VOCALS_SUFFIX}"
    every = out / f"{src.stem}{VOICES_SUFFIX}"
    raw_lead = out / f"{src.stem}{LEAD_SUFFIX}"
    stems = (backing, every, raw_lead)
    if all(p.is_file() and p.stat().st_mtime >= src.stat().st_mtime for p in stems):
        sr = SAMPLE_RATE
        lead, voices = load_stereo(raw_lead, sr), load_stereo(every, sr)
    else:
        lead, voices, instrumental, sr = separate_vocals(src)
        write_compressed(backing, instrumental, sr)
        write_compressed(every, voices, sr)
        write_compressed(raw_lead, lead, sr)
    vocals, filled = fill_lead(lead, voices, sr)
    write_compressed(voice, vocals, sr)
    notes, soft = melody_with_soft(vocals, sr, config, lead=lead, voices=voices)
    if config.songs.retune:
        from .retune import retune_notes

        mono = vocals.mean(axis=0)
        (notes, _), (soft, _) = retune_notes(notes, mono, sr), retune_notes(soft, mono, sr)
    if len(notes) < config.songs.min_notes:
        raise SingfitError(f"{src.name}: no sung melody found in the separated vocal")
    write_midi(melody, [("Vocals", notes)])
    return Extracted(
        melody=melody,
        instrumental=backing,
        vocals=voice,
        notes=len(notes),
        sung_seconds=sum(n.dur_s for n in notes),
        low=min(n.pitch for n in notes),
        high=max(n.pitch for n in notes),
        lead_filled_s=filled,
        soft=soft,
    )
