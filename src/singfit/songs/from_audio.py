"""Turn a recorded song into karaoke material: its sung melody and its instrumental."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from ..errors import SingfitError
from .midi import write_midi
from .model import Note

INSTRUMENTAL_SUFFIX = ".instrumental.m4a"
VOCALS_SUFFIX = ".vocals.m4a"  # kept for aligning lyrics; the karaoke does not play it
# The separated vocal is never clean: a guitar or synth leaks into it, quietly. A note this far
# below the loud level of the voice is taken for leakage and dropped.
QUIET_DB = 14.0
LOUD_PERCENTILE = 95.0
LEVEL_FRAME_S = 0.05
AUDIO_EXTENSIONS = (".flac", ".mp3", ".m4a", ".wav", ".ogg", ".opus", ".aac", ".aiff", ".wma")


@dataclass(frozen=True, slots=True)
class Extracted:
    melody: Path  # MIDI file with the sung melody, on the record's own timeline
    instrumental: Path  # the record without the lead vocal
    vocals: Path  # the isolated lead vocal
    notes: int
    sung_seconds: float
    low: int
    high: int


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


def melody_from_vocals(vocals, sr: int, config: Config) -> list[Note]:
    """Notes sung in an isolated vocal track of shape (2, samples) or (samples,)."""
    import librosa
    import numpy as np

    from ..audio.segment import analyze_audio

    mono = np.asarray(vocals, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=0)
    target = config.pitch_tracking.sample_rate
    if sr != target:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target)
    analysis = analyze_audio(mono, target, config=config, keep_audio=False)
    notes = [
        Note(start_s=n.start_s, dur_s=n.end_s - n.start_s, pitch=int(round(n.pitch)))
        for n in analysis.notes
    ]
    return keep_one_voice(drop_quiet_notes(notes, mono, target), config.songs.max_span_st)


def extract_song(path: str | Path, out_dir: str | Path, config: Config | None = None) -> Extracted:
    """Separate the lead vocal of an audio file; write `<name>.mid` and the instrumental."""
    from ..audio.separate import load_stereo, separate_vocals, write_compressed

    config = config or Config()
    src = Path(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    melody = out / f"{src.stem}.mid"
    backing = out / f"{src.stem}{INSTRUMENTAL_SUFFIX}"
    voice = out / f"{src.stem}{VOCALS_SUFFIX}"
    made = backing.is_file() and voice.is_file()
    if made and min(backing.stat().st_mtime, voice.stat().st_mtime) >= src.stat().st_mtime:
        # Already separated: only the notes are worked out again.
        sr = config.pitch_tracking.sample_rate
        notes = melody_from_vocals(load_stereo(voice, sr), sr, config)
        vocals = instrumental = None
    else:
        vocals, instrumental, sr = separate_vocals(src)
        notes = melody_from_vocals(vocals, sr, config)
    if len(notes) < config.songs.min_notes:
        raise SingfitError(f"{src.name}: no sung melody found in the separated vocal")
    write_midi(melody, [("Vocals", notes)])
    if vocals is not None:
        write_compressed(backing, instrumental, sr)
        write_compressed(voice, vocals, sr)
    return Extracted(
        melody=melody,
        instrumental=backing,
        vocals=voice,
        notes=len(notes),
        sung_seconds=sum(n.dur_s for n in notes),
        low=min(n.pitch for n in notes),
        high=max(n.pitch for n in notes),
    )
