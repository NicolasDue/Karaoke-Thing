"""Split a recorded song into lead vocal and instrumental (needs the 'separate' extra)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from ..errors import AudioLoadError, SingfitError

# Two models, run one after the other (both Mel-Band RoFormers, fetched once by audio-separator):
VOCAL_MODEL = "vocals_mel_band_roformer.ckpt"  # song -> every voice | everything else
# ...then every voice -> the lead singer | the backing voices
LEAD_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
MODEL_DIR = Path.home() / ".cache" / "audio-separator-models"
SAMPLE_RATE = 44100
# The lead model sometimes hands a passage to the backing voices: a line only a second singer
# or a doubled voice sings ("Gone away" answering the lead), or a chorus sung by a whole
# choir. Where the voices sing and the lead stays this far below them for this long, the
# voices are taken as the lead there. What they sing without words under it (an "ooh") is
# removed later by the lyrics (`keep_worded_notes`).
LEAD_GONE_DB = 10.0
LEAD_GONE_MIN_S = 1.0
LEVEL_FRAME_S = 0.5
VOICE_ACTIVE_DB = 20.0  # a frame within this of the voices' loud level has singing in it
LOUD_PERCENTILE = 95.0


def load_stereo(path: str | Path, sr: int) -> np.ndarray:
    """Any audio file as float32 stereo, shape (2, samples), at `sr` Hz. Decoded by ffmpeg."""
    p = Path(path)
    if not p.is_file():
        raise AudioLoadError(f"audio file not found: {p}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioLoadError("ffmpeg is needed to read song audio; install it first")
    cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(p)]
    cmd += ["-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["no audio"]
        raise AudioLoadError(f"{p.name}: cannot decode audio ({msg[0]})")
    return np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, 2).T.copy()


def _split(separator, model: str, source: Path, first: str) -> tuple[Path, Path]:
    """Run one model on a file: (the stem whose name has `first`, the other stem)."""
    separator.load_model(model_filename=model)
    made = [Path(separator.output_dir) / Path(f).name for f in separator.separate(str(source))]
    named = [f for f in made if f"({first})" in f.name.lower().replace(source.stem.lower(), "")]
    rest = [f for f in made if f not in named]
    if len(named) != 1 or len(rest) != 1:
        raise SingfitError(f"{model}: expected two stems, got {[f.name for f in made]}")
    return named[0], rest[0]


def lead_gone(lead: np.ndarray, voices: np.ndarray, sr: int) -> np.ndarray:
    """Per LEVEL_FRAME_S frame: True where the voices sing on but the lead stem went missing."""
    size = int(LEVEL_FRAME_S * sr)
    frames = min(lead.shape[-1], voices.shape[-1]) // size

    def level(x: np.ndarray) -> np.ndarray:
        mono = x.mean(axis=0) if x.ndim == 2 else x
        return np.sqrt(np.mean(np.square(mono[: frames * size].reshape(frames, size)), axis=1))

    out = np.zeros(frames, dtype=bool)
    if frames == 0:
        return out
    all_voices, lead_only = level(voices), level(lead)
    loud = float(np.percentile(all_voices, LOUD_PERCENTILE))
    if loud <= 0:
        return out
    singing = all_voices >= loud * 10 ** (-VOICE_ACTIVE_DB / 20)
    missing = singing & (lead_only < all_voices * 10 ** (-LEAD_GONE_DB / 20))
    # A passage: frames from one missing frame to another with no frame of sung lead between.
    start = last = None
    for i in range(frames + 1):
        present = i == frames or (singing[i] and not missing[i])
        if not present:
            if missing[i]:
                start, last = (i if start is None else start), i
            continue
        if start is not None and (last - start + 1) * LEVEL_FRAME_S >= LEAD_GONE_MIN_S:
            out[start : last + 1] = True
        start = last = None
    return out


def fill_lead(lead: np.ndarray, voices: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """The lead stem with the passages it lost taken from all voices; and their total seconds."""
    gone = lead_gone(lead, voices, sr)
    n = min(lead.shape[-1], voices.shape[-1])
    if not gone.any():
        return lead[..., :n], 0.0
    size = int(LEVEL_FRAME_S * sr)
    centres = (np.arange(len(gone)) + 0.5) * size
    weight = np.interp(np.arange(n), centres, gone.astype(np.float32)).astype(np.float32)
    mixed = lead[..., :n] * (1.0 - weight) + voices[..., :n] * weight
    return mixed.astype(np.float32), float(gone.sum() * LEVEL_FRAME_S)


def separate_vocals(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(lead vocal, all voices, instrumental, sample rate), as the two models give them.

    All are float32 arrays of shape (2, samples). The instrumental has no voices at all, the
    lead no backing voices. Passages the lead model lost are filled in later (`fill_lead`).
    """
    try:
        from audio_separator.separator import Separator
    except ImportError as e:
        raise SingfitError(
            "vocal separation needs extra packages: run `uv sync --extra separate`"
        ) from e

    src = Path(path)
    if not src.is_file():
        raise AudioLoadError(f"audio file not found: {src}")
    with tempfile.TemporaryDirectory() as tmp:
        separator = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(MODEL_DIR),
            output_dir=tmp,
            output_format="FLAC",
            sample_rate=SAMPLE_RATE,
        )
        try:
            voices, backing_track = _split(separator, VOCAL_MODEL, src, "vocals")
            # The copy keeps the stem's name free of brackets, which mark the stems.
            every_voice = Path(tmp) / "voices.flac"
            voices.rename(every_voice)
            lead, _ = _split(separator, LEAD_MODEL, every_voice, "vocals")
        except (RuntimeError, OSError) as e:
            raise SingfitError(f"{src.name}: separating the voice failed ({e})") from e
        voices_audio = load_stereo(every_voice, SAMPLE_RATE)
        lead_audio = load_stereo(lead, SAMPLE_RATE)
        instrumental = load_stereo(backing_track, SAMPLE_RATE)
    n = min(lead_audio.shape[1], voices_audio.shape[1], instrumental.shape[1])
    return lead_audio[:, :n], voices_audio[:, :n], instrumental[:, :n], SAMPLE_RATE


def write_compressed(path: str | Path, audio: np.ndarray, sr: int) -> None:
    """Write (2, samples) audio as AAC in an .m4a file (small, and browsers play it)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioLoadError("ffmpeg is needed to write audio; install it first")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        sf.write(str(wav), np.clip(audio.T, -1.0, 1.0), sr, subtype="PCM_16")
        cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(wav)]
        cmd += ["-c:a", "aac", "-b:a", "192k", str(path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AudioLoadError(f"cannot write {Path(path).name}: {proc.stderr.strip()[-200:]}")
