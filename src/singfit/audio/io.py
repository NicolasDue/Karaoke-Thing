"""Audio file input and output."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

from ..errors import AudioLoadError


def _librosa_load(path: Path, sr: int) -> np.ndarray:
    import librosa

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def load_audio(path: str | Path, sr: int) -> np.ndarray:
    """Load any audio file as mono float32 at `sr` Hz.

    Tries librosa (soundfile backend) first; falls back to decoding with ffmpeg.
    """
    p = Path(path)
    if not p.is_file():
        raise AudioLoadError(f"audio file not found: {p}")
    try:
        y = _librosa_load(p, sr)
    except Exception as first:  # noqa: BLE001 - many backend-specific errors
        y = _ffmpeg_load(p, sr, first)
    if y.size == 0:
        raise AudioLoadError(f"{p.name}: audio is empty")
    return y


def _ffmpeg_load(p: Path, sr: int, first: Exception) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioLoadError(f"{p.name}: cannot decode ({first}); install ffmpeg for more formats")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "decoded.wav"
        cmd = [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(p),
            "-ac",
            "1",
            "-ar",
            str(sr),
            str(wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not wav.exists():
            msg = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else str(first)
            raise AudioLoadError(f"{p.name}: cannot decode audio ({msg})")
        try:
            return _librosa_load(wav, sr)
        except Exception as e:  # noqa: BLE001
            raise AudioLoadError(f"{p.name}: cannot decode audio ({e})") from e


def write_wav(path: str | Path, audio: np.ndarray, sr: int) -> None:
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sr, subtype="PCM_16")
