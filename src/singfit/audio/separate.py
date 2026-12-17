"""Split a recorded song into lead vocal and instrumental (needs the 'separate' extra)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from ..errors import AudioLoadError, SingfitError

MODEL = "htdemucs"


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


def separate_vocals(path: str | Path) -> tuple[np.ndarray, np.ndarray, int]:
    """(vocals, instrumental, sample rate); both float32 arrays of shape (2, samples)."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as e:
        raise SingfitError(
            "vocal separation needs extra packages: run `uv sync --extra separate`"
        ) from e

    model = get_model(MODEL)
    model.eval()
    mix = load_stereo(path, model.samplerate)
    wav = torch.from_numpy(mix)
    # Demucs expects the normalisation it was trained with.
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with torch.no_grad():
        try:
            out = apply_model(model, ((wav - mean) / std)[None], device=device, split=True)
        except RuntimeError:
            if device == "cpu":
                raise
            out = apply_model(model, ((wav - mean) / std)[None], device="cpu", split=True)
    stems = (out[0].cpu() * std + mean).numpy()
    vocals = stems[model.sources.index("vocals")].astype(np.float32)
    return vocals, (mix - vocals).astype(np.float32), int(model.samplerate)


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
