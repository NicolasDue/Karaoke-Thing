"""What a stretch of audio sounds like (singing, rapping, guitar...), by a trained classifier.

PANNs CNN14 (Kong et al., "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio
Pattern Recognition", 2020; https://github.com/qiuqiangkong/audioset_tagging_cnn, MIT License)
was trained on AudioSet's 527 sound classes. Run on the separated voice, it tells a voice from
an instrument that leaked into it, which pitch trackers cannot: a guitar has a pitch too. The
network below is CNN14's, cut down to inference; its weights load as plain tensors.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path.home() / ".cache" / "singfit" / "models" / "panns"
CHECKPOINT = "Cnn14_mAP=0.431.pth"
# The learned voice gate: which windows of a separated voice hold lyrics being sung
# (`sung_chance`). Made by bench/voice_gate.py from JamendoLyrics; a few kilobytes of numbers.
GATE = Path(__file__).with_name("voice_gate.json")
SAMPLE_RATE = 32000
WINDOW_S = 1.0  # each window is classified on its own...
STEP_S = 0.5  # ...every this many seconds
VOICE = ("Speech", "Singing", "Male singing", "Female singing", "Rapping", "Humming", "Choir")
INSTRUMENT = (
    "Guitar",
    "Electric guitar",
    "Acoustic guitar",
    "Bass guitar",
    "Piano",
    "Keyboard (musical)",
    "Synthesizer",
    "Violin, fiddle",
    "Saxophone",
    "Trumpet",
    "Flute",
    "Organ",
    "Harmonica",
)

_cache: dict[str, object] = {}


def labels(model_dir: Path | None = None) -> list[str]:
    with open(
        (model_dir or MODEL_DIR) / "class_labels_indices.csv", newline="", encoding="utf-8"
    ) as f:
        return [row["display_name"] for row in csv.DictReader(f)]


def _network():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, (3, 3), padding=(1, 1), bias=False)
            self.conv2 = nn.Conv2d(cout, cout, (3, 3), padding=(1, 1), bias=False)
            self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

        def forward(self, x, pool):
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            return F.avg_pool2d(x, kernel_size=pool)

    class Cnn14(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn0 = nn.BatchNorm2d(64)
            sizes = [1, 64, 128, 256, 512, 1024, 2048]
            for i in range(6):
                setattr(self, f"conv_block{i + 1}", ConvBlock(sizes[i], sizes[i + 1]))
            self.fc1 = nn.Linear(2048, 2048)
            self.fc_audioset = nn.Linear(2048, 527)

        def forward(self, logmel):  # (batch, frames, 64)
            x = logmel.unsqueeze(1).transpose(1, 3)
            x = self.bn0(x).transpose(1, 3)
            for i in range(6):
                x = getattr(self, f"conv_block{i + 1}")(x, (2, 2) if i < 5 else (1, 1))
            x = torch.mean(x, dim=3)
            x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
            x = F.relu(self.fc1(x))
            return torch.sigmoid(self.fc_audioset(x))

    return Cnn14()


def _load(model_dir: Path):
    import torch

    key = str(model_dir)
    if key not in _cache:
        state = torch.load(model_dir / CHECKPOINT, map_location="cpu", weights_only=True)["model"]
        model = _network()
        own = {k: v for k, v in state.items() if not k.startswith(("spectrogram_", "logmel_"))}
        model.load_state_dict(own, strict=True)
        _cache[key] = (model.eval(), state["logmel_extractor.melW"].float())
    return _cache[key]


def classify(
    mono: np.ndarray, sr: int, model_dir: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(window start times, (windows, 527) class probabilities), a window every STEP_S."""
    import librosa
    import torch

    model, mel_w = _load(model_dir or MODEL_DIR)
    if sr != SAMPLE_RATE:
        mono = librosa.resample(
            np.asarray(mono, dtype=np.float32), orig_sr=sr, target_sr=SAMPLE_RATE
        )
    audio = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
    spec = (
        torch.stft(
            audio,
            n_fft=1024,
            hop_length=320,
            win_length=1024,
            window=torch.hann_window(1024),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        ).abs()
        ** 2
    )  # (513, frames), 10 ms frames
    logmel = 10 * torch.log10(torch.clamp(spec.T @ mel_w, min=1e-10))  # (frames, 64)
    per = int(WINDOW_S * 100)
    step = int(STEP_S * 100)
    starts = list(range(0, max(1, logmel.shape[0] - per + 1), step))
    windows = torch.stack([logmel[s : s + per] for s in starts]) if starts else logmel[None]
    with torch.no_grad():
        probs = torch.cat([model(windows[i : i + 64]) for i in range(0, len(windows), 64)])
    return np.array(starts) * 0.01, probs.numpy()


def voice_share(probs: np.ndarray, names: list[str]) -> np.ndarray:
    """Per window: how much of what is heard is a voice rather than an instrument, 0..1.

    The hand-made measure, kept for comparison and for when the learned gate's file is missing.
    """
    v = probs[:, [names.index(n) for n in VOICE]].max(axis=1)
    i = probs[:, [names.index(n) for n in INSTRUMENT]].max(axis=1)
    return v / np.maximum(v + i, 1e-9)


def window_levels(mono: np.ndarray, sr: int, starts: np.ndarray) -> np.ndarray:
    """Each window's loudness, in dB below the track's loud level (its 95th percentile)."""
    n = int(WINDOW_S * sr)
    db = np.array(
        [
            10
            * np.log10(
                np.mean(np.square(mono[int(s * sr) : int(s * sr) + n], dtype=np.float64)) + 1e-12
            )
            for s in starts
        ]
    )
    return np.clip(db - np.percentile(db, 95), -60.0, 10.0) if len(db) else db


def gate_features(probs: np.ndarray, level: np.ndarray) -> np.ndarray:
    """What the learned gate reads per window: each class's log probability, then the level."""
    return np.column_stack([np.log(np.clip(probs, 1e-4, 1.0)), level / 10.0])


def load_gate(path: Path | None = None) -> dict | None:
    """The learned gate (bench/voice_gate.py) as arrays; None when its file is missing."""
    path = path or GATE
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: np.asarray(raw[k], dtype=float) for k in ("mean", "scale", "coef")} | {
        "intercept": float(raw["intercept"])
    }


def sung_chance(probs: np.ndarray, level: np.ndarray, gate: dict) -> np.ndarray:
    """Per window, the learned gate's chance that lyrics are being sung, 0..1."""
    z = ((gate_features(probs, level) - gate["mean"]) / gate["scale"]) @ gate["coef"]
    return 1.0 / (1.0 + np.exp(-(z + gate["intercept"])))
