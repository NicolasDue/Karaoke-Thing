"""RMVPE: the pitch of the singing voice, and whether a voice sings, frame by frame.

RMVPE (Wei et al., "RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music",
Interspeech 2023) is a network trained to follow the sung melody inside music, which is what
the hand-made filters after pYIN try to do (drop leaking instruments, keep soft singing).

The network below is RMVPE's as published in RVC (infer/rmvpe.py of
https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI, MIT License,
Copyright (c) 2023 liujing04), cut down to inference. The weights, `rmvpe.pt` from the same
project, are loaded as plain tensors (no pickled code runs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL = Path.home() / ".cache" / "singfit" / "models" / "rmvpe" / "rmvpe.pt"
SAMPLE_RATE = 16000
HOP = 160  # 10 ms frames
FRAME_S = HOP / SAMPLE_RATE
VOICED = 0.03  # a frame is voiced when its strongest pitch bin is above this
CHUNK = 2048  # frames run through the network at once (a multiple of 32)
CONTEXT = 128  # frames of context on each side of a chunk, discarded afterwards

_cache: dict[str, object] = {}


def _network():
    import torch
    from torch import nn

    class BiGRU(nn.Module):
        def __init__(self, input_features, hidden_features, num_layers):
            super().__init__()
            self.gru = nn.GRU(
                input_features,
                hidden_features,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
            )

        def forward(self, x):
            return self.gru(x)[0]

    class ConvBlockRes(nn.Module):
        def __init__(self, in_channels, out_channels, momentum=0.01):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
                nn.BatchNorm2d(out_channels, momentum=momentum),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
                nn.BatchNorm2d(out_channels, momentum=momentum),
                nn.ReLU(),
            )
            if in_channels != out_channels:
                self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))

        def forward(self, x):
            if not hasattr(self, "shortcut"):
                return self.conv(x) + x
            return self.conv(x) + self.shortcut(x)

    class ResEncoderBlock(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, n_blocks=1, momentum=0.01):
            super().__init__()
            self.conv = nn.ModuleList([ConvBlockRes(in_channels, out_channels, momentum)])
            for _ in range(n_blocks - 1):
                self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
            self.kernel_size = kernel_size
            if kernel_size is not None:
                self.pool = nn.AvgPool2d(kernel_size=kernel_size)

        def forward(self, x):
            for conv in self.conv:
                x = conv(x)
            if self.kernel_size is not None:
                return x, self.pool(x)
            return x

    class Encoder(nn.Module):
        def __init__(self, in_channels, in_size, n_encoders, kernel_size, n_blocks, out_channels):
            super().__init__()
            self.bn = nn.BatchNorm2d(in_channels, momentum=0.01)
            self.layers = nn.ModuleList()
            for _ in range(n_encoders):
                block = ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks)
                self.layers.append(block)
                in_channels, out_channels, in_size = out_channels, out_channels * 2, in_size // 2
            self.out_channel = out_channels

        def forward(self, x):
            skips = []
            x = self.bn(x)
            for layer in self.layers:
                t, x = layer(x)
                skips.append(t)
            return x, skips

    class Intermediate(nn.Module):
        def __init__(self, in_channels, out_channels, n_inters, n_blocks):
            super().__init__()
            first = ResEncoderBlock(in_channels, out_channels, None, n_blocks)
            self.layers = nn.ModuleList([first])
            for _ in range(n_inters - 1):
                self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks))

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    class ResDecoderBlock(nn.Module):
        def __init__(self, in_channels, out_channels, stride, n_blocks=1, momentum=0.01):
            super().__init__()
            out_padding = (0, 1) if stride == (1, 2) else (1, 1)
            self.conv1 = nn.Sequential(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    (3, 3),
                    stride,
                    (1, 1),
                    output_padding=out_padding,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels, momentum=momentum),
                nn.ReLU(),
            )
            self.conv2 = nn.ModuleList([ConvBlockRes(out_channels * 2, out_channels, momentum)])
            for _ in range(n_blocks - 1):
                self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

        def forward(self, x, skip):
            x = torch.cat((self.conv1(x), skip), dim=1)
            for conv in self.conv2:
                x = conv(x)
            return x

    class Decoder(nn.Module):
        def __init__(self, in_channels, n_decoders, stride, n_blocks):
            super().__init__()
            self.layers = nn.ModuleList()
            for _ in range(n_decoders):
                self.layers.append(ResDecoderBlock(in_channels, in_channels // 2, stride, n_blocks))
                in_channels //= 2

        def forward(self, x, skips):
            for i, layer in enumerate(self.layers):
                x = layer(x, skips[-1 - i])
            return x

    class DeepUnet(nn.Module):
        def __init__(self, kernel_size, n_blocks, en_de_layers=5, inter_layers=4):
            super().__init__()
            self.encoder = Encoder(1, 128, en_de_layers, kernel_size, n_blocks, 16)
            self.intermediate = Intermediate(
                self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
            )
            self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

        def forward(self, x):
            x, skips = self.encoder(x)
            return self.decoder(self.intermediate(x), skips)

    class E2E(nn.Module):
        def __init__(self, n_blocks, n_gru, kernel_size):
            super().__init__()
            self.unet = DeepUnet(kernel_size, n_blocks)
            self.cnn = nn.Conv2d(16, 3, (3, 3), padding=(1, 1))
            self.fc = nn.Sequential(
                BiGRU(3 * 128, 256, n_gru), nn.Linear(512, 360), nn.Dropout(0.25), nn.Sigmoid()
            )

        def forward(self, mel):
            mel = mel.transpose(-1, -2).unsqueeze(1)
            return self.fc(self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2))

    return E2E(4, 1, (2, 2))


def _load(model_path: Path):
    import torch

    key = str(model_path)
    if key not in _cache:
        if not model_path.is_file():
            from ..errors import SingfitError

            raise SingfitError(f"the RMVPE model is not at {model_path}")
        model = _network()
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        _cache[key] = model.eval().float()
    return _cache[key]


def _mel(mono: np.ndarray):
    """Log mel spectrogram as RMVPE was trained on it: 128 bands, 30 Hz–8 kHz, 10 ms hop."""
    import librosa
    import torch

    basis = librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True
    )
    audio = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32)).unsqueeze(0)
    spec = torch.stft(
        audio,
        n_fft=1024,
        hop_length=HOP,
        win_length=1024,
        window=torch.hann_window(1024),
        center=True,
        return_complex=True,
    ).abs()
    mel = torch.matmul(torch.from_numpy(basis).float(), spec)
    return torch.log(torch.clamp(mel, min=1e-5))  # (1, 128, frames)


def salience(mono: np.ndarray, sr: int, model_path: Path | None = None) -> np.ndarray:
    """(frames, 360) pitch salience every 10 ms: 20-cent bins from about 31 Hz up."""
    import librosa
    import torch

    if sr != SAMPLE_RATE:
        mono = np.asarray(mono, dtype=np.float32)
        mono = librosa.resample(mono, orig_sr=sr, target_sr=SAMPLE_RATE)
    model = _load(model_path or MODEL)
    mel = _mel(mono)
    frames = mel.shape[-1]
    out = np.zeros((frames, 360), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, frames, CHUNK):
            a, b = max(0, start - CONTEXT), min(frames, start + CHUNK + CONTEXT)
            piece = mel[..., a:b]
            pad = (-piece.shape[-1]) % 32
            if pad:
                piece = torch.nn.functional.pad(piece, (0, pad))
            hidden = model(piece)[0, : b - a].numpy()
            keep = slice(start - a, start - a + min(CHUNK, frames - start))
            out[start : start + CHUNK][: keep.stop - keep.start] = hidden[keep]
    return out


_CENTS = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))


def decode(sal: np.ndarray, threshold: float = VOICED) -> tuple[np.ndarray, np.ndarray]:
    """(f0 in Hz, 0 where unvoiced; confidence 0..1) per frame, from `salience`."""
    if not len(sal):
        return np.zeros(0), np.zeros(0)
    center = np.argmax(sal, axis=1) + 4
    padded = np.pad(sal, ((0, 0), (4, 4)))
    idx = center[:, None] + np.arange(-4, 5)[None, :]
    weights = np.take_along_axis(padded, idx, axis=1)
    cents = (weights * _CENTS[idx]).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
    confidence = sal.max(axis=1)
    f0 = np.where(confidence > threshold, 10 * 2 ** (cents / 1200), 0.0)
    return f0, confidence


def track(
    mono: np.ndarray, sr: int, model_path: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(f0 in Hz with 0 where no voice sings, confidence) every FRAME_S seconds."""
    return decode(salience(mono, sr, model_path))


class RmvpeTracker:
    """RMVPE as a `PitchTracker`: its 10 ms frames, voiced wherever it hears a voice sing."""

    def track(self, audio: np.ndarray, sr: int):
        from .pitch import PitchTrack

        f0, confidence = track(audio, sr)
        with np.errstate(divide="ignore", invalid="ignore"):
            midi = np.where(f0 > 0, 69 + 12 * np.log2(f0 / 440.0), np.nan)
        times = np.arange(len(f0)) * FRAME_S
        return PitchTrack(times=times, midi=midi, voiced_prob=confidence, hop_s=FRAME_S)
