"""SOME: notes (start, length, pitch) read from a singing voice by a trained network.

SOME, the "Singing-Oriented MIDI Extractor" by OpenVPI (https://github.com/openvpi/SOME, MIT
License), learned where notes start and end and what pitch they have from annotated singing,
which the hand-made note segmentation after pYIN tries to do with rules. The network and the
decoding below are SOME's (modules/model, modules/conform, modules/attention, modules/conv,
utils/infer_utils), cut down to inference. Its weights are loaded as plain tensors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..songs.model import Note

MODEL_DIR = Path.home() / ".cache" / "singfit" / "models" / "some" / "0119_continuous256_5spk"
CHECKPOINT = "model_ckpt_steps_100000_simplified.ckpt"
SAMPLE_RATE = 44100
HOP = 512
CHUNK_S = 25.0  # the network attends over a whole chunk: longer ones are cut at a quiet point
SILENT_DB = 40.0  # quieter than this below the loudest frame is a place to cut

_cache: dict[str, object] = {}


def _network(cfg: dict):
    import torch
    import torch.nn.functional as F
    from einops import rearrange
    from torch import nn

    class GLU(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            out, gate = x.chunk(2, dim=self.dim)
            return out * gate.sigmoid()

    class Attention(nn.Module):
        def __init__(self, dim, heads=4, dim_head=32):
            super().__init__()
            self.heads = heads
            hidden = dim_head * heads
            self.to_q = nn.Linear(dim, hidden, bias=False)
            self.to_kv = nn.Linear(dim, hidden * 2, bias=False)
            self.to_out = nn.Sequential(nn.Linear(hidden, dim))

        def forward(self, q):
            k, v = self.to_kv(q).chunk(2, dim=2)
            q = self.to_q(q)
            q, k, v = (rearrange(t, "b t (h c) -> b h t c", h=self.heads) for t in (q, k, v))
            out = F.scaled_dot_product_attention(q, k, v)
            return self.to_out(rearrange(out, "b h t c -> b t (h c)"))

    class ConformConv(nn.Module):
        def __init__(self, channels, kernel_size=31):
            super().__init__()
            self.act2 = nn.SiLU()
            self.act1 = GLU(1)
            self.pointwise_conv1 = nn.Conv1d(channels, 2 * channels, 1)
            pad = (kernel_size - 1) // 2
            self.depthwise_conv = nn.Conv1d(
                channels, channels, kernel_size, padding=pad, groups=channels
            )
            self.norm = nn.BatchNorm1d(channels)
            self.pointwise_conv2 = nn.Conv1d(channels, channels, 1)
            self.drop = nn.Identity()

        def forward(self, x):
            x = self.act1(self.pointwise_conv1(x.transpose(1, 2)))
            x = self.act2(self.norm(self.depthwise_conv(x)))
            return self.drop(self.pointwise_conv2(x)).transpose(1, 2)

    class FFN(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.ln1 = nn.Linear(dim, dim * 4)
            self.ln2 = nn.Linear(dim * 4, dim)
            self.drop1, self.drop2, self.act = nn.Identity(), nn.Identity(), nn.SiLU()

        def forward(self, x):
            return self.drop2(self.ln2(self.drop1(self.act(self.ln1(x)))))

    class ConformBlock(nn.Module):
        def __init__(self, dim, kernel_size, heads, head_dim):
            super().__init__()
            self.ffn1, self.ffn2 = FFN(dim), FFN(dim)
            self.att = Attention(dim, heads=heads, dim_head=head_dim)
            self.attdrop = nn.Identity()
            self.conv = ConformConv(dim, kernel_size)
            self.norm1, self.norm2, self.norm3 = (
                nn.LayerNorm(dim),
                nn.LayerNorm(dim),
                nn.LayerNorm(dim),
            )
            self.norm4, self.norm5 = nn.LayerNorm(dim), nn.LayerNorm(dim)

        def forward(self, x):
            x = self.ffn1(self.norm1(x)) * 0.5 + x
            x = self.attdrop(self.att(self.norm2(x))) + x
            x = self.conv(self.norm3(x)) + x
            x = self.ffn2(self.norm4(x)) * 0.5 + x
            return self.norm5(x)

    class Gcf(nn.Module):
        def __init__(self, dim, kernel_size, heads, head_dim):
            super().__init__()
            self.att1 = ConformBlock(dim, kernel_size, heads, head_dim)
            self.att2 = ConformBlock(dim, kernel_size, heads, head_dim)
            self.glu1 = nn.Sequential(nn.Linear(dim, dim * 2), GLU(2))
            self.glu2 = nn.Sequential(nn.Linear(dim, dim * 2), GLU(2))

        def forward(self, midi, bound):
            midi, bound = self.att1(midi), self.att2(bound)
            return midi + self.glu2(bound), bound + self.glu1(midi)

    class GmidiConform(nn.Module):
        def __init__(self, lay, dim, indim, outdim, kernel_size, heads, head_dim):
            super().__init__()
            self.inln, self.inln1 = nn.Linear(indim, dim), nn.Linear(indim, dim)
            self.outln, self.cutheard = nn.Linear(dim, outdim), nn.Linear(dim, 1)
            self.cf_lay = nn.ModuleList(
                [Gcf(dim, kernel_size, heads, head_dim) for _ in range(lay)]
            )
            self.att1 = ConformBlock(dim, kernel_size, heads, head_dim)
            self.att2 = ConformBlock(dim, kernel_size, heads, head_dim)

        def forward(self, x):
            x, x1 = self.inln(x), self.inln1(x)
            for layer in self.cf_lay:
                x, x1 = layer(x, x1)
            x, x1 = self.att1(x), self.att2(x1)
            return torch.sigmoid(self.outln(x)), torch.sigmoid(self.cutheard(x1)).squeeze(-1)

    class MidiConforms(nn.Module):  # the checkpoint's names: model.model.*
        def __init__(self):
            super().__init__()
            a = cfg["midi_extractor_args"]
            self.model = GmidiConform(
                a["lay"],
                a["dim"],
                cfg["units_dim"],
                cfg["midi_num_bins"],
                a["kernel_size"],
                a["attention_heads"],
                a["attention_heads_dim"],
            )

        def forward(self, x):
            return self.model(x)

    return MidiConforms()


def _load(model_dir: Path):
    import torch
    import yaml

    key = str(model_dir)
    if key not in _cache:
        if not (model_dir / CHECKPOINT).is_file():
            from ..errors import SingfitError

            raise SingfitError(f"the SOME model is not in {model_dir}")
        cfg = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))
        model = _network(cfg)
        state = torch.load(model_dir / CHECKPOINT, map_location="cpu", weights_only=True)
        state = {
            k[len("model.") :]: v for k, v in state["state_dict"].items() if k.startswith("model.")
        }
        model.load_state_dict(state, strict=True)
        _cache[key] = (model.eval(), cfg)
    return _cache[key]


def _mel(wave: np.ndarray, cfg: dict):
    import librosa
    import torch
    import torch.nn.functional as F

    win, hop = cfg["win_size"], cfg["hop_size"]
    basis = librosa.filters.mel(
        sr=cfg["audio_sample_rate"],
        n_fft=win,
        n_mels=cfg["units_dim"],
        fmin=cfg["fmin"],
        fmax=cfg["fmax"],
        htk=True,
    )
    audio = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)).unsqueeze(0)
    audio = F.pad(audio, (win // 2, (win + 1) // 2))
    spec = torch.stft(
        audio,
        n_fft=win,
        hop_length=hop,
        win_length=win,
        window=torch.hann_window(win),
        center=False,
        return_complex=True,
    ).abs()
    mel = torch.matmul(torch.from_numpy(basis).float(), spec)
    return torch.log(torch.clamp(mel, min=1e-5)).transpose(1, 2)  # (1, frames, bands)


def _decode(probs, bounds, cfg: dict) -> list[tuple[float, int, bool]]:
    """(pitch, frames, sung) per note, as SOME decodes its outputs."""
    import torch
    import torch.nn.functional as F

    # Note boundaries: a new note wherever the summed boundary probability passes a whole step.
    step = bounds.cumsum(dim=1).round().long()
    first = torch.full((bounds.shape[0], 1), -1, dtype=step.dtype)
    frame2item = (torch.diff(step, dim=1, prepend=first) > 0).long().cumsum(dim=1)
    # Pitch per frame: the probability-weighted mean near the strongest bin; rest if all are weak.
    vmin, vmax = cfg["midi_min"], cfg["midi_max"]
    bins = probs.shape[-1]
    interval = (vmax - vmin) / (bins - 1)
    width = int(3 * cfg["midi_prob_deviation"] / interval)
    idx = torch.arange(bins)[None, None, :]
    center = torch.argmax(probs, dim=-1, keepdim=True)
    near = (idx >= torch.clip(center - width, min=0)) & (
        idx < torch.clip(center + width + 1, max=bins)
    )
    weights = probs * near
    total = weights.sum(dim=2)
    values = (weights * (idx * interval + vmin)).sum(dim=2) / (total + (total == 0))
    sung = probs.max(dim=-1)[0] >= cfg["rest_threshold"]
    # Per note: its length, whether most of it is sung, and the mean pitch near its mode.
    space = int(frame2item.max()) + 1
    ones = torch.ones_like(frame2item)
    dur = frame2item.new_zeros(1, space).scatter_add(1, frame2item, ones)[:, 1:]
    sung_dur = frame2item.new_zeros(1, space).scatter_add(1, frame2item, sung.long())[:, 1:]
    mask = sung_dur / dur.clamp(min=1) >= 0.5
    quant = values.round().long().clamp(0, 127)
    hist = (
        frame2item.new_zeros(1, space * 128)
        .scatter_add(1, frame2item * 128 + quant, ones * sung)
        .unflatten(1, [space, 128])[:, 1:, :]
    )
    mode = hist.float().argmax(dim=2).to(values.dtype)
    mode_per_frame = torch.gather(F.pad(mode, [1, 0]), 1, frame2item)
    close = sung & (values >= mode_per_frame - 0.5) & (values <= mode_per_frame + 0.5)
    close_dur = frame2item.new_zeros(1, space).scatter_add(1, frame2item, close.long())[:, 1:]
    pitch = values.new_zeros(1, space).scatter_add(1, frame2item, values * close)[:, 1:]
    pitch = pitch / (close_dur + (close_dur == 0))
    return [
        (float(p), int(d), bool(m))
        for p, d, m in zip(pitch[0].tolist(), dur[0].tolist(), mask[0].tolist(), strict=True)
    ]


def _chunks(wave: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """(start, end) samples: cut where the voice is quiet, none longer than CHUNK_S."""
    frame = int(0.02 * sr)
    n = max(1, len(wave) // frame)
    rms = np.sqrt(np.mean(np.square(wave[: n * frame].reshape(n, frame)), axis=1)) + 1e-9
    quiet = 20 * np.log10(rms / rms.max()) < -SILENT_DB
    limit = int(CHUNK_S / 0.02)
    cuts, start = [0], 0
    while n - start > limit:
        window = range(start + limit // 2, start + limit)
        silent = [i for i in window if quiet[i]]
        cut = silent[-1] if silent else min(window, key=lambda i: rms[i])
        cuts.append(cut)
        start = cut
    cuts.append(n)
    return [
        (a * frame, b * frame if b < n else len(wave)) for a, b in zip(cuts, cuts[1:], strict=False)
    ]


def transcribe(mono: np.ndarray, sr: int, model_dir: Path | None = None) -> list[Note]:
    """The sung notes of a voice recording (mono), on its own timeline."""
    import librosa
    import torch

    model, cfg = _load(model_dir or MODEL_DIR)
    if sr != cfg["audio_sample_rate"]:
        mono = librosa.resample(
            np.asarray(mono, dtype=np.float32), orig_sr=sr, target_sr=cfg["audio_sample_rate"]
        )
        sr = cfg["audio_sample_rate"]
    step = cfg["hop_size"] / sr
    notes: list[Note] = []
    with torch.no_grad():
        for a, b in _chunks(np.asarray(mono, dtype=np.float32), sr):
            units = _mel(mono[a:b], cfg)
            if units.shape[1] < 2:
                continue
            probs, bounds = model(units)
            at = a / sr
            for pitch, frames, sung in _decode(probs, bounds, cfg):
                if sung and frames > 0:
                    notes.append(Note(start_s=at, dur_s=frames * step, pitch=int(round(pitch))))
                at += frames * step
    return notes
