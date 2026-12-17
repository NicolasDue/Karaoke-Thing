"""Pitch tracking: audio -> frame-wise MIDI pitch with voicing."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.signal import butter, sosfilt

from ..config import PitchTrackingConfig
from ..units import hz_to_midi, midi_to_hz, note_to_midi


@dataclass(frozen=True, slots=True)
class PitchTrack:
    times: np.ndarray  # (N,) seconds, frame centres
    midi: np.ndarray  # (N,) float semitones, NaN where unvoiced
    voiced_prob: np.ndarray  # (N,) 0..1
    hop_s: float

    @property
    def voiced(self) -> np.ndarray:
        return ~np.isnan(self.midi)

    @property
    def voiced_seconds(self) -> float:
        return float(np.count_nonzero(self.voiced) * self.hop_s)


class PitchTracker(Protocol):
    def track(self, audio: np.ndarray, sr: int) -> PitchTrack: ...


class PyinTracker:
    """librosa's probabilistic YIN. Expects audio already at config.sample_rate."""

    def __init__(self, config: PitchTrackingConfig | None = None) -> None:
        self.config = config or PitchTrackingConfig()

    def track(self, audio: np.ndarray, sr: int) -> PitchTrack:
        import librosa

        cfg = self.config
        if sr != cfg.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=cfg.sample_rate)
            sr = cfg.sample_rate
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f0, voiced_flag, voiced_prob = librosa.pyin(
                np.asarray(audio, dtype=np.float32),
                fmin=float(midi_to_hz(note_to_midi(cfg.fmin_note))),
                fmax=float(midi_to_hz(note_to_midi(cfg.fmax_note))),
                sr=sr,
                frame_length=cfg.frame_length,
                hop_length=cfg.hop_length,
            )
        # Gate on energy above gate_highpass_hz: a voice always has strong overtones there,
        # while room rumble and hum (fans, air conditioning) have almost none.
        sos = butter(4, cfg.gate_highpass_hz, btype="highpass", fs=sr, output="sos")
        rms = librosa.feature.rms(
            y=sosfilt(sos, np.asarray(audio, dtype=np.float64)).astype(np.float32),
            frame_length=cfg.frame_length,
            hop_length=cfg.hop_length,
        )[0][: len(f0)]
        loud = np.percentile(rms, 95) if rms.size else 0.0
        gate = rms >= loud * 10.0 ** (cfg.silence_gate_db / 20.0)
        voiced_flag = voiced_flag & gate
        midi = hz_to_midi(np.where(voiced_flag, f0, np.nan))
        # A pitch pinned to the edge of the search range means the tracker wanted to go
        # further (room hum, octave errors): not a measurement to trust.
        lo = note_to_midi(cfg.fmin_note) + cfg.edge_margin_st
        hi = note_to_midi(cfg.fmax_note) - cfg.edge_margin_st
        with np.errstate(invalid="ignore"):
            voiced_flag = voiced_flag & (midi >= lo) & (midi <= hi)
        midi = np.where(voiced_flag, midi, np.nan)
        times = librosa.times_like(f0, sr=sr, hop_length=cfg.hop_length)
        return PitchTrack(
            times=np.asarray(times, dtype=float),
            midi=np.asarray(midi, dtype=float),
            voiced_prob=np.nan_to_num(np.asarray(voiced_prob, dtype=float)),
            hop_s=cfg.hop_length / sr,
        )
