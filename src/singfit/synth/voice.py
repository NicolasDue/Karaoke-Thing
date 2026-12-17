"""A synthetic singer: renders note sequences to audio with vibrato and range-dependent wobble.

Pitch control gets worse towards the edges of the range, which is what the profile's
instability measure and the comfort table are meant to pick up.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

from ..songs.model import Note
from ..units import midi_to_hz


@dataclass
class SyntheticSinger:
    lowest: float = 45.0  # A2
    highest: float = 65.0  # F4
    comfort_low: float = 50.0  # D3
    comfort_high: float = 60.0  # C4
    vibrato_hz: float = 5.5
    vibrato_cents: float = 25.0
    base_jitter_cents: float = 8.0
    edge_jitter_cents: float = 60.0
    jitter_cutoff_hz: float = 6.0
    n_harmonics: int = 6  # fundamental + 5 harmonics
    noise_db: float = -40.0
    seed: int = 0
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def jitter_cents(self, midi: float) -> float:
        """Jitter size: base inside the comfortable range, rising linearly to edge at the limits."""
        if midi < self.comfort_low:
            span = max(self.comfort_low - self.lowest, 1e-9)
            d = (self.comfort_low - midi) / span
        elif midi > self.comfort_high:
            span = max(self.highest - self.comfort_high, 1e-9)
            d = (midi - self.comfort_high) / span
        else:
            d = 0.0
        d = min(max(d, 0.0), 1.0)
        return self.base_jitter_cents + d * (self.edge_jitter_cents - self.base_jitter_cents)

    def render(self, notes: Sequence[Note], sr: int = 22050, tail_s: float = 0.5) -> np.ndarray:
        if not notes:
            return np.zeros(int(tail_s * sr), dtype=np.float32)
        total = max(n.end_s for n in notes) + tail_s
        n_samples = int(np.ceil(total * sr))
        t = np.arange(n_samples) / sr

        # Smooth unit-variance noise for pitch wobble (one-pole low-pass of white noise).
        a = np.exp(-2.0 * np.pi * self.jitter_cutoff_hz / sr)
        white = self.rng.standard_normal(n_samples)
        smooth = lfilter([1.0 - a], [1.0, -a], white)
        warm = min(n_samples, int(sr / self.jitter_cutoff_hz))
        smooth /= np.std(smooth[warm:]) if n_samples > warm + 10 else (np.std(smooth) or 1.0)

        f0 = np.zeros(n_samples)
        amp = np.zeros(n_samples)
        vib_phase = self.rng.uniform(0, 2 * np.pi)
        ramp_n = int(0.02 * sr)
        for n in notes:
            i0 = int(round(n.start_s * sr))
            i1 = min(int(round(n.end_s * sr)), n_samples)
            if i1 <= i0:
                continue
            seg_t = t[i0:i1]
            cents = (
                self.vibrato_cents * np.sin(2 * np.pi * self.vibrato_hz * seg_t + vib_phase)
                + self.jitter_cents(n.pitch) * smooth[i0:i1]
            )
            f0[i0:i1] = midi_to_hz(n.pitch + cents / 100.0)
            env = np.ones(i1 - i0)
            k = min(ramp_n, (i1 - i0) // 2)
            if k > 0:
                env[:k] = np.linspace(0.0, 1.0, k)
                env[-k:] = np.linspace(1.0, 0.0, k)
            amp[i0:i1] = env

        # Phase-continuous oscillator.
        phase = 2 * np.pi * np.cumsum(f0) / sr
        y = np.zeros(n_samples)
        for h in range(1, self.n_harmonics + 1):
            y += np.sin(h * phase) / h
        y *= amp
        peak = np.max(np.abs(y)) or 1.0
        y = 0.5 * y / peak
        y += 0.5 * 10 ** (self.noise_db / 20.0) * self.rng.standard_normal(n_samples)
        return y.astype(np.float32)
