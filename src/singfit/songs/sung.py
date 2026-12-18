"""Which notes heard in a voice track are sung lyrics: a model learned on JamendoLyrics.

A note can be heard in the voice track and still not be the lead singing words: a breath, an
instrument leaking in quietly, or a backing voice where the lead model lost the lead and all
voices were used (`audio.separate.fill_lead`). A level threshold alone cannot tell a line sung
softly from such a note. The model weighs what is known about each note: the sound
classifier's view (`VoiceTrack`), its level in the voice track, how much of it the lead stem
carries, and how far its pitch is from the song's and its neighbours'. `bench/note_filter.py`
trains it on the word timings of JamendoLyrics and writes FILTER.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import Note

FILTER = Path(__file__).with_name("note_filter.json")
FEATURES = (
    "sung chance",
    "voice share",
    "level",
    "lead level",
    "lead over voices",
    "pitch from the song's",
    "pitch away from the song's",
    "pitch from its neighbours'",
    "pitch away from its neighbours'",
    "length",
)
LOUD_PERCENTILE = 95.0
LEVEL_FRAME_S = 0.05
NEAR_S = 4.0  # a note's neighbours: the notes centred within this of its centre


def _loud(mono: np.ndarray, sr: int) -> float:
    frame = max(1, int(LEVEL_FRAME_S * sr))
    usable = len(mono) - len(mono) % frame
    if usable == 0:
        return 0.0
    rms = np.sqrt(np.mean(np.square(mono[:usable].reshape(-1, frame)), axis=1))
    return float(np.percentile(rms, LOUD_PERCENTILE))


def _rms(mono: np.ndarray, sr: int, notes: list[Note]) -> np.ndarray:
    out = np.zeros(len(notes))
    for i, n in enumerate(notes):
        a = int(n.start_s * sr)
        piece = mono[a : max(a + 1, int(n.end_s * sr))]
        out[i] = float(np.sqrt(np.mean(np.square(piece)))) if len(piece) else 0.0
    return out


def _db(ratio: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip(20 * np.log10(np.maximum(ratio, 1e-9)), low, high)


def _middle(pitches: np.ndarray, weights: np.ndarray) -> float:
    """The weighted median."""
    order = np.argsort(pitches)
    cum = np.cumsum(weights[order])
    return float(pitches[order][np.searchsorted(cum, cum[-1] / 2)])


def note_features(notes: list[Note], track, vocals, lead, voices, sr: int) -> np.ndarray:
    """One row of FEATURES per note. `track` is a `VoiceTrack` with its sung chance; the
    three voice tracks are mono at `sr`: the one the notes were heard in, the lead stem as the
    lead model gave it, and all voices."""
    if not notes:
        return np.zeros((0, len(FEATURES)))
    rows = []
    for x in (vocals, lead, voices):
        x = np.asarray(x, dtype=np.float32)
        rows.append((_rms(x, sr, notes), _loud(x, sr)))
    (heard, heard_loud), (led, lead_loud), (every, _) = rows
    level = _db(heard / max(heard_loud, 1e-9), -60, 10) / 10
    lead_level = _db(led / max(lead_loud, 1e-9), -60, 10) / 10
    lead_share = _db(led / np.maximum(every, 1e-9), -40, 6) / 10
    pitch = np.array([n.pitch for n in notes], dtype=float)
    dur = np.array([n.dur_s for n in notes])
    centre = np.array([(n.start_s + n.end_s) / 2 for n in notes])
    song = (pitch - _middle(pitch, dur)) / 12
    near = np.zeros(len(notes))
    for i in range(len(notes)):
        others = (np.abs(centre - centre[i]) <= NEAR_S) & (np.arange(len(notes)) != i)
        ref = _middle(pitch[others], dur[others]) if others.any() else _middle(pitch, dur)
        near[i] = (pitch[i] - ref) / 12
    chance = np.array([track.mean(track.sung, n.start_s, n.end_s) for n in notes])
    share = np.array([track.mean(track.share, n.start_s, n.end_s) for n in notes])
    return np.column_stack(
        [
            chance,
            share,
            level,
            lead_level,
            lead_share,
            song,
            np.abs(song),
            near,
            np.abs(near),
            np.log(np.maximum(dur, 0.01)),
        ]
    )


def load_filter(path: str | Path | None = None) -> dict | None:
    """The learned note filter (scaling, weights, the chance a note is kept from), or None."""
    p = Path(path) if path else FILTER
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    if tuple(d["features"]) != FEATURES:
        return None
    return {
        "mean": np.asarray(d["mean"]),
        "scale": np.asarray(d["scale"]),
        "coef": np.asarray(d["coef"]),
        "intercept": float(d["intercept"]),
        "keep": float(d["keep"]),
    }


def sung_chances(features: np.ndarray, model: dict) -> np.ndarray:
    """The chance that each note (a row of `note_features`) is sung lyrics."""
    if len(features) == 0:
        return np.zeros(0)
    z = ((features - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"]
    return 1.0 / (1.0 + np.exp(-z))
