"""Note segmentation: frame-wise pitch -> sung notes and phrases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from ..config import Config, SegmentationConfig
from ..songs.model import group_phrases
from .io import load_audio
from .pitch import PitchTrack, PitchTracker, PyinTracker


@dataclass(frozen=True, slots=True)
class SungNote:
    start_s: float
    end_s: float
    pitch: float  # median MIDI pitch
    instability_cents: float  # NaN if the note is too short to measure

    @property
    def dur_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True, slots=True)
class RecordingAnalysis:
    path: str
    duration_s: float
    track: PitchTrack
    notes: tuple[SungNote, ...]
    phrases: tuple[tuple[int, int], ...]
    audio: np.ndarray | None  # kept for future timbre extractors
    sr: int


def voiced_runs(voiced: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) index ranges of consecutive True values."""
    if voiced.size == 0:
        return []
    v = np.concatenate([[False], voiced.astype(bool), [False]])
    edges = np.flatnonzero(np.diff(v.astype(int)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def bridge_gaps(midi: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate unvoiced gaps of up to `max_gap` frames between voiced frames."""
    out = midi.copy()
    runs = voiced_runs(~np.isnan(midi))
    for (_, end_prev), (start_next, _) in zip(runs, runs[1:], strict=False):
        gap = start_next - end_prev
        if 0 < gap <= max_gap:
            left, right = midi[end_prev - 1], midi[start_next]
            out[end_prev:start_next] = np.linspace(left, right, gap + 2)[1:-1]
    return out


def split_run(x: np.ndarray, cfg: SegmentationConfig, min_frames: int = 1) -> list[tuple[int, int]]:
    """Greedy split of one voiced run (already filtered) into note index ranges, relative to x.

    A running centre is the median of the current note's frames (initialised from its first
    `init_frames`). When `split_frames` consecutive frames are more than `split_threshold_st`
    from the centre, the note closes at the first of them and a new note starts there.
    """
    n = len(x)
    notes: list[tuple[int, int]] = []
    seg_start = 0
    dev_start: int | None = None
    for i in range(n):
        ref_end = dev_start if dev_start is not None else i
        if ref_end - seg_start >= cfg.init_frames:
            centre = float(np.median(x[seg_start:ref_end]))
        else:
            centre = float(np.median(x[seg_start : min(seg_start + cfg.init_frames, n)]))
        if abs(x[i] - centre) > cfg.split_threshold_st:
            if dev_start is None:
                dev_start = i
            if i - dev_start + 1 >= cfg.split_frames:
                notes.append((seg_start, dev_start))
                seg_start = dev_start
                dev_start = None
        else:
            dev_start = None
    notes.append((seg_start, n))
    segments = absorb_short([(a, b) for a, b in notes if b > a], min_frames)
    return merge_same_pitch(segments, x, cfg.split_threshold_st)


def absorb_short(segments: list[tuple[int, int]], min_frames: int) -> list[tuple[int, int]]:
    """Fold segments shorter than `min_frames` into the previous segment (the next one if first).

    Inside one voiced run, a too-short piece is a glide or a wobble, not a note; dropping it
    would leave a fake gap and a fake onset. (Refinement over the design's plain greedy split.)
    """
    out: list[tuple[int, int]] = []
    for a, b in segments:
        if b - a < min_frames and out:
            out[-1] = (out[-1][0], b)
        elif out and out[-1][1] - out[-1][0] < min_frames:
            out[-1] = (out[-1][0], b)  # previous was a short leading piece
        else:
            out.append((a, b))
    return out


def merge_same_pitch(
    segments: list[tuple[int, int]], x: np.ndarray, threshold: float
) -> list[tuple[int, int]]:
    """Re-join adjacent segments whose medians differ by no more than `threshold`.

    A wobble that lasts long enough to trigger a split but returns to the same pitch is not a
    new note. (Refinement over the design's plain greedy split; found on synthetic edge notes.)
    """
    merged: list[tuple[int, int]] = []
    for seg in segments:
        if merged:
            pa, pb = merged[-1]
            if abs(np.median(x[pa:pb]) - np.median(x[seg[0] : seg[1]])) <= threshold:
                merged[-1] = (pa, seg[1])
                continue
        merged.append(seg)
    return merged


def instability_cents(values: np.ndarray, core: float) -> float:
    """Std (cents) of frames around their median, over the middle `core` share of the note."""
    n = len(values)
    trim = int(round(n * (1.0 - core) / 2.0))
    mid = values[trim : n - trim] if n - 2 * trim >= 3 else values
    return float(np.std(mid - np.median(mid)) * 100.0)


def segment_notes(track: PitchTrack, cfg: SegmentationConfig | None = None) -> list[SungNote]:
    """Turn a pitch track into notes.

    Decision: pitch and instability are measured on the median-filtered contour, the same one
    used for splitting. The filter removes isolated pYIN octave spikes but keeps vibrato and
    slow wobble, which have periods well above the 5-frame window.
    """
    cfg = cfg or SegmentationConfig()
    if track.midi.size == 0:
        return []
    midi = bridge_gaps(track.midi, cfg.bridge_frames)
    hop = track.hop_s
    notes: list[SungNote] = []
    for a, b in voiced_runs(~np.isnan(midi)):
        run = midi[a:b]
        size = min(cfg.median_frames, len(run))
        if size % 2 == 0:
            size -= 1
        filtered = median_filter(run, size=max(size, 1), mode="nearest")
        min_frames = int(np.ceil(cfg.min_note_s / hop - 1e-9))
        for s, e in split_run(filtered, cfg, min_frames):
            start_s = float(track.times[a + s] - hop / 2)
            end_s = float(track.times[a + e - 1] + hop / 2)
            if end_s - start_s < cfg.min_note_s - 1e-9:
                continue
            vals = filtered[s:e]
            inst = (
                instability_cents(vals, cfg.stable_core)
                if end_s - start_s >= cfg.min_stable_note_s - 1e-9
                else float("nan")
            )
            notes.append(
                SungNote(
                    start_s=max(start_s, 0.0),
                    end_s=end_s,
                    pitch=float(np.median(vals)),
                    instability_cents=inst,
                )
            )
    return notes


def sung_phrases(notes: list[SungNote], breath_gap_s: float) -> tuple[tuple[int, int], ...]:
    return group_phrases([n.start_s for n in notes], [n.end_s for n in notes], breath_gap_s)


def analyze_audio(
    audio: np.ndarray,
    sr: int,
    *,
    path: str = "<memory>",
    config: Config | None = None,
    tracker: PitchTracker | None = None,
    keep_audio: bool = True,
) -> RecordingAnalysis:
    config = config or Config()
    tracker = tracker or PyinTracker(config.pitch_tracking)
    track = tracker.track(audio, sr)
    notes = segment_notes(track, config.segmentation)
    return RecordingAnalysis(
        path=path,
        duration_s=len(audio) / sr,
        track=track,
        notes=tuple(notes),
        phrases=sung_phrases(notes, config.songs.breath_gap_s),
        audio=audio if keep_audio else None,
        sr=sr,
    )


def analyze_recording(
    path: str | Path,
    config: Config | None = None,
    tracker: PitchTracker | None = None,
    keep_audio: bool = True,
) -> RecordingAnalysis:
    config = config or Config()
    sr = config.pitch_tracking.sample_rate
    audio = load_audio(path, sr)
    return analyze_audio(
        audio, sr, path=str(path), config=config, tracker=tracker, keep_audio=keep_audio
    )
