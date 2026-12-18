"""The original voice as the karaoke page hears a voice: its pitch detector, in Python.

The page grades you against the original singer, so the original is measured here the way
the page measures you (see `page.html`, "pitch detection (YIN)"; keep the two in step): one
frame every 1/60 s, the last 4096 samples at 48 kHz, YIN, then the middle of the last three
results. For each note this gives:

- the pitch the singer actually sings on it, as an offset from the written note (`tune`):
  written notes are whole semitones, singers and records are not (Black Hole Sun sits about a
  third of a semitone flat, and a third of its notes are sung more than half a semitone from
  the written one).
- the share of the note in which a pitch is heard at all (`voiced`): consonants, breath and
  rap leave 14-39% of the note time on the nine songs here without one, for the original as
  for you, so that time is not graded.

Sung into the page, the original voice is then on pitch 76% of the time its pitch is heard on
those songs (66% against the written notes), and the same voice a semitone off 8% (13%). An
offset beyond MAX_TUNE_ST means the note and the voice disagree (a harmony heard instead of the
lead, a wrong note): the written pitch is kept, and bench/self_score.py lists the spot.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..songs.model import Note

SR = 48000  # a common microphone rate
FRAME_HOP = SR // 60  # the page draws, and listens, 60 times a second
WINDOW = 4096
PITCH_LAG_S = 0.05  # as the page's PITCH_LAG: what the detector adds on top of the delay
MIN_RMS = 0.008
THRESHOLD = 0.15
FALLBACK = 0.35
FMIN, FMAX = 60.0, 1100.0
MAX_TUNE_ST = 1.0  # further from the written note, the note itself is taken to be wrong
CHUNK = 256  # frames analysed at once


def detect_pitch(x: np.ndarray, sr: int) -> float | None:
    """The page's detectPitch for one window: the frequency in Hz, or None."""
    got = _detect(np.asarray(x, dtype=np.float32)[None, :], sr)[0]
    return None if np.isnan(got) else float(got)


def _detect(frames: np.ndarray, sr: int) -> np.ndarray:
    """detectPitch for each row of `frames` (Hz, NaN where none)."""
    n = frames.shape[1]
    half = n >> 1
    tau_min = int(sr // FMAX)
    tau_max = min(half - 1, int(sr // FMIN))
    x = frames.astype(np.float64)
    out = np.full(len(x), np.nan)
    loud = np.sqrt(np.mean(x * x, axis=1)) >= MIN_RMS
    if not loud.any():
        return out
    x = x[loud]
    # d[tau] = sum over i < half of (x[i] - x[i + tau])^2, for tau = 0 .. tau_max + 1
    size = 1 << int(np.ceil(np.log2(n + half)))
    spec_x = np.fft.rfft(x, size)
    spec_a = np.fft.rfft(x[:, :half], size)
    cross = np.fft.irfft(np.conj(spec_a) * spec_x, size)[:, : tau_max + 2]
    sq = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x * x, axis=1)], axis=1)
    taus = np.arange(tau_max + 2)
    head = sq[:, half][:, None]
    tail = sq[:, taus + half] - sq[:, taus]
    d = (head + tail - 2 * cross).astype(np.float32).astype(np.float64)
    # cumulative mean normalised difference, d'[0] = 1
    run = np.cumsum(d[:, 1:], axis=1)
    norm = np.ones_like(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm[:, 1:] = np.where(run > 0, d[:, 1:] * taus[1:] / run, 1.0)
    norm = norm.astype(np.float32).astype(np.float64)
    found = np.full(len(x), np.nan)
    for r in range(len(x)):
        row = norm[r]
        below = np.flatnonzero(row[tau_min : tau_max + 1] < THRESHOLD)
        if below.size:
            best = tau_min + int(below[0])
            while best + 1 <= tau_max and row[best + 1] < row[best]:
                best += 1
        else:
            best = tau_min + int(np.argmin(row[tau_min : tau_max + 1]))
            if row[best] > FALLBACK:
                continue
        a, b, c = row[best - 1], row[best], row[best + 1]
        den = a - 2 * b + c
        tau = best + (a - c) / (2 * den) if den else best
        found[r] = sr / tau
    out[loud] = found
    return out


def pitch_track(mono: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """(frame end times, MIDI pitch or NaN) as the page's frame loop gets them: each frame's
    detection, then the middle of the last three (when at least two found a pitch)."""
    x = np.asarray(mono, dtype=np.float32)
    hop = sr // 60
    ends = np.arange(hop, len(x) + 1, hop)
    hz = np.full(len(ends), np.nan)
    usable = np.flatnonzero(ends >= WINDOW)
    for i in range(0, len(usable), CHUNK):
        idx = usable[i : i + CHUNK]
        frames = np.stack([x[e - WINDOW : e] for e in ends[idx]])
        hz[idx] = _detect(frames, sr)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = 69 + 12 * np.log2(hz / 440)
    midi = np.full(len(raw), np.nan)
    for i in range(len(raw)):
        v = np.sort(raw[max(0, i - 2) : i + 1][~np.isnan(raw[max(0, i - 2) : i + 1])])
        if len(v) >= 2:
            midi[i] = v[len(v) // 2]
    return ends / sr, midi


def note_targets(
    times: np.ndarray, midi: np.ndarray, notes: Sequence[Note]
) -> tuple[list[float], list[float]]:
    """For each note: (the sung pitch's offset from it in semitones, within MAX_TUNE_ST; the
    share of its frames with a pitch heard). Frames count for the note under them PITCH_LAG_S
    earlier, as the page counts yours."""
    at = times - PITCH_LAG_S
    tune, voiced = [], []
    for n in notes:
        inside = (at >= n.start_s) & (at < n.end_s)
        heard = midi[inside]
        heard = heard[~np.isnan(heard)]
        voiced.append(round(len(heard) / inside.sum(), 3) if inside.any() else 0.0)
        if len(heard):
            folded = heard + 12 * np.round((n.pitch - heard) / 12)  # any octave, as the page
            off = float(np.median(folded - n.pitch))
            tune.append(round(off, 2) if abs(off) <= MAX_TUNE_ST else 0.0)
        else:
            tune.append(0.0)
    return tune, voiced


def targets_of_file(path: str | Path, notes: Sequence[Note]) -> tuple[list[float], list[float]]:
    """`note_targets` of the original singer's isolated voice, from its audio file."""
    from ..audio.separate import load_stereo

    return note_targets(*pitch_track(load_stereo(path, SR).mean(axis=0)), notes)


CURVE_DT = 0.02  # the pitch line's step, seconds
CURVE_GAP = 3  # gaps inside a note up to this many steps are drawn through
CURVE_MIN_SHARE = 0.3  # a note with less of it heard gets a level line at its own pitch
CURVE_SMOOTH = 5  # frames of the tracker in the running median that takes blips out
CURVE_CLOCK_S = (0.0, 0.01, 0.02, 0.03, 0.04)  # how late the page may hear what a tracker hears
CURVE_FOLLOW_ST = 0.75  # the page's CURVE_ZERO_ST: further from the line earns nothing
CURVE_REACH_ST = 3.5  # the line is kept this far from its note; further is a tracker's slip


def note_curve(
    times: np.ndarray,
    midi: np.ndarray,
    notes: Sequence[Note],
    tune: Sequence[float] | None = None,
    page: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict | None:
    """The original singer's pitch as a line, for the page's pitch-line mode: the pitch heard
    (`times`, `midi` with NaN where none) inside each note, every `CURVE_DT` from the first
    note's start, in the note's own octave, with its slides and bends. `{"t0", "dt", "m"}`,
    `m` holding None where there is nothing to follow (between notes, on consonants).

    The line is asked of a singer only where it can be followed. A note in which little pitch
    is heard gets a level line at the pitch the note is graded at otherwise (the written pitch
    moved by `tune`, see `note_targets`). So does a note on which the original voice itself,
    as the page hears it (`page`: times and pitches from `pitch_track`, on the page's clock),
    is not on the line by the page's own rule (`CURVE_FOLLOW_ST`, whole note moved up to one
    step either way): the two trackers hear different things there (another voice, an overtone),
    and neither is believed over the note. Without `page`, a note heard more than
    `MAX_TUNE_ST` from where it is written is level too.
    """
    if not len(notes):
        return None
    midi = np.asarray(midi, dtype=float)
    pad = CURVE_SMOOTH // 2
    padded = np.pad(midi, pad, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, CURVE_SMOOTH)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        smooth = np.where(np.isnan(midi), np.nan, np.nanmedian(windows, axis=1))
    t0 = notes[0].start_s
    count = int(np.ceil((max(n.end_s for n in notes) - t0) / CURVE_DT)) + 1
    grid = t0 + CURVE_DT * np.arange(count)
    near = np.clip(np.searchsorted(times, grid), 1, max(len(times) - 1, 1))
    near -= (grid - times[near - 1]) < (times[near] - grid)
    line = np.where(np.abs(times[near] - grid) <= CURVE_DT, smooth[near], np.nan)
    out = np.full(count, np.nan)
    if page is not None:
        at_grid = np.round((page[0] - t0) / CURVE_DT).astype(int)
    for k, n in enumerate(notes):
        level = n.pitch + (tune[k] if tune is not None else 0.0)
        a, b = np.searchsorted(grid, [n.start_s, n.end_s])
        if b <= a:
            continue
        part = line[a:b] + 12 * np.round((n.pitch - line[a:b]) / 12)
        part[np.abs(part - n.pitch) > CURVE_REACH_ST] = np.nan
        heard = ~np.isnan(part)
        if heard.mean() < CURVE_MIN_SHARE:
            out[a:b] = level
            continue
        at = np.flatnonzero(heard)
        for i, j in zip(at[:-1], at[1:], strict=True):  # short gaps inside the note
            if 1 < j - i <= CURVE_GAP + 1:
                part[i:j] = np.linspace(part[i], part[j], j - i, endpoint=False)
        if page is None:
            followed = abs(np.median(part[heard]) - n.pitch) <= MAX_TUNE_ST
        else:
            followed = _followed(part, at_grid - a, page[1])
        out[a:b] = part if followed else level
    values = [None if np.isnan(v) else round(float(v), 2) for v in out]
    return {"t0": round(float(t0), 3), "dt": CURVE_DT, "m": values}


def _followed(part: np.ndarray, at: np.ndarray, pitches: np.ndarray) -> bool:
    """Whether the pitches the page hears (at steps `at` of `part`, a note's piece of the line)
    are on the line as the page judges it: the median distance, in any octave, within
    `CURVE_FOLLOW_ST` with the note moved by one step either way or not at all. True when the
    page hears too little there to say."""
    best = np.inf
    for step in (-1, 0, 1):
        inside = (at + step >= 0) & (at + step < len(part)) & ~np.isnan(pitches)
        gap = pitches[inside] - part[at[inside] + step]
        gap = np.abs(gap - 12 * np.round(gap / 12))
        gap = gap[~np.isnan(gap)]
        if len(gap) >= 3:
            best = min(best, float(np.median(gap)))
    return best == np.inf or best < CURVE_FOLLOW_ST


def clock_shift(
    times: np.ndarray, midi: np.ndarray, page_times: np.ndarray, page_midi: np.ndarray
) -> float:
    """How much later the page's detector hears what the track (`times`, `midi`) holds: the
    one of `CURVE_CLOCK_S` that brings the page's pitches closest to the track's (in any
    octave, where they hear the same note). The page's pitch comes from the last 85 ms of sound and
    the middle of three frames; `PITCH_LAG_S` allows for most of that, not all (on nine songs
    the best fit was 20 to 30 ms more), and a slide is steep enough for it to matter."""
    heard = ~np.isnan(page_midi)
    if not heard.any() or not len(times):
        return 0.0
    best, least = 0.0, np.inf
    for shift in CURVE_CLOCK_S:
        at = np.clip(np.searchsorted(times + shift, page_times[heard]), 0, len(times) - 1)
        gap = page_midi[heard] - midi[at]
        gap = np.abs(gap - 12 * np.round(gap / 12))
        gap = gap[gap <= 1.0]  # where the two hear the same note
        far = float(gap.mean()) if len(gap) else np.inf
        if far < least:
            best, least = shift, far
    return best


def curve_of_file(
    path: str | Path, notes: Sequence[Note], tune: Sequence[float] | None = None
) -> dict | None:
    """`note_curve` of the original singer's isolated voice: its pitch from RMVPE, which holds
    a singer's pitch through rough and breathy moments, or without its weights from the page's
    own detector. RMVPE's line is put on the page's clock (`clock_shift`)."""
    from ..audio import rmvpe
    from ..audio.separate import load_stereo

    if rmvpe.MODEL.is_file():
        f0, _ = rmvpe.track(load_stereo(path, rmvpe.SAMPLE_RATE).mean(axis=0), rmvpe.SAMPLE_RATE)
        with np.errstate(divide="ignore", invalid="ignore"):
            midi = np.where(f0 > 0, 69 + 12 * np.log2(f0 / 440.0), np.nan)
        times = np.arange(len(midi)) * rmvpe.FRAME_S
        page_times, page_midi = pitch_track(load_stereo(path, SR).mean(axis=0))
        page_times = page_times - PITCH_LAG_S
        times = times + clock_shift(times, midi, page_times, page_midi)
        return note_curve(times, midi, notes, tune, (page_times, page_midi))
    times, midi = pitch_track(load_stereo(path, SR).mean(axis=0))
    return note_curve(times - PITCH_LAG_S, midi, notes, tune)


CACHE = Path.home() / ".cache" / "singfit" / "karaoke"


def original_targets(
    voice: str | Path, notes: Sequence[Note], cache: Path | None = None
) -> dict[str, Any]:
    """What the karaoke page grades against, measured in the original voice: `onsets` and
    `others` (`onsets.marks_of_file`), and for each note `levels` (`loudness.levels_of_file`),
    `tune` and `voiced` (`targets_of_file`), and the pitch line `curve` (`curve_of_file`).
    The keys are `server.song_payload`'s arguments.

    They take a few seconds a song, so they are kept in `cache`, under a key made of the
    voice file, the notes and the code that measures them: a change to any of those measures
    again.
    """
    import hashlib
    import json

    from ..audio import rmvpe
    from . import loudness, onsets

    p = Path(voice)
    stat = p.stat()
    key = hashlib.sha256()
    key.update(f"{p.resolve()}|{stat.st_mtime_ns}|{stat.st_size}|".encode())
    key.update(json.dumps([[n.start_s, n.dur_s, n.pitch] for n in notes]).encode())
    key.update(b"rmvpe" if rmvpe.MODEL.is_file() else b"")
    for module in (__file__, loudness.__file__, onsets.__file__, rmvpe.__file__):
        key.update(Path(module).read_bytes())
    path = (cache or CACHE) / f"{key.hexdigest()[:32]}.json"
    names = ("onsets", "others", "levels", "tune", "voiced", "curve")
    if path.is_file():
        try:
            got = json.loads(path.read_text(encoding="utf-8"))
            return {name: got[name] for name in names}
        except (ValueError, KeyError):
            pass
    marks, rest = onsets.marks_of_file(p)
    tune, voiced = targets_of_file(p, notes)
    line = curve_of_file(p, notes, tune)
    measured = (marks, rest, loudness.levels_of_file(p, notes), tune, voiced, line)
    got = dict(zip(names, measured, strict=True))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got), encoding="utf-8")
    except OSError:
        pass  # a cache that cannot be written only costs time
    return got
