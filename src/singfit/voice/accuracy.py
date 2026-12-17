"""Accuracy calibration: measure a sing-along recording against the melody it was sung to.

Free time-warping is not usable here: it fits any melody to any recording about equally well
(checked against wrong songs), so its scores say nothing. Instead the timing is constrained by
what is physically true of a sing-along, and wrong keys serve as a built-in control:

1. Rigid fit. The singer follows the record, so melody time maps to recording time by one
   tempo factor and one start offset. Both are searched, for all 12 keys, by correlating
   pitch-class-over-time matrices. The best key must clearly beat the others; with a melody
   file that does not follow the record, no key stands out.
2. Sections. The melody is cut into sections, each allowed a few seconds of local slack. A
   section is *anchored* when it fits far better in the right key than in wrong keys. A song
   needs several anchored sections to be used. Sections without singing were not attempted
   and are left out; unanchored sections of a usable song count as misses, since the anchored
   sections around them fix where they are.
3. Notes. Each melody note is looked up in the recording: was it sung, and how many cents off
   (after removing the song's overall tuning offset)?
4. Results are pooled per sung pitch into AccuracyFeatures.

Pitch is compared modulo the octave, because melody files store arbitrary octaves; the octave
the singer used is read off the recording.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

from ..audio.pitch import PitchTrack
from ..config import AccuracyConfig
from ..songs.model import Note, Song
from ..units import ramp
from .profile import AccuracyBin, AccuracyFeatures, SongAccuracy


@dataclass(frozen=True, slots=True)
class NoteAccuracy:
    target_pitch: int  # pitch in the melody file
    sung_target: int  # the target placed in the key and octave the singer used
    dur_s: float
    coverage: float  # share of the note's time that was voiced
    error_cents: float  # NaN when the note was not sung
    score: float  # 0..1


@dataclass(frozen=True, slots=True)
class Section:
    start_s: float  # in melody time
    end_s: float
    match: float  # share of the section's melody matched, in the fitted key
    wrong_key_match: float  # typical match in the 11 other keys: the chance level
    lag_s: float  # local timing correction that was applied
    anchored: bool
    attempted: bool


@dataclass(frozen=True, slots=True)
class SongMeasurement:
    summary: SongAccuracy
    notes: tuple[NoteAccuracy, ...]  # notes of attempted sections
    sections: tuple[Section, ...]
    usable: bool
    reason: str  # why it is not usable, else ""
    tempo: float
    start_s: float
    fit: float  # rigid whole-song match in the best key
    runner_up_fit: float  # ...and in the next best key


def fold(semitones):
    """Distance to the nearest octave multiple: maps any interval into [-6, 6)."""
    return (np.asarray(semitones, dtype=float) + 6.0) % 12.0 - 6.0


def track_chroma(track: PitchTrack, hop_s: float) -> np.ndarray:
    """(12, T): share of each grid cell's frames sung at each pitch class."""
    n = int(track.times[-1] / hop_s) + 1 if track.times.size else 0
    out = np.zeros((12, n))
    if n == 0:
        return out
    cell = np.minimum((track.times / hop_s).astype(int), n - 1)
    voiced = ~np.isnan(track.midi)
    np.add.at(out, (np.rint(track.midi[voiced]).astype(int) % 12, cell[voiced]), 1.0)
    return out / np.maximum(np.bincount(cell, minlength=n), 1)


def notes_chroma(notes: Sequence[Note], hop_s: float, tempo: float, t0: float) -> np.ndarray:
    """(12, T): melody notes as pitch class over time, time scaled by `tempo` from `t0`."""
    n = int((notes[-1].end_s - t0) * tempo / hop_s) + 1
    out = np.zeros((12, n))
    for note in notes:
        i = int((note.start_s - t0) * tempo / hop_s)
        j = max(int((note.end_s - t0) * tempo / hop_s), i + 1)
        out[note.pitch % 12, i:j] = 1.0
    return out


def key_match(sung: np.ndarray, melody: np.ndarray) -> np.ndarray:
    """match[k, i]: share of the melody matched when it is raised k semitones and its first
    cell is placed at recording cell `i - (melody cells - 1)`."""
    total = melody.sum() or 1.0
    rows = [
        sum(fftconvolve(sung[(pc + k) % 12], melody[pc][::-1], mode="full") for pc in range(12))
        for k in range(12)
    ]
    return np.array(rows) / total


def rigid_fit(sung: np.ndarray, song: Song, cfg: AccuracyConfig):
    """Best (fit, tempo, start_s, key) and the fit of the runner-up key."""
    t0 = song.notes[0].start_s
    per_key = np.zeros(12)
    best = (0.0, 1.0, 0.0, 0)
    for tempo in np.arange(cfg.tempo_min, cfg.tempo_max + 1e-9, cfg.tempo_step):
        melody = notes_chroma(song.notes, cfg.align_hop_s, tempo, t0)
        m = key_match(sung, melody)
        per_key = np.maximum(per_key, m.max(axis=1))
        k, i = np.unravel_index(int(m.argmax()), m.shape)
        if m[k, i] > best[0]:
            # recording time = tempo * melody time + start
            start = (i - (melody.shape[1] - 1)) * cfg.align_hop_s - tempo * t0
            best = (float(m[k, i]), float(tempo), float(start), int(k))
    runner_up = float(np.sort(per_key)[-2])
    return best, runner_up


def fit_sections(
    sung: np.ndarray, song: Song, tempo: float, start_s: float, key: int, cfg: AccuracyConfig
) -> list[Section]:
    hop = cfg.align_hop_s
    band = int(round(cfg.section_band_s / hop))
    sections: list[Section] = []
    t = song.notes[0].start_s
    end = song.notes[-1].end_s
    while t < end:
        notes = [n for n in song.notes if t <= n.start_s < t + cfg.section_s]
        if notes:
            melody = notes_chroma(notes, hop, tempo, t)
            m = key_match(sung, melody)
            centre = int(round((tempo * t + start_s) / hop)) + melody.shape[1] - 1
            lo, hi = max(centre - band, 0), min(centre + band, m.shape[1] - 1)
            if hi >= lo:
                window = m[:, lo : hi + 1]
                i = int(window[key].argmax())
                match = float(window[key, i])
                wrong = float(np.median(np.delete(window.max(axis=1), key)))
                # Was there singing at all where this section belongs?
                a = max(int((tempo * t + start_s) / hop), 0)
                b = max(int((tempo * notes[-1].end_s + start_s) / hop) + 1, a)
                sung_time = float(sung[:, a:b].sum())
                attempted = sung_time >= cfg.min_attempt_share * float(melody.sum())
                anchored = match >= cfg.min_anchor_match and match >= cfg.anchor_ratio * wrong
                sections.append(
                    Section(
                        start_s=t,
                        end_s=t + cfg.section_s,
                        match=match,
                        wrong_key_match=wrong,
                        lag_s=(lo + i - centre) * hop,
                        anchored=anchored,
                        attempted=attempted,
                    )
                )
        t += cfg.section_s
    return sections


def measure_song(
    track: PitchTrack,
    song: Song,
    cfg: AccuracyConfig,
    *,
    recording: str = "",
) -> SongMeasurement:
    """Fit one recording's pitch track to one melody and score the melody's notes."""
    sung = track_chroma(track, cfg.align_hop_s)
    (fit, tempo, start_s, key), runner_up = rigid_fit(sung, song, cfg)
    sections = fit_sections(sung, song, tempo, start_s, key, cfg)
    anchored = [s for s in sections if s.anchored]

    reason = ""
    if fit < cfg.min_fit_ratio * runner_up:
        reason = "no key fits clearly better than the others"
    elif len(anchored) < cfg.min_anchored_sections:
        reason = f"only {len(anchored)} section(s) line up with the recording"

    # Local timing: anchored sections keep their own lag, the others take the neighbours'.
    if anchored:
        centres = np.array([(s.start_s + s.end_s) / 2 for s in anchored])
        lags = np.array([s.lag_s for s in anchored])
    else:
        centres, lags = np.array([0.0]), np.array([0.0])

    def to_recording(t: float) -> float:
        return tempo * t + start_s + float(np.interp(t, centres, lags))

    key_st = key if key < 6 else key - 12
    raw = []  # (note, coverage, sung pitch or NaN)
    for section in sections:
        if not section.attempted:
            continue
        for note in song.notes:
            if not (section.start_s <= note.start_s < section.end_s):
                continue
            a = to_recording(note.start_s) - cfg.note_slack_s
            b = to_recording(note.end_s) + cfg.note_slack_s
            frames = track.midi[(track.times >= a) & (track.times < b)]
            voiced = frames[~np.isnan(frames)]
            coverage = float(voiced.size / frames.size) if frames.size else 0.0
            pitch = float(np.median(voiced)) if coverage >= cfg.min_coverage else float("nan")
            raw.append((note, coverage, pitch))

    diffs = np.array([p - (n.pitch + key_st) for n, _, p in raw], dtype=float)
    sung_mask = ~np.isnan(diffs)
    errors = fold(diffs) * 100.0  # cents; NaN where not sung
    close = sung_mask & (np.abs(errors) <= 100.0)
    # The octave the singer used, from the notes that were about right.
    octaves = np.rint(diffs[close] / 12.0)
    octave = int(np.median(octaves)) if octaves.size else 0
    # Records are not always at A = 440 Hz and the singer follows the record: remove the
    # song-wide offset.
    tuning = float(np.clip(np.median(errors[close]), -50.0, 50.0)) if close.sum() >= 5 else 0.0

    notes: list[NoteAccuracy] = []
    for (note, coverage, pitch), err in zip(raw, errors, strict=True):
        placed = note.pitch + key_st + 12 * octave
        if np.isnan(pitch):
            notes.append(NoteAccuracy(note.pitch, placed, note.dur_s, coverage, np.nan, 0.0))
            continue
        err_c = float(err - tuning)
        pitch_factor = 1.0 - ramp(abs(err_c), cfg.full_score_cents, cfg.zero_score_cents)
        cover_factor = min(1.0, coverage / cfg.full_coverage)
        score = pitch_factor * cover_factor
        notes.append(NoteAccuracy(note.pitch, placed, note.dur_s, coverage, err_c, score))

    durs = np.array([n.dur_s for n in notes])
    scores = np.array([n.score for n in notes])
    errs = np.array([n.error_cents for n in notes])
    ok = ~np.isnan(errs)
    total = float(durs.sum()) or 1.0
    if not notes and not reason:
        reason = "no section was sung"
    summary = SongAccuracy(
        title=song.title,
        recording=recording,
        key_offset=key_st,
        octave=octave,
        tuning_cents=tuning,
        matched_share=float(durs[ok & (np.abs(errs) <= 100.0)].sum() / total),
        score=float(np.sum(durs * scores) / total),
        mean_abs_cents=float(np.average(np.abs(errs[ok]), weights=durs[ok])) if ok.any() else None,
        notes=len(notes),
    )
    return SongMeasurement(
        summary=summary,
        notes=tuple(notes),
        sections=tuple(sections),
        usable=not reason,
        reason=reason,
        tempo=tempo,
        start_s=start_s,
        fit=fit,
        runner_up_fit=runner_up,
    )


def pool_accuracy(measurements: Sequence[SongMeasurement]) -> AccuracyFeatures:
    """Pool note results of the usable songs into per-pitch bins."""
    seconds: dict[int, float] = {}
    score: dict[int, float] = {}
    err_sum: dict[int, float] = {}
    err_time: dict[int, float] = {}
    for m in measurements:
        if not m.usable:
            continue
        for n in m.notes:
            p = n.sung_target
            seconds[p] = seconds.get(p, 0.0) + n.dur_s
            score[p] = score.get(p, 0.0) + n.dur_s * n.score
            if not np.isnan(n.error_cents):
                err_sum[p] = err_sum.get(p, 0.0) + n.dur_s * abs(n.error_cents)
                err_time[p] = err_time.get(p, 0.0) + n.dur_s
    bins = tuple(
        AccuracyBin(
            midi=p,
            seconds=seconds[p],
            score=score[p] / seconds[p],
            mean_abs_cents=(err_sum[p] / err_time[p]) if err_time.get(p) else None,
        )
        for p in sorted(seconds)
    )
    return AccuracyFeatures(bins=bins, songs=tuple(m.summary for m in measurements if m.usable))
