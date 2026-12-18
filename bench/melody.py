"""Benchmark the sung melody: pitch against human vocal MIDIs, voice detection on JamendoLyrics.

    uv run python bench/melody.py pitch      # the user's songs that have a matching vocal MIDI
    uv run python bench/melody.py voicing    # JamendoLyrics songs separated by bench/jamendo.py

Methods compared, all on the separated lead voice:
- pyin: the current pipeline before lyrics (pYIN, note segmentation, quiet and band filters);
- pyin_all: the same with the quiet notes kept;
- rmvpe: RMVPE's pitch and voicing, frame by frame;
- rmvpe_notes: RMVPE's pitch cut into notes by the pipeline's segmentation (no level filters);
- some: SOME's notes.

Pitch: a human-made vocal MIDI is laid over the recording with `match.fit_melody` (one key
and offset), then each method may move each phrase by up to SLACK_S, so that small timing
differences of the MIDI do not count against anyone. Measured on frames where the MIDI has a
note: how many the method finds sung (recall), and how many of those have the right pitch
within half a semitone (raw pitch accuracy), or the right pitch in any octave (chroma).

Voicing: the hand-checked word times say when words are sung. Frames inside a word are
"sung", frames more than MARGIN_S from every word are "not sung", the rest are not counted.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

STEP = 0.01  # seconds per frame
SLACK_S = 0.3
MARGIN_S = 0.3
RESULTS = Path(__file__).parent / "results"
ROOT = Path(__file__).parent.parent
CACHE = Path.home() / ".cache" / "singfit" / "bench" / "melody"
METHODS_VERSION = 2  # raise when a method changes, so that kept results are made again
MISSING_S = 3.0  # this much of the recording on one moment of the MIDI: the MIDI lacks it
VOICE_SHARE = 0.5  # PANNs gate: voice at least as likely as an instrument
LAKH = Path.home() / ".cache" / "singfit" / "lmd" / "files" / "clean_midi"
# Song in songs/generated: a full MIDI arrangement of it, and the name of its vocal track.
# Not Virtual Insanity: its Lakh files have no vocal track (the catalog took a synth lead).
REFERENCES = {
    "Ordinary World": (LAKH / "Duran Duran" / "Ordinary World.1.mid", "Melody"),
}
# The singer's median note (MIDI), to put the reference in the right octave.
REFERENCE_MEDIAN = {"Ordinary World": 61}


def grid_from_notes(notes, frames: int) -> np.ndarray:
    g = np.full(frames, np.nan)
    for n in notes:
        a, b = int(round(n.start_s / STEP)), int(round(n.end_s / STEP))
        g[max(a, 0) : min(b, frames)] = n.pitch
    return g


def methods(vocals: Path, redo: bool = False) -> dict[str, np.ndarray]:
    """Each method's pitch per frame (MIDI number, NaN where it hears no voice), kept in CACHE.

    Also "voice": PANNs' share of voice over instruments per frame (0..1), for gating.
    """
    path = CACHE / f"{vocals.name}.v{METHODS_VERSION}.npz"
    if path.is_file() and not redo and path.stat().st_mtime > vocals.stat().st_mtime:
        return dict(np.load(path))
    from singfit.audio import rmvpe, some, sounds
    from singfit.audio.io import load_audio
    from singfit.audio.segment import analyze_audio
    from singfit.config import Config, SongsConfig
    from singfit.songs.from_audio import melody_with_soft
    from singfit.songs.model import Note

    y16 = load_audio(vocals, 16000)
    frames = int(len(y16) / 16000 / STEP) + 1
    out = {}
    pyin = Config(songs=SongsConfig(note_model="pyin", min_voice_share=0.0))
    loud, soft = melody_with_soft(load_audio(vocals, 22050), 22050, pyin)
    out["pyin"] = grid_from_notes(loud, frames)
    out["pyin_all"] = grid_from_notes(sorted(loud + soft, key=lambda n: n.start_s), frames)
    f0, _ = rmvpe.track(y16, 16000)
    with np.errstate(divide="ignore", invalid="ignore"):
        pitch = np.where(f0 > 0, 69 + 12 * np.log2(f0 / 440), np.nan)
    g = np.full(frames, np.nan)
    g[: min(frames, len(pitch))] = pitch[:frames]
    out["rmvpe"] = g
    # RMVPE's pitch cut into notes by the same segmentation as pYIN's, no level filters.
    found = analyze_audio(y16, 16000, config=pyin, tracker=rmvpe.RmvpeTracker(), keep_audio=False)
    notes = [Note(n.start_s, n.end_s - n.start_s, int(round(n.pitch))) for n in found.notes]
    out["rmvpe_notes"] = grid_from_notes(notes, frames)
    out["some"] = grid_from_notes(some.transcribe(load_audio(vocals, 44100), 44100), frames)
    starts, probs = sounds.classify(load_audio(vocals, sounds.SAMPLE_RATE), sounds.SAMPLE_RATE)
    share = sounds.voice_share(probs, sounds.labels())
    centres = starts + sounds.WINDOW_S / 2
    out["voice"] = np.interp(np.arange(frames) * STEP, centres, share)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def sized(track: np.ndarray, frames: int) -> np.ndarray:
    """A pitch track cut or padded (no voice) to a number of frames."""
    return np.concatenate([track[:frames], np.full(max(0, frames - len(track)), np.nan)])


def with_combinations(
    got: dict[str, np.ndarray], final: np.ndarray | None
) -> dict[str, np.ndarray]:
    """The methods, the pipeline's own output, and each gated by PANNs (voice over instruments)."""
    voice = got["voice"]
    out = {k: v for k, v in got.items() if k != "voice"}
    if final is not None:
        out["final"] = sized(final, len(voice))
    for k in list(out):
        if k == "rmvpe":  # frame by frame
            out[f"{k}+voice"] = np.where(voice >= VOICE_SHARE, out[k], np.nan)
        else:  # note by note, on the note's mean share, as the pipeline does
            out[f"{k}+voice"] = gate_notes(out[k], voice)
    return out


def gate_notes(track: np.ndarray, voice: np.ndarray) -> np.ndarray:
    """A note track with the notes whose mean voice share is below VOICE_SHARE removed."""
    out = track.copy()
    i = 0
    while i < len(track):
        if np.isnan(track[i]):
            i += 1
            continue
        j = i
        while j < len(track) and track[j] == track[i]:
            j += 1
        if voice[i:j].mean() < VOICE_SHARE:
            out[i:j] = np.nan
        i = j
    return out


def score(est: np.ndarray, ref: list, frames: int, missing=()) -> dict[str, float]:
    """How well a pitch track (frames) matches reference notes; see the module notes."""
    shift = int(SLACK_S / STEP)
    est = sized(est, frames)
    sounding = found = right = chroma = 0
    for phrase in _phrases(ref):
        g = grid_from_notes(phrase, frames)
        idx = np.flatnonzero(~np.isnan(g))
        best = None
        for d in range(-shift, shift + 1):
            e = est[np.clip(idx + d, 0, frames - 1)]
            voiced = ~np.isnan(e)
            diff = np.abs(e[voiced] - g[idx][voiced])
            if best is None or (diff <= 0.5).sum() > best[1]:
                octave = np.abs(((diff + 6) % 12) - 6) <= 0.5
                best = (int(voiced.sum()), int((diff <= 0.5).sum()), int(octave.sum()))
        sounding += len(idx)
        found, right, chroma = found + best[0], right + best[1], chroma + best[2]
    # Notes where the reference has none: voiced frames inside the reference's span that are
    # further than SLACK_S from every reference note.
    near = np.zeros(frames, dtype=bool)
    for n in ref:
        near[max(0, int((n.start_s - SLACK_S) / STEP)) : int((n.end_s + SLACK_S) / STEP)] = True
    counted = np.zeros(frames, dtype=bool)
    counted[int(ref[0].start_s / STEP) : int(ref[-1].end_s / STEP)] = True
    for lo, hi in missing:
        counted[int(lo / STEP) : int(hi / STEP)] = False
    voiced = ~np.isnan(est) & counted
    extra = int((voiced & ~near).sum())
    return {
        "reference_s": round(sounding * STEP, 1),
        "recall": round(found / sounding, 3),
        "pitch_ok": round(right / max(found, 1), 3),
        "chroma_ok": round(chroma / max(found, 1), 3),
        "overall": round(right / sounding, 3),
        "extra_s": round(extra * STEP, 1),
        "precision": round(1 - extra / max(int(voiced.sum()), 1), 3),
    }


def _phrases(notes, rest_s: float = 1.0):
    groups, current = [], []
    for n in notes:
        if current and n.start_s - current[-1].end_s > rest_s:
            groups.append(current)
            current = []
        current.append(n)
    return groups + ([current] if current else [])


def reference(name: str, full: Path, track: str):
    """A song's human-made vocal line, warped onto the recording.

    The whole arrangement of the MIDI (every instrument but drums) is compared with the
    recording's harmony (chroma), and dynamic time warping finds which moment of the MIDI each
    moment of the recording is; the vocal track's notes are moved through that warp. The key
    is the chroma rotation that matches best; the octave, the one nearest the singer.
    """
    import librosa
    import pretty_midi

    from singfit.audio.io import load_audio
    from singfit.songs.library import find_given
    from singfit.songs.model import Note

    given = next(g for g in find_given(ROOT / "songs" / "source") if g.name == name)
    sr, hop = 22050, 2048
    y = load_audio(given.audio, sr)
    audio = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    pm = pretty_midi.PrettyMIDI(str(full))
    voice = next(i for i in pm.instruments if i.name.strip() == track)
    for inst in pm.instruments:
        if inst.is_drum:
            inst.notes = []

    def unit(c):  # columns of length 1; silence as an even spread, so it still compares
        c = c + 1e-3
        return c / np.linalg.norm(c, axis=0, keepdims=True)

    score_chroma, audio = unit(pm.get_chroma(fs=sr / hop)), unit(audio)
    best = None
    for shift in range(12):
        cost, path = librosa.sequence.dtw(C=1 - np.roll(score_chroma, shift, axis=0).T @ audio)
        if best is None or cost[-1, -1] < best[0]:
            best = (cost[-1, -1], shift, path[::-1])
    _, shift, path = best
    score_t = path[:, 0] * hop / sr
    audio_t = path[:, 1] * hop / sr
    keys, first, counts = np.unique(score_t, return_index=True, return_counts=True)
    warp = audio_t[first]
    # Stretches of the recording that the MIDI does not have: many seconds of the recording
    # held on one moment of the MIDI. Nothing there can be scored.
    missing = [
        (float(warp[i]), float(warp[i] + c * hop / sr))
        for i, c in enumerate(counts)
        if c * hop / sr >= MISSING_S
    ]

    def at(t):
        return float(np.interp(t, keys, warp))

    pitches = np.array([n.pitch for n in voice.notes]) + shift
    octave = 12 * round((REFERENCE_MEDIAN.get(name, np.median(pitches)) - np.median(pitches)) / 12)
    notes = [
        Note(at(n.start), max(0.02, at(n.end) - at(n.start)), int(n.pitch + shift + octave))
        for n in voice.notes
    ]
    return sorted(notes, key=lambda n: n.start_s), missing


def pitch(redo: bool = False) -> None:
    from flags import read_notes

    from singfit.songs.model import Note

    rows = []
    for name, midi in REFERENCES.items():
        vocals = ROOT / "songs" / "generated" / f"{name}.vocals.m4a"
        if not vocals.is_file() or not midi[0].is_file():
            continue
        ref, missing = reference(name, *midi)
        print(f"{name}: the MIDI lacks " + ", ".join(f"{a:.0f}-{b:.0f} s" for a, b in missing))
        frames = int(ref[-1].end_s / STEP) + int(SLACK_S / STEP) + 10
        made = ROOT / "songs" / "generated" / f"{name}.mid"
        final = None
        if made.is_file():
            final = grid_from_notes([Note(a, b - a, p) for a, b, p in read_notes(made)], frames)
        for method, est in with_combinations(methods(vocals, redo), final).items():
            rows.append({"song": name, "method": method, **score(est, ref, frames, missing)})
            print(rows[-1], flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "melody_pitch.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def voicing() -> None:
    import jamendo

    rows = []
    totals: dict[str, np.ndarray] = {}
    for song in jamendo.songs():
        vocals = jamendo.stem(song, "vocals")
        if not vocals.is_file():
            continue
        ref, _ = jamendo.reference(song)
        ann = list(
            csv.DictReader(open(jamendo.DATA / "annotations" / "words" / f"{song['name']}.csv"))
        )
        spans = [(float(r["word_start"]), float(r["word_end"])) for r in ann]
        frames = int((spans[-1][1] + 30) / STEP)
        label = np.full(frames, -1)  # -1 not counted, 0 not sung, 1 sung
        near = np.zeros(frames, dtype=bool)
        for a, b in spans:
            near[max(0, int((a - MARGIN_S) / STEP)) : int((b + MARGIN_S) / STEP)] = True
        label[~near] = 0
        for a, b in spans:
            label[int(a / STEP) : int(b / STEP)] = 1
        got = methods(vocals)
        got = {k: sized(v, frames) for k, v in with_combinations(got, None).items()}
        for method, est in got.items():
            voiced = ~np.isnan(est)
            tp = int((voiced & (label == 1)).sum())
            fp = int((voiced & (label == 0)).sum())
            fn = int((~voiced & (label == 1)).sum())
            counts = totals.setdefault(method, np.zeros(3))
            counts += (tp, fp, fn)
            rows.append(
                {
                    "song": song["name"],
                    "method": method,
                    "precision": round(tp / max(tp + fp, 1), 3),
                    "recall": round(tp / max(tp + fn, 1), 3),
                }
            )
        print(song["name"], flush=True)
    summary = []
    for method, (tp, fp, fn) in totals.items():
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        summary.append(
            {
                "method": method,
                "precision": round(p, 3),
                "recall": round(r, 3),
                "f1": round(2 * p * r / max(p + r, 1e-9), 3),
                "false_voice_s": round(fp * STEP, 1),
                "missed_s": round(fn * STEP, 1),
            }
        )
        print(summary[-1])
    RESULTS.mkdir(exist_ok=True)
    for path, data in (("melody_voicing_songs.csv", rows), ("melody_voicing.csv", summary)):
        with open(RESULTS / path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    {"pitch": pitch, "voicing": voicing}[sys.argv[1]](*(["--redo"] == sys.argv[2:3]) * [True])
