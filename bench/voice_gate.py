"""Learn when the separated voice track holds lyrics being sung, from JamendoLyrics' word times.

The instrument gate compared a few of the sound classifier's 527 classes by hand (the largest of
seven voice classes against the largest of thirteen instruments). It misses what is on neither
list, and decides on noise when every class is near zero: in Black Hole Sun's guitar solo the
top classes are "Music" and "Singing bowl", and the hand-made share still came out at 0.6-0.9,
voice. Here a logistic regression reads all 527 class probabilities and the window's loudness,
and is trained on whether a lyric word is sung in the window, on the separated vocals of the
JamendoLyrics songs. Every score is leave-one-song-out: the song tested was not trained on.

    uv run python bench/voice_gate.py           # scores per window and per note; saves the model

Needs the stems of `bench/jamendo.py separate`; features are cached in CACHE.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import jamendo  # noqa: E402
import melody  # noqa: E402

CACHE = Path.home() / ".cache" / "singfit" / "bench" / "voice_gate"
RESULTS = Path(__file__).parent / "results"
SUNG = 0.5  # a window is sung when words cover at least this share of it...
CLEAR_S = 0.3  # ...and not sung when no word is within this of it; others are left out
C_VALUES = (0.003, 0.01, 0.03, 0.1)  # regularisation tried (smaller: simpler model)


def song_features(song: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(window centres, class probabilities, level in dB below the loud level), cached."""
    from singfit.audio import sounds
    from singfit.audio.io import load_audio

    vocals = jamendo.stem(song, "vocals")
    path = CACHE / f"{song['name']}.npz"
    if path.is_file() and path.stat().st_mtime > vocals.stat().st_mtime:
        d = np.load(path)
        return d["centres"], d["probs"], d["level"]
    audio = load_audio(vocals, sounds.SAMPLE_RATE)
    starts, probs = sounds.classify(audio, sounds.SAMPLE_RATE)
    level = sounds.window_levels(audio, sounds.SAMPLE_RATE, starts)
    centres = starts + sounds.WINDOW_S / 2
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, centres=centres, probs=probs, level=level)
    return centres, probs, level


def word_spans(song: dict[str, str]) -> list[tuple[float, float]]:
    path = jamendo.DATA / "annotations" / "words" / f"{song['name']}.csv"
    return [(float(r["word_start"]), float(r["word_end"])) for r in csv.DictReader(open(path))]


def window_labels(centres: np.ndarray, spans) -> np.ndarray:
    """1 sung, 0 not sung, -1 left out (partly sung, or a word just outside it)."""
    from singfit.audio import sounds

    half = sounds.WINDOW_S / 2
    out = np.full(len(centres), -1)
    for i, c in enumerate(centres):
        a, b = c - half, c + half
        covered = sum(max(0.0, min(b, e) - max(a, s)) for s, e in spans)
        near = any(s < b + CLEAR_S and e > a - CLEAR_S for s, e in spans)
        if covered >= SUNG * (b - a):
            out[i] = 1
        elif not near:
            out[i] = 0
    return out


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """The chance a sung window scores above a not-sung one (ties count half)."""
    from scipy.stats import rankdata

    r = rankdata(score)
    pos = label == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def fit(X: np.ndarray, y: np.ndarray, c: float):
    from sklearn.linear_model import LogisticRegression

    mean, scale = X.mean(axis=0), X.std(axis=0) + 1e-6
    model = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    model.fit((X - mean) / scale, y)
    return {
        "mean": mean,
        "scale": scale,
        "coef": model.coef_[0],
        "intercept": float(model.intercept_[0]),
    }


def predict(gate, X: np.ndarray) -> np.ndarray:
    z = ((X - gate["mean"]) / gate["scale"]) @ gate["coef"] + gate["intercept"]
    return 1 / (1 + np.exp(-z))


def note_counts(track: np.ndarray, tests, label: np.ndarray):
    """(sung kept, not-sung kept, sung lost) frames of SOME's notes, gated note by note: a note
    stays when, for every (chance per frame, threshold) in `tests`, its mean is at least that."""
    gated = track.copy()
    i = 0
    while i < len(track):
        if np.isnan(track[i]):
            i += 1
            continue
        j = i
        while j < len(track) and track[j] == track[i]:
            j += 1
        if any(chance[i:j].mean() < t for chance, t in tests):
            gated[i:j] = np.nan
        i = j
    voiced = ~np.isnan(gated)
    return (
        int((voiced & (label == 1)).sum()),
        int((voiced & (label == 0)).sum()),
        int((~voiced & (label == 1)).sum()),
    )


def frame_labels(spans, frames: int) -> np.ndarray:
    """As bench/melody.py's voicing: per 10 ms frame, 1 sung, 0 clear of words, -1 near one."""
    label = np.full(frames, -1)
    near = np.zeros(frames, dtype=bool)
    for a, b in spans:
        near[
            max(0, int((a - melody.MARGIN_S) / melody.STEP)) : int(
                (b + melody.MARGIN_S) / melody.STEP
            )
        ] = True  # noqa: E501
    label[~near] = 0
    for a, b in spans:
        label[int(a / melody.STEP) : int(b / melody.STEP)] = 1
    return label


def main() -> None:
    from singfit.audio import sounds

    names = sounds.labels()
    data = []
    for song in jamendo.songs():
        if not jamendo.stem(song, "vocals").is_file():
            continue
        centres, probs, level = song_features(song)
        spans = word_spans(song)
        data.append(
            {
                "song": song,
                "centres": centres,
                "X": sounds.gate_features(probs, level),
                "y": window_labels(centres, spans),
                "share": sounds.voice_share(probs, names),
                "spans": spans,
            }
        )
        print(f"features: {song['name']}", flush=True)
    print(f"{len(data)} songs, {sum((d['y'] >= 0).sum() for d in data)} windows labelled")

    # Leave one song out, for each regularisation; the best is kept for the notes below.
    best_c, best = None, -1.0
    held: dict[float, list[np.ndarray]] = {}
    for c in C_VALUES:
        held[c] = []
        for k, d in enumerate(data):
            train = [e for j, e in enumerate(data) if j != k]
            X = np.concatenate([e["X"][e["y"] >= 0] for e in train])
            y = np.concatenate([e["y"][e["y"] >= 0] for e in train])
            held[c].append(predict(fit(X, y, c), d["X"]))
        y_all = np.concatenate([d["y"] for d in data])
        p_all = np.concatenate(held[c])
        a = auc(p_all[y_all >= 0], y_all[y_all >= 0])
        print(f"C={c}: AUC {a:.3f} (sung against not sung, windows of songs not trained on)")
        if a > best:
            best_c, best = c, a
    y_all = np.concatenate([d["y"] for d in data])
    s_all = np.concatenate([d["share"] for d in data])
    print(f"hand-made voice share: AUC {auc(s_all[y_all >= 0], y_all[y_all >= 0]):.3f}")

    # What gating SOME's notes does, per frame, as bench/melody.py's voicing counts it.
    rows = []
    gates = {"none": [], "share 0.5": [("share", 0.5)]}
    gates |= {f"learned {t}": [("learned", t)] for t in (0.1, 0.2, 0.3, 0.4, 0.5)}
    gates |= {f"learned {t} + share 0.5": [("learned", t), ("share", 0.5)] for t in (0.1, 0.2, 0.3)}
    totals = {g: np.zeros(3) for g in gates}
    for k, d in enumerate(data):
        track = melody.methods(jamendo.stem(d["song"], "vocals"))["some"]
        frames = len(track)
        label = frame_labels(d["spans"], frames)
        times = np.arange(frames) * melody.STEP
        chance = {
            "share": np.interp(times, d["centres"], d["share"]),
            "learned": np.interp(times, d["centres"], held[best_c][k]),
        }
        for g, tests in gates.items():
            counts = note_counts(track, [(chance[c], t) for c, t in tests], label)
            totals[g] += counts
            rows.append(
                {
                    "song": d["song"]["name"],
                    "gate": g,
                    "kept_sung_s": counts[0] * 0.01,
                    "kept_unsung_s": counts[1] * 0.01,
                    "lost_sung_s": counts[2] * 0.01,
                }
            )
    summary = []
    for g, (tp, fp, fn) in totals.items():
        p, r = float(tp / max(tp + fp, 1)), float(tp / max(tp + fn, 1))
        summary.append(
            {
                "gate": g,
                "precision": round(p, 3),
                "recall": round(r, 3),
                "f1": round(2 * p * r / max(p + r, 1e-9), 3),
                "false_voice_s": round(float(fp) * melody.STEP, 1),
                "missed_s": round(float(fn) * melody.STEP, 1),
            }
        )
        print(summary[-1])
    RESULTS.mkdir(exist_ok=True)
    for path, rows_ in (("voice_gate_songs.csv", rows), ("voice_gate.csv", summary)):
        with open(RESULTS / path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_[0]))
            writer.writeheader()
            writer.writerows(rows_)

    # The model for the pipeline: every song, the regularisation that tested best.
    X = np.concatenate([d["X"][d["y"] >= 0] for d in data])
    y = np.concatenate([d["y"][d["y"] >= 0] for d in data])
    gate = fit(X, y, best_c)
    out = {
        "about": "P(lyrics are sung) per window of the separated voice, from PANNs CNN14's "
        "527 class probabilities and the window's level; logistic regression trained by "
        "bench/voice_gate.py on JamendoLyrics' hand-timed words",
        "songs": [d["song"]["name"] for d in data],
        "C": best_c,
        "auc_held_out": round(best, 4),
        "mean": gate["mean"].round(6).tolist(),
        "scale": gate["scale"].round(6).tolist(),
        "coef": gate["coef"].round(6).tolist(),
        "intercept": round(gate["intercept"], 6),
    }
    sounds.GATE.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"saved {sounds.GATE}")


if __name__ == "__main__":
    main()
