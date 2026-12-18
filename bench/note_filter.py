"""Learn which notes are sung lyrics (src/singfit/songs/sung.py) on JamendoLyrics, and test it.

The notes are SOME's, after the instrument gates the pipeline runs first (`min_sung_chance`,
`min_voice_share`). Each is labelled by the hand-timed words: the share of its 10 ms frames
inside a word, against those clear of words (frames near a word are left out, as in
bench/melody.py's voicing). A logistic regression over `sung.FEATURES` is tested leaving one
song out, against the fixed level threshold it replaces (`from_audio.QUIET_DB`); both are
followed by `keep_one_voice`, as in the pipeline. The model trained on every song, with the
regularisation and keep threshold that tested best, is written to `sung.FILTER`.

    uv run python bench/note_filter.py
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
import voice_gate  # noqa: E402

CACHE = Path.home() / ".cache" / "singfit" / "bench" / "note_filter"
RESULTS = Path(__file__).parent / "results"
SR = 44100
C_VALUES = (0.01, 0.1, 1.0)
KEEPS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
# F1 barely moves over the keep thresholds; within this of the best, the highest is taken:
# fewer notes that are not sung, which is what most flags were about.
TIE_F1 = 0.001
LYRICS = "mms_repeats"  # the timed lyrics soft notes are taken back under, as in refine_melody


def some_notes(song):
    """SOME's notes in the song's voice track, cached."""
    from singfit.audio import some
    from singfit.audio.io import load_audio
    from singfit.songs.model import Note

    vocals = jamendo.stem(song, "vocals")
    path = CACHE / f"{song['name']}.notes.npy"
    if path.is_file() and path.stat().st_mtime > vocals.stat().st_mtime:
        return [Note(float(s), float(d), int(p)) for s, d, p in np.load(path)]
    notes = some.transcribe(load_audio(vocals, SR), SR)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, np.array([(n.start_s, n.dur_s, n.pitch) for n in notes]))
    return notes


def song_data(song, sung_chance: np.ndarray) -> dict:
    """The notes past the instrument gates, their features and frame labels."""
    from singfit.audio import sounds
    from singfit.audio.io import load_audio
    from singfit.songs.from_audio import VoiceTrack
    from singfit.songs.library import LEAD_SUFFIX
    from singfit.songs.sung import note_features

    centres, probs, _ = voice_gate.song_features(song)
    track = VoiceTrack(centres, sounds.voice_share(probs, sounds.labels()), sung_chance)
    notes = [n for n in some_notes(song) if track.passes(n.start_s, n.end_s, 0.5, 0.1)]
    vocals = load_audio(jamendo.stem(song, "vocals"), SR)
    lead = load_audio(jamendo.WORK / song["name"] / f"{song['name']}{LEAD_SUFFIX}", SR)
    voices = load_audio(jamendo.stem(song, "voices"), SR)
    X = note_features(notes, track, vocals, lead, voices, SR)
    frames = int(len(vocals) / SR / melody.STEP) + 1
    label = voice_gate.frame_labels(voice_gate.word_spans(song), frames)
    sung = np.zeros(len(notes))
    clear = np.zeros(len(notes))
    for i, n in enumerate(notes):
        part = label[int(n.start_s / melody.STEP) : int(n.end_s / melody.STEP)]
        sung[i], clear[i] = (part == 1).sum(), (part == 0).sum()
    from singfit.karaoke.align import UNSURE_SCORE, line_confidence

    lines = jamendo.load(jamendo.WORK / song["name"] / f"pred.{LYRICS}.json")
    words = [
        (w.start_s - 0.1, w.end_s + 0.3)
        for ln in lines
        if ln and line_confidence(ln) >= UNSURE_SCORE
        for w in ln
    ]
    worded = np.array([any(n.start_s < b and n.end_s > a for a, b in words) for n in notes])
    return {
        "song": song,
        "notes": notes,
        "X": X,
        "sung": sung,
        "clear": clear,
        "worded": worded.astype(bool),
        "all_sung": int((label == 1).sum()),
    }


def counts(d: dict, keep: np.ndarray) -> np.ndarray:
    """(sung frames kept, frames clear of words kept, sung frames lost), after keep_one_voice
    and after taking back the notes left out that sound under clearly heard words, as the
    pipeline does (`melody_with_soft`, `refine_melody`)."""
    from singfit.songs.from_audio import keep_one_voice

    kept = [n for n, k in zip(d["notes"], keep, strict=True) if k]
    left = set(id(n) for n in keep_one_voice(kept, 24))
    final = np.array([id(n) in left for n in d["notes"]], dtype=bool)
    if final.any():
        pitch = np.array([n.pitch for n in d["notes"]])
        low, high = pitch[final].min(), pitch[final].max()
        final |= ~keep & d["worded"] & (pitch >= low) & (pitch <= high)
    tp = d["sung"][final].sum()
    return np.array([tp, d["clear"][final].sum(), d["all_sung"] - tp])


def summary(name: str, c: np.ndarray) -> dict:
    tp, fp, fn = c
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    row = {
        "filter": name,
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(2 * p * r / max(p + r, 1e-9), 4),
        "false_voice_s": round(fp * melody.STEP, 1),
        "missed_s": round(fn * melody.STEP, 1),
    }
    print(
        f"  {name:34} precision {p:.3f}  recall {r:.3f}  F1 {row['f1']:.4f}  "
        f"false {row['false_voice_s']:6.1f} s  missed {row['missed_s']:6.1f} s",
        flush=True,
    )
    return row


def fit(X, y, w, c):
    from sklearn.linear_model import LogisticRegression

    mean, scale = X.mean(axis=0), X.std(axis=0) + 1e-6
    model = LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
    model.fit((X - mean) / scale, y, sample_weight=w)
    return {
        "mean": mean,
        "scale": scale,
        "coef": model.coef_[0],
        "intercept": float(model.intercept_[0]),
    }


def main() -> None:
    from singfit.audio import sounds
    from singfit.songs import sung
    from singfit.songs.from_audio import QUIET_DB

    # The voice gate's chance, as it would be on a song it was not trained on.
    songs = [s for s in jamendo.songs() if jamendo.stem(s, "vocals").is_file()]
    windows = []
    for song in songs:
        centres, probs, level = voice_gate.song_features(song)
        windows.append(
            (
                sounds.gate_features(probs, level),
                voice_gate.window_labels(centres, voice_gate.word_spans(song)),
            )
        )
    data = []
    for k, song in enumerate(songs):
        X = np.concatenate([x[y >= 0] for j, (x, y) in enumerate(windows) if j != k])
        y = np.concatenate([y[y >= 0] for j, (_, y) in enumerate(windows) if j != k])
        held = voice_gate.predict(voice_gate.fit(X, y, 0.003), windows[k][0])
        data.append(song_data(song, held))
        print(f"notes: {song['name']} ({len(data[-1]['notes'])})", flush=True)
    for d in data:
        labelled = d["sung"] + d["clear"]
        d["use"] = labelled > 0
        d["y"] = (d["sung"] >= d["clear"]).astype(int)
        d["w"] = labelled

    rows = []
    print("fixed level threshold (now):")
    rows.append(
        summary(
            f"level, {QUIET_DB:g} dB", sum(counts(d, d["X"][:, 2] >= -QUIET_DB / 10) for d in data)
        )
    )
    rows.append(summary("every note", sum(counts(d, np.ones(len(d["notes"]), bool)) for d in data)))
    scored = []
    for c in C_VALUES:
        held = []
        for k, d in enumerate(data):
            train = [e for j, e in enumerate(data) if j != k]
            model = fit(
                np.concatenate([e["X"][e["use"]] for e in train]),
                np.concatenate([e["y"][e["use"]] for e in train]),
                np.concatenate([e["w"][e["use"]] for e in train]),
                c,
            )
            held.append(sung.sung_chances(d["X"], model))
        print(f"learned, C={c}, songs left out:")
        for t in KEEPS:
            row = summary(
                f"learned C={c}, keep from {t}",
                sum(counts(d, p >= t) for d, p in zip(data, held, strict=True)),
            )
            rows.append(row)
            scored.append((c, t, row["f1"]))
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "note_filter.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    top = max(f for _, _, f in scored)
    c, keep, f1 = max((x for x in scored if x[2] >= top - TIE_F1), key=lambda x: (x[1], x[2]))
    model = fit(
        np.concatenate([d["X"][d["use"]] for d in data]),
        np.concatenate([d["y"][d["use"]] for d in data]),
        np.concatenate([d["w"][d["use"]] for d in data]),
        c,
    )
    for name, w in zip(sung.FEATURES, model["coef"], strict=True):
        print(f"  weight {w:+.2f}  {name}")
    out = {
        "about": "P(a note is sung lyrics), from what the voice track, the lead stem and the "
        "pitch say about it; logistic regression trained by bench/note_filter.py on "
        "JamendoLyrics' hand-timed words",
        "songs": [d["song"]["name"] for d in data],
        "features": list(sung.FEATURES),
        "C": c,
        "keep": keep,
        "f1_held_out": f1,
        "mean": model["mean"].round(6).tolist(),
        "scale": model["scale"].round(6).tolist(),
        "coef": model["coef"].round(6).tolist(),
        "intercept": round(model["intercept"], 6),
    }
    sung.FILTER.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"saved {sung.FILTER} (C={c}, keep from {keep})")


if __name__ == "__main__":
    main()
