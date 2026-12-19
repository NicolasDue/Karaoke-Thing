"""Lyrics heard in the voice, for songs given without lyrics, on JamendoLyrics.

Whisper's words (as `transcribe.hear` hears them, cached) made into lines and timed as
`songs.prepare` does for a recording given alone, against the hand-checked words: how many
of them are found (recall), how many words found are in the lyrics (precision), and how far
the found ones start from where they are sung. The same songs with their lyrics given
(`mms_repeats`) for comparison. Prints numbers only, never lyrics.

    uv run python bench/transcribed.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import jamendo  # noqa: E402


def transcribed(song: dict[str, str]) -> list:
    from singfit.audio.io import load_audio
    from singfit.karaoke import transcribe
    from singfit.karaoke.align import align_words, settle_on_hints
    from singfit.songs.prepare import _heard_in
    from singfit.songs.repeats import place_repeats, retime_repeats

    cache = jamendo.WORK / song["name"] / "pred.transcribed.json"
    if cache.is_file():
        return jamendo.load(cache)
    vocals = jamendo.stem(song, "vocals")
    voice = load_audio(vocals, 16000)
    heard_file = jamendo.WORK / song["name"] / "whisper_longform.json"  # as `transcribe.hear` now
    if not heard_file.is_file():
        got = transcribe.hear(voice)
        heard_file.write_text(json.dumps([[h.text, h.start_s, h.end_s] for h in got]), "utf-8")
    heard = [transcribe.Heard(*h) for h in json.loads(heard_file.read_text("utf-8"))]
    lines, starts = transcribe.heard_lines(heard, _heard_in(vocals))
    words = settle_on_hints(align_words(voice, 16000, lines, starts), starts)
    words = place_repeats(retime_repeats(transcribe.split_at_rests(words))[0])[0]
    jamendo.save(song, "transcribed", words)
    return words


def main() -> None:
    from singfit.evaluate import TOLERANCE_S, match_words

    rows, pooled = [], {"given lyrics": [], "transcribed": []}
    for song in jamendo.songs():
        if not jamendo.stem(song, "vocals").is_file():
            continue
        ref, _ = jamendo.reference(song)
        given = jamendo.load(jamendo.WORK / song["name"] / "pred.mms_repeats.json")
        for name, lines in (("given lyrics", given), ("transcribed", transcribed(song))):
            pred = [(w.text, w.start_s) for ws in lines for w in ws]
            pairs = match_words([w for w, _ in pred], [w for w, _ in ref])
            err = np.array([abs(pred[i][1] - ref[j][1]) for i, j in pairs])
            row = {
                "song": song["name"],
                "language": song["Language"],
                "lyrics": name,
                "recall": round(len(pairs) / len(ref), 3),
                "precision": round(len(pairs) / max(len(pred), 1), 3),
                "aae_s": round(float(err.mean()), 3) if len(err) else "",
                f"within_{TOLERANCE_S}s": round(float(np.mean(err <= TOLERANCE_S)), 3),
            }
            rows.append(row)
            pooled[name].append((len(ref), len(pred), err))
    for name, got in pooled.items():
        ref_n = sum(r for r, _, _ in got)
        pred_n = sum(p for _, p, _ in got)
        err = np.concatenate([e for _, _, e in got])
        print(
            f"{name:13} songs {len(got)}  recall {len(err) / ref_n:.3f}  precision "
            f"{len(err) / pred_n:.3f}  start error {err.mean():.3f} s (median "
            f"{np.median(err):.3f})  within {TOLERANCE_S} s {np.mean(err <= TOLERANCE_S):.3f}"
        )
    with open(jamendo.RESULTS / "transcribed.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
