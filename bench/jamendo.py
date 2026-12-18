"""Benchmark the lyrics timing on JamendoLyrics, against hand-checked word times.

JamendoLyrics (Durand, Stoller, Ewert, ICASSP 2023; github.com/f90/jamendolyrics) has songs
with every word's start and end time checked by hand, and freely licensed audio. Each step
skips what is already done, so it can be stopped and run again:

    uv run python bench/jamendo.py separate          # slow: about 12 min a song, stems kept
    uv run python bench/jamendo.py align mms_raw     # predicted word times, one variant
    uv run python bench/jamendo.py score             # table, and bench/results/jamendo.csv

Data and stems live outside the repository (`DATA`, `WORK`); results are small and kept here.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path.home() / ".cache" / "singfit" / "bench" / "jamendolyrics"
WORK = Path.home() / ".cache" / "singfit" / "bench" / "work"
RESULTS = Path(__file__).parent / "results"
SET = {"English": 14, "Spanish": 6}  # the songs used: the first ones by name, per language


def songs() -> list[dict[str, str]]:
    rows = sorted(csv.DictReader(open(DATA / "JamendoLyrics.csv")), key=lambda r: r["Filepath"])
    chosen = []
    for language, count in SET.items():
        chosen += [r for r in rows if r["Language"] == language][:count]
    for r in chosen:
        r["name"] = Path(r["Filepath"]).stem
    return chosen


def separate() -> None:
    from singfit.config import Config
    from singfit.songs.from_audio import extract_song
    from singfit.songs.library import INSTRUMENTAL_SUFFIX, LEAD_SUFFIX, VOICES_SUFFIX

    for k, song in enumerate(songs(), 1):
        out = WORK / song["name"]
        stems = [
            out / f"{song['name']}{s}" for s in (LEAD_SUFFIX, VOICES_SUFFIX, INSTRUMENTAL_SUFFIX)
        ]
        if all(p.is_file() for p in stems) and (out / f"{song['name']}.mid").is_file():
            continue
        started = time.time()
        try:
            extract_song(DATA / "mp3" / song["Filepath"], out, Config())
        except Exception as e:  # one bad song must not stop the night's run
            print(f"{k}/{len(songs())} {song['name']}: failed ({e})", flush=True)
            continue
        print(f"{k}/{len(songs())} {song['name']}: {time.time() - started:.0f} s", flush=True)


def reference(song: dict[str, str]) -> tuple[list[tuple[str, float]], list[int]]:
    """The hand-checked (word, start) list, and the index of each line's first word."""
    words = (DATA / "lyrics" / f"{song['name']}.words.txt").read_text(encoding="utf-8").split()
    rows = list(csv.DictReader(open(DATA / "annotations" / "words" / f"{song['name']}.csv")))
    pairs = [(w, float(r["word_start"])) for w, r in zip(words, rows, strict=True)]
    starts = [0] + [i + 1 for i, r in enumerate(rows[:-1]) if r["line_end"] not in ("", "nan")]
    return pairs, starts


def lyric_lines(song: dict[str, str]) -> list[list[str]]:
    from singfit.karaoke.align import read_lyrics

    text = (DATA / "lyrics" / f"{song['name']}.txt").read_text(encoding="utf-8")
    return read_lyrics(text)[0]


def stem(song: dict[str, str], kind: str) -> Path:
    from singfit.songs.library import VOCALS_SUFFIX, VOICES_SUFFIX

    suffix = {"vocals": VOCALS_SUFFIX, "voices": VOICES_SUFFIX}.get(kind)
    if suffix is None:
        return DATA / "mp3" / song["Filepath"]
    return WORK / song["name"] / f"{song['name']}{suffix}"


def save(song: dict[str, str], variant: str, lines) -> None:
    rows = [[w.text, w.start_s, w.end_s, w.score, i] for i, ws in enumerate(lines) for w in ws]
    path = WORK / song["name"] / f"pred.{variant}.json"
    path.write_text(json.dumps({"words": rows}), encoding="utf-8")


def load(path: Path):
    from singfit.karaoke.align import Word

    lines: dict[int, list] = {}
    for text, start, end, score, i in json.loads(path.read_text(encoding="utf-8"))["words"]:
        lines.setdefault(i, []).append(Word(text, start, end, score))
    return [lines[i] for i in sorted(lines)]


def _mms(song: dict[str, str], kind: str) -> None:
    """MMS forced alignment on a stem; also the two steps after it, as their own variants."""
    from singfit.audio.io import load_audio
    from singfit.karaoke.align import align_words, start_at_phrases, voice_phrases
    from singfit.songs.repeats import retime_repeats

    audio = load_audio(stem(song, kind), 16000)
    raw = align_words(audio, 16000, lyric_lines(song), None, phrases=False)
    tag = "" if kind == "vocals" else f"_{kind}"
    save(song, f"mms{tag}_raw", raw)
    if kind == "vocals":
        phrased = start_at_phrases(raw, *voice_phrases(audio, 16000))
        save(song, "mms_phrases", phrased)
        save(song, "mms_repeats", retime_repeats(raw)[0])
        save(song, "mms_full", retime_repeats(phrased)[0])


def _whisper(song: dict[str, str]) -> None:
    """Whisper on the vocals: alone (its words matched to the lyrics), and as line times for MMS."""
    from singfit.audio.io import load_audio
    from singfit.karaoke.align import align_words, settle_on_hints
    from singfit.karaoke.transcribe import Heard, hear, line_hints, to_lyrics
    from singfit.songs.repeats import retime_repeats

    audio = load_audio(stem(song, "vocals"), 16000)
    cache = WORK / song["name"] / "whisper.json"
    if cache.is_file():
        heard = [Heard(*h) for h in json.loads(cache.read_text(encoding="utf-8"))]
    else:
        heard = hear(audio, song["Language"])
        cache.write_text(
            json.dumps([[h.text, h.start_s, h.end_s] for h in heard]), encoding="utf-8"
        )
    lines = lyric_lines(song)
    timed, share = to_lyrics(heard, lines)
    print(f"  whisper heard {share:.0%} of the lyric words", flush=True)
    save(song, "whisper", timed)
    hints = line_hints(timed)
    guided = settle_on_hints(align_words(audio, 16000, lines, hints, phrases=False), hints)
    save(song, "mms_whisper", guided)
    save(song, "mms_whisper_repeats", retime_repeats(guided)[0])


MARKER = {"mms": "mms_raw", "mms_voices": "mms_voices_raw", "mms_mix": "mms_mix_raw"}
ALIGNERS = {
    "mms": lambda song: _mms(song, "vocals"),
    "mms_voices": lambda song: _mms(song, "voices"),
    "mms_mix": lambda song: _mms(song, "mix"),
    "whisper": _whisper,
}


def align(name: str, *flags: str) -> None:
    redo = "--redo" in flags
    for song in songs():
        if not stem(song, "vocals").is_file():
            continue
        done = WORK / song["name"] / f"pred.{MARKER.get(name, name)}.json"
        if done.is_file() and not redo:
            continue
        started = time.time()
        ALIGNERS[name](song)
        print(f"{name} {song['name']}: {time.time() - started:.0f} s", flush=True)


def score() -> None:
    from singfit.evaluate import TOLERANCE_S, onset_errors

    per_song = []
    pooled: dict[str, dict[str, list]] = {}
    for song in songs():
        ref, line_starts = reference(song)
        for path in sorted((WORK / song["name"]).glob("pred.*.json")):
            variant = path.name[len("pred.") : -len(".json")]
            predicted = [(w.text, w.start_s) for ws in load(path) for w in ws]
            err = onset_errors(predicted, ref, line_starts)
            per_song.append(
                {
                    "variant": variant,
                    "song": song["name"],
                    "language": song["Language"],
                    "words": len(err.words),
                    "aae": round(err.aae, 3),
                    "pco": round(err.pco, 3),
                    "line_aae": round(float(err.lines.mean()), 3) if len(err.lines) else "",
                }
            )
            for key in (variant, f"{variant} [{song['Language'][:2]}]"):
                bucket = pooled.setdefault(key, {"words": [], "lines": [], "songs": set()})
                bucket["words"].append(err.words)
                bucket["lines"].append(err.lines)
                bucket["songs"].add(song["name"])
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "jamendo_songs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_song[0]))
        writer.writeheader()
        writer.writerows(per_song)
    summary = []
    for key, b in sorted(pooled.items()):
        words, lines = np.concatenate(b["words"]), np.concatenate(b["lines"])
        summary.append(
            {
                "variant": key,
                "songs": len(b["songs"]),
                "words": len(words),
                "aae_s": round(float(words.mean()), 3),
                "median_s": round(float(np.median(words)), 3),
                f"within_{TOLERANCE_S}s": round(float(np.mean(words <= TOLERANCE_S)), 3),
                "within_1s": round(float(np.mean(words <= 1.0)), 3),
                "line_aae_s": round(float(lines.mean()), 3),
                f"lines_within_{TOLERANCE_S}s": round(float(np.mean(lines <= TOLERANCE_S)), 3),
            }
        )
    with open(RESULTS / "jamendo.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    keys = list(summary[0])
    print("  ".join(f"{k:>16}" if i else f"{k:<28}" for i, k in enumerate(keys)))
    for row in summary:
        print("  ".join(f"{row[k]!s:>16}" if i else f"{row[k]!s:<28}" for i, k in enumerate(keys)))


if __name__ == "__main__":
    {"separate": separate, "align": align, "score": score}[sys.argv[1]](*sys.argv[2:])
