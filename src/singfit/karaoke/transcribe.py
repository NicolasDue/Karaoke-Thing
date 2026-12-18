"""Whisper: what is actually sung, each word with a time; a second opinion for the lyrics timing.

Forced alignment (`align.py`) places the given words wherever they fit best, even where they
are not sung. Whisper (OpenAI's large-v3-turbo) listens without the lyrics: the words it hears
and the given lyrics are matched, and the matched words are anchors heard independently of the
forced alignment; `line_hints` turns them into a time per line.

Used by the benchmark only (bench/jamendo.py): on JamendoLyrics none of three ways of
combining it with forced alignment beat forced alignment alone (DESIGN.md §24.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..evaluate import match_words
from .align import Word

MODEL_DIR = Path.home() / ".cache" / "singfit" / "models" / "whisper-large-v3-turbo"
SAMPLE_RATE = 16000

_cache: dict[str, object] = {}


@dataclass(frozen=True)
class Heard:
    text: str
    start_s: float
    end_s: float


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def hear(
    mono16k: np.ndarray, language: str | None = None, model_dir: Path | None = None
) -> list[Heard]:
    """The words Whisper hears in a voice recording at 16 kHz, with start and end times."""
    import torch
    from transformers import pipeline

    model_dir = model_dir or MODEL_DIR
    key = str(model_dir)
    if key not in _cache:
        device = _device()
        _cache[key] = pipeline(
            "automatic-speech-recognition",
            model=str(model_dir),
            device=device,
            dtype=torch.float16 if device == "mps" else torch.float32,
        )
    asr = _cache[key]
    kwargs = {"task": "transcribe"}
    if language:
        kwargs["language"] = language.lower()
    out = asr(
        {"raw": np.asarray(mono16k, dtype=np.float32), "sampling_rate": SAMPLE_RATE},
        chunk_length_s=30,
        # One 30 s piece at a time: in batches of 4, word timestamps on Apple's GPU grew past
        # 18 GB on a 16 GB machine (it swapped for 40 min without finishing a song); one at a
        # time a whole song takes about a quarter of its length, in under 8 GB.
        batch_size=1,
        return_timestamps="word",
        generate_kwargs=kwargs,
    )
    if _device() == "mps":
        torch.mps.empty_cache()  # what the song needed is not kept for the next
    words = []
    for chunk in out.get("chunks", []):
        start, end = chunk["timestamp"]
        text = chunk["text"].strip()
        if text and start is not None:
            words.append(Heard(text, float(start), float(end if end is not None else start)))
    return words


def to_lyrics(heard: list[Heard], lines: list[list[str]]) -> tuple[list[list[Word]], float]:
    """The lyrics timed by what Whisper heard; and the share of lyric words it heard.

    Matched words take Whisper's times (score 1). The others are spread by length over the gap
    between the end of the heard word before and the start of the one after (score 0).
    Whisper's words are split on spaces first, so "don't stop" heard as one chunk still
    matches two lyric words.
    """
    pieces: list[Heard] = []
    for h in heard:
        parts = h.text.split()
        step = (h.end_s - h.start_s) / max(len(parts), 1)
        pieces += [
            Heard(p, h.start_s + i * step, h.start_s + (i + 1) * step) for i, p in enumerate(parts)
        ]
    flat = [w for line in lines for w in line]
    pairs = dict((j, i) for i, j in match_words([p.text for p in pieces], flat))
    known = sorted(pairs)
    starts = np.full(len(flat), np.nan)
    ends = np.full(len(flat), np.nan)
    for j, i in pairs.items():
        starts[j], ends[j] = pieces[i].start_s, pieces[i].end_s
    weight = np.array([max(len(w), 1) for w in flat], dtype=float)
    if known:
        # Seconds per letter of the heard words, for words before the first or after the last.
        spans = [(ends[j] - starts[j]) / weight[j] for j in known if ends[j] > starts[j]]
        pace = float(np.median(spans)) if spans else 0.08
        bounds = [(-1, None)] + [(j, None) for j in known] + [(len(flat), None)]
        for (a, _), (b, _) in zip(bounds, bounds[1:], strict=False):
            run = list(range(a + 1, b))
            if not run:
                continue
            letters = weight[run]
            if a < 0:  # before the first heard word: back from it, at the heard pace
                t1 = starts[b]
                t0 = max(0.0, t1 - pace * letters.sum())
            elif b >= len(flat):  # after the last heard word: on from it
                t0 = ends[a]
                t1 = t0 + pace * letters.sum()
            else:  # between two heard words: in the gap from one's end to the other's start
                t0, t1 = ends[a], max(starts[b], ends[a])
            edges = t0 + (t1 - t0) * np.concatenate([[0.0], np.cumsum(letters)]) / letters.sum()
            starts[run], ends[run] = edges[:-1], edges[1:]
    else:
        starts = ends = np.zeros(len(flat))
    out, k = [], 0
    for line in lines:
        row = []
        for w in line:
            row.append(
                Word(
                    w, float(starts[k]), float(max(ends[k], starts[k])), 1.0 if k in pairs else 0.0
                )
            )
            k += 1
        out.append(row)
    return out, len(pairs) / max(len(flat), 1)


def line_hints(timed: list[list[Word]]) -> list[float]:
    """A rough start for every line, from Whisper's timing: its first heard word, moved back.

    A line whose first word was not heard starts where its first heard word does, less the
    words before it at the pace of the line; a line with no heard word, where `to_lyrics`
    spread it. The hints never go back in time.
    """
    hints = []
    for words in timed:
        heard = [i for i, w in enumerate(words) if w.score > 0]
        if not heard:
            hints.append(words[0].start_s)
            continue
        i = heard[0]
        pace = (words[-1].end_s - words[0].start_s) / max(sum(len(w.text) for w in words), 1)
        hints.append(words[i].start_s - pace * sum(len(w.text) for w in words[:i]))
    return [float(h) for h in np.maximum.accumulate(np.maximum(hints, 0.0))] if hints else []
