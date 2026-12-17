"""Forced alignment: time every word of known lyrics against an isolated vocal.

A speech model (torchaudio's MMS_FA, a wav2vec2 CTC model made for alignment) gives, for each
20 ms frame, the probability of each letter. The best path of the lyrics' letters through
those frames gives when each word starts. A wildcard between lines absorbs singing that is
not in the text (ad-libs, backing vocals).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import SingfitError

CHUNK_S = 30.0  # the model is run on pieces this long...
OVERLAP_S = 2.0  # ...overlapping by this much, so no word sits on an edge
FRAME_S = 0.02  # the model's time step
HINT_SLACK_S = 2.0  # with rough line times: how far a line may sit from its hint
HINT_LAST_S = 12.0  # ...and how long the last line may run
UNSURE_SCORE = 0.1  # lines heard below this confidence are probably misplaced


@dataclass(frozen=True, slots=True)
class Word:
    text: str  # as written in the lyrics
    start_s: float
    end_s: float
    score: float  # 0..1, how confidently the model heard it there


def read_lyrics(text: str) -> tuple[list[list[str]], list[float] | None]:
    """Plain lyrics as lines of words, and each line's rough start time if the text has them.

    Accepts plain text or .lrc. Line times of an .lrc are kept as hints (only when every line
    has one); word tags and header lines are dropped.
    """
    lines, hints = [], []
    for raw in text.splitlines():
        m = re.match(r"\s*\[(\d+):(\d+(?:\.\d+)?)\]", raw)
        line = re.sub(r"\[[^\]]*\]|<\d+:\d+(?:\.\d+)?>", "", raw).strip()
        words = line.split()
        if words:
            lines.append(words)
            hints.append(int(m.group(1)) * 60 + float(m.group(2)) if m else None)
    complete = bool(hints) and all(h is not None for h in hints)
    return lines, (hints if complete else None)


def spell(word: str, labels: dict[str, int]) -> list[int]:
    """The letters of a word the model knows (lower case, no punctuation or digits)."""
    w = word.lower().replace("’", "'")
    return [labels[c] for c in w if c in labels and c not in "-*"]


def emissions(mono16k: np.ndarray, model, device: str) -> np.ndarray:
    """Per-frame letter log-probabilities for the whole recording, computed in chunks."""
    import torch

    sr = 16000
    size, step = int(CHUNK_S * sr), int((CHUNK_S - OVERLAP_S) * sr)
    parts = []
    with torch.inference_mode():
        for start in range(0, max(len(mono16k) - int(OVERLAP_S * sr), 1), step):
            piece = torch.from_numpy(mono16k[start : start + size]).to(device)[None]
            out, _ = model(piece)
            parts.append((start, out[0].float().cpu().numpy()))
    frame = sr * 0.02  # samples per frame
    total = int(len(mono16k) / frame)
    result = None
    half = int(OVERLAP_S / 2 / 0.02)
    for i, (start, em) in enumerate(parts):
        if result is None:
            result = np.full((total + 1, em.shape[1]), -30.0, dtype=np.float32)
        a = int(round(start / frame))
        lo = half if i > 0 else 0  # drop the unreliable start of every later chunk
        em = em[lo:]
        n = min(len(em), result.shape[0] - (a + lo))
        if n > 0:
            result[a + lo : a + lo + n] = em[:n]
    return result


def align_words(
    vocals: np.ndarray, sr: int, lines: list[list[str]], hints: list[float] | None = None
) -> list[list[Word]]:
    """Time each word of `lines` in the vocal recording (mono or (2, samples)).

    `hints` are rough start times per line, if known; each line is then searched near its own.
    """
    try:
        import librosa
        import torch
        import torchaudio
        from torchaudio.pipelines import MMS_FA as bundle
    except ImportError as e:
        raise SingfitError(
            "aligning lyrics needs extra packages: run `uv sync --extra separate`"
        ) from e

    mono = np.asarray(vocals, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=0)
    if sr != bundle.sample_rate:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=bundle.sample_rate)
    peak = float(np.max(np.abs(mono))) or 1.0
    mono = mono / peak

    labels = {c: i for i, c in enumerate(bundle.get_labels(star="*"))}
    star = labels["*"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = bundle.get_model(with_star=True).to(device).eval()
    try:
        em = emissions(mono, model, device)
    except RuntimeError:
        model = model.to("cpu")
        em = emissions(mono, model, "cpu")

    spans: dict[tuple[int, int], list[float]] = {}

    def run(first_line: int, last_line: int, f0: int, f1: int) -> None:
        """Align lines first_line..last_line (inclusive) inside frames f0..f1."""
        tokens: list[int] = [star]
        owners: list[tuple[int, int] | None] = [None]  # (line, word) of each token
        for li in range(first_line, last_line + 1):
            for wi, word in enumerate(lines[li]):
                for t in spell(word, labels):
                    tokens.append(t)
                    owners.append((li, wi))
            tokens.append(star)
            owners.append(None)
        piece = em[f0:f1]
        if len(tokens) <= 2:
            return
        if len(tokens) > piece.shape[0]:
            raise SingfitError("the lyrics are longer than the recording can hold")
        path, scores = torchaudio.functional.forced_align(
            torch.from_numpy(piece)[None], torch.tensor([tokens], dtype=torch.int32), blank=0
        )
        path, scores = path[0].numpy(), scores[0].exp().numpy()
        # Every frame where the label changes to a non-blank one starts the next token.
        k, prev = -1, 0
        for f, lab in enumerate(path):
            if lab != 0 and (lab != prev or tokens[k] != lab):
                k += 1
            prev = lab
            if lab == 0 or k < 0 or k >= len(owners) or owners[k] is None:
                continue
            t = (f0 + f) * FRAME_S
            span = spans.setdefault(owners[k], [t, t, 0.0, 0.0])
            span[1] = t + FRAME_S
            span[2] += float(scores[f])
            span[3] += 1.0

    if hints is None:
        run(0, len(lines) - 1, 0, em.shape[0])
    else:
        # Rough line times keep each line inside its own window, so a passage the model
        # cannot follow (ad-libs over backing vocals) does not derail the lines after it.
        prev_end = 0
        for li, hint in enumerate(hints):
            nxt = hints[li + 1] if li + 1 < len(hints) else hint + HINT_LAST_S
            f0 = max(int((hint - HINT_SLACK_S) / FRAME_S), 0, prev_end)  # never before the last
            f1 = min(int((max(nxt, hint) + HINT_SLACK_S) / FRAME_S), em.shape[0])
            try:
                run(li, li, f0, f1)
            except SingfitError:
                continue  # more letters than the window holds: left untimed, placed below
            ends = [spans[(li, w)][1] for w in range(len(lines[li])) if (li, w) in spans]
            if ends:
                prev_end = int(max(ends) / FRAME_S)

    out: list[list[Word]] = []
    last_end = 0.0
    for li, words in enumerate(lines):
        row = []
        if hints is not None:
            last_end = (
                max(last_end, hints[li])
                if not any((li, w) in spans for w in range(len(words)))
                else last_end
            )
        for wi, word in enumerate(words):
            s = spans.get((li, wi))
            if s is None:  # a word with no letters the model knows: place it after the last one
                row.append(Word(word, last_end, last_end, 0.0))
                continue
            row.append(Word(word, s[0], s[1], s[2] / max(s[3], 1.0)))
            last_end = s[1]
        out.append(row)
    return out


def _stamp(t: float) -> str:
    t = max(t, 0.0)
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def to_lrc(lines: list[list[Word]]) -> str:
    """LRC text with a time for each line and for each word."""
    rows = []
    for words in lines:
        if not words:
            continue
        body = " ".join(f"<{_stamp(w.start_s)}>{w.text}" for w in words)
        rows.append(f"[{_stamp(words[0].start_s)}]{body}")
    return "\n".join(rows) + "\n"


def align_file(vocals_path: str | Path, lyrics_path: str | Path, out_path: str | Path):
    """Align a lyrics text (or untimed/rough .lrc) to a vocal recording; write a word-timed .lrc."""
    from ..audio.io import load_audio

    text = Path(lyrics_path).read_text(encoding="utf-8-sig", errors="replace")
    lines, hints = read_lyrics(text)
    if not lines:
        raise SingfitError(f"{Path(lyrics_path).name}: no lyrics found")
    words = align_words(load_audio(vocals_path, 16000), 16000, lines, hints)
    Path(out_path).write_text(to_lrc(words), encoding="utf-8")
    return words


def line_confidence(words: list[Word]) -> float:
    return float(np.mean([w.score for w in words])) if words else 0.0
