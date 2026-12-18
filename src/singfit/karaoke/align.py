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
HINT_TRUST_S = 1.0  # a line found further than this from its given time is put at that time
UNSURE_SCORE = 0.1  # lines heard below this confidence are probably misplaced
# Where the isolated voice is silent no word can be sung. A frame is silent when it is this far
# below the voice's loud level and not within SILENT_PAD_S of a sounding frame (consonants
# are quiet, but they sit next to vowels).
SILENT_DB = 35.0  # quieter than this below the voice's loud level is silence: soft singing is not
SILENT_PAD_S = 0.15
LOUD_PERCENTILE = 95.0
IMPOSSIBLE = -30.0  # log-probability given to a letter in a silent frame
WORD_MARGIN_S = 0.5  # singing may start this long before a line's first letter or end after
# A line not heard clearly is looked for again as one compact unit (`place_unclear`): in
# windows this many times its expected length, stepped through the gap it must be in.
PLACE_SLACK = 2.0
PLACE_MIN_S = 1.5
PLACE_STEP_S = 0.2

Spans = dict[tuple[int, int], list[float]]  # (line, word) -> [start s, end s, score sum, frames]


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
        if any(c.isalnum() for c in line):  # not a blank line or a "..." placeholder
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


def silent_frames(mono: np.ndarray, sr: int, frames: int) -> np.ndarray:
    """For each FRAME_S step of the recording: True where the voice is silent."""
    size = int(round(FRAME_S * sr))
    usable = min(len(mono) // size, frames)
    silent = np.ones(frames, dtype=bool)
    if usable == 0:
        return silent
    rms = np.sqrt(np.mean(np.square(mono[: usable * size].reshape(usable, size)), axis=1))
    loud = float(np.percentile(rms, LOUD_PERCENTILE))
    sounding = rms >= loud * 10 ** (-SILENT_DB / 20) if loud > 0 else np.zeros(usable, bool)
    pad = int(round(SILENT_PAD_S / FRAME_S))
    near = np.convolve(sounding, np.ones(2 * pad + 1), mode="same") > 0
    silent[:usable] = ~near
    return silent


def forbid_letters(em: np.ndarray, silent: np.ndarray, keep: tuple[int, ...]) -> np.ndarray:
    """Emissions in which silent frames can only hold the `keep` labels (blank, wildcard)."""
    out = em.copy()
    letters = np.ones(em.shape[1], dtype=bool)
    letters[list(keep)] = False
    rows = np.flatnonzero(silent[: len(em)])
    out[np.ix_(rows, np.flatnonzero(letters))] = IMPOSSIBLE
    return out


def span_confidence(spans: Spans, line: int, words: int) -> float:
    """Mean word score of a line, as `line_confidence` gives for the finished words."""
    got = [spans[(line, w)] for w in range(words) if (line, w) in spans]
    return sum(s[2] / max(s[3], 1.0) for s in got) / words if words else 0.0


def place_unclear(lines: list[list[str]], spans: Spans, frames: int, align, letters) -> Spans:
    """Spans in which lines not heard clearly are placed again, each as one compact unit.

    One pass over the whole song lets such a line stretch: a word lands on one repeat of a
    hook, the next word on a later repeat. Here each unclear line is tried in short windows
    across the gap between its clear neighbours, and the placements that score best while
    staying in order are kept, if together they beat what was there.

    `align(first, last, f0, f1)` aligns lines first..last inside frames f0..f1 and returns
    their spans; `letters(line)` is how many letters of the line the model knows.
    """
    conf = [span_confidence(spans, i, len(ws)) for i, ws in enumerate(lines)]
    clear = [c >= UNSURE_SCORE for c in conf]

    def bounds(i: int) -> tuple[float, float] | None:
        got = [spans[(i, w)] for w in range(len(lines[i])) if (i, w) in spans]
        return (min(s[0] for s in got), max(s[1] for s in got)) if got else None

    paces = [
        (b[1] - b[0]) / letters(i)
        for i in range(len(lines))
        if clear[i] and letters(i) and (b := bounds(i))
    ]
    if not paces:
        return spans
    pace = float(np.median(paces))  # seconds per letter where the singing was heard clearly
    out = dict(spans)
    i = 0
    while i < len(lines):
        if clear[i] or not letters(i):
            i += 1
            continue
        j = i
        while j + 1 < len(lines) and not clear[j + 1] and letters(j + 1):
            j += 1
        before = next((bounds(k) for k in range(i - 1, -1, -1) if clear[k] and bounds(k)), None)
        after = next((bounds(k) for k in range(j + 1, len(lines)) if clear[k] and bounds(k)), None)
        lo = int(before[1] / FRAME_S) if before else 0
        hi = int(after[0] / FRAME_S) if after else frames
        # Every way to place each line: (start s, end s, confidence, its spans).
        options: list[list[tuple[float, float, float, Spans]]] = []
        for li in range(i, j + 1):
            size = int(max(PLACE_MIN_S, letters(li) * pace * PLACE_SLACK) / FRAME_S)
            starts = range(lo, max(hi - size, lo) + 1, int(PLACE_STEP_S / FRAME_S))
            found = []
            for f0 in starts:
                try:
                    got = align(li, li, f0, min(f0 + size, hi))
                except SingfitError:
                    continue
                if got:
                    a = min(s[0] for s in got.values())
                    b = max(s[1] for s in got.values())
                    found.append((a, b, span_confidence(got, li, len(lines[li])), got))
            options.append(found)
        if all(options):
            # Best total confidence with every line after the one before it.
            best: list[list[tuple[float, int]]] = []  # per line, per option: (total, previous)
            for n, found in enumerate(options):
                row = []
                for a, _, c, _ in found:
                    prev = (
                        [
                            (best[n - 1][k][0], k)
                            for k, (_, b, _, _) in enumerate(options[n - 1])
                            if b <= a + 1e-9
                        ]
                        if n
                        else [(0.0, -1)]
                    )
                    row.append((max(prev)[0] + c, max(prev)[1]) if prev else (-1.0, -1))
                best.append(row)
            total, k = max((t, k) for k, (t, _) in enumerate(best[-1]))
            if total > sum(conf[i : j + 1]):
                for n in range(len(options) - 1, -1, -1):
                    li = i + n
                    for key in [key for key in out if key[0] == li]:
                        del out[key]
                    out.update(options[n][k][3])
                    k = best[n][k][1]
        i = j + 1
    return out


def align_words(
    vocals: np.ndarray,
    sr: int,
    lines: list[list[str]],
    hints: list[float] | None = None,
    phrases: bool = False,
) -> list[list[Word]]:
    """Time each word of `lines` in the vocal recording (mono or (2, samples)).

    `hints` are rough start times per line, if known; each line is then searched near its own.
    `phrases`: move barely heard lines to where the voice starts a phrase (`start_at_phrases`).
    Off by default: on JamendoLyrics it made word starts worse in five songs of nine (mean
    error 0.33 s to 0.43 s) while it fixed one flagged line of Ordinary World.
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
    em = forbid_letters(em, silent_frames(mono, bundle.sample_rate, len(em)), (0, star))

    spans: Spans = {}

    def run(first_line: int, last_line: int, f0: int, f1: int) -> Spans:
        """Align lines first_line..last_line (inclusive) inside frames f0..f1."""
        found: Spans = {}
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
            return found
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
            span = found.setdefault(owners[k], [t, t, 0.0, 0.0])
            span[1] = t + FRAME_S
            span[2] += float(scores[f])
            span[3] += 1.0
        return found

    if hints is None:
        spans.update(run(0, len(lines) - 1, 0, em.shape[0]))
    else:
        # Rough line times keep each line inside its own window, so a passage the model
        # cannot follow (ad-libs over backing vocals) does not derail the lines after it.
        prev_end = 0
        for li, hint in enumerate(hints):
            nxt = hints[li + 1] if li + 1 < len(hints) else hint + HINT_LAST_S
            f0 = max(int((hint - HINT_SLACK_S) / FRAME_S), 0, prev_end)  # never before the last
            f1 = min(int((max(nxt, hint) + HINT_SLACK_S) / FRAME_S), em.shape[0])
            try:
                spans.update(run(li, li, f0, f1))
            except SingfitError:
                continue  # more letters than the window holds: left untimed, placed below
            ends = [spans[(li, w)][1] for w in range(len(lines[li])) if (li, w) in spans]
            if ends:
                prev_end = int(max(ends) / FRAME_S)

    spans = place_unclear(
        lines, spans, em.shape[0], run, lambda li: sum(len(spell(w, labels)) for w in lines[li])
    )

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
    return start_at_phrases(out, *voice_phrases(mono, bundle.sample_rate)) if phrases else out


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


def sung_spans(lines: list[list[Word]]) -> list[tuple[float, float]]:
    """The stretches of the song in which the lyrics are sung, as (start, end) in seconds.

    A line heard clearly covers its own words, plus a margin. A line not heard clearly is
    somewhere between its clear neighbours, so it covers everything between them.
    """
    clear = [bool(ws) and line_confidence(ws) >= UNSURE_SCORE for ws in lines]
    spans: list[tuple[float, float]] = []
    for i, words in enumerate(lines):
        if not words:
            continue
        if clear[i]:
            spans.append((words[0].start_s - WORD_MARGIN_S, words[-1].end_s + WORD_MARGIN_S))
            continue
        before = [lines[j][-1].end_s for j in range(i) if clear[j]]
        after = [lines[j][0].start_s for j in range(i + 1, len(lines)) if clear[j]]
        spans.append((before[-1] if before else 0.0, after[0] if after else float("inf")))
    return spans


PHRASE_DB = 30.0  # the voice sounds within this of its loud level...
PHRASE_REST_S = 0.25  # ...and a phrase starts after at least this long without it
MID_PHRASE_S = 1.0  # a line starting after this long of continuous singing starts mid-phrase
MOVE_SCORE = 0.2  # only lines heard less clearly than this are moved


def voice_phrases(mono: np.ndarray, sr: int) -> tuple[list[float], np.ndarray]:
    """(times where the voice starts again after a rest, per FRAME_S: whether it sounds)."""
    size = int(round(FRAME_S * sr))
    n = len(mono) // size
    if n == 0:
        return [], np.zeros(0, bool)
    rms = np.sqrt(np.mean(np.square(mono[: n * size].reshape(n, size)), axis=1))
    loud = float(np.percentile(rms, LOUD_PERCENTILE))
    sounding = rms >= loud * 10 ** (-PHRASE_DB / 20) if loud > 0 else np.zeros(n, bool)
    rest = int(round(PHRASE_REST_S / FRAME_S))
    starts = [
        i * FRAME_S for i in range(rest, n) if sounding[i] and not sounding[i - rest : i].any()
    ]
    return starts, sounding


def start_at_phrases(
    lines: list[list[Word]], starts: list[float], sounding: np.ndarray
) -> list[list[Word]]:
    """Barely heard lines starting mid-phrase, moved to the next phrase start before the next line.

    A line the model could not hear (an echo, a line the lyrics give differently from how it
    is sung) gets squeezed onto the end of the singing before it: a held vowel, a backing
    phrase. Sung lines start after a breath, so when such a line starts after more than
    MID_PHRASE_S of continuous singing, and the voice starts again after a rest before the
    next line, the line starts there, its words spread at the pace of the clear lines.
    """
    if not starts or not len(sounding):
        return lines
    clear = [ws for ws in lines if ws and line_confidence(ws) >= UNSURE_SCORE]
    paces = [
        (ws[-1].end_s - ws[0].start_s) / sum(len(w.text) for w in ws)
        for ws in clear
        if ws[-1].end_s > ws[0].start_s
    ]
    pace = float(np.median(paces)) if paces else 0.08
    out = [list(ws) for ws in lines]
    for i, words in enumerate(lines):
        if not words or line_confidence(words) >= MOVE_SCORE:
            continue
        at = int(words[0].start_s / FRAME_S)
        run = 0
        while at - run - 1 >= 0 and at - run - 1 < len(sounding) and sounding[at - run - 1]:
            run += 1
        if run * FRAME_S < MID_PHRASE_S:
            continue
        following = next((ws[0].start_s for ws in out[i + 1 :] if ws), None)
        if following is None:
            continue  # the last line: nothing bounds where it could go
        start = next((s for s in starts if words[0].start_s < s < following), None)
        if start is None:
            continue
        letters = [max(len(w.text), 1) for w in words]
        each = min(pace, max(following - start - 0.1, 0.0) / sum(letters))
        row = []
        for w, n in zip(words, letters, strict=True):
            row.append(Word(w.text, round(start, 3), round(start + n * each, 3), w.score))
            start += n * each
        out[i] = row
    return out


def settle_on_hints(lines: list[list[Word]], hints: list[float]) -> list[list[Word]]:
    """Lines not heard clearly, or heard far from their given times, put at those times.

    Where the model cannot hear a line, a given line time is the best there is. And a line
    heard well but far from its time is usually a repeat of the same words (the next chorus
    line). Such a line then starts at its time and its words are spread by their length, at
    the pace of the lines that were heard, ending before the next line's time. Scores stay.
    """
    clear = [
        bool(ws)
        and line_confidence(ws) >= UNSURE_SCORE
        and abs(ws[0].start_s - hint) <= HINT_TRUST_S
        for ws, hint in zip(lines, hints, strict=True)
    ]
    paces = [
        (ws[-1].end_s - ws[0].start_s) / sum(len(w.text) for w in ws)
        for ws, ok in zip(lines, clear, strict=True)
        if ok and ws[-1].end_s > ws[0].start_s
    ]
    pace = float(np.median(paces)) if paces else 0.08  # seconds per letter
    out = []
    for i, (words, hint) in enumerate(zip(lines, hints, strict=True)):
        if clear[i] or not words:
            out.append(words)
            continue
        letters = [max(len(w.text), 1) for w in words]
        room = hints[i + 1] - hint - 0.1 if i + 1 < len(hints) else float("inf")
        each = max(min(pace, room / sum(letters)), 0.0)
        at, row = hint, []
        for w, n in zip(words, letters, strict=True):
            row.append(Word(w.text, at, at + n * each, w.score))
            at += n * each
        out.append(row)
    return out
