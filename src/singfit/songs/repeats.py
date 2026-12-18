"""Repeated lyric lines help each other: a chorus line sung four times is heard well most times.

Lines with the same words are sung, nearly always, with the same rhythm and the same tune. So
where one repeat was timed or heard worse than the others:

- `retime_repeats`: its words are put at the offsets (from the line's start) that the clear
  repeats agree on, when they disagree with it by more than `RETIME_S`;
- `place_repeats`: a repeat not heard clearly is put where its clear repeats sit against a
  neighbouring line that repeats with them (the same section, sung again);
- `fill_from_repeats`: where it has far fewer notes than the best repeat, the best repeat's
  notes fill its gaps, in its own key, but only where the voice is heard at that moment.

What makes a repeat worse is measured, not assumed: its alignment confidence, and how much
of it the melody covers.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from statistics import median

from ..karaoke.align import UNSURE_SCORE, Word, line_confidence
from .model import Note

MIN_WORDS = 2  # shorter lines ("Yeah") repeat by chance and say little
RETIME_S = 0.35  # a word further than this from where the other repeats put it is mistimed
FILL_SHARE = 0.6  # a repeat with less sung time than this share of the best one has gaps
ANCHOR_SCORE = 0.2  # place_repeats: the neighbours it goes by must be heard at least this well
AGREE_S = 0.5  # ...and where several pairs say where, they must agree within this
HOLD_S = 0.8  # a line's last word may be held this long after it starts
MIN_GAP_NOTE_S = 0.1  # template notes shorter than this are not copied


def _key(words: list[Word]) -> tuple[str, ...]:
    return tuple(re.sub(r"[^\w']", "", w.text.lower()) for w in words)


def repeat_groups(lines: list[list[Word]]) -> list[list[int]]:
    """Indices of lines sung with the same words, for every set of two or more."""
    groups: dict[tuple[str, ...], list[int]] = {}
    for i, words in enumerate(lines):
        if len(words) >= MIN_WORDS:
            groups.setdefault(_key(words), []).append(i)
    return [g for g in groups.values() if len(g) >= 2]


def retime_repeats(lines: list[list[Word]]) -> tuple[list[list[Word]], int]:
    """Repeated lines whose word times disagree with their clear repeats, retimed by them.

    The template is each word's median offset from the line start over the repeats heard
    clearly (two or more; with one, it only corrects repeats not heard clearly). A repeat is
    retimed when, after the best overall shift, a word is more than RETIME_S from the
    template, and it is either not heard clearly or outvoted (three or more clear repeats,
    so the median is not its own). The retimed line must still fit between its neighbours.
    Returns the lines and how many were retimed.
    """
    out = [list(ws) for ws in lines]
    changed = 0
    for group in repeat_groups(lines):
        clear = [i for i in group if line_confidence(lines[i]) >= UNSURE_SCORE]
        if not clear:
            continue
        n = len(lines[group[0]])

        def offsets(i: int, end: bool = False) -> list[float]:
            start = lines[i][0].start_s
            return [(w.end_s if end else w.start_s) - start for w in lines[i]]

        starts = [median(offsets(i)[j] for i in clear) for j in range(n)]
        ends = [median(offsets(i, end=True)[j] for i in clear) for j in range(n)]
        for i in group:
            own = offsets(i)
            shift = median(o - t for o, t in zip(own, starts, strict=True))
            worst = max(abs(o - t - shift) for o, t in zip(own, starts, strict=True))
            if worst <= RETIME_S:
                continue
            unclear = i not in clear
            if not unclear and len(clear) < 3:
                continue
            base = lines[i][0].start_s + shift
            following = next(
                (lines[k][0].start_s for k in range(i + 1, len(lines)) if lines[k]), None
            )
            if following is not None and base + starts[-1] >= following:
                continue
            before = [lines[k][-1].start_s for k in range(i) if lines[k]]
            if before and base <= before[-1]:
                continue
            words = []
            for j, w in enumerate(lines[i]):
                start = base + starts[j]
                end = base + max(ends[j], starts[j] + 0.05)
                if j + 1 < n:
                    end = min(end, base + starts[j + 1])
                words.append(Word(w.text, round(start, 3), round(end, 3), w.score))
            out[i] = words
            changed += 1
    return out, changed


def place_repeats(
    lines: list[list[Word]], anchor: float = ANCHOR_SCORE, agree: float | None = AGREE_S
) -> tuple[list[list[Word]], int]:
    """Repeats not heard clearly, moved to where their section puts them.

    A line the model barely hears gets squeezed against the line before it (Ordinary World's
    second "Gone away", put on the held end of the line before, 3 s early). Sections repeat
    whole: where a clear repeat of the line starts some time before or after a neighbouring
    line, and this repeat's neighbour has the same words and is heard clearly, this repeat
    starts that same time from its neighbour (the median over every such pair). It moves only
    when that is more than `RETIME_S` away, and only into the room between the line before's
    last word and the line after. The neighbours must be heard well (`ANCHOR_SCORE`) and the
    pairs agree (`AGREE_S`): on JamendoLyrics, trusting any clear neighbour moved six lines,
    three closer and three further; with these, three, two closer and one 0.4 s further (mean
    word error 0.684 s to 0.682 s). Returns the lines and how many moved.
    """
    out = [list(ws) for ws in lines]
    conf = [line_confidence(ws) if ws else 0.0 for ws in lines]
    clear = [c >= UNSURE_SCORE for c in conf]
    moved = 0
    for group in repeat_groups(lines):
        for i in group:
            if clear[i]:
                continue
            wanted = []
            for r in group:
                if r == i or not clear[r]:
                    continue
                for step in (1, -1):
                    ni, nr = i + step, r + step
                    if not (0 <= ni < len(lines) and 0 <= nr < len(lines)):
                        continue
                    if not lines[ni] or not lines[nr] or conf[ni] < anchor or conf[nr] < anchor:
                        continue
                    if _key(lines[ni]) != _key(lines[nr]):
                        continue
                    wanted.append(lines[ni][0].start_s + lines[r][0].start_s - lines[nr][0].start_s)
            if not wanted:
                continue
            if agree is not None and max(wanted) - min(wanted) > agree:
                continue
            shift = median(wanted) - lines[i][0].start_s
            if abs(shift) <= RETIME_S:
                continue
            before = [lines[k][-1].start_s for k in range(i) if lines[k]]
            after = next((lines[k][0].start_s for k in range(i + 1, len(lines)) if lines[k]), None)
            if before and lines[i][0].start_s + shift <= before[-1]:
                continue
            if after is not None and lines[i][-1].end_s + shift > after:
                continue
            out[i] = [
                Word(w.text, round(w.start_s + shift, 3), round(w.end_s + shift, 3), w.score)
                for w in lines[i]
            ]
            moved += 1
    return out, moved


def fill_from_repeats(
    notes: list[Note],
    lines: list[list[Word]],
    heard: Callable[[float, float], bool],
) -> tuple[list[Note], int]:
    """Gaps in the melody of a repeated line, filled from the repeat with the most notes.

    `heard(start, end)` says whether the voice sounds then: a note is only copied where it
    does, so a repeat the singer really cut short stays short. The copied notes are moved
    into the repeat's own key, measured on the notes both have (a last chorus a step up).
    Not on the pitch heard in the voice track where they go: where a line has no notes of its
    own, it is often because an instrument drowned it there (Legendary Iron Hood 3:20, a
    guitar), and the pitch heard is the instrument's.
    Returns the notes and how many were added.
    """
    added: list[Note] = []

    def window(i: int) -> tuple[float, float]:
        start = lines[i][0].start_s
        end = lines[i][-1].start_s + HOLD_S
        following = next((lines[k][0].start_s for k in range(i + 1, len(lines)) if lines[k]), None)
        return start, min(end, following) if following is not None else end

    def inside(i: int) -> list[Note]:
        a, b = window(i)
        return [x for x in notes if a <= x.start_s < b]

    def sung(ns: list[Note]) -> float:
        return sum(x.dur_s for x in ns)

    for group in repeat_groups(lines):
        clear = [i for i in group if line_confidence(lines[i]) >= UNSURE_SCORE]
        if not clear:
            continue
        best = max(clear, key=lambda i: sung(inside(i)))
        template = inside(best)
        t0 = lines[best][0].start_s
        if not template:
            continue
        for i in group:
            own = inside(i)
            if i == best or sung(own) >= FILL_SHARE * sung(template):
                continue
            s0 = lines[i][0].start_s
            a, b = window(i)
            diffs = []
            for t in template:
                at = s0 + (t.start_s - t0) + t.dur_s / 2
                match = next((x for x in own if x.start_s <= at < x.end_s), None)
                if match is not None:
                    diffs.append(match.pitch - t.pitch)
            shift = round(median(diffs)) if len(diffs) >= 2 else 0
            for t in template:
                start = s0 + (t.start_s - t0)
                end = start + t.dur_s
                if t.dur_s < MIN_GAP_NOTE_S or start < a or end > b:
                    continue
                # Any note sounding then, also one begun before the line: a voice sings one
                # note at a time.
                if any(x.start_s < end and x.end_s > start for x in notes + added):
                    continue
                if heard(start, end):
                    added.append(Note(start_s=start, dur_s=t.dur_s, pitch=t.pitch + shift))
    return sorted(notes + added, key=lambda x: x.start_s), len(added)
