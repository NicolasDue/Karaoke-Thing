"""Measuring timed lyrics against reference word times (benchmarks, and the singer's flags).

The measures are the usual ones for lyrics alignment: the average absolute error of word
starts (AAE, in seconds) and the share of words starting within 0.3 s of the reference (PCO,
"percentage of correct onsets"). Line starts are measured too: they are what the karaoke shows
first, in big letters.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

TOLERANCE_S = 0.3


def norm(word: str) -> str:
    """A word as compared: lower case, letters and digits only."""
    return re.sub(r"[^\w]", "", word.lower().replace("’", "'")).replace("_", "")


def match_words(predicted: Sequence[str], reference: Sequence[str]) -> list[tuple[int, int]]:
    """Pairs (predicted index, reference index) of the same words in the same order: as many
    as can be (a longest common subsequence).

    Not difflib's matcher: it takes the longest runs first, and in a song whose chorus comes
    back it can pair a heard chorus with the wrong repeat, squeezing everything between.
    """
    a, b = [norm(w) for w in predicted], [norm(w) for w in reference]
    if a == b:
        return [(i, i) for i in range(len(a))]
    if not a or not b:
        return []
    ids: dict[str, int] = {}
    bb = np.array([ids.setdefault(w, len(ids)) for w in b])
    # table[i, j]: most words matched between a[:i] and b[:j]; a row is a running maximum.
    table = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    for i, w in enumerate(a, 1):
        same = bb == ids.get(w, -1)
        row = np.maximum(table[i - 1, 1:], np.where(same, table[i - 1, :-1] + 1, 0))
        table[i, 1:] = np.maximum.accumulate(row)
    pairs = []
    i, j = len(a), len(b)
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and table[i, j] == table[i - 1, j - 1] + 1:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif table[i - 1, j] >= table[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


@dataclass(frozen=True)
class Errors:
    words: np.ndarray  # absolute start error of each matched word, seconds
    lines: np.ndarray  # absolute start error of each line's first word, seconds

    @property
    def aae(self) -> float:
        return float(np.mean(self.words)) if len(self.words) else float("nan")

    @property
    def pco(self) -> float:
        return float(np.mean(self.words <= TOLERANCE_S)) if len(self.words) else float("nan")


def onset_errors(
    predicted: Sequence[tuple[str, float]],
    reference: Sequence[tuple[str, float]],
    line_starts: Sequence[int] = (),
) -> Errors:
    """Start errors of predicted (word, start) against reference (word, start).

    `line_starts` are the reference indices of each line's first word.
    """
    pairs = match_words([w for w, _ in predicted], [w for w, _ in reference])
    errors = {j: abs(predicted[i][1] - reference[j][1]) for i, j in pairs}
    words = np.array(list(errors.values()), dtype=float)
    lines = np.array([errors[j] for j in line_starts if j in errors], dtype=float)
    return Errors(words=words, lines=lines)
