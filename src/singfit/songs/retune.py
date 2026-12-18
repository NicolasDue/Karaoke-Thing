"""Notes moved to the pitch heard in the voice, where two independent listeners agree on it.

The note transcriber (SOME) is sometimes a few semitones off what is sung. Two pitch trackers
that work in unrelated ways are asked what they hear over each note: the karaoke page's own
(YIN, `karaoke.heard`, on the waveform's period) and RMVPE (a neural network on the spectrum).
Where both hear the voice more than `OFF_ST` from the note and within `AGREE_ST` of each
other, the note is moved there, in the octave RMVPE hears (the page's tracker is often an
octave out, and the page does not mind octaves). One tracker alone is not believed: the
page's is thrown by a strong overtone or another voice in the stem for whole notes at a time
(on nine songs it heard 2 to 8% of the sung time away from a note that RMVPE confirmed).

A long note is asked about piece by piece (`PIECE_S`): the transcriber sometimes writes one
note over a held syllable whose pitch steps or falls (Down Under 2:01, "Bombay": a note at G3
for 1.4 s, sung on D4 for its first half second), and the pieces that are heard elsewhere
become notes of their own.

Found by grading the original singer's own voice with the page (`bench/self_score.py`): on
nine songs, 1 to 5% of the sung time was on notes that both trackers placed elsewhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .model import Note

OFF_ST = 1.0  # both hear the voice further than this from the note
AGREE_ST = 0.7  # and this close to each other
MIN_FRAMES = 3  # frames of each tracker inside the note
MIN_VOICED = 0.5  # share of the note in which each tracker hears a pitch
FAR_ST = 7  # RMVPE's octave is taken up to this many semitones from the note
PIECE_S = 0.25  # a note of two or more of these is judged in pieces about this long


def _pieces(notes: Sequence[Note]) -> tuple[list[Note], list[int]]:
    """(the notes with the long ones cut in equal pieces, the index of each piece's note)."""
    pieces, of = [], []
    for i, n in enumerate(notes):
        k = max(1, int(n.dur_s / PIECE_S))
        for j in range(k):
            pieces.append(replace(n, start_s=n.start_s + j * n.dur_s / k, dur_s=n.dur_s / k))
            of.append(i)
    return pieces, of


def _offsets(
    notes: Sequence[Note], times: np.ndarray, midi: np.ndarray, fold: bool
) -> list[float | None]:
    """For each note, the median of the pitch heard in it minus the note's (`fold`: brought to
    the octave around the note); None where fewer than `MIN_FRAMES` frames, or under
    `MIN_VOICED` of them, have a pitch."""
    out: list[float | None] = []
    for n in notes:
        a, b = np.searchsorted(times, [n.start_s, n.start_s + n.dur_s])
        heard = midi[a:b]
        heard = heard[~np.isnan(heard)]
        if len(heard) < MIN_FRAMES or len(heard) < MIN_VOICED * (b - a):
            out.append(None)
            continue
        off = heard - n.pitch
        out.append(float(np.median(off - 12 * np.round(off / 12) if fold else off)))
    return out


def retuned(
    notes: Sequence[Note], page: Sequence[float | None], net: Sequence[float | None]
) -> tuple[list[Note], int]:
    """(notes, how many moved), given what each tracker hears against each note (`_offsets`):
    `page` in any octave, `net` (RMVPE) in the octave it hears."""
    out, moved = [], 0
    for n, a, b in zip(notes, page, net, strict=True):
        if a is None or b is None:
            out.append(n)
            continue
        gap = a - b
        gap -= 12 * round(gap / 12)  # the page's tracker against RMVPE, octaves apart or not
        near = b - 12 * round(b / 12)  # RMVPE against the note, octaves apart or not
        step = round(b + gap / 2)
        if abs(step) > FAR_ST:  # so far, RMVPE's octave is in doubt too: the note's is kept
            step -= 12 * round(step / 12)
        if abs(gap) > AGREE_ST or abs(near) <= OFF_ST or abs(near + gap) <= OFF_ST or step == 0:
            out.append(n)
            continue
        out.append(replace(n, pitch=n.pitch + step))
        moved += 1
    return out, moved


def _joined(pieces: Sequence[Note], of: Sequence[int]) -> list[Note]:
    """Pieces of one note that ended at the same pitch, back as one note."""
    out: list[Note] = []
    last = -1
    for n, i in zip(pieces, of, strict=True):
        if i == last and out[-1].pitch == n.pitch:
            out[-1] = replace(out[-1], dur_s=n.start_s + n.dur_s - out[-1].start_s)
        else:
            out.append(n)
        last = i
    return out


def retune_notes(notes: Sequence[Note], mono: np.ndarray, sr: int) -> tuple[list[Note], int]:
    """(notes, how many moved): `notes` with those both trackers hear elsewhere in `mono` moved
    there. Unchanged when RMVPE is not installed."""
    from ..audio import rmvpe
    from ..karaoke import heard

    if not notes or not rmvpe.MODEL.is_file():
        return list(notes), 0
    times, midi = heard.pitch_track(mono, sr)
    page = np.asarray(midi, dtype=float)
    f0, _ = rmvpe.track(mono, sr)
    with np.errstate(divide="ignore", invalid="ignore"):
        net = np.where(f0 > 0, 69 + 12 * np.log2(f0 / 440.0), np.nan)
    pieces, of = _pieces(notes)
    got, moved = retuned(
        pieces,
        _offsets(pieces, np.asarray(times) - heard.PITCH_LAG_S, page, fold=True),
        _offsets(pieces, np.arange(len(net)) * rmvpe.FRAME_S, net, fold=False),
    )
    return _joined(got, of), moved
