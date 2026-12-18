"""Notes moved to the pitch two trackers both hear."""

import numpy as np

from singfit.songs.model import Note
from singfit.songs.retune import _joined, _offsets, _pieces, retuned


def test_a_note_moves_only_where_both_trackers_hear_it_elsewhere_and_agree():
    notes = [Note(float(i), 0.2, 60) for i in range(7)]
    page = [0.1, -2.1, -2.1, 3.0, None, 5.9, -5.0]
    net = [0.0, -1.8, 0.2, 1.5, -2.0, -5.9, 7.2]
    got, moved = retuned(notes, page, net)
    # in tune; both two below; one alone; they disagree; one hears nothing; +6 and -6 agree;
    # the page an octave under RMVPE: RMVPE's octave is taken
    assert [n.pitch for n in got] == [60, 58, 60, 60, 60, 54, 67] and moved == 3


def test_a_long_note_is_judged_in_pieces_and_the_pieces_left_alike_are_joined():
    pieces, of = _pieces([Note(0.0, 0.2, 60), Note(1.0, 1.0, 55)])
    assert of == [0, 1, 1, 1, 1] and abs(pieces[2].start_s - 1.25) < 1e-9
    seven = [None, 7.0, 7.1, 0.2, 0.0]  # the long note's first half is sung a fifth higher
    got, moved = retuned(pieces, seven, seven)
    joined = _joined(got, of)
    assert moved == 2 and [(n.start_s, n.dur_s, n.pitch) for n in joined] == [
        (0.0, 0.2, 60),
        (1.0, 0.5, 62),
        (1.5, 0.5, 55),
    ]


def test_offsets_are_medians_and_need_enough_frames():
    times = np.arange(0, 2, 0.01)
    midi = np.where(times < 1, 74.2, np.nan)  # an octave and two semitones above
    midi[100:102] = 60.0
    notes = [Note(0.0, 1.0, 60), Note(1.0, 1.0, 60)]
    first, second = _offsets(notes, times, midi, fold=True)
    assert abs(first - 2.2) < 1e-9 and second is None
    assert abs(_offsets(notes, times, midi, fold=False)[0] - 14.2) < 1e-9
