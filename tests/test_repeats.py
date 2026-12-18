import pytest

from singfit.karaoke.align import Word
from singfit.songs.model import Note
from singfit.songs.repeats import fill_from_repeats, repeat_groups, retime_repeats

OFFSETS = (0.0, 0.25, 0.45, 1.65, 2.2, 2.35)  # the rhythm every repeat is sung in
TEXT = ("In", "the", "projects", "around", "the", "world")


def line(start, offsets=OFFSETS, score=0.9, text=TEXT):
    return [Word(w, start + o, start + o + 0.15, score) for w, o in zip(text, offsets, strict=True)]


def test_repeated_lines_are_found_by_their_words():
    lines = [line(10), [Word("Yeah", 13, 13.2, 0.9)], line(20), [Word("Yeah,", 23, 23.2, 0.9)]]
    lines.append(line(30, text=("In", "the", "Projects", "around", "the", "World!")))
    assert repeat_groups(lines) == [[0, 2, 4]]  # one-word lines are not counted


def test_a_repeat_timed_unlike_the_others_takes_their_rhythm():
    wrong = (0.0, 0.32, 0.48, 0.86, 2.18, 2.34)  # "around" placed 0.8 s early
    lines = [line(10), line(20), line(30, wrong), line(40)]
    out, changed = retime_repeats(lines)
    assert changed == 1 and out[:2] == lines[:2] and out[3] == lines[3]
    assert [w.start_s for w in out[2]] == pytest.approx([30 + o for o in OFFSETS], abs=0.02)
    assert [w.score for w in out[2]] == [w.score for w in lines[2]]


def test_two_clear_repeats_that_disagree_are_both_kept():
    lines = [line(10), line(20, (0.0, 0.32, 0.48, 0.86, 2.18, 2.34))]
    assert retime_repeats(lines) == (lines, 0)
    # One of them not heard clearly: the clear one decides.
    unsure = [line(10), line(20, (0.0, 0.32, 0.48, 0.86, 2.18, 2.34), score=0.01)]
    out, changed = retime_repeats(unsure)
    assert changed == 1 and out[1][3].start_s == pytest.approx(21.65, abs=0.02)


def test_a_retimed_line_must_still_fit_between_its_neighbours():
    lines = [line(10), line(20), line(30, (0.0, 0.1, 0.2, 0.3, 0.4, 0.5), score=0.01)]
    assert retime_repeats(lines)[1] == 1  # retimed (and started 0.8 s earlier)...
    late = lines + [[Word("next", 31.0, 31.3, 0.9), Word("one", 31.3, 31.5, 0.9)]]
    assert retime_repeats(late)[1] == 0  # ...but not over the next line
    early = lines[:2] + [[Word("just", 29.0, 29.2, 0.9), Word("before", 29.3, 29.6, 0.9)]]
    assert retime_repeats(early + lines[2:])[1] == 0  # ...nor over the line before


def test_gaps_in_a_repeat_are_filled_from_the_best_one_where_the_voice_is_heard():
    lines = [line(10), line(20), line(30)]
    tune = [(0.0, 57), (0.5, 55), (1.0, 53), (1.65, 52), (2.2, 55)]
    notes = [Note(10 + t, 0.4, p) for t, p in tune]  # the first repeat: all of it
    notes += [Note(20 + t, 0.4, p + 2) for t, p in tune[:2]]  # a step up, cut after two notes
    notes += [Note(30 + t, 0.4, p) for t, p in tune[:1]]  # the singer really stops here
    out, added = fill_from_repeats(notes, lines, heard=lambda a, b: a < 25)
    assert added == 3
    second = [(round(n.start_s - 20, 2), n.pitch) for n in out if 20 <= n.start_s < 25]
    assert second == [(t, p + 2) for t, p in tune]  # in the repeat's own key
    assert len([n for n in out if n.start_s >= 30]) == 1  # not heard: not filled


def test_no_note_is_copied_over_one_begun_just_before_the_line():
    lines = [line(10), line(20)]
    tune = [(0.0, 57), (0.5, 55), (1.0, 53), (1.65, 52), (2.2, 55)]
    notes = [Note(10 + t, 0.4, p) for t, p in tune]
    notes.append(Note(19.99, 1.2, 65))  # a held note from just before the repeat's first word
    out, added = fill_from_repeats(notes, lines, heard=lambda a, b: True)
    assert added == 2  # those at 21.65 and 22.2; the first three would sound under it
    second = sorted((round(n.start_s, 2), n.pitch) for n in out if n.start_s >= 19.9)
    assert second[0] == (19.99, 65)
    assert all(not (n.start_s < 21.19 and n.end_s > 19.99) for n in out if n.start_s >= 20)


def test_a_barely_heard_repeat_goes_where_its_section_puts_it():
    from singfit.karaoke.align import Word
    from singfit.songs.repeats import place_repeats

    def line(text, start, score):
        words = text.split()
        return [
            Word(w, start + 0.3 * k, start + 0.3 * k + 0.25, score) for k, w in enumerate(words)
        ]

    lines = [
        line("where is the life", 60.0, 0.5),
        line("gone away", 66.0, 0.5),  # clear, 1.5 s before the chorus
        line("but i won't cry", 67.5, 0.5),
        line("where is my friend", 130.0, 0.5),
        line("gone away", 131.3, 0.0),  # barely heard, squeezed against the line before
        line("but i won't cry", 136.0, 0.4),
    ]
    out, moved = place_repeats(lines)
    assert moved == 1 and out[4][0].start_s == 134.5 and out[4][1].start_s == 134.8
    lines[5] = line("but i won't cry", 136.0, 0.1)  # the chorus barely heard too: no anchor
    assert place_repeats(lines)[1] == 0
