import pytest

from singfit.config import Config
from singfit.scoring.components import COMPONENTS
from singfit.scoring.engine import make_context

from .conftest import make_song


def cost(name, profile, song, shift=0, config=None):
    ctx = make_context(profile, song, config or Config())
    return COMPONENTS[name].cost(ctx, shift).cost


ALL = ["range", "tessitura", "holds", "span", "leaps", "speed", "breath"]


@pytest.mark.parametrize("name", ALL)
def test_zero_on_easy_song(name, profile, easy_song):
    assert cost(name, profile, easy_song) == pytest.approx(0.0)


def test_range_rises_as_song_moves_out(profile):
    costs = []
    for top in (66, 68, 70, 72):  # highest is 67
        pitches = [57, 59, 60, 62, 64, top, 62, 60, 59, 57]
        costs.append(cost("range", profile, make_song(pitches)))
    assert costs[0] == 0.0
    assert costs == sorted(costs) and costs[-1] > costs[1]


def test_range_detail_counts_notes(profile):
    song = make_song([57, 59, 69, 70, 59, 57, 55, 57])
    ctx = make_context(profile, song, Config())
    score = COMPONENTS["range"].cost(ctx, 0)
    assert score.detail["notes_out_of_range"] == 2


def test_tessitura_rises_outside_comfort(profile):
    costs = [
        cost("tessitura", profile, make_song([base + (i % 3) for i in range(10)]))
        for base in (56, 60, 62, 64, 66)
    ]
    assert costs == sorted(costs)
    assert costs[0] == pytest.approx(0.0) and costs[-1] > 0.3


def test_leaps_rise_with_interval(profile):
    # large_leap_st = 9 -> floor max(9, 7) = 9
    costs = []
    for leap in (5, 9, 11, 14):
        pitches = [50 + (leap if i % 2 else 0) for i in range(10)]
        costs.append(cost("leaps", profile, make_song(pitches)))
    assert costs[0] == 0.0 and costs[1] == 0.0
    assert costs == sorted(costs) and costs[-1] == pytest.approx(1.0)


def test_leaps_across_phrases_ignored(profile):
    # The big jump happens only across a breath, so it doesn't count.
    pitches = [55, 56, 55, 56, 70, 71, 70, 71]
    assert cost("leaps", profile, make_song(pitches, phrase_every=4)) == 0.0


def test_speed_rises_with_tempo(profile):
    # fast_note_s = 0.15 -> eff min(0.15, 0.20) = 0.15
    costs = []
    for d in (0.3, 0.15, 0.1, 0.06):
        costs.append(cost("speed", profile, make_song([55, 57] * 8, dur=d, gap=0.0)))
    assert costs[0] == 0.0 and costs[1] == 0.0
    assert costs == sorted(costs) and costs[-1] == pytest.approx(1.0)


def test_breath_rises_with_phrase_length(profile):
    # longest_phrase_s = 8 -> eff 8; ramp from 6.4 to 12
    costs = []
    for n in (8, 16, 24, 40):  # 0.5 s notes, continuous phrase
        costs.append(cost("breath", profile, make_song([57] * n, gap=0.0)))
    assert costs[0] == 0.0
    assert costs == sorted(costs) and costs[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["span", "leaps", "speed", "breath"])
def test_shift_independent_components(name, profile):
    song = make_song([50, 62, 51, 63, 52, 64, 53, 65] * 3, dur=0.1, gap=0.0)
    values = {cost(name, profile, song, shift=k) for k in range(-5, 6)}
    assert len(values) == 1
    assert COMPONENTS[name].shift_dependent is False


def test_floors_apply_at_scoring_time(profile):
    # A profile showing only slow singing still accepts 0.2 s notes (floor).
    from .conftest import make_profile

    slow = make_profile(fast_note_s=1.0)
    song = make_song([55, 57] * 8, dur=0.2, gap=0.0)
    assert cost("speed", slow, song) == 0.0


def test_holds_penalise_long_uncomfortable_notes(profile):
    # Same pitches and same total time at the uncomfortable top (66); only the note lengths differ.
    core = [57, 58, 57, 58, 57, 58, 57, 58]
    short = make_song(core + [66] * 6, dur=[0.5] * 8 + [0.3] * 6, gap=0.05)
    long_ = make_song(core + [66] * 1, dur=[0.5] * 8 + [1.8], gap=0.05)
    assert cost("holds", profile, short) == 0.0  # below hold_min_s: passing notes
    assert cost("holds", profile, long_) > 0.5
    # A long note in the comfortable core costs nothing.
    assert cost("holds", profile, make_song(core + [57], dur=[0.5] * 8 + [3.0])) == 0.0


def test_holds_depend_on_shift(profile):
    song = make_song([57, 58, 57, 58, 57, 58, 57, 58, 60], dur=[0.5] * 8 + [2.0])
    assert cost("holds", profile, song, shift=0) == 0.0
    assert cost("holds", profile, song, shift=6) > 0.3


def test_span_rises_with_melody_width(profile):
    # comfortable span 10 st, full range 19 st
    costs = []
    for width in (5, 10, 14, 19, 24):
        pitches = [50 + round(width * i / 9) for i in range(10)]
        costs.append(cost("span", profile, make_song(pitches)))
    assert costs[0] == 0.0 and costs[1] == pytest.approx(0.0, abs=0.12)
    assert costs == sorted(costs)
    assert costs[3] > 0.6 and costs[4] == pytest.approx(1.0)


def test_span_ignores_a_few_stray_notes(profile):
    narrow = [55, 57, 59, 57] * 10
    with_stray = narrow + [79]
    a = cost("span", profile, make_song(narrow, dur=0.5))
    b = cost("span", profile, make_song(with_stray, dur=[0.5] * 40 + [0.1]))
    assert a == 0.0 and b == 0.0
