import pytest

from singfit.config import Config
from singfit.errors import SingfitError
from singfit.scoring.engine import rank_songs, score_song

from .conftest import make_profile, make_song


def _filling() -> list[int]:
    """A melody that exactly fills the fixture profile's fully comfortable zone, with weight
    at both edges, so that its best key is unique."""
    from singfit.scoring.comfort import comfort_table

    table = comfort_table(make_profile().pitch, Config().scoring)
    full = [m for m in range(128) if table[m] >= 1.0 - 1e-9]
    lo, hi = full[0], full[-1]
    assert full == list(range(lo, hi + 1))
    mid = (lo + hi) // 2
    return [lo, mid - 2, mid, hi, hi - 2, mid + 1, lo + 1, lo, mid - 1, mid + 2, hi, hi - 1, lo, hi]


FILLING = _filling()


@pytest.mark.parametrize("k", [-19, -9, -4, 3, 7, 11, 16])
def test_transposition_invariance(profile, k):
    # No tie tolerance: the optimum is unique, so the best shift must move exactly with the song.
    cfg = Config.from_dict({"scoring": {"tie_tolerance": 0.0}})
    base = score_song(profile, make_song(FILLING), cfg)
    moved = score_song(profile, make_song([p + k for p in FILLING]), cfg)
    assert base.best.shift == 0
    assert moved.best.shift == -k
    assert moved.best.total == pytest.approx(base.best.total)
    assert (moved.sung_low, moved.sung_high) == (base.sung_low, base.sung_high)


def test_easy_song_scores_high(profile, easy_song):
    r = score_song(profile, easy_song)
    assert r.best.total == pytest.approx(100.0)
    assert r.best.shift == 0
    assert r.notes_out_of_range == 0
    assert len(r.by_shift) == 49


def test_tie_break_prefers_smallest_shift():
    # A narrow song in a wide comfort range: many shifts are perfect; 0 must win.
    wide = make_profile(lowest=40, comfort_low=45, comfort_high=70, highest=75)
    r = score_song(wide, make_song([57, 58, 57, 58, 57, 58, 57, 58]))
    assert r.best.shift == 0


def test_tie_break_prefers_negative_on_equal_magnitude():
    from singfit.scoring.engine import _choose_best
    from singfit.scoring.results import ShiftScore

    scores = [ShiftScore(-2, 90.0, ()), ShiftScore(2, 90.2, ()), ShiftScore(0, 80.0, ())]
    assert _choose_best(scores, tolerance=0.5).shift == -2


def test_missing_timing_group_renormalises(easy_song):
    p = make_profile(timing=False)
    r = score_song(p, easy_song)
    names = {c.name for c in r.best.components}
    assert names == {"range", "tessitura", "holds", "span"}
    assert sum(c.weight for c in r.best.components) == pytest.approx(1.0)
    assert 0.0 <= r.best.total <= 100.0


def test_no_components_is_error(easy_song):
    from dataclasses import replace

    p = replace(make_profile(timing=False), pitch=None)
    with pytest.raises(SingfitError):
        score_song(p, easy_song)


def test_zero_weight_drops_component(profile, easy_song):
    cfg = Config.from_dict({"scoring": {"weights": {"breath": 0}}})
    r = score_song(profile, easy_song, cfg)
    assert "breath" not in {c.name for c in r.best.components}


def test_max_shift_limits_search(profile):
    cfg = Config.from_dict({"scoring": {"max_shift": 3}})
    r = score_song(profile, make_song([p + 10 for p in FILLING]), cfg)
    assert r.best.shift == -3
    assert len(r.by_shift) == 7
    assert r.notes_out_of_range > 0


def test_ranking_order_and_stability(profile, easy_song):
    hard = make_song([70, 72, 74, 75, 74, 72, 70, 40, 38, 40], title="hard")
    twin_a = make_song([55, 57, 59, 57] * 3, title="a twin")
    twin_b = make_song([55, 57, 59, 57] * 3, title="B twin")
    ranked = rank_songs(profile, [hard, twin_b, easy_song, twin_a])
    titles = [r.song.title for r in ranked]
    assert titles[-1] == "hard"
    assert titles.index("a twin") < titles.index("B twin")  # tie broken by title
    totals = [r.best.total for r in ranked]
    assert totals == sorted(totals, reverse=True)


def test_result_json_shape(profile, easy_song):
    d = score_song(profile, easy_song).to_dict()
    assert set(d) >= {"title", "score", "shift", "sung_low", "sung_high", "best", "by_shift"}
    assert set(d["best"]["components"]) == {
        "range",
        "tessitura",
        "holds",
        "span",
        "leaps",
        "speed",
        "breath",
    }
    assert d["original_key_score"] == d["original_key"]["total"]
    assert d["original_key_octaves"] == 0


# ---- original key (whole-octave shifts only) -------------------------------------------------


def test_original_key_uses_only_octave_shifts(profile):
    # A song a fifth above the comfortable range: best key is -7; the original key can only
    # move by octaves, so it must score lower.
    r = score_song(profile, make_song([p + 7 for p in FILLING]))
    assert r.best.shift == -7
    assert r.original.shift % 12 == 0
    assert r.original.total < r.best.total - 5


def test_original_key_finds_the_right_octave(profile):
    # The same melody stored two octaves up (common in MIDI files) is fine two octaves down.
    r = score_song(profile, make_song([p + 24 for p in FILLING]))
    assert r.original.shift == -24
    assert r.original.total == pytest.approx(r.best.total)


def test_song_already_in_a_good_key_scores_the_same_both_ways(profile, easy_song):
    r = score_song(profile, easy_song)
    assert r.original.shift == 0
    assert r.original.total == pytest.approx(r.best.total)


def test_rank_by_original_key_changes_the_order(profile):
    # The same 10-semitone melody twice: once in a comfortable key, once a tritone away,
    # where neither octave fits the comfortable zone (50..65 in the fixture).
    tune = [52, 54, 55, 57, 59, 62, 60, 57, 55, 52, 54, 62]
    in_key = make_song(tune, title="in key")
    off_key = make_song([p + 6 for p in tune], title="off")
    best = rank_songs(profile, [in_key, off_key], by="best")
    orig = rank_songs(profile, [in_key, off_key], by="original")
    assert best[0].best.total == pytest.approx(best[1].best.total)  # identical once transposed
    assert [r.song.title for r in orig] == ["in key", "off"]
    assert orig[0].original.total > orig[1].original.total + 5
    with pytest.raises(SingfitError):
        rank_songs(profile, [in_key], by="nonsense")
