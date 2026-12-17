from dataclasses import replace

import numpy as np
import pytest

from singfit.config import ScoringConfig
from singfit.scoring.comfort import comfort_table, trapezoid, usage_factors

from .conftest import make_profile

CFG = ScoringConfig()


def test_usage_shape():
    # make_profile: range 48..67, comfortable 52..62, time sung falls off outside it.
    t = comfort_table(make_profile().pitch, CFG)
    assert np.all(t[52:63] == pytest.approx(1.0))  # the well-used core
    assert t[47] == 0.0 and t[30] == 0.0  # beyond lowest - 1
    assert t[68] == 0.0 and t[100] == 0.0  # beyond highest + 1
    assert np.all(np.diff(t[47:53]) >= 0)  # rises into the core
    assert np.all(np.diff(t[62:69]) <= 0)  # falls off above it
    assert 0.0 < t[48] < t[50] <= 1.0
    assert 0.0 < t[67] < t[65] <= 1.0


def test_rarely_sung_pitch_is_less_comfortable():
    p = make_profile().pitch
    # Same range, but pitch 60 was barely visited (as were its neighbours).
    thin = replace(
        p, bins=tuple(replace(b, seconds=0.3) if b.midi in (59, 60, 61) else b for b in p.bins)
    )
    full, sparse = comfort_table(p, CFG), comfort_table(thin, CFG)
    assert full[60] == pytest.approx(1.0)
    assert sparse[60] < 0.5
    assert sparse[55] == pytest.approx(1.0)


def test_smoothing_bridges_a_gap_between_scale_tones():
    # One unvisited semitone between two well-used ones is not a hole in the voice.
    p = make_profile().pitch
    gap = replace(p, bins=tuple(replace(b, seconds=0.0) if b.midi == 57 else b for b in p.bins))
    assert comfort_table(gap, CFG)[57] == pytest.approx(1.0)


def test_unstable_bins_marked_down_but_floored():
    steady = comfort_table(make_profile().pitch, CFG)
    wobbly = comfort_table(make_profile(edge_instability=200.0).pitch, CFG)
    assert wobbly[57] == pytest.approx(steady[57])  # middle unchanged
    for m in (49, 50, 65, 66):
        assert wobbly[m] < steady[m]
        assert wobbly[m] >= CFG.control_floor * steady[m] - 1e-12


def test_vibrato_cancels_out():
    # Uniformly high instability everywhere: the relative ratio is 1, so no penalty.
    p = make_profile().pitch
    p2 = replace(p, bins=tuple(replace(b, instability_cents=80.0) for b in p.bins))
    np.testing.assert_allclose(comfort_table(p2, CFG), comfort_table(p, CFG))


def test_missing_instability_means_full_control():
    p = make_profile().pitch
    p2 = replace(p, bins=tuple(replace(b, instability_cents=None) for b in p.bins))
    assert comfort_table(p2, CFG)[57] == pytest.approx(1.0)


def test_profile_without_bins_falls_back_to_trapezoid():
    p = replace(make_profile().pitch, bins=())
    assert usage_factors(p, CFG) is None
    t = comfort_table(p, CFG)
    np.testing.assert_allclose(t, trapezoid(np.arange(128, dtype=float), p))
    assert t[57] == 1.0 and t[47] == 0.0 and 0.0 < t[50] < 1.0


def test_usage_can_be_switched_off_for_sing_along_recordings():
    p = make_profile().pitch
    thin = replace(
        p, bins=tuple(replace(b, seconds=0.3) if b.midi in (59, 60, 61) else b for b in p.bins)
    )
    cfg = replace(CFG, comfort_from_usage=False)
    t = comfort_table(thin, cfg)
    assert t[60] == pytest.approx(1.0)  # rarely sung, but inside the comfortable range
    # Same as the range trapezoid (steadiness is uniform in this fixture, so control is 1).
    np.testing.assert_allclose(t, trapezoid(np.arange(128, dtype=float), thin))
    assert t[47] == 0.0 and 0.0 < t[50] < 1.0
