import io

import pytest
from rich.console import Console

from singfit.synth.demo import run_demo


@pytest.fixture(scope="module")
def demo():
    return run_demo(seed=0, console=Console(file=io.StringIO(), width=120))


def test_all_expectations_hold(demo):
    failed = [text for text, ok in demo.checks if not ok]
    assert not failed


def test_ballads_top_two_with_expected_shifts(demo):
    by_title = {r.song.title: r for r in demo.results}
    ballad, high = by_title["Easy Ballad"], by_title["Easy Ballad (High Key)"]
    assert {demo.results[0].song.title, demo.results[1].song.title} == {
        "Easy Ballad",
        "Easy Ballad (High Key)",
    }
    assert abs(ballad.best.total - high.best.total) <= 1.0
    assert abs(ballad.best.shift) <= 1
    assert abs(high.best.shift + 7) <= 1


@pytest.mark.parametrize(
    "title,component",
    [
        ("Wide Range", "range"),
        ("Fast Patter", "speed"),
        ("Long Phrases", "breath"),
        ("Big Leaps", "leaps"),
    ],
)
def test_hard_song_weakest_component(demo, title, component):
    r = next(r for r in demo.results if r.song.title == title)
    assert min(r.best.components, key=lambda c: c.ease).name == component


def test_other_seeds_also_work():
    result = run_demo(seed=3, console=Console(file=io.StringIO()))
    assert all(ok for _, ok in result.checks)


def test_keep_directory(tmp_path):
    run_demo(tmp_path, seed=0, console=Console(file=io.StringIO()))
    assert len(list((tmp_path / "recordings").glob("*.wav"))) == 3
    assert len(list((tmp_path / "songs").iterdir())) == 6
