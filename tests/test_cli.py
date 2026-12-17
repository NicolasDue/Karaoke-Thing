import json

import pytest
from typer.testing import CliRunner

from singfit.cli import app
from singfit.synth.songs import write_demo_songs

runner = CliRunner()


@pytest.fixture(scope="module")
def profile_file(demo_wavs, tmp_path_factory):
    out = tmp_path_factory.mktemp("cli") / "voice.json"
    result = runner.invoke(app, ["profile", *map(str, demo_wavs), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "Range" in result.stdout
    return out


@pytest.fixture
def song_dir(tmp_path):
    d = tmp_path / "songs"
    write_demo_songs(d)
    (d / "broken.txt").write_text("#TITLE:Broken\n#BPM:300\n: 0 four 0 la\nE\n")
    (d / "ignored.wav").write_bytes(b"")  # unsupported types inside a directory are ignored
    return d


def test_rank_json(profile_file, song_dir):
    result = runner.invoke(app, ["rank", str(profile_file), str(song_dir), "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    titles = [r["title"] for r in data["results"]]
    assert len(titles) == 6
    assert set(titles[:2]) == {"Easy Ballad", "Easy Ballad (High Key)"}
    assert data["results"][0]["by_shift"] and "best" in data["results"][0]
    scores = [r["score"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)
    assert [s["path"].endswith("broken.txt") for s in data["skipped"]] == [True]


def test_rank_table_reports_skipped(profile_file, song_dir):
    result = runner.invoke(app, ["rank", str(profile_file), str(song_dir), "--top", "3"])
    assert result.exit_code == 0, result.output
    assert "Easy Ballad" in result.stdout
    assert "Wide Range" not in result.stdout  # cut by --top
    assert "Skipped 1 file" in result.stdout and "line 3" in result.stdout


def test_rank_max_shift(profile_file, song_dir):
    result = runner.invoke(
        app, ["rank", str(profile_file), str(song_dir), "--json", "--max-shift", "2"]
    )
    data = json.loads(result.stdout)
    assert all(abs(r["shift"]) <= 2 for r in data["results"])
    assert all(len(r["by_shift"]) == 5 for r in data["results"])


def test_show(profile_file):
    result = runner.invoke(app, ["show", str(profile_file)])
    assert result.exit_code == 0, result.output
    assert "Comfortable range" in result.stdout and "Time sung per semitone" in result.stdout


def test_missing_files_exit_1(profile_file, tmp_path):
    r1 = runner.invoke(app, ["rank", str(tmp_path / "nope.json"), str(tmp_path)])
    assert r1.exit_code == 1 and "error" in r1.output
    r2 = runner.invoke(
        app, ["profile", str(tmp_path / "missing.wav"), "-o", str(tmp_path / "v.json")]
    )
    assert r2.exit_code == 1 and "not found" in r2.output
    r3 = runner.invoke(app, ["rank", str(profile_file), str(tmp_path / "empty_dir_missing")])
    assert r3.exit_code == 1


def test_bad_config_exit_1(profile_file, song_dir, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[scoring]\nnope = 1\n")
    result = runner.invoke(app, ["rank", str(profile_file), str(song_dir), "--config", str(cfg)])
    assert result.exit_code == 1 and "scoring.nope" in result.output


def test_rank_sort_original(profile_file, song_dir):
    result = runner.invoke(
        app, ["rank", str(profile_file), str(song_dir), "--json", "--sort", "original"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["results"]
    scores = [r["original_key_score"] for r in data]
    assert scores == sorted(scores, reverse=True)
    by_title = {r["title"]: r for r in data}
    high = by_title["Easy Ballad (High Key)"]
    # +7 semitones cannot be undone by octaves: harder in its original key than in its best key.
    assert high["original_key_score"] < high["score"] - 5
    assert by_title["Easy Ballad"]["original_key_score"] == pytest.approx(
        by_title["Easy Ballad"]["score"], abs=0.5
    )

    table = runner.invoke(app, ["rank", str(profile_file), str(song_dir), "--sort", "original"])
    assert table.exit_code == 0 and "original key" in table.stdout
    bad = runner.invoke(app, ["rank", str(profile_file), str(song_dir), "--sort", "nope"])
    assert bad.exit_code == 1
