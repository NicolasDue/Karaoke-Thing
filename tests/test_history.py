import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from importlib import resources

import pytest

from singfit.karaoke import history
from singfit.karaoke.server import make_server


def test_a_result_is_stored_with_the_mean_of_what_was_measured():
    row = history.clean_row({"song": " A song ", "pitch": 0.8, "on_time": 0.6, "flow": None})
    assert row["song"] == "A song" and row["score"] == 0.7 and row["flow"] is None
    assert len(row["at"]) == 19  # local time, to the second
    kept = history.clean_row({"song": "A", "pitch": 1, "at": "2026-12-01T20:00:00"})
    assert kept["at"] == "2026-12-01T20:00:00" and kept["score"] == 1.0


@pytest.mark.parametrize(
    "raw",
    [
        {"pitch": 0.5},  # no song
        {"song": "A"},  # nothing measured
        {"song": "A", "pitch": 1.2},
        {"song": "A", "pitch": float("nan")},
        {"song": "A", "pitch": "high"},
    ],
)
def test_unusable_results_are_refused(raw):
    with pytest.raises((ValueError, TypeError)):
        history.clean_row(raw)


def test_the_server_keeps_posted_scores_for_the_next_session(tmp_path):
    store = tmp_path / "scores.jsonl"
    store.write_text('{"song": "Old", "pitch": 0.5, "at": "2026-12-01T20:00:00"}\nnot json\n')
    server = make_server("<html></html>", scores=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/scores"
    try:
        assert [r["song"] for r in json.load(urllib.request.urlopen(url))] == ["Old"]
        body = json.dumps({"song": "New", "pitch": 0.9, "flow": 0.7, "at": "1999-01-01"}).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        got = json.load(urllib.request.urlopen(req))
        assert [r["song"] for r in got] == ["Old", "New"] and got[1]["score"] == 0.8
        assert not got[1]["at"].startswith("1999")  # the time is the server's, not the page's
        for bad, kind in ((b'{"song": "X"}', "application/json"), (body, "text/plain")):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(urllib.request.Request(url, bad, {"Content-Type": kind}))
    finally:
        server.shutdown()
        server.server_close()
    assert [r["song"] for r in history.load_rows(store)] == ["Old", "New"]


def test_the_server_stores_spots_flagged_while_singing(tmp_path):
    store = tmp_path / "flags.jsonl"
    server = make_server("<html></html>", flags=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/flags"
    post = {"song": "A", "t": 81.234, "line": "Came in from a rainy", "kind": "nonsense"}
    try:
        req = urllib.request.Request(
            url, json.dumps(post).encode(), {"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req)
        for bad in ({"song": "A"}, {"song": "", "t": 3}, {"song": "A", "t": -1}):
            req = urllib.request.Request(
                url, json.dumps(bad).encode(), {"Content-Type": "application/json"}
            )
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(req)
    finally:
        server.shutdown()
        server.server_close()
    rows = [json.loads(line) for line in store.read_text().splitlines()]
    assert len(rows) == 1
    assert (rows[0]["song"], rows[0]["t"], rows[0]["kind"]) == ("A", 81.23, "other")
    assert rows[0]["line"] == "Came in from a rainy" and rows[0]["at"]


PAGE_POINTS = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const from = html.indexOf("function overall");
const to = html.indexOf("function lineChart");
const api = new Function(html.slice(from, to)
  + "; return { overall, songPoints, dayPoints, rowsOf };"
)();
const rows = JSON.parse(process.argv[3]);
const kinds = [{ blind: true, n: 1 }, { blind: false, n: 2 }, { n: 3 }];
console.log(JSON.stringify({
  song: api.songPoints(rows, "A"), days: api.dayPoints(rows),
  apart: [true, false].map(b => api.rowsOf(kinds, b).map(r => r.n)),
  overall: [api.overall({ pitch: 0.9, on_time: null, flow: 0.5 }), api.overall({})],
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_the_page_charts_one_song_by_attempt_and_all_songs_by_day(tmp_path):
    rows = [
        history.clean_row({"song": s, "pitch": p, "at": at})
        for s, p, at in [
            ("A", 0.4, "2026-12-01T20:00:00"),
            ("B", 0.8, "2026-12-01T21:00:00"),
            ("A", 0.5, "2026-12-04T09:30:00"),
        ]
    ]
    (tmp_path / "points.js").write_text(PAGE_POINTS)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "points.js"), str(page), json.dumps(rows)],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    assert [(p["x"], round(p["y"])) for p in got["song"]] == [(0, 40), (1, 50)]
    assert got["song"][1]["label"] == "2026-12-04 09:30"
    # Days sit at their real distance: three days apart, not next to each other.
    assert [(p["x"], round(p["y"]), p["n"]) for p in got["days"]] == [(0, 60, 2), (3, 50, 1)]
    assert got["overall"] == [0.7, None]
    assert got["apart"] == [[1], [2, 3]]  # rows from before blind mode are not blind


def test_both_pitch_scores_and_the_mode_shown_are_kept():
    from singfit.karaoke import history

    row = history.clean_row(
        {"song": "A", "pitch": 0.9, "pitch_notes": 0.8, "pitch_line": 0.9, "pitch_mode": "line"}
    )
    assert (row["pitch_notes"], row["pitch_line"], row["pitch_mode"]) == (0.8, 0.9, "line")
    assert history.clean_row({"song": "A", "pitch": 1, "pitch_mode": "x"})["pitch_mode"] is None


def test_a_blind_take_is_marked_and_older_rows_are_not():
    assert history.clean_row({"song": "A", "pitch": 1, "blind": True})["blind"] is True
    assert history.clean_row({"song": "A", "pitch": 1})["blind"] is False
    assert history.clean_row({"song": "A", "pitch": 1, "blind": "no"})["blind"] is False
