"""The learned microphone-delay model: fitting, storing, serving, and the page's copy of it."""

import json
import shutil
import subprocess
import threading
import urllib.request
from importlib import resources

import numpy as np
import pytest

from singfit.karaoke import delay
from singfit.karaoke.server import make_server

WIRED = {"out": 0.012, "base": 0.005, "inp": 0.01, "load": 0.3, "frame": 0.0167}
BLUETOOTH = {"out": 0.16, "base": 0.005, "inp": 0.01, "load": 0.3, "frame": 0.0167}


def row(delay_s, readings, out="Speakers", mic="Mic", spread=0.01):
    raw = {"delay": delay_s, "spread": spread, "n": 20, **readings}
    return delay.clean_row({**raw, "out_device": out, "in_device": mic, "sample_rate": 48000})


def test_without_calibrations_the_model_is_the_browsers_estimate():
    model = delay.fit([])
    assert delay.predict(model, WIRED, "Speakers|Mic") == pytest.approx(0.027)
    assert delay.predict(model, BLUETOOTH) == pytest.approx(0.175)


def test_one_calibration_teaches_its_devices_and_barely_moves_others():
    model = delay.fit([row(0.21, BLUETOOTH, out="Buds")])
    assert delay.predict(model, BLUETOOTH, "Buds|Mic") == pytest.approx(0.21, abs=0.004)
    assert delay.predict(model, WIRED, "Speakers|Mic") == pytest.approx(0.027, abs=0.006)


def test_a_reported_delay_change_moves_the_prediction_on_known_devices():
    model = delay.fit([row(0.21, BLUETOOTH, out="Buds")])
    later = {**BLUETOOTH, "out": 0.2}  # the browser now reports 40 ms more
    moved = delay.predict(model, later, "Buds|Mic") - delay.predict(model, BLUETOOTH, "Buds|Mic")
    assert 0.03 < moved < 0.06


def test_what_all_devices_share_is_learned_for_devices_never_calibrated():
    rng = np.random.default_rng(3)
    rows = []
    for d in range(8):  # every device is 40 ms slower than the browser says
        x = {**WIRED, "out": float(rng.uniform(0.01, 0.2))}
        rows.append(row(sum(x[k] for k in ("out", "base", "inp")) + 0.04, x, out=f"dev{d}"))
    model = delay.fit(rows)
    new = delay.predict(model, WIRED, "never seen|Mic")
    assert 0.047 < new < 0.075  # most of the 40 ms, from the browser's 27 ms towards 67 ms


def test_load_is_used_only_when_the_calibrations_show_it_matters():
    rng = np.random.default_rng(5)
    flat, loaded = [], []
    for _ in range(30):
        x = {**WIRED, "load": float(rng.uniform(0, 3))}
        flat.append(row(0.06 + rng.normal(0, 0.005), x))
        loaded.append(row(0.06 + 0.02 * x["load"] + rng.normal(0, 0.005), x))
    busy, idle = {**WIRED, "load": 3.0}, {**WIRED, "load": 0.0}

    def effect(rows):
        model = delay.fit(rows)
        return delay.predict(model, busy, "Speakers|Mic") - delay.predict(
            model, idle, "Speakers|Mic"
        )

    assert abs(effect(flat)) < 0.008
    assert effect(loaded) == pytest.approx(0.06, abs=0.015)


def test_an_uneven_calibration_counts_for_less():
    steady, uneven = row(0.10, WIRED, spread=0.005), row(0.20, WIRED, spread=0.09)
    assert delay.predict(delay.fit([steady, uneven]), WIRED, "Speakers|Mic") < 0.12


def test_bad_rows_are_refused_and_unreadable_lines_skipped(tmp_path):
    for bad in ({"delay": 5}, {"delay": "x"}, {"delay": 0.1, "out": float("nan")}):
        with pytest.raises((ValueError, TypeError)):
            delay.clean_row(bad)
    store = tmp_path / "deep" / "calibrations.jsonl"
    delay.append_row(store, row(0.1, WIRED))
    store.write_text(store.read_text() + "not json\n" + json.dumps({"delay": 9}) + "\n")
    assert [r["delay"] for r in delay.load_rows(store)] == [0.1]


def test_the_server_learns_from_a_posted_calibration_and_keeps_it(tmp_path):
    store = tmp_path / "calibrations.jsonl"
    server = make_server("<html></html>", calibrations=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/delay"
    try:
        first = json.load(urllib.request.urlopen(url))
        assert first["model"]["rows"] == 0 and first["load"] >= 0
        body = json.dumps(row(0.21, BLUETOOTH, out="Buds")).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        got = json.load(urllib.request.urlopen(req))
        assert got["model"]["rows"] == 1 and "Buds|Mic" in got["model"]["devices"]
        form = urllib.request.Request(url, body, {"Content-Type": "text/plain"})
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(form)
    finally:
        server.shutdown()
        server.server_close()
    assert len(delay.load_rows(store)) == 1  # there for the next session


PAGE_MODEL = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const from = html.indexOf("function predictDelay");
const to = html.indexOf("/* ---------- delay calibration");
const api = new Function(html.slice(from, to) + "; return { predictDelay };")();
const c = JSON.parse(process.argv[3]);
console.log(JSON.stringify(c.cases.map(([x, d]) => api.predictDelay(c.model, x, d))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_the_page_predicts_exactly_as_the_fitted_model_does(tmp_path):
    model = delay.fit([row(0.21, BLUETOOTH, out="Buds"), row(0.05, WIRED)])
    cases = [(BLUETOOTH, "Buds|Mic"), (WIRED, "Speakers|Mic"), (WIRED, "other|Mic"), ({}, "")]
    (tmp_path / "model.js").write_text(PAGE_MODEL)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        [
            "node",
            str(tmp_path / "model.js"),
            str(page),
            json.dumps({"model": model, "cases": cases}),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout) == pytest.approx([delay.predict(model, x, d) for x, d in cases])
