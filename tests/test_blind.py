"""Blind mode: which notes the page shows after they were sung."""

import json
import shutil
import subprocess
from importlib import resources

import pytest

BLIND = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const one = name => html.match(new RegExp("const " + name + "[^;]*;"))[0];
const cut = (a, b) => html.slice(html.indexOf(a), html.indexOf(b));
const api = new Function(one("PITCH_FULL_ST") + one("BLIND_PITCH") 
  + one("CURVE_SLACK_S") + one("CURVE_SLIP_ST")
  + cut("function noteCredit(", "// How closely your loudness")
  + cut("function pitchMissed(", "const usualLoud")
  + "; return { pitchMissed, loudMissed };")();
const note = (off, more) => ({ t: 10, d: 0.5, off: Array(20).fill(off), ut: 0.33, credit: null,
  ls: 0, lt: 0.33, lm: null, ...more });
const loud = (db, usual, more) => api.loudMissed(note(0, { ls: db * 0.33, ...more }), 11, usual);
const settled = note(0, { ls: 8 * 0.33 });
const line = { cv: { t0: 10, dt: 0.02, m: Array(26).fill(60) }, shift: 0, fold: true };
const sung = m => Array.from({ length: 20 }, (_, i) => [10 + i / 50, m, 0.02]);
const onLine = m => api.pitchMissed(note(0, { lc: null, lf: sung(m) }), 11, line);
console.log(JSON.stringify({
  pitch: [0, 0.4, -0.4, 0.6, -2].map(off => api.pitchMissed(note(off), 11, null)),
  ahead: api.pitchMissed(note(2), 10.4, null),
  held: [10.9, 11.1].map(t => api.pitchMissed(note(2, { d: 4 }), t, null)),
  silent: api.pitchMissed(note(0, { off: [], ut: 0 }), 11, null),
  line: [72.1, 61].map(onLine),
  loud: [[2, 0], [8, 0], [-8, 0], [8, 6], [8, null]].map(([db, usual]) => loud(db, usual)),
  loudSilent: loud(0, 9, { lt: 0 }),
  settled: [[10.3, 0], [10.6, 0], [10.7, 8]].map(([t, usual]) => api.loudMissed(settled, t, usual)),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_blind_mode_shows_only_what_was_sung_too_far_off(tmp_path):
    (tmp_path / "blind.js").write_text(BLIND)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "blind.js"), str(page)], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    assert got["pitch"] == [False, False, False, True, True]
    assert got["ahead"] is False  # not before it is over...
    assert got["held"] == [False, True]  # ...or, held long, after its first second
    assert got["silent"] is False  # a note that was not sung is not out of tune
    assert got["line"] == [False, True]  # against the pitch line, in any octave
    # too loud, too soft; the usual level taken out; no verdict before that level is known
    assert got["loud"] == [False, True, True, False, False]
    assert got["loudSilent"] is False
    assert got["settled"] == [False, True, True]  # the verdict at its end stays


COLOURS = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const one = name => html.match(new RegExp("const " + name + "[^;]*;"))[0];
const cut = (a, b) => html.slice(html.indexOf(a), html.indexOf(b));
const api = new Function(
  'const COL = { hit: "hit", near: "near", off: "off", dim: "dim", accent: "accent" };'
  + one("HIT_ST") + html.match(/const LOUD_SMOOTH_S[^;]*;/)[0]
  + cut("function sungColour(", "function draw(")
  + "; return { sungColour, sungLoudColour };")();
console.log(JSON.stringify({
  pitch: [null, 0.2, 0.5, 0.6, 1, 2].map(d => [api.sungColour(d, true), api.sungColour(d, false)]),
  loud: [null, 2, 3, 4, 6, 7].map(o => [api.sungLoudColour(o, true), api.sungLoudColour(o, false)]),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_blind_trail_is_green_only_where_the_note_is_hit(tmp_path):
    (tmp_path / "colours.js").write_text(COLOURS)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "colours.js"), str(page)], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    # [blind, ordinary] for each distance; blind is green exactly on the note, accent elsewhere
    assert got["pitch"] == [["accent", "dim"], ["hit", "hit"], ["hit", "hit"],
                            ["accent", "near"], ["accent", "near"], ["accent", "off"]]
    # the loudness lane: green within 3 dB of the singer's line, accent beyond it
    assert got["loud"] == [["accent", "dim"], ["hit", "hit"], ["hit", "hit"],
                           ["accent", "near"], ["accent", "near"], ["accent", "off"]]
