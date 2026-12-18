import json
import shutil
import subprocess
from importlib import resources

import numpy as np
import pytest

from singfit.karaoke import heard
from singfit.songs.model import Note

SR = heard.SR


def tone(hz, seconds, amp=0.2, vibrato=0.0):
    t = np.arange(int(seconds * SR)) / SR
    phase = 2 * np.pi * np.cumsum(hz * 2 ** (vibrato * np.sin(2 * np.pi * 5.5 * t) / 12)) / SR
    return (amp * (np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase))).astype(
        np.float32
    )


def windows():
    rng = np.random.default_rng(1)
    return [
        tone(220.0, 0.1)[: heard.WINDOW],
        tone(329.63, 0.1, vibrato=0.3)[: heard.WINDOW],
        tone(110.0, 0.1, amp=0.5)[: heard.WINDOW],
        tone(440.0, 0.1, amp=0.001)[: heard.WINDOW],  # too quiet
        (0.2 * rng.standard_normal(heard.WINDOW)).astype(np.float32),  # noise
    ]


PAGE_PITCH = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const from = html.indexOf("function detectPitch");
const to = html.indexOf("/* ---------- onset detection");
const detectPitch = new Function(html.slice(from, to) + "; return detectPitch;")();
const wins = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
console.log(JSON.stringify(wins.map(w => detectPitch(Float32Array.from(w), 48000))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_the_original_is_heard_as_the_page_hears_a_voice(tmp_path):
    wins = windows()
    (tmp_path / "pitch.js").write_text(PAGE_PITCH)
    (tmp_path / "wins.json").write_text(json.dumps([w.tolist() for w in wins]))
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "pitch.js"), str(page), str(tmp_path / "wins.json")],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    for js, w in zip(json.loads(out.stdout), wins, strict=True):
        py = heard.detect_pitch(w, SR)
        assert (js is None) == (py is None)
        if js is not None:
            assert py == pytest.approx(js, rel=1e-4)
    assert heard.detect_pitch(wins[0], SR) == pytest.approx(220.0, rel=0.01)
    assert heard.detect_pitch(wins[3], SR) is None


def test_each_note_gets_the_pitch_sung_on_it_and_how_much_of_it_has_one():
    # 1 s of A3 sung a third of a semitone flat, then 1 s of silence, then a note never sung
    flat = 220.0 * 2 ** (-0.33 / 12)
    mono = np.concatenate([tone(flat, 1.0), np.zeros(SR, dtype=np.float32)])
    notes = [Note(0.2, 0.6, 57), Note(0.9, 0.6, 57), Note(1.6, 0.3, 60)]
    tune, voiced = heard.note_targets(*heard.pitch_track(mono), notes)
    assert tune[0] == pytest.approx(-0.33, abs=0.03) and voiced[0] == 1.0
    assert 0.0 < voiced[1] < 0.5  # sung for its first 0.1 s or so only
    assert tune[2] == 0.0 and voiced[2] == 0.0


def test_a_note_heard_far_from_its_pitch_keeps_its_written_pitch():
    notes = [Note(0.2, 0.6, 57)]
    tune, voiced = heard.note_targets(*heard.pitch_track(tone(261.63, 1.0)), notes)  # C4, not A3
    assert tune == [0.0] and voiced == [1.0]


def test_the_targets_are_measured_once_and_again_when_the_notes_change(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(heard, "targets_of_file", lambda p, n: calls.append(1) or ([0.0], [1.0]))
    from singfit.karaoke import loudness

    monkeypatch.setattr(loudness, "levels_of_file", lambda p, n: [0.5])
    from singfit.karaoke import onsets

    monkeypatch.setattr(onsets, "marks_of_file", lambda p: ([0.1], [0.3]))
    line = {"t0": 0.0, "dt": 0.02, "m": [60.0]}
    monkeypatch.setattr(heard, "curve_of_file", lambda p, n, tune: line)
    voice = tmp_path / "v.m4a"
    voice.write_bytes(b"x")
    notes = [Note(0.0, 1.0, 60)]
    first = heard.original_targets(voice, notes, cache=tmp_path / "cache")
    again = heard.original_targets(voice, notes, cache=tmp_path / "cache")
    want = {"onsets": [0.1], "others": [0.3], "levels": [0.5], "tune": [0.0], "voiced": [1.0]}
    want["curve"] = line
    assert first == again == want and len(calls) == 1
    heard.original_targets(voice, [Note(0.0, 1.0, 62)], cache=tmp_path / "cache")
    assert len(calls) == 2


PITCH = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const one = name => html.match(new RegExp("const " + name + "[^;]*;"))[0];
const consts = one("PITCH_FULL_ST") + one("PITCH_COVER");
const from = html.indexOf("function noteCredit(");
const to = html.indexOf("// How closely your loudness");
const score = new Function("notes", consts + html.slice(from, to) + "; return pitchShare();");
const out = {};
for (const [name, takes] of Object.entries(JSON.parse(process.argv[3])))
  out[name] = score(takes.map(off => ({ vs: 1, sung: 1, ut: off.length / 60, off, credit: null })));
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_the_page_grades_each_note_by_the_middle_pitch_sung_on_it(tmp_path):
    rng = np.random.default_rng(2)
    # a voice that glides into each note and wavers on it, as singers do: on pitch as a whole
    glide = np.concatenate([np.linspace(-2, 0, 12), 0.6 * np.sin(np.arange(48) / 2)])
    glide -= np.median(glide)
    takes = {
        "glides": [list(glide)] * 8,
        "half sharp": [list(glide + 0.5)] * 8,
        "a semitone sharp": [list(glide + 1.0)] * 8,
        "another tune": [list(rng.integers(-6, 7) + glide) for _ in range(60)],
        "half of each note": [list(glide[:30])] * 8,
        "silent": [[]] * 8,
    }
    (tmp_path / "pitch.js").write_text(PITCH)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "pitch.js"), str(page), json.dumps(takes)],
        capture_output=True,
        text=True,
        check=True,
    )
    got = json.loads(out.stdout)
    assert got["glides"] == 1  # moment by moment against a level bar it would lose a third
    assert abs(got["half sharp"] - 0.5) < 0.05 and got["a semitone sharp"] == 0
    assert got["another tune"] < 0.2
    assert 0.3 < got["half of each note"] < 0.7 and got["silent"] == 0


def test_the_pitch_line_follows_the_voice_inside_notes_and_falls_back_to_the_note():
    times = np.arange(0, 4, 0.01)
    midi = np.full(len(times), np.nan)
    midi[(times >= 0.0) & (times < 1.0)] = 72.0 + np.linspace(-2, 0.3, 100)  # a slide, an octave up
    midi[40:42] = np.nan  # a short gap inside the note
    midi[(times >= 2.0) & (times < 3.0)] = 64.6  # far from the note written there
    notes = [Note(0.0, 1.0, 60), Note(1.5, 0.4, 62), Note(2.0, 1.0, 60)]
    line = heard.note_curve(times, midi, notes)
    m = line["m"]
    at = lambda t: m[round((t - line["t0"]) / line["dt"])]  # noqa: E731
    assert line["dt"] == heard.CURVE_DT and line["t0"] == 0.0
    assert (
        abs(at(0.1) - 58.2) < 0.2 and abs(at(0.9) - 60.1) < 0.2
    )  # the slide, in the note's octave
    assert at(0.4) is not None  # the gap is drawn through
    assert at(1.2) is None  # nothing between notes
    assert at(1.6) == 62 and at(2.5) == 60  # no pitch heard; heard too far away: the note itself


LINE = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const one = name => html.match(new RegExp("const " + name + "[^;]*;"))[0];
const from = html.indexOf("function curveAt(");
const to = html.indexOf("// `line`: null to score note by note");
const api = new Function(one("CURVE_SLACK_S") + one("CURVE_SLIP_ST") + one("LOUD_SMOOTH_S")
  + html.slice(from, to)
  + "; return { curveAt, curveWant, curveCredit, levelAt, lineCredit };")();
const cv = { t0: 1, dt: 0.02, m: [] };
// a slow slide up, then nothing
for (let i = 0; i < 100; i++) cv.m.push(i < 50 ? 60 + i * 0.04 : null);
const off = (t, m) => m - api.curveWant(cv, t, m, 0, false);
const pts = [[1, -3], [2, 3], [9, 0]];
console.log(JSON.stringify({
  at: [api.curveAt(cv, 1.5), api.curveAt(cv, 2.5), api.curveAt(cv, 0.5), api.curveAt(cv, 9)],
  on: off(1.5, 61), sharp: off(1.5, 61.5), slack: off(1.5, 61.05),
  octave: api.curveWant(cv, 1.5, 73, 0, true),
  shifted: api.curveWant(cv, 1.5, 63, 2, false), none: api.curveWant(cv, 2.5, 60, 0, true),
  credit: [0.2, 0.5, 1.0, -2].map(api.curveCredit),
  ...(() => {   // a steep slide, 4 semitones in 0.4 s: followed a step late, and held level
    const steep = { t0: 0, dt: 0.02, m: Array.from({ length: 20 }, (_, i) => 60 + i * 0.2) };
    const sung = f => ({ lf: steep.m.map((v, i) => [i * 0.02, f(v, i), 0.02]), lc: null });
    const late = sung((v, i) => 60 + Math.max(0, i - 1) * 0.2 + 12), level = sung(() => 62);
    const flat = { t0: 0, dt: 0.02, m: Array(20).fill(62) };   // a level line, sung with vibrato
    const vib = sung((v, i) => 62 + 0.9 * Math.sin(i * 1.3));
    vib.lc = null;
    const wavy = api.lineCredit({ lf: vib.lf, lc: null }, flat, 0, true).credit;
    const slips = sung((v, i) => (i % 3 ? v : v - 19));   // a third of it heard a twelfth low
    const slipped = api.lineCredit(slips, steep, 0, true);
    return { wavy, slipped, late: api.lineCredit(late, steep, 0, true),
      held: api.lineCredit(level, steep, 0, true),
      strict: api.lineCredit(sung(v => v + 12), steep, 0, false).credit };
  })(),
  level: [1.5, 0, 2.5, 5.5, 8.9, 20].map(t => api.levelAt(pts, t)),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_the_page_follows_the_pitch_line_and_the_loudness_line(tmp_path):
    (tmp_path / "line.js").write_text(LINE)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "line.js"), str(page)], capture_output=True, text=True, check=True
    )
    got = json.loads(out.stdout)
    assert got["at"] == [61, None, None, None]  # on the line; after it; before it; far past it
    assert abs(got["on"]) < 1e-9 and abs(got["sharp"] - 0.46) < 1e-9  # the nearest point in reach
    assert abs(got["slack"]) < 0.02  # a slide sung a touch early is on the line
    assert got["octave"] == 61 and got["shifted"] == 63 and got["none"] is None
    assert got["credit"][0] == 1 and 0.4 < got["credit"][1] < 0.6 and got["credit"][2:] == [0, 0]
    # the whole note may sit a step late on the line; a level pitch through a slide is off it
    assert got["late"]["credit"] == 1 and abs(got["late"]["time"] - 0.38) < 1e-9
    assert got["held"]["credit"] == 0 and got["strict"] == 0  # and octaves count when asked
    assert got["wavy"] == 1  # a level line is a note: judged by the middle pitch, as notes are
    # the detector's slips are not heard time, not wrong singing
    assert got["slipped"]["credit"] == 1 and abs(got["slipped"]["time"] - 0.26) < 1e-9
    # between two notes' middles; before the first, in reach; too far from any: no line
    assert got["level"][:2] == [0, -3] and got["level"][2] == 3 and got["level"][3] is None
    assert got["level"][4] == 0 and got["level"][5] is None


def test_a_trackers_line_is_put_on_the_pages_clock():
    times = np.arange(0, 4, 0.01)
    midi = 60 + 6 * np.sin(times * 3)  # a pitch that keeps moving
    page_times = np.arange(0.005, 4, 1 / 60)
    page = 60 + 6 * np.sin((page_times - 0.03) * 3)  # the page hears it 30 ms later
    page[::7] = np.nan
    assert heard.clock_shift(times, midi, page_times, page) == 0.03


def test_the_line_is_level_where_the_page_does_not_hear_the_voice_on_it():
    times = np.arange(0, 2, 0.01)
    midi = np.where(times < 1, 60.0 + 2 * times, 64.0)  # a slide on the first note, level after
    notes = [Note(0.0, 1.0, 61), Note(1.0, 1.0, 64)]
    page_times = np.arange(0, 2, 1 / 60)
    agrees = np.where(page_times < 1, 60.0 + 2 * page_times, 64.0)
    other = np.where(page_times < 1, 60.0 + 2 * page_times, 66.5)  # another voice on the second
    line = heard.note_curve(times, midi, notes, [0.0, 0.4], (page_times, agrees))
    assert line["m"][10] == 60.4 and line["m"][75] == 64.0
    line = heard.note_curve(times, midi, notes, [0.0, 0.4], (page_times, other))
    assert line["m"][10] == 60.4 and line["m"][75] == 64.4  # the note as it is graded otherwise
