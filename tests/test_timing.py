"""Syllable onsets, and the karaoke page's timing and flow scores (its own code, run by Node)."""

import json
import shutil
import subprocess
from importlib import resources

import numpy as np
import pytest

from singfit.karaoke.onsets import SR, detect_onsets, steady_onsets
from singfit.karaoke.server import song_payload
from tests.conftest import make_song

HARNESS = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const from = html.indexOf("/* ---------- onset detection"), to = html.indexOf("const hzToMidi");
const names = "makeOnsetDetector, splitPhrases, judgePhrase, timingTotals";
const api = new Function(html.slice(from, to) + "; return { " + names + " };")();
const x = new Float32Array(fs.readFileSync(process.argv[3]).buffer.slice(0));
const det = api.makeOnsetDetector(Number(process.argv[4])), heard = [];
for (let i = 0; i < x.length; i += 700) {
  const part = x.subarray(i, Math.min(x.length, i + 700));
  heard.push(...det.push(part, (i + part.length) / Number(process.argv[4])));
}
const cases = JSON.parse(process.argv[5]), scores = {};
for (const [name, c] of Object.entries(cases)) {
  const phrases = api.splitPhrases(c.targets);
  for (const p of phrases) Object.assign(p, api.judgePhrase(p.T, c.sung, c.others));
  scores[name] = api.timingTotals(phrases);
}
console.log(JSON.stringify({ heard, scores }));
"""


def syllables(times, sr=SR, length_s=None):
    """A voice-like test signal: a short buzz starting at each time, silence between."""
    audio = np.zeros(int((length_s or max(times) + 0.5) * sr), dtype=np.float32)
    t = np.arange(int(0.09 * sr)) / sr
    buzz = sum(np.sin(2 * np.pi * 160 * k * t) / k for k in range(1, 12)) * np.exp(-t / 0.04)
    for at in times:
        i = int(at * sr)
        audio[i : i + len(buzz)] += (0.2 * buzz).astype(np.float32)
    return audio


def uneven_times(n=40, seed=3):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.choice([0.14, 0.21, 0.28, 0.42], size=n)) + 0.5


def test_onsets_found_where_syllables_start():
    times = uneven_times()
    found = np.array(detect_onsets(syllables(times), SR))
    assert len(found) == len(times)
    assert np.max(np.abs(found - times)) < 0.02


def test_steady_onsets_are_onsets_found_again_with_the_frames_moved():
    times = [0.5, 0.9, 1.3, 1.7, 2.3]
    audio = syllables(times)
    found = detect_onsets(audio, SR)
    steady, rest = steady_onsets(audio, SR)
    assert set(steady) <= set(found) and len(steady) >= len(times) - 1
    assert all(min(abs(t - s) for s in steady) > 0.035 for t in rest)
    assert steady_onsets(np.zeros(SR, dtype=np.float32), SR) == ([], [])


def test_silence_and_faint_noise_have_no_onsets():
    assert detect_onsets(np.zeros(SR, dtype=np.float32), SR) == []
    noise = np.random.default_rng(1).normal(0, 0.001, SR).astype(np.float32)
    assert detect_onsets(noise, SR) == []


def test_payload_onsets_default_to_note_starts_and_keep_only_sung_ones():
    song = make_song([60, 62, 64, 65, 67, 65, 64, 62])
    starts = [round(n.start_s, 3) for n in song.notes]
    assert song_payload(song, lines=[])["onsets"] == starts
    inside = song.notes[2].start_s + 0.02
    far = song.notes[-1].start_s + song.notes[-1].dur_s + 5
    assert song_payload(song, lines=[], onsets=[far, inside])["onsets"] == [round(inside, 3)]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_page_detector_matches_python_and_scores_timing_and_flow(tmp_path):
    times = uneven_times(60)
    audio = syllables(times)
    expected = detect_onsets(audio, SR)
    rng = np.random.default_rng(7)
    span = (float(times[0]), float(times[-1]))
    cases = {
        "exact": {"targets": expected, "sung": expected},
        "late": {"targets": expected, "sung": [t + 0.1 for t in expected]},
        "random": {"targets": expected, "sung": sorted(rng.uniform(*span, len(expected)).tolist())},
        "silent": {"targets": expected, "sung": []},
    }
    # sounds between the syllables: counted against the singer, unless the original makes them
    between = [(a + b) / 2 for a, b in zip(expected, expected[1:], strict=False) if b - a > 0.2]
    busy = sorted(expected + between)
    cases["extra"] = {"targets": expected, "sung": busy}
    cases["excused"] = {"targets": expected, "sung": busy, "others": between}
    (tmp_path / "voice.f32").write_bytes(audio.tobytes())
    (tmp_path / "harness.js").write_text(HARNESS)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "harness.js"), str(page), str(tmp_path / "voice.f32"), str(SR)]
        + [json.dumps(cases)],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(out.stdout)
    assert np.allclose(result["heard"], expected, atol=1e-3)  # the page hears what Python hears

    s = result["scores"]
    assert s["exact"]["on"] > 0.95 and s["exact"]["flow"] > 0.95
    assert s["late"]["on"] < 0.3 and s["late"]["flow"] > 0.9  # steadily late: flow kept
    assert abs(s["late"]["lag"] - 0.1) < 0.015
    assert s["random"]["on"] < 0.25 and s["random"]["flow"] < 0.25 and s["random"]["lag"] is None
    assert s["silent"]["on"] == 0 and s["silent"]["flow"] == 0
    assert s["extra"]["on"] < 0.85 and s["excused"]["on"] > 0.95


CALIBRATION = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const from = html.indexOf("/* ---------- delay calibration"), to = html.indexOf("const hzToMidi");
const names = "clickOffset, delayFrom, CLICK_EVERY_S";
const api = new Function(html.slice(from, to) + "; return { " + names + " };")();
const sounds = JSON.parse(process.argv[3]), offsets = [], taken = new Set();
for (const at of sounds) {
  const hit = api.clickOffset(at, 1.0, 40);
  if (hit && !taken.has(hit.k)) { taken.add(hit.k); offsets.push(hit.d); }
}
console.log(JSON.stringify({ every: api.CLICK_EVERY_S, ...api.delayFrom(offsets) }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_calibration_finds_the_delay_despite_jitter_and_stray_sounds(tmp_path):
    every = 0.6
    rng = np.random.default_rng(11)
    sounds = [1.0 + k * every + 0.18 + rng.normal(0, 0.02) for k in range(40) if k % 7 != 3]
    sounds += [
        1.0 + 5 * every + 0.5,
        0.2,
        1.0 + 12 * every + 0.3,
    ]  # a cough, a noise before, an echo
    (tmp_path / "calibration.js").write_text(CALIBRATION)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "calibration.js"), str(page), json.dumps(sorted(sounds))],
        capture_output=True,
        text=True,
        check=True,
    )
    r = json.loads(out.stdout)
    assert r["every"] == every
    assert r["n"] >= 30
    assert abs(r["delay"] - 0.18) < 0.01
    assert r["spread"] < 0.03


SIGHT = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const from = html.indexOf("/* ---------- delay calibration"), to = html.indexOf("const hzToMidi");
const names = "clickOffset, delayFrom, screenDelayFrom, CLICK_EVERY_S, SIGHT_BEATS";
const api = new Function(html.slice(from, to) + "; return { " + names + " };")();
const every = api.CLICK_EVERY_S * api.SIGHT_BEATS, c = JSON.parse(process.argv[3]);
console.log(JSON.stringify(c.map(({ picture, out, mic }) => {
  const offsets = [];
  for (let k = 0; k < 9; k++) {
    const hit = api.clickOffset(3 + k * every + picture + mic + 0.01 * (k % 3 - 1), 3, 9, every);
    if (hit && hit.k === k) offsets.push(hit.d);
  }
  return api.screenDelayFrom(api.delayFrom(offsets).delay, out + mic, out);
})));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_the_flash_test_finds_the_pictures_delay_whatever_the_microphone_adds(tmp_path):
    cases = [
        {"picture": 0.12, "out": 0.02, "mic": 0.03},
        {"picture": 0.9, "out": 0.2, "mic": 0.15},  # later than a whole beat of the click test
        {"picture": 1.5, "out": 0.02, "mic": 0.2},
    ]
    (tmp_path / "sight.js").write_text(SIGHT)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "sight.js"), str(page), json.dumps(cases)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout) == pytest.approx([c["picture"] for c in cases], abs=0.011)


LINES = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const from = html.indexOf("const LINE_LEAD_S"), to = html.indexOf("function updateLyrics");
const api = new Function(html.slice(from, to) + "; return { lineTimes };")();
console.log(JSON.stringify(api.lineTimes(JSON.parse(process.argv[3]))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_a_lyric_line_stays_up_until_its_last_word_is_sung(tmp_path):
    lines = [
        [[10.0, "one "], [10.4, "two"]],  # shown early: nothing before it
        [[11.0, "back "], [11.5, "to "], [12.0, "back"]],  # 0.6 s after the last word of line 1
        [[12.2, "at "], [12.6, "once"]],  # starts before line 2's last word could be over
        [[20.0, "after "], [20.5, "a "], [21.0, "rest"]],  # a long gap: the full lead
    ]
    (tmp_path / "lines.js").write_text(LINES)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "lines.js"), str(page), json.dumps(lines)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout) == pytest.approx([8.5, 10.9, 12.2, 18.5])
