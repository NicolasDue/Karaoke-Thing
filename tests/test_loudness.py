import json
import re
import shutil
import subprocess
from importlib import resources

import numpy as np
import pytest
from scipy.signal import freqz

from singfit.karaoke import history, loudness
from singfit.karaoke.server import song_payload
from singfit.songs.model import Note
from tests.test_karaoke import make_song

SR = loudness.SR


def tone(amps, seconds=2.0, hz=220.0):
    t = np.arange(int(seconds * SR)) / SR
    return np.concatenate([a * np.sin(2 * np.pi * hz * t) for a in amps])


def levels(mono, notes):
    return loudness.note_levels(*loudness.loudness(mono, SR), notes)


def test_a_note_sung_louder_is_given_a_higher_level():
    notes = [Note(0.0, 2.0, 57), Note(2.0, 2.0, 57), Note(4.0, 2.0, 57)]
    got = levels(tone([0.1, 0.4, 0.1]), notes)
    assert got[0] == pytest.approx(0.0, abs=0.5) and got[2] == pytest.approx(0.0, abs=0.5)
    assert 9.0 < got[1] <= 12.1  # four times the amplitude is 12 dB, a little smoothed


def test_levels_do_not_depend_on_the_recording_level():
    notes = [Note(0.0, 2.0, 57), Note(2.0, 2.0, 57), Note(4.0, 2.0, 57)]
    mono = tone([0.1, 0.3, 0.2])
    assert levels(mono, notes) == pytest.approx(levels(mono * 0.05, notes), abs=0.11)


def test_a_near_silent_note_does_not_sway_the_levels():
    notes = [Note(0.0, 2.0, 57), Note(2.0, 2.0, 57), Note(4.0, 2.0, 57)]
    assert levels(tone([0.2, 0.0001, 0.2]), notes)[1] == -loudness.CLIP_DB


def test_a_note_past_the_audio_has_no_level():
    got = levels(tone([0.2]), [Note(0.5, 1.0, 57), Note(9.0, 1.0, 57)])
    assert got[1] is None and got[0] == 0.0


def test_the_weighting_is_the_loudness_meters_k_weighting():
    hp = loudness._biquad("highpass", loudness.HIGHPASS_HZ, SR, q=loudness.HIGHPASS_Q)
    shelf = loudness._biquad("highshelf", loudness.SHELF_HZ, SR, gain_db=loudness.SHELF_DB)
    freqs = np.array([20.0, 200.0, 6000.0])
    gain = np.ones(3)
    for b, a in (hp, shelf):
        gain = gain * np.abs(freqz(b, a, worN=freqs, fs=SR)[1])
    db = 20 * np.log10(gain)
    assert db[0] < -5 and abs(db[1]) < 0.5 and 3.5 < db[2] < 4.1


def test_the_page_measures_the_microphone_as_the_singer_is_measured():
    page = (resources.files("singfit.karaoke") / "page.html").read_text(encoding="utf-8")
    assert f"const DYN_SMOOTH_S = {loudness.SMOOTH_S};" in page
    assert f"const DYN_CLIP_DB = {loudness.CLIP_DB:g};" in page
    assert f'type: "highpass", frequency: {loudness.HIGHPASS_HZ:g}' in page
    shelf = f'type: "highshelf", frequency: {loudness.SHELF_HZ:g}, gain: {loudness.SHELF_DB:g}'
    assert shelf in page


def test_the_payload_carries_one_level_per_note_or_none():
    song = make_song([60, 62, 64, 65, 67, 65, 64, 62])
    given = [0.0, 1.5, None, -2.0, 0.0, 0.0, 0.0, 0.0]
    assert song_payload(song, lines=[], levels=given)["levels"][1] == 1.5
    assert song_payload(song, lines=[], levels=[0.0])["levels"] is None
    assert song_payload(song, lines=[])["levels"] is None


def test_dynamics_is_kept_beside_the_score_not_in_it():
    row = history.clean_row({"song": "A", "pitch": 0.8, "on_time": 0.6, "dynamics": 0.2})
    assert row["dynamics"] == 0.2 and row["score"] == 0.7
    assert history.clean_row({"song": "A", "pitch": 1})["dynamics"] is None
    with pytest.raises(ValueError):
        history.clean_row({"song": "A", "pitch": 1, "dynamics": 1.5})


PAGE_DYNAMICS = """
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const consts = html.match(/const DYN_[A-Z_]+ = [^;]+;/g).join("\\n");
const from = html.indexOf("function smoothLevels");
const to = html.indexOf("\\n}\\n", html.indexOf("function dynamicsScore")) + 3;
const score = new Function("notes", consts + html.slice(from, to) + "; return dynamicsScore();");
console.log(JSON.stringify(JSON.parse(process.argv[3]).map(notes => score(notes))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's script")
def test_the_page_scores_following_the_singers_ups_and_downs(tmp_path):
    target = [0, -4, 3, 1, -6, 5, 0, -2, 4, -3, 2, -5]

    def sung(levels, voiced=0.3):
        power = [10 ** (v / 10) for v in levels]
        return [
            {"t": i * 1.2, "d": 1.0, "lv": target[i], "pw": p * voiced, "vt": voiced}
            for i, p in enumerate(power)
        ]

    takes = [
        sung([20 + 1.5 * v for v in target]),  # louder overall and wider: still follows
        sung([20 - v for v in target]),  # loud where the singer is soft
        sung([20 + v for v in target], voiced=0.05),  # too little sung to judge
        sung([20 + v for v in target])[:5],  # too few notes
    ]
    (tmp_path / "dyn.js").write_text(PAGE_DYNAMICS)
    page = resources.files("singfit.karaoke") / "page.html"
    out = subprocess.run(
        ["node", str(tmp_path / "dyn.js"), str(page), json.dumps(takes)],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    follows, opposite, short, few = json.loads(out.stdout)
    assert follows == pytest.approx(1.0, abs=1e-6)
    assert opposite == 0 and short is None and few is None
    assert re.search(r"dynamics: dynamicsScore\(\)", page.read_text(encoding="utf-8"))
