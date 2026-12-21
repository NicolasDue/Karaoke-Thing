"""Sing each prepared song's own original voice into the karaoke's grader, and list where it
scores low.

The isolated voice of the record is what the notes, syllable marks and loudness targets were
taken from, so it should score high (not 100%: a singer slides and bends around the written
pitch, and the page hears a voice through its own simple detectors). Where it scores low, the
targets or the grading are wrong there: a note at a pitch the singer does not sing, syllable
marks the page's onset detector does not hear in the same voice, loudness targets that do not
follow it. The grading is the page's own code (bench/self_score.js runs it under Node).

    uv run python bench/self_score.py [songs/generated] [--contrast]

--contrast also grades wrong singing, which must score low: the voice sharp, late, and
another song's voice.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
WORK = Path.home() / ".cache" / "singfit" / "bench" / "self_score"
RESULTS = HERE / "results"
SR = 48000
LOW_PITCH = 0.5  # a stretch of notes whose heard time is on pitch less than this share...
MIN_STRETCH_S = 1.0  # ...over at least this much sung time is a low spot
LOW_TIMING = 0.5  # a phrase whose "on time" (before chance is taken off) is below this
DYN_WINDOW_S = 12.0  # dynamics: the voice's loudness against the targets, over windows this long


def clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def payload_for(melody: Path):
    """The song as the karaoke page gets it, and the original voice beside it."""
    from singfit.config import Config
    from singfit.karaoke.heard import original_targets
    from singfit.karaoke.server import song_payload
    from singfit.songs.from_audio import vocals_for
    from singfit.songs.loader import load_song
    from singfit.songs.model import ParseOptions

    voice = vocals_for(melody)
    if voice is None:
        return None, None
    song = load_song(melody, ParseOptions(config=Config().songs))
    data = song_payload(song, lines=None, **original_targets(voice, song.notes))
    return data, voice


def grade(melody: Path) -> dict | None:
    from singfit.audio.separate import load_stereo
    from singfit.karaoke.loudness import weighted

    data, voice = payload_for(melody)
    if data is None:
        return None
    work = WORK / melody.stem
    work.mkdir(parents=True, exist_ok=True)
    (work / "payload.json").write_text(json.dumps(data), encoding="utf-8")
    mono = load_stereo(voice, SR).mean(axis=0).astype(np.float32)
    mono.tofile(work / "voice.f32")
    weighted(mono, SR).astype(np.float32).tofile(work / "weighted.f32")
    out = run_page(work, work)
    (work / "result.json").write_text(out.stdout, encoding="utf-8")
    return json.loads(out.stdout)


def run_page(song: Path, voice: Path, **wrong: float) -> subprocess.CompletedProcess:
    """The page's grading of the voice kept in `voice` against the song kept in `song` (both
    folders written by `grade`). `wrong`: detune (semitones) or late (seconds), see the script."""
    page = resources.files("singfit.karaoke") / "page.html"
    files = (song / "payload.json", voice / "voice.f32", voice / "weighted.f32")
    out = subprocess.run(
        ["node", str(HERE / "self_score.js"), str(page), *map(str, files)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **{f"SELF_SCORE_{k.upper()}": str(v) for k, v in wrong.items()}},
    )
    if out.returncode != 0:
        raise RuntimeError(f"{song.name}: {out.stderr.strip()[-500:]}")
    return out


PARTS = ("pitch", "pitch_line", "on_time", "flow", "dynamics")
# The share of the notes heard that blind mode would show, for pitch and for volume: low for the
# original voice, high for wrong singing.
BLIND = ("blind_pitch", "blind_loud")
# Wrong singing that must score low, and on what: the voice a semitone sharp, half a semitone
# sharp, late, and the next song's voice in place of this one's. And level notes, slides
# ignored: right by the notes, and below the original by the pitch line.
CONTRASTS = {
    "+1 st": ({"detune": 1.0}, ("pitch", "pitch_line")),
    "+0.5 st": ({"detune": 0.5}, ("pitch", "pitch_line")),
    "0.15 s late": ({"late": 0.15}, ("on_time",)),
    "level notes": ({"level": 1}, ("pitch", "pitch_line")),
    "another song": ({}, PARTS),
}


def contrasts(folders: list[Path]) -> list[dict]:
    """Each song graded on wrong singing (`CONTRASTS`), from the folders `grade` wrote."""

    def one(job: tuple[int, str]) -> dict:
        i, name = job
        song = folders[i]
        voice = folders[(i + 1) % len(folders)] if name == "another song" else song
        got = json.loads(run_page(song, voice, **CONTRASTS[name][0]).stdout)
        return {"song": song.name, "singing": name, **{k: got[k] or 0 for k in PARTS + BLIND}}

    jobs = [(i, name) for i in range(len(folders)) for name in CONTRASTS]
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:  # each is a Node process
        return list(pool.map(one, jobs))


def show_contrasts(wrong: list[dict]) -> None:
    print("\nwrong singing, lowest to highest over the songs (%):")
    for name, (_, parts) in CONTRASTS.items():
        got = [r for r in wrong if r["singing"] == name]
        ends = [
            f"{k} {100 * min(r[k] for r in got):.0f}-{100 * max(r[k] for r in got):.0f}"
            for k in (*parts, *BLIND)
        ]
        print(f"    {name:13} " + "  ".join(ends))


def pitch_spots(notes: list[dict]) -> list[dict]:
    """Stretches of notes the voice is heard on but mostly off their pitch."""
    spots, run = [], []

    def flush():
        heard = sum(n["vt"] for n in run)
        if run and heard >= MIN_STRETCH_S:
            hit = sum(n["credit"] * n["vt"] for n in run)
            off = [n["heard"] - n["p"] for n in run if n["heard"] is not None]
            spots.append(
                {
                    "kind": "pitch",
                    "start": run[0]["t"],
                    "end": run[-1]["t"] + run[-1]["d"],
                    "score": hit / heard,
                    "detail": f"{len(run)} notes, heard {np.median(off):+.1f} st from them (median)"
                    + (
                        f", words '{''.join(n['text'] for n in run).strip()[:40]}'"
                        if any(n["text"] for n in run)
                        else ""
                    ),
                }
            )
        run.clear()

    for n in notes:
        low = n["vt"] > 0.05 and n["credit"] < LOW_PITCH
        if low and (not run or n["t"] - (run[-1]["t"] + run[-1]["d"]) < 0.3):
            run.append(n)
        else:
            flush()
            if low:
                run.append(n)
    flush()
    return spots


def timing_spots(phrases: list[dict]) -> list[dict]:
    return [
        {
            "kind": "timing",
            "start": p["a"],
            "end": p["b"],
            "score": p["on"],
            "detail": f"{p['n']} syllable marks, {p['heard']} onsets heard by the page; "
            f"flow {p['flow']:.0%}, chance {p['chance_on']:.0%}",
        }
        for p in phrases
        if p["on"] is not None and p["n"] >= 3 and p["on"] < LOW_TIMING
    ]


def smooth(c: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """As the page's smoothLevels: over the notes centred within its DYN_SMOOTH_S."""
    from singfit.karaoke.loudness import SMOOTH_S

    return np.array(
        [np.average(v[np.abs(c - x) <= SMOOTH_S], weights=w[np.abs(c - x) <= SMOOTH_S]) for x in c]
    )


def dynamics_spots(notes: list[dict]) -> list[dict]:
    """Windows where the voice's own loudness does not go with the targets taken from it, both
    smoothed as the page smooths them."""
    use = [n for n in notes if n["lv"] is not None and n["level"] is not None and n["vt"] >= 0.1]
    if len(use) < 8:
        return []
    t = np.array([n["t"] + n["d"] / 2 for n in use])
    w = np.array([n["vt"] for n in use])
    target = smooth(t, np.array([n["lv"] for n in use]), w)
    level = smooth(t, np.array([n["level"] for n in use]), w)
    spots = []
    a = t[0]
    while a < t[-1]:
        inside = (t >= a) & (t < a + DYN_WINDOW_S)
        if inside.sum() >= 8 and np.std(target[inside]) > 0.5 and np.std(level[inside]) > 0:
            r = float(np.corrcoef(target[inside], level[inside])[0, 1])
            if r < 0.5:
                spots.append(
                    {
                        "kind": "dynamics",
                        "start": float(a),
                        "end": float(a + DYN_WINDOW_S),
                        "score": max(0.0, r),
                        "detail": f"correlation {r:+.2f} over {int(inside.sum())} notes; targets "
                        f"vary {np.ptp(target[inside]):.1f} dB",
                    }
                )
        a += DYN_WINDOW_S
    return spots


def main() -> None:
    given = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = Path(given[0]) if given else Path("songs/generated")
    rows, spots = [], []
    for melody in sorted(folder.glob("*.mid")):
        got = grade(melody)
        if got is None:
            continue
        found = pitch_spots(got["notes"]) + timing_spots(got["phrases"])
        found += dynamics_spots(got["notes"])
        pct = lambda v: "  –" if v is None else f"{100 * v:3.0f}%"  # noqa: E731
        print(
            f"{melody.stem[:36]:37} on pitch {pct(got['pitch'])}  by the line"
            f" {pct(got.get('pitch_line'))}  on time {pct(got['on_time'])}"
            f"  flow {pct(got['flow'])}  dynamics {pct(got['dynamics'])}"
            f"  shown blind: pitch {pct(got['blind_pitch'])} volume {pct(got['blind_loud'])}",
            flush=True,
        )
        rows.append(
            {
                "song": melody.stem,
                **{k: got.get(k) for k in (*PARTS, *BLIND, "lag")},
            }
        )
        for s in sorted(found, key=lambda s: s["start"]):
            print(
                f"    {s['kind']:8} {clock(s['start'])}-{clock(s['end'])}  "
                f"{100 * s['score']:3.0f}%  {s['detail']}"
            )
            spots.append({"song": melody.stem, **s})
    wrong = []
    if "--contrast" in sys.argv:
        wrong = contrasts([WORK / row["song"] for row in rows])
        show_contrasts(wrong)
    RESULTS.mkdir(exist_ok=True)
    tables = {"self_score.csv": rows, "self_score_spots.csv": spots, "self_score_wrong.csv": wrong}
    for name, table in tables.items():
        if table:
            with open(RESULTS / name, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)


if __name__ == "__main__":
    main()
