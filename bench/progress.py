"""How far the benchmark runs are, as progress bars with an ETA. Read-only: it only looks at
the files the runs write and at the running processes, so it never disturbs them.

    uv run python bench/progress.py           # once
    uv run python bench/progress.py --watch   # refreshed every 5 s, until Ctrl-C
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

import jamendo  # noqa: E402
import melody  # noqa: E402
import voice_gate  # noqa: E402

RECENT = 4  # the ETA uses the pace of the last few songs
LONGEST_GAP_S = 3600  # a longer gap between two songs is a pause (a restart), not their pace


def running() -> list[str]:
    out = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
    return [
        line
        for line in out.splitlines()
        if "bin/python" in line and "bench/" in line and "progress.py" not in line
    ]


def stage(name: str, done: list[float], total: int, active: bool, waiting: str = "") -> str:
    """One line: a bar if the stage is running or part done, else what it waits for."""
    n = len(done)
    if n >= total:
        return f"{name}: done ({n}/{total})"
    if not active:
        return f"{name}: {waiting or 'not running'} ({n}/{total} done)"
    done = sorted(done)
    gaps = [b - a for a, b in zip(done, done[1:], strict=False) if b - a < LONGEST_GAP_S][-RECENT:]
    pace = sum(gaps) / len(gaps) if gaps else None
    since = time.time() - done[-1] if done else 0.0
    elapsed = (pace or 0.0) * n + since if pace else since
    bar = tqdm.format_meter(
        n, total, elapsed, ncols=100, prefix=name, unit="song", rate=1 / pace if pace else None
    )
    note = f"  {pace / 60:.1f} min/song lately; this song {since / 60:.0f} min in" if pace else ""
    return bar + note


def report() -> str:
    songs = jamendo.songs()
    procs = running()
    on = lambda text: any(text in p for p in procs)  # noqa: E731

    def mtimes(paths):
        return [p.stat().st_mtime for p in paths if p.is_file()]

    work = jamendo.WORK
    separated = mtimes(work / s["name"] / f"{s['name']}.mid" for s in songs)
    gate_done = mtimes(voice_gate.CACHE / f"{s['name']}.npz" for s in songs)
    lines = [
        stage("Separating the benchmark songs", separated, len(songs), on("jamendo.py separate")),
        stage(
            "Lyric timing (forced alignment)",
            mtimes(work / s["name"] / "pred.mms_full.json" for s in songs),
            len(songs),
            on("jamendo.py align mms"),
            "waits for the separation",
        ),
        stage(
            "Lyric timing with Whisper",
            mtimes(work / s["name"] / "pred.mms_whisper_repeats.json" for s in songs),
            len(songs),
            on("jamendo.py align whisper"),
            "waits for the forced alignment",
        ),
        stage(
            "Voice gate: classifier features",
            gate_done,
            len(songs),
            on("voice_gate.py") and len(gate_done) < len(separated),
            "to run again once all songs are separated"
            if len(separated) > len(gate_done)
            else "not running",
        ),
        stage(
            "Notes per method (pYIN, RMVPE, SOME)",
            mtimes(
                melody.CACHE / f"{s['name']}.vocals.m4a.v{melody.METHODS_VERSION}.npz"
                for s in songs
            ),
            len(songs),
            on("melody.py voicing") or on("voice_gate.py"),
            "waits for Whisper",
        ),
    ]
    scored = jamendo.RESULTS / "jamendo.csv"
    if scored.is_file():
        when = time.strftime("%H:%M", time.localtime(scored.stat().st_mtime))
        lines.append(f"Lyric scores last written at {when} (bench/results/jamendo.csv)")
    lines.append("Running: " + (", ".join(p.split("bench/")[-1] for p in procs) or "nothing"))
    return "\n".join(lines)


if __name__ == "__main__":
    if "--watch" not in sys.argv:
        print(report())
        sys.exit()
    try:
        while True:
            text = report()
            print("\033[2J\033[H" + time.strftime("%H:%M:%S") + "\n" + text, flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        pass
