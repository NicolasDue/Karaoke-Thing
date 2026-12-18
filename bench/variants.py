"""Run the whole of `prepare` under different settings and score each against the singer's flags.

    uv run python bench/variants.py run [variant ...]    # all variants if none named
    uv run python bench/variants.py score

Each variant writes to its own folder under WORK, never to songs/generated; the separated
stems already in songs/generated are copied in, so nothing is separated again. Scores: the
flag checks (bench/flags.py) and, for songs with a reference vocal line, how well the notes
match it (bench/melody.py).
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from dataclasses import astuple, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).parent.parent
GENERATED = ROOT / "songs" / "generated"
WORK = Path.home() / ".cache" / "singfit" / "bench" / "variants"
RESULTS = Path(__file__).parent / "results"
SONGS = [  # with stems in songs/generated
    "Ordinary World",
    "01. Legendary Iron Hood",
    "06. Daydreaming in the Projects",
    "02. (How Could Anybody) Feel at Home",
    "Black Hole Sun",
    "Virtual Insanity (Remastered 2006)",
    "Periódico de Ayer",
    "Down Under",
    "Where Is My Mind (2007 Remaster)",
]
# name: settings of [songs] changed; every one given, so defaults cannot drift. "gate": "share"
# hides the learned gate's file, as before it existed (the repeat filler then tests the share).
LEVEL = {"note_filter": False}  # soft notes by a fixed level threshold, as before the filter
VARIANTS = {
    "pyin": LEVEL | {"note_model": "pyin", "min_voice_share": 0.0, "min_sung_chance": 0.0},
    "some": LEVEL | {"note_model": "some", "min_voice_share": 0.0, "min_sung_chance": 0.0},
    "some_gate5": LEVEL | {"note_model": "some", "min_voice_share": 0.5, "gate": "share"},
    "some_gate3": LEVEL | {"note_model": "some", "min_voice_share": 0.3, "gate": "share"},
    "pyin_gate3": LEVEL | {"note_model": "pyin", "min_voice_share": 0.3, "gate": "share"},
    "some_sung2": LEVEL | {"note_model": "some", "min_voice_share": 0.0, "min_sung_chance": 0.2},
    "some_both1": LEVEL | {"note_model": "some", "min_voice_share": 0.5, "min_sung_chance": 0.1},
    "some_both2": LEVEL | {"note_model": "some", "min_voice_share": 0.5, "min_sung_chance": 0.2},
    "some_both3": LEVEL | {"note_model": "some", "min_voice_share": 0.5, "min_sung_chance": 0.3},
    # The learned note filter (singfit.songs.sung) in place of the level threshold.
    "filter": {"note_model": "some", "min_voice_share": 0.5, "min_sung_chance": 0.1},
}


def _stems_ready(name: str) -> bool:
    from singfit.songs.library import INSTRUMENTAL_SUFFIX, LEAD_SUFFIX, VOICES_SUFFIX

    stems = [GENERATED / f"{name}{s}" for s in (LEAD_SUFFIX, VOICES_SUFFIX, INSTRUMENTAL_SUFFIX)]
    record = GENERATED / f"{name}.json"
    # Stems newer than the song's record are still being made by a prepare run.
    return (
        all(p.is_file() for p in stems)
        and record.is_file()
        and record.stat().st_mtime >= max(p.stat().st_mtime for p in stems)
    )


def run(names: list[str]) -> None:
    import singfit.songs.prepare as prepare
    from singfit.config import Config
    from singfit.errors import SingfitError
    from singfit.karaoke.align import Word
    from singfit.songs.library import (
        INSTRUMENTAL_SUFFIX,
        LEAD_SUFFIX,
        VOICES_SUFFIX,
        find_given,
    )
    from singfit.songs.prepare import prepare_song

    # The lyrics come out the same in every variant (they are timed in the voice, before any
    # note is found): time them once per song, kept on disk while the separation is unchanged.
    timed = prepare._time_lyrics
    store = WORK / "_lyrics"
    store.mkdir(parents=True, exist_ok=True)

    def time_once(given, vocals, out):
        kept, lrc = store / f"{given.name}.json", store / f"{given.name}.lrc"
        lead = GENERATED / f"{given.name}{LEAD_SUFFIX}"
        if kept.is_file() and kept.stat().st_mtime >= lead.stat().st_mtime:
            data = json.loads(kept.read_text(encoding="utf-8"))
            shutil.copyfile(lrc, out)
            words = data["words"]
            if words is not None:
                words = [[Word(*w) for w in line] for line in words]
            return words, data["done"]
        words, done = timed(given, vocals, out)
        rows = None if words is None else [[list(astuple(w)) for w in ws] for ws in words]
        kept.write_text(json.dumps({"words": rows, "done": done}), encoding="utf-8")
        shutil.copyfile(out, lrc)
        return words, done

    prepare._time_lyrics = time_once
    base = Config.load(ROOT / "singfit.toml")
    givens = {g.name: g for g in find_given(ROOT / "songs" / "source")}
    from singfit.audio import sounds

    learned = sounds.GATE
    for variant in names or list(VARIANTS):
        settings = dict(VARIANTS[variant])
        sounds.GATE = learned if settings.pop("gate", "learned") == "learned" else WORK / "none"
        config = replace(base, songs=replace(base.songs, **settings))
        out = WORK / variant
        out.mkdir(parents=True, exist_ok=True)
        for name in SONGS:
            if not _stems_ready(name):
                print(f"{variant}: {name}: stems not ready, skipped", flush=True)
                continue
            for suffix in (LEAD_SUFFIX, VOICES_SUFFIX, INSTRUMENTAL_SUFFIX):
                shutil.copy2(GENERATED / f"{name}{suffix}", out / f"{name}{suffix}")
            try:
                got = prepare_song(givens[name], out, config)
                print(f"{variant}: {name}: {'; '.join(got.remarks)[:150]}", flush=True)
            except SingfitError as e:
                print(f"{variant}: {name}: FAILED {e}", flush=True)


def repeat_agreement(lines, notes) -> tuple[float, float]:
    """How alike the notes of repeated lines are: (agreeing seconds, compared seconds).

    Each pair of repeats is laid over each other at their first words' starts (each word's
    stretch moved by its own start difference), and compared every STEP where both have a
    note: agreeing when the pitches are the same. Uses no reference: a method that makes
    fewer random mistakes agrees more with itself.
    """
    import numpy as np

    from singfit.karaoke.align import Word
    from singfit.songs.repeats import repeat_groups

    step = 0.02
    words = [[Word(w, t, t, 1.0) for t, w in ws] for ws in lines]
    starts = np.array([a for a, _, _ in notes])

    def pitch_at(t):
        i = np.searchsorted(starts, t, side="right") - 1
        if i >= 0 and notes[i][1] > t:
            return notes[i][2]
        return None

    agree = compared = 0
    for group in repeat_groups(words):
        for x, i in enumerate(group):
            for j in group[x + 1 :]:
                a, b = lines[i], lines[j]
                if len(a) != len(b):
                    continue
                ends_a = [t for t, _ in a[1:]] + [a[-1][0] + 1.0]
                for (ta, _), (tb, _), end in zip(a, b, ends_a, strict=True):
                    for t in np.arange(ta, min(end, ta + 2.0), step):
                        pa, pb = pitch_at(t), pitch_at(tb + (t - ta))
                        if pa is not None and pb is not None:
                            compared += 1
                            agree += pa == pb
    return agree * step, compared * step


def score() -> None:
    import flags
    import melody

    from singfit.songs.model import Note

    refs = {}
    for name, midi in melody.REFERENCES.items():
        refs[name] = melody.reference(name, *midi)
    rows = []
    for variant in VARIANTS:
        out = WORK / variant
        if not out.is_dir():
            continue
        print(f"\n{variant}")
        passed = flags.run(out)
        row = {"variant": variant, "flags_passed": passed, "flags": len(flags.CHECKS)}
        shares = {}  # per song, so that a song with many repeats does not decide alone
        for name in SONGS:
            lrc, mid = out / f"{name}.lrc", out / f"{name}.mid"
            if lrc.is_file() and mid.is_file():
                a, c = repeat_agreement(flags.read_lines(lrc), flags.read_notes(mid))
                if c > 0:
                    shares[name] = a / c
                    row[f"repeats_{name.split('. ')[-1][:12].lower().replace(' ', '_')}"] = round(
                        a / c, 3
                    )
        row["repeats_agree"] = round(sum(shares.values()) / max(len(shares), 1), 3)
        print(f"  repeated lines: notes agree {row['repeats_agree']:.1%} ({len(shares)} songs)")
        for name, (ref, missing) in refs.items():
            made = out / f"{name}.mid"
            if not made.is_file():
                continue
            frames = int(ref[-1].end_s / melody.STEP) + 40
            notes = [Note(a, b - a, p) for a, b, p in flags.read_notes(made)]
            got = melody.score(melody.grid_from_notes(notes, frames), ref, frames, missing)
            short = name.split(" (")[0].lower().replace(" ", "_")
            row |= {f"{short}_{k}": v for k, v in got.items() if k != "reference_s"}
            print(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in got.items()))
        rows.append(row)
    RESULTS.mkdir(exist_ok=True)
    keys = sorted(
        {k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99
    )
    with open(RESULTS / "variants.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2:]), "score": score}[sys.argv[1]]()
