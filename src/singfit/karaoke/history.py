"""The scores of finished karaoke songs, kept across sessions so progress can be shown.

One JSON line per finished song in `~/.singfit/scores.jsonl`: which song, when, and the
scores the page shows (on pitch, on time, flow, dynamics) as shares 0..1. `score` is the mean
of the first three over the ones that were measured; it is what the charts plot. Dynamics
(whether you sing louder and softer where the original singer does) is kept beside it, not in
it, until it has been seen on real takes: it is a new measure, and older rows lack it.

Pitch is scored two ways, note by note and against the singer's pitch line (see the page);
`pitch` is the one that was shown (`pitch_mode`: "notes" or "line"), and both are kept as
`pitch_notes` and `pitch_line`, so takes can be compared whichever was shown.

`blind` marks a take sung in blind mode (the notes hidden). The page keeps those apart: they
have their own bests and charts. Rows from before there was a blind mode are not blind.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_STORE = Path.home() / ".singfit" / "scores.jsonl"
PARTS = ("pitch", "on_time", "flow")
EXTRA = ("dynamics", "pitch_notes", "pitch_line")  # stored, not part of `score`
PITCH_MODES = ("notes", "line")


def clean_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A finished song as it is stored. Raises ValueError when it is not a usable result."""
    song = str(raw.get("song") or "").strip()[:300]
    if not song:
        raise ValueError("no song")
    row: dict[str, Any] = {"song": song}
    for name in PARTS + EXTRA:
        value = raw.get(name)
        if value is None:
            row[name] = None
            continue
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"bad value for {name}")
        row[name] = round(value, 4)
    measured = [row[name] for name in PARTS if row[name] is not None]
    if not measured:
        raise ValueError("nothing was measured")
    row["score"] = round(sum(measured) / len(measured), 4)
    mode = raw.get("pitch_mode")
    row["pitch_mode"] = mode if mode in PITCH_MODES else None
    row["blind"] = raw.get("blind") is True
    row["shift"] = max(-36, min(36, int(raw.get("shift") or 0)))
    at = str(raw.get("at") or "")
    try:
        datetime.fromisoformat(at)
    except ValueError:
        at = datetime.now().isoformat(timespec="seconds")  # local time: a day is the singer's day
    row["at"] = at
    return row


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Every stored result, oldest first; lines that cannot be read are skipped."""
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(clean_row(json.loads(line)))
            except (ValueError, TypeError, AttributeError):
                continue
    return rows


FLAGS_STORE = Path.home() / ".singfit" / "flags.jsonl"
FLAG_KINDS = ("lyrics", "notes", "other")


def clean_flag(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A spot the singer marked as wrong while singing: song, song time, and what they saw.

    Kept so the preparation of that song can be looked at there. Raises ValueError when the
    song or the time is missing.
    """
    song = str(raw.get("song") or "").strip()[:300]
    t = float(raw.get("t"))
    if not song or not math.isfinite(t) or not 0.0 <= t <= 36_000:
        raise ValueError("no song or time")
    kind = str(raw.get("kind") or "other")
    return {
        "song": song,
        "t": round(t, 2),
        "kind": kind if kind in FLAG_KINDS else "other",
        "line": str(raw.get("line") or "")[:300],
        "at": datetime.now().isoformat(timespec="seconds"),
    }


def append_row(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
