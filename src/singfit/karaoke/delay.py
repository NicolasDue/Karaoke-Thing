"""A small learned model of the microphone delay.

Every click-along calibration is kept as one row: the delay it measured, what the browser said
about its own audio delays, which headphones and microphone were in use, and how busy the
computer was. From those rows a linear model is fitted that predicts the delay from the same
readings, so the page can keep the delay right without asking for a new calibration.

The model is Bayesian ridge regression, chosen because the data is a handful of rows:

    delay = w . readings + shift + shift of this pair of devices

Before any calibration it is the browser's own estimate (weights of 1 on the reported delays,
0 on the load readings, no shifts). Each weight and shift has a prior spread that says how far
data may move it; the spread of a device pair's shift is wide, so one calibration on a pair is
enough to learn it, while the weights only move once several calibrations agree.

The page predicts with the same formula (`predictDelay` in page.html); keep the two in step.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Readings, in the order of the weights. All delays in seconds.
#   out    AudioContext.outputLatency   base   AudioContext.baseLatency
#   inp    the microphone track's reported latency
#   load   the computer's load average per processor core
#   frame  the page's average time between drawn frames
FEATURES = ("out", "base", "inp", "load", "frame")
PRIOR_WEIGHTS = (1.0, 1.0, 1.0, 0.0, 0.0)
WEIGHT_SPREAD = (0.5, 0.5, 0.5, 0.01, 0.5)  # how far each weight may move from its prior
SHIFT_SPREAD_S = 0.03  # the shift common to all devices
DEVICE_SPREAD_S = 0.15  # the shift of one pair of devices, before any are known
DEVICE_SPREAD_WEIGHT = 0.5  # that starting guess counts as this many device pairs
DEVICE_SPREAD_ROUNDS = 8
NOISE_S = 0.015  # how far one steady calibration is from the truth
STEADY_S = 0.03  # a calibration with this much spread counts half as much
MAX_DELAY_S = 0.6
DEFAULT_STORE = Path.home() / ".singfit" / "calibrations.jsonl"


def device_key(row: Mapping[str, Any]) -> str:
    return f"{row.get('out_device', '')}|{row.get('in_device', '')}"


def clean_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A calibration as it is stored. Raises ValueError when it is not a usable measurement."""
    row: dict[str, Any] = {}
    for name in ("delay", "spread", *FEATURES):
        value = float(raw.get(name, 0.0) or 0.0)
        if not math.isfinite(value) or not 0.0 <= value <= 100.0:
            raise ValueError(f"bad value for {name}")
        row[name] = round(value, 5)
    if not 0.0 <= row["delay"] <= MAX_DELAY_S:
        raise ValueError("delay out of range")
    row["n"] = int(raw.get("n", 0))
    row["sample_rate"] = int(raw.get("sample_rate", 0) or 0)
    for name in ("out_device", "in_device"):
        row[name] = str(raw.get(name, ""))[:200]
    row["at"] = float(raw.get("at") or time.time())
    return row


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Every stored calibration; lines that cannot be read are skipped."""
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(clean_row(json.loads(line)))
            except (ValueError, TypeError):
                continue
    return rows


def append_row(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def fit(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The model for these calibrations, as plain data the page can use."""
    devices = sorted({device_key(r) for r in rows})
    k = len(FEATURES)
    size = k + 1 + len(devices)
    prior = np.zeros(size)
    prior[:k] = PRIOR_WEIGHTS
    spread = np.array([*WEIGHT_SPREAD, SHIFT_SPREAD_S, *[DEVICE_SPREAD_S] * len(devices)])
    theta = prior.copy()
    if rows:
        x = np.zeros((len(rows), size))
        for i, r in enumerate(rows):
            x[i, :k] = [r[name] for name in FEATURES]
            x[i, k] = 1.0
            x[i, k + 1 + devices.index(device_key(r))] = 1.0
        y = np.array([r["delay"] for r in rows])
        # An uneven calibration is a noisier measurement.
        noise = NOISE_S * np.sqrt(1.0 + np.array([(r["spread"] / STEADY_S) ** 2 for r in rows]))
        # Solve for the move away from the prior, with each move scaled by its spread. How much
        # device pairs differ from one another is itself learned: when their shifts agree, what
        # they share goes to the common shift, which then also serves devices not seen yet.
        for _ in range(DEVICE_SPREAD_ROUNDS):
            a = np.vstack([(x * spread) / noise[:, None], np.eye(size)])
            b = np.concatenate([(y - x @ prior) / noise, np.zeros(size)])
            theta = prior + spread * np.linalg.lstsq(a, b, rcond=None)[0]
            shifts = theta[k + 1 :]
            seen = DEVICE_SPREAD_WEIGHT * DEVICE_SPREAD_S**2 + float(np.sum(shifts**2))
            spread[k + 1 :] = max(NOISE_S, math.sqrt(seen / (DEVICE_SPREAD_WEIGHT + len(devices))))
    return {
        "features": list(FEATURES),
        "weights": [float(w) for w in theta[:k]],
        "shift": float(theta[k]),
        "devices": {d: float(theta[k + 1 + i]) for i, d in enumerate(devices)},
        "rows": len(rows),
    }


def predict(model: Mapping[str, Any], readings: Mapping[str, float], device: str = "") -> float:
    total = model["shift"] + model["devices"].get(device, 0.0)
    for name, weight in zip(model["features"], model["weights"], strict=True):
        total += weight * readings.get(name, 0.0)
    return min(MAX_DELAY_S, max(0.0, total))


def system_load() -> float:
    """Load average of the last minute per processor core; 0 where the system has none."""
    try:
        return os.getloadavg()[0] / (os.cpu_count() or 1)
    except (AttributeError, OSError):
        return 0.0
