"""MIDI melody parser: picks the vocal track and reduces it to a monophonic line."""

from __future__ import annotations

import re
import warnings as _warnings
from pathlib import Path

import numpy as np

from ..config import SongsConfig
from ..errors import SongParseError
from .model import Note, ParseOptions, Song, build_song, clean_vocal_line

with _warnings.catch_warnings():
    _warnings.simplefilter("ignore")
    import pretty_midi


def monophony_ratio(intervals: list[tuple[float, float]]) -> float:
    """Share of sounding time during which exactly one note sounds."""
    if not intervals:
        return 0.0
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals])
    active = 0
    last_t = events[0][0]
    one = 0.0
    sounding = 0.0
    for t, delta in events:
        span = t - last_t
        if active >= 1:
            sounding += span
        if active == 1:
            one += span
        active += delta
        last_t = t
    return one / sounding if sounding > 0 else 0.0


def skyline(raw: list[tuple[float, float, int]], min_dur: float) -> list[Note]:
    """Reduce (start, end, pitch) notes to a monophonic line.

    Sort by start then descending pitch; at equal start keep the highest; when a note starts
    before the previous ends, truncate the previous at the new start. Drop notes shorter than
    min_dur.
    """
    ordered = sorted(raw, key=lambda x: (x[0], -x[2]))
    kept: list[list[float]] = []  # [start, end, pitch]
    for s, e, p in ordered:
        if e <= s:
            continue
        if kept and abs(kept[-1][0] - s) < 1e-9:
            continue  # same start, lower pitch: keep the highest already stored
        if kept and s < kept[-1][1]:
            kept[-1][1] = s
        kept.append([s, e, p])
    return [
        Note(start_s=s, dur_s=e - s, pitch=int(p)) for s, e, p in kept if e - s >= min_dur - 1e-9
    ]


def vocal_name_tier(name: str | None, cfg: SongsConfig) -> int:
    """How strongly a track name suggests the lead vocal line.

    3: says vocal/voice/melody... and names no instrument or backing part ("Lead Vocal")
    2: a choir patch often used for the melody ("Voice Oohs", "Choir Aahs")
    1: just "lead" with no instrument ("Lead")
    0: anything else, including "Lead Guitar" and "Backing Vocals"
    """
    n = name or ""
    flags = re.IGNORECASE
    if re.search(cfg.non_vocal_track_pattern, n, flags):
        return 0
    if re.search(cfg.choir_track_pattern, n, flags):
        return 2
    if re.search(cfg.vocal_track_pattern, n, flags):
        return 3
    if re.search(r"\blead\b", n, flags):
        return 1
    return 0


def lyric_alignment(inst, lyric_times: list[float], tolerance_s: float = 0.05) -> float:
    """Share of lyric events that fall on a note onset of this track (karaoke files)."""
    if not lyric_times or not inst.notes:
        return 0.0
    onsets = np.sort(np.array([n.start for n in inst.notes]))
    lyr = np.asarray(lyric_times, dtype=float)
    if len(onsets) == 1:
        nearest = np.abs(onsets[0] - lyr)
    else:
        idx = np.clip(np.searchsorted(onsets, lyr), 1, len(onsets) - 1)
        nearest = np.minimum(np.abs(onsets[idx] - lyr), np.abs(onsets[idx - 1] - lyr))
    return float(np.mean(nearest <= tolerance_s))


def find_vocal_track(
    instruments, lyric_times: list[float], cfg: SongsConfig
) -> tuple[int, str] | None:
    """Index of the lead-vocal track and why, or None when nothing identifies it.

    1. Karaoke lyrics: the track whose note onsets line up with the lyric events.
    2. Track names, by vocal_name_tier; ties go to the more monophonic track. A named track
       must also look like a lead line: mostly monophonic and spanning much of the song.
       (Choir pads and short hooks named "Melody" or "Choir Aahs" fail this.)
    """
    candidates = [
        (i, inst)
        for i, inst in enumerate(instruments)
        if not inst.is_drum and len(inst.notes) >= cfg.min_notes
    ]
    if not candidates:
        return None
    if lyric_times:
        scored = [(lyric_alignment(inst, lyric_times), i) for i, inst in candidates]
        share, i = max(scored)
        if share >= cfg.min_lyric_alignment:
            return i, f"by lyrics ({share:.0%} of lyric events on its notes)"
    song_end = max(n.end for _, inst in candidates for n in inst.notes)

    def looks_like_lead(inst) -> bool:
        mono = monophony_ratio([(n.start, n.end) for n in inst.notes])
        span = max(n.end for n in inst.notes) - min(n.start for n in inst.notes)
        return mono >= cfg.min_vocal_monophony and span >= cfg.min_vocal_span * song_end

    tiers = [
        (vocal_name_tier(inst.name, cfg), i, inst)
        for i, inst in candidates
        if looks_like_lead(inst)
    ]
    top = max((t for t, _, _ in tiers), default=0)
    if top == 0:
        return None
    named = [(i, inst) for t, i, inst in tiers if t == top]
    i, _ = max(named, key=lambda it: monophony_ratio([(n.start, n.end) for n in it[1].notes]))
    return i, "by name"


class MidiParser:
    extensions = (".mid", ".midi")

    def parse(self, path: Path, options: ParseOptions) -> Song:
        cfg = options.config
        try:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                pm = pretty_midi.PrettyMIDI(str(path))
        except Exception as e:  # pretty_midi/mido raise many exception types
            raise SongParseError(f"{path.name}: cannot read MIDI file ({e})") from e

        instruments = list(pm.instruments)
        notes_warnings: list[str] = []
        lyric_times = [ly.time for ly in pm.lyrics if ly.text.strip()]
        inst = self._choose(instruments, lyric_times, options, path, notes_warnings)

        raw = [(n.start, n.end, n.pitch) for n in inst.notes]
        notes = skyline(raw, cfg.min_midi_note_s)
        notes, cleaned = clean_vocal_line(notes, cfg, path.name)
        notes_warnings.extend(cleaned)
        return build_song(
            title=path.stem,
            artist=None,
            path=str(path),
            format="midi",
            notes=notes,
            config=cfg,
            warnings=notes_warnings,
        )

    def _choose(
        self, instruments, lyric_times, options: ParseOptions, path: Path, warns: list[str]
    ):
        cfg = options.config
        if options.track is not None:
            sel = options.track.strip()
            if sel.lstrip("-").isdigit():
                idx = int(sel)
                if not 0 <= idx < len(instruments):
                    raise SongParseError(
                        f"{path.name}: track index {idx} out of range (0..{len(instruments) - 1})"
                    )
                return instruments[idx]
            for inst in instruments:
                if inst.name.strip().lower() == sel.lower():
                    return inst
            names = ", ".join(repr(i.name) for i in instruments) or "none"
            raise SongParseError(f"{path.name}: no track named {sel!r} (tracks: {names})")

        candidates = [
            (i, inst)
            for i, inst in enumerate(instruments)
            if not inst.is_drum and len(inst.notes) >= cfg.min_notes
        ]
        if not candidates:
            raise SongParseError(
                f"{path.name}: no non-drum track with at least {cfg.min_notes} notes"
            )
        if len(candidates) == 1:
            return candidates[0][1]

        found = find_vocal_track(instruments, lyric_times, cfg)
        if found is not None:
            i, reason = found
            warns.append(f"chose track {i} ({instruments[i].name.strip()!r}) {reason}")
            return instruments[i]

        def key(item):
            _, inst = item
            ratio = monophony_ratio([(n.start, n.end) for n in inst.notes])
            return (round(ratio, 6), len(inst.notes))

        i, inst = max(candidates, key=key)
        warns.append(
            f"chose track {i} ({inst.name!r}) as the most monophonic; use --track to override"
        )
        return inst


def write_midi(
    path: str | Path,
    tracks: list[tuple[str, list[Note]]],
    *,
    drum_track: list[Note] | None = None,
) -> None:
    """Write named tracks of notes to a MIDI file (used by the demo and tests)."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    for name, notes in tracks:
        inst = pretty_midi.Instrument(program=52, name=name)  # choir aahs
        for n in notes:
            inst.notes.append(
                pretty_midi.Note(velocity=90, pitch=int(n.pitch), start=n.start_s, end=n.end_s)
            )
        pm.instruments.append(inst)
    if drum_track:
        drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
        for n in drum_track:
            drums.notes.append(
                pretty_midi.Note(velocity=90, pitch=int(n.pitch), start=n.start_s, end=n.end_s)
            )
        pm.instruments.append(drums)
    pm.write(str(path))
