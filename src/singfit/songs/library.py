"""Where a song's files live: what was given, and what singfit made from it.

    songs/source/      files someone provides; singfit only reads them
    songs/generated/   files `singfit prepare` writes; safe to delete, they can be made again

A song is every file in `source/` with the same name before the extension. Any of these may
be there, and `prepare` uses all it finds:

    Name.flac (or .mp3, .m4a, .wav ...)   the recording
    Name.txt                              the lyrics, one sung line per line
    Name.lrc                              lyrics with times (per line, or per word)
    Name.mid                              the melody, as a MIDI file
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SOURCE = "source"
GENERATED = "generated"
AUDIO_EXTENSIONS = (".flac", ".mp3", ".m4a", ".wav", ".ogg", ".opus", ".aac", ".aiff", ".wma")
MELODY_EXTENSIONS = (".mid", ".midi")
INSTRUMENTAL_SUFFIX = ".instrumental.m4a"
VOCALS_SUFFIX = ".vocals.m4a"  # kept for aligning lyrics; the karaoke does not play it
VOICES_SUFFIX = ".voices.m4a"  # every voice, backing ones included; not played either
THEME_SUFFIX = ".theme.json"  # the song's colours and emoji for the karaoke (`prepare --theme`)
HEARD_LYRICS_SUFFIX = ".heard.txt"  # lyrics heard in the voice, when none were given; to correct
LEAD_SUFFIX = ".lead.m4a"  # the lead model's own output, before `fill_lead`; not played
RECORD_SUFFIX = ".json"  # what each generated song was made from, and how
WORD_TAG = re.compile(r"<\d+:\d+(?:\.\d+)?>")
LINE_TAG = re.compile(r"^\s*\[\d+:\d+(?:\.\d+)?\]", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class Given:
    """The files provided for one song. Any may be missing."""

    name: str
    audio: Path | None = None
    words: Path | None = None  # plain lyrics
    timed: Path | None = None  # .lrc
    melody: Path | None = None  # MIDI

    def files(self) -> dict[str, Path]:
        parts = {"audio": self.audio, "words": self.words, "timed": self.timed}
        return {k: v for k, v in {**parts, "melody": self.melody}.items() if v is not None}

    def signature(self) -> dict[str, Any]:
        """What identifies the inputs: a change in any of them means the song is made again."""
        return {
            kind: {"file": p.name, "size": p.stat().st_size, "modified": int(p.stat().st_mtime)}
            for kind, p in self.files().items()
        }


@dataclass(frozen=True, slots=True)
class Made:
    """Where the generated files of one song go."""

    melody: Path
    lyrics: Path
    vocals: Path
    voices: Path
    lead: Path
    instrumental: Path
    record: Path


def made_paths(generated: Path, name: str) -> Made:
    return Made(
        melody=generated / f"{name}.mid",
        lyrics=generated / f"{name}.lrc",
        vocals=generated / f"{name}{VOCALS_SUFFIX}",
        voices=generated / f"{name}{VOICES_SUFFIX}",
        lead=generated / f"{name}{LEAD_SUFFIX}",
        instrumental=generated / f"{name}{INSTRUMENTAL_SUFFIX}",
        record=generated / f"{name}{RECORD_SUFFIX}",
    )


def find_given(source: Path) -> list[Given]:
    """Every song in the source folder, by name. Hidden files and folders are ignored."""
    found: dict[str, dict[str, Path]] = {}
    for p in sorted(source.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        kind = (
            "audio"
            if ext in AUDIO_EXTENSIONS
            else "words"
            if ext == ".txt"
            else "timed"
            if ext == ".lrc"
            else "melody"
            if ext in MELODY_EXTENSIONS
            else None
        )
        if kind:
            found.setdefault(p.stem, {}).setdefault(kind, p)  # first of several, by name
    return [Given(name=name, **files) for name, files in sorted(found.items())]


def timing_of(lrc_text: str) -> str:
    """How finely a lyrics text is timed: "words", "lines" or "none"."""
    if WORD_TAG.search(lrc_text):
        return "words"
    return "lines" if LINE_TAG.search(lrc_text) else "none"


def read_record(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_record(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
