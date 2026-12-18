"""Parser registry keyed by file extension, and song discovery."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..errors import SingfitError, SongParseError
from .midi import MidiParser
from .model import ParseOptions, Song, SongParser
from .ultrastar import UltraStarParser

PARSERS: dict[str, SongParser] = {}


def register_parser(parser: SongParser) -> SongParser:
    for ext in parser.extensions:
        PARSERS[ext.lower()] = parser
    return parser


register_parser(MidiParser())
register_parser(UltraStarParser())


def supported_extensions() -> tuple[str, ...]:
    return tuple(sorted(PARSERS))


def load_song(path: str | Path, options: ParseOptions | None = None) -> Song:
    p = Path(path)
    parser = PARSERS.get(p.suffix.lower())
    if parser is None:
        raise SongParseError(f"{p.name}: unsupported file type {p.suffix!r}")
    if not p.is_file():
        raise SongParseError(f"{p}: file not found")
    return parser.parse(p, options or ParseOptions())


def _plain_lyrics(path: Path) -> bool:
    """A .txt with no UltraStar header at all: a lyrics sheet kept beside a melody, not a song."""
    if path.suffix.lower() != ".txt":
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return not any(line.lstrip("\ufeff ").startswith("#") for line in text.splitlines())


def discover_songs(paths: Iterable[str | Path]) -> list[Path]:
    """Expand files and directories (recursively) into song files with a supported extension.

    Explicitly named files are kept even with an unsupported extension, so load_song can report
    them; files found inside directories are filtered by extension.
    """
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            moved = {"extracted": "generated", "audio": "source", "midi": "catalog/midi"}
            hint = ""
            if p.name in moved and (p.parent / moved[p.name]).exists():
                hint = f" (song folders were reorganised: use {p.parent / moved[p.name]})"
            raise SingfitError(f"song path not found: {p}{hint}")
        if p.is_dir():
            candidates = sorted(
                f
                for f in p.rglob("*")
                if f.is_file() and f.suffix.lower() in PARSERS and not _plain_lyrics(f)
            )
        else:
            candidates = [p]
        for f in candidates:
            key = f.resolve()
            if key not in seen:
                seen.add(key)
                found.append(f)
    return found
