"""UltraStar .txt parser and writer.

Format summary:
    #TITLE:..., #ARTIST:..., #BPM:300 (decimal comma allowed), #GAP:1200 (ms)
    <type> <start_beat> <length_beats> <pitch> <text>   type in  : * F R G
    - <beat>          line break (ignored: phrases come from rests)
    P1 / P2           duet singers (only P1 kept)
    E                 end of song
Beat length is 60 / (BPM * 4) seconds; pitch 0 is C4 (MIDI 60).
"""

from __future__ import annotations

from pathlib import Path

from ..errors import SongParseError
from .model import Note, ParseOptions, Song, build_song, clean_vocal_line

PITCHED_TYPES = {":", "*"}
UNPITCHED_TYPES = {"F", "R", "G"}


def _parse_number(text: str, what: str, path: Path) -> float:
    try:
        return float(text.strip().replace(",", "."))
    except ValueError as e:
        raise SongParseError(f"{path.name}: invalid {what}: {text.strip()!r}") from e


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


class UltraStarParser:
    extensions = (".txt",)

    def parse(self, path: Path, options: ParseOptions) -> Song:
        cfg = options.config
        text = _read_text(path)
        header: dict[str, str] = {}
        notes: list[Note] = []
        warns: list[str] = []
        dropped = 0
        total = 0
        singer = None  # None (solo), "P1", "P2", ...
        saw_duet = False
        beat_s = None
        gap_s = 0.0

        for lineno, line in enumerate(text.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if ":" not in s:
                    continue
                key, value = s[1:].split(":", 1)
                header[key.strip().upper()] = value.strip()
                continue
            if beat_s is None:
                # First body line: validate header.
                if header.get("RELATIVE", "").lower() in ("yes", "true", "1"):
                    raise SongParseError(f"{path.name}: relative mode not supported")
                if "BPM" not in header:
                    raise SongParseError(f"{path.name}: missing #BPM header")
                bpm = _parse_number(header["BPM"], "BPM", path)
                if bpm <= 0:
                    raise SongParseError(f"{path.name}: BPM must be positive")
                beat_s = 60.0 / (bpm * 4.0)
                if "GAP" in header:
                    gap_s = _parse_number(header["GAP"], "GAP", path) / 1000.0

            tag = s[0]
            if tag == "E":
                break
            if tag == "P" and s[1:].strip().isdigit():
                singer = "P" + s[1:].strip()
                saw_duet = True
                continue
            if tag == "-":
                continue
            if tag in PITCHED_TYPES or tag in UNPITCHED_TYPES:
                parts = s[1:].split(maxsplit=3)
                if len(parts) < 3:
                    raise SongParseError(f"{path.name}: line {lineno}: malformed note line")
                try:
                    start_beat = int(parts[0])
                    length = int(parts[1])
                    pitch = int(parts[2])
                except ValueError as e:
                    raise SongParseError(f"{path.name}: line {lineno}: malformed note line") from e
                if singer not in (None, "P1"):
                    continue
                total += 1
                if tag in UNPITCHED_TYPES:
                    dropped += 1
                    continue
                if length <= 0:
                    raise SongParseError(f"{path.name}: line {lineno}: non-positive note length")
                notes.append(
                    Note(
                        start_s=gap_s + start_beat * beat_s,
                        dur_s=length * beat_s,
                        pitch=pitch + 60,
                    )
                )
                continue
            raise SongParseError(f"{path.name}: line {lineno}: unrecognised line {s[:20]!r}")

        if beat_s is None:
            raise SongParseError(f"{path.name}: no notes found")
        if saw_duet:
            warns.append("duet file: only singer P1 is used")
        if total and dropped / total > cfg.max_dropped_share:
            warns.append(f"{dropped} of {total} notes are freestyle/rap and were ignored")

        notes, cleaned = clean_vocal_line(notes, cfg, path.name)
        warns.extend(cleaned)
        return build_song(
            title=header.get("TITLE") or path.stem,
            artist=header.get("ARTIST") or None,
            path=str(path),
            format="ultrastar",
            notes=notes,
            config=cfg,
            warnings=warns,
        )


def write_ultrastar(
    path: str | Path,
    notes: list[Note],
    *,
    title: str,
    artist: str | None = None,
    bpm: float = 300.0,
    gap_ms: float = 0.0,
) -> None:
    """Write notes to an UltraStar file. Note times must fall on the beat grid of `bpm`."""
    beat_s = 60.0 / (bpm * 4.0)
    lines = [f"#TITLE:{title}"]
    if artist:
        lines.append(f"#ARTIST:{artist}")
    lines += [f"#BPM:{bpm:g}", f"#GAP:{gap_ms:g}"]
    prev_end = None
    for n in notes:
        start = round((n.start_s - gap_ms / 1000.0) / beat_s)
        length = max(1, round(n.dur_s / beat_s))
        if prev_end is not None and start > prev_end:
            lines.append(f"- {prev_end}")
        lines.append(f": {start} {length} {n.pitch - 60} la")
        prev_end = start + length
    lines.append("E")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
