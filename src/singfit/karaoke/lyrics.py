"""Timed lyrics from song files, as lines of (time_s, syllable).

MIDI: lyric meta events, or text events in the .kar convention. UltraStar: the note texts.
Files without lyrics give an empty list.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

Syllable = tuple[float, str]
Line = list[Syllable]

MAX_LINE_CHARS = 48
LINE_GAP_S = 1.5  # a silence this long starts a new line when the file marks no line breaks
MIN_TEXT_EVENTS = 20  # fewer text events than this are titles and credits, not lyrics


def _split_long(line: Line) -> list[Line]:
    """Break a line that is too long to show, at word boundaries."""
    out: list[Line] = []
    current: Line = []
    length = 0
    for t, text in line:
        starts_word = not current or current[-1][1].endswith((" ", "-")) or text.startswith(" ")
        if current and length + len(text) > MAX_LINE_CHARS and starts_word:
            out.append(current)
            current, length = [], 0
        current.append((t, text))
        length += len(text)
    if current:
        out.append(current)
    return out


def lines_from_events(events: list[Syllable]) -> list[Line]:
    """Group timed text events into lines.

    Line-break markers: a leading "/" or "\\" (.kar) and "\\r" or "\\n" anywhere (lyric events).
    Without any marker, lines break at long silences.
    """
    lines: list[Line] = []
    current: Line = []
    marked = False
    cleaned: list[tuple[float, str, bool, bool]] = []  # time, text, break before, break after
    for t, raw in sorted(events, key=lambda e: e[0]):
        text = raw.replace("\x00", "")
        if text.startswith("@"):  # .kar header lines (title, language, credits)
            continue
        before = text.startswith(("/", "\\"))
        after = text.endswith(("\r", "\n"))
        inner = text.strip("\r\n")
        if "\n" in inner or "\r" in inner:  # break in the middle: split there
            after = True
            inner = inner.replace("\r", " ").replace("\n", " ")
        text = inner.lstrip("/\\")
        marked = marked or before or after
        cleaned.append((t, text, before, after))

    last_t = None
    for t, text, before, after in cleaned:
        gap_break = not marked and last_t is not None and t - last_t > LINE_GAP_S
        if (before or gap_break) and current:
            lines.append(current)
            current = []
        if text.strip():
            current.append((t, text))
            last_t = t
        if after and current:
            lines.append(current)
            current = []
    if current:
        lines.append(current)
    return [part for line in lines for part in _split_long(line)]


def midi_lyrics(path: Path) -> list[Line]:
    import pretty_midi

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = pretty_midi.PrettyMIDI(str(path))
    except Exception:
        return []
    events = [(float(e.time), e.text) for e in pm.lyrics]
    if sum(1 for _, text in events if text.strip()) < MIN_TEXT_EVENTS:
        texts = [(float(e.time), e.text) for e in getattr(pm, "text_events", [])]
        sung = [e for e in texts if e[1].strip() and not e[1].startswith("@")]
        events = texts if len(sung) >= MIN_TEXT_EVENTS else []
    return lines_from_events(events)


def ultrastar_lyrics(path: Path) -> list[Line]:
    from ..songs.ultrastar import _read_text

    bpm, gap_s = None, 0.0
    lines: list[Line] = []
    current: Line = []
    singer = None
    for raw in _read_text(path).splitlines():
        s = raw.rstrip("\r\n")
        if not s.strip():
            continue
        if s.startswith("#"):
            key, _, value = s[1:].partition(":")
            try:
                if key.strip().upper() == "BPM":
                    bpm = float(value.strip().replace(",", "."))
                elif key.strip().upper() == "GAP":
                    gap_s = float(value.strip().replace(",", ".")) / 1000.0
            except ValueError:
                return []
            continue
        tag = s.lstrip()[0]
        if tag == "E":
            break
        if tag == "P":
            singer = s.strip()[1:].strip()
            continue
        if singer not in (None, "1"):
            continue
        if tag == "-":
            if current:
                lines.append(current)
                current = []
            continue
        parts = s.lstrip()[1:].lstrip().split(" ", 3)
        if bpm is None or bpm <= 0 or len(parts) < 4:
            continue
        try:
            start = gap_s + int(parts[0]) * 60.0 / (bpm * 4.0)
        except ValueError:
            continue
        if parts[3].strip():
            current.append((start, parts[3].replace("~", "")))
    if current:
        lines.append(current)
    lines = [[s for s in line if s[1]] for line in lines]
    return [part for line in lines if line for part in _split_long(line)]


_LRC_TIME = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]")
_LRC_WORD = re.compile(r"<(\d+):(\d+(?:\.\d+)?)>")


def lrc_lyrics(path: Path) -> list[Line]:
    """Synced lyrics in LRC format: `[mm:ss.xx]a line`, optionally `<mm:ss.xx>` before words."""
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    offset_s = 0.0
    m = re.search(r"\[offset:\s*([+-]?\d+)\s*\]", text, re.IGNORECASE)
    if m:
        offset_s = -int(m.group(1)) / 1000.0  # positive offset = lyrics appear earlier
    lines: list[Line] = []
    for raw in text.splitlines():
        stamps = []
        rest = raw.strip()
        while True:
            m = _LRC_TIME.match(rest)
            if not m:
                break
            stamps.append(int(m.group(1)) * 60 + float(m.group(2).replace(":", ".")))
            rest = rest[m.end() :].lstrip()
        if not stamps or not _LRC_WORD.sub("", rest).strip():
            continue
        for start in stamps:  # a repeated line carries several timestamps
            line: Line = []
            pos, t = 0, start
            for w in _LRC_WORD.finditer(rest):
                if rest[pos : w.start()]:
                    line.append((t + offset_s, rest[pos : w.start()]))
                t = int(w.group(1)) * 60 + float(w.group(2))
                pos = w.end()
            if rest[pos:]:
                line.append((t + offset_s, rest[pos:]))
            lines.append(line)
    lines.sort(key=lambda line: line[0][0])
    return [part for line in lines for part in _split_long(line)]


def load_lyrics(path: str | Path) -> list[Line]:
    """Lyrics for a song file. A `<name>.lrc` next to it wins over lyrics inside the file."""
    p = Path(path)
    sidecar = p.with_suffix(".lrc")
    if sidecar.is_file():
        found = lrc_lyrics(sidecar)
        if found:
            return found
    if p.suffix.lower() in (".mid", ".midi", ".kar"):
        return midi_lyrics(p)
    if p.suffix.lower() == ".txt":
        return ultrastar_lyrics(p)
    return []
