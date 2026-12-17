"""Build the karaoke page and serve it on localhost (browsers need that for the microphone)."""

from __future__ import annotations

import bisect
import json
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

from ..config import Config
from ..scoring.engine import score_song
from ..songs.model import Song
from ..voice.profile import VoiceProfile
from . import delay
from .lyrics import Line, load_lyrics

PLACEHOLDER = "/*__DATA__*/null"
SYLLABLE_SNAP_S = 0.15  # a syllable belongs to the note that starts this close to it
ONSET_SLACK_S = 0.1  # an onset this close to a note belongs to the melody
CREDITS_LEAD_S = 3.0  # lyric lines ending this long before the first note are credits


def song_payload(
    song: Song,
    lines: Sequence[Line] | None = None,
    profile: VoiceProfile | None = None,
    config: Config | None = None,
    onsets: Sequence[float] | None = None,
) -> dict[str, Any]:
    """One song as the page needs it. With a profile, the keys that suit the voice are added.

    `onsets` are the syllable starts heard in the original voice; timing is scored against them.
    Only those inside the melody count. Without them, every note start is a syllable start.
    """
    lines = load_lyrics(song.path) if lines is None else lines
    first = song.notes[0].start_s
    lines = [list(line) for line in lines if line and line[-1][0] >= first - CREDITS_LEAD_S]

    starts = [n.start_s for n in song.notes]
    texts = [""] * len(starts)
    for line in lines:
        for t, text in line:
            i = bisect.bisect_left(starts, t)
            near = [j for j in (i - 1, i) if 0 <= j < len(starts)]
            j = min(near, key=lambda k: abs(starts[k] - t))
            if abs(starts[j] - t) <= SYLLABLE_SNAP_S:
                texts[j] += text

    title = f"{song.artist} - {song.title}" if song.artist else song.title
    data: dict[str, Any] = {
        "title": title,
        "notes": [
            [round(n.start_s, 3), round(n.dur_s, 3), n.pitch, texts[i]]
            for i, n in enumerate(song.notes)
        ],
        "lines": [[[round(t, 3), text] for t, text in line] for line in lines],
        "warnings": list(song.warnings),
        "onsets": _sung_onsets(onsets, song) if onsets else [round(t, 3) for t in starts],
        "audio": None,  # URL of the instrumental, set by the caller when there is one
        "shift_original": None,
        "shift_best": None,
    }
    if profile is not None:
        result = score_song(profile, song, config or Config())
        data["shift_original"] = result.original.shift
        data["shift_best"] = result.best.shift
    return data


def _sung_onsets(onsets: Sequence[float], song: Song) -> list[float]:
    """The onsets that fall inside a note (with a little slack): what the singer did, not noise."""
    starts = [n.start_s for n in song.notes]
    kept = []
    for t in sorted(onsets):
        i = bisect.bisect_right(starts, t + ONSET_SLACK_S) - 1
        if i >= 0 and t <= song.notes[i].start_s + song.notes[i].dur_s + ONSET_SLACK_S:
            kept.append(round(t, 3))
    return kept


def build_page(songs: Sequence[dict[str, Any]]) -> str:
    """The page with the songs embedded: one self-contained HTML document."""
    template = resources.files(__package__).joinpath("page.html").read_text(encoding="utf-8")
    data = json.dumps({"songs": list(songs)}, ensure_ascii=False).replace("</", "<\\/")
    assert PLACEHOLDER in template
    return template.replace(PLACEHOLDER, data, 1)


def make_server(
    html: str,
    port: int = 0,
    audio_files: Sequence[Path] = (),
    calibrations: Path | None = None,
) -> ThreadingHTTPServer:
    """Serve the page at / and the given audio files at /audio/<index>.

    /delay gives the delay model and the computer's load; a calibration posted there is added to
    the `calibrations` file (kept in memory only when there is none) and the model is refitted.
    """
    body = html.encode("utf-8")
    files = list(audio_files)
    rows = delay.load_rows(calibrations) if calibrations else []
    state = {"model": delay.fit(rows)}

    def delay_reply() -> bytes:
        return json.dumps({"model": state["model"], "load": delay.system_load()}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(body, "text/html; charset=utf-8")
                return
            if path.startswith("/audio/") and path[7:].isdigit() and int(path[7:]) < len(files):
                try:
                    self._send(files[int(path[7:])].read_bytes(), "audio/mp4")
                except OSError:
                    self.send_error(404)
                return
            if path == "/delay":
                self._send(delay_reply(), "application/json")
                return
            self.send_error(404)

        def do_POST(self) -> None:
            # Only this page may add calibrations: another site's script cannot send JSON here.
            length = int(self.headers.get("Content-Length") or 0)
            is_json = (self.headers.get("Content-Type") or "").startswith("application/json")
            if self.path != "/delay" or not is_json or not 0 < length <= 10_000:
                self.send_error(400)
                return
            try:
                row = delay.clean_row(json.loads(self.rfile.read(length)))
            except (ValueError, TypeError, AttributeError):
                self.send_error(400)
                return
            rows.append(row)
            if calibrations:
                try:
                    delay.append_row(calibrations, row)
                except OSError:
                    pass  # still learned for this session
            state["model"] = delay.fit(rows)
            self._send(delay_reply(), "application/json")

        def _send(self, data: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args: Any) -> None:  # keep the terminal quiet
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
