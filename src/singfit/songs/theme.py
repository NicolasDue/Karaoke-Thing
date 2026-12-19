"""A colour theme and an emoji for each song, chosen by a language model (Mistral).

The karaoke page keeps its layout; a theme only gives it the song's colours (the same CSS
variables cat mode sets) and an emoji that rides the tip of your voice, as the cat does. Asked
once per song while preparing it, with the song's name and its first lyric lines, and kept as
`Song.theme.json` next to the song's other generated files.

The colours are checked before they are kept: text must be readable on the background (WCAG
contrast 4.5:1), the dim text and the three judgement colours visible on it. A theme that fails
is sent back once with what failed; if it fails again there is no theme, and the page keeps its
own colours.

The API key is read from the environment (`MISTRAL_API_KEY`) and never written anywhere.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..errors import SingfitError

API_URL = "https://api.mistral.ai/v1/chat/completions"
KEY_ENV = "MISTRAL_API_KEY"
TIMEOUT_S = 60
LYRIC_LINES = 16  # the first lines are enough for the mood; the model often knows the song

# The page's CSS variables (see karaoke/page.html), what each is for, and the least contrast
# each needs against the background.
COLOURS = {
    "bg": ("page background", None),
    "panel": ("buttons and boxes, a little apart from the background", None),
    "line": ("borders and grid lines, faint on the background", None),
    "text": ("main text and the sung lyrics", 4.5),
    "dim": ("secondary text, labels, lyrics still to sing", 2.5),
    "note": ("the melody's note bars", 1.4),
    "hit": ("a note sung right (traditionally a green)", 2.0),
    "near": ("a note sung close (traditionally an amber)", 2.0),
    "off": ("a note sung wrong (traditionally a red)", 2.0),
    "accent": ("highlights, the active button, your voice's dot", 2.5),
    "zone": ("the in-tune zone of the tuner bar, soft", None),
}
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
LRC_TAG = re.compile(r"\[[^\]]*\]|<[^>]*>")

PROMPT = """You design the colour theme of a karaoke screen for one song.

Song: {name}
{lyrics}
Choose:
- "emoji": one emoji that stands for this song (its title, story or mood). It rides the singer's
  pitch on screen, so it should be a single, clear picture.
- "colours": a palette in the song's mood (its album art, era, genre or story), as "#rrggbb"
  hex for each of these keys:
{keys}
The screen is mostly background with thin note bars on it, used for minutes at a time: keep the
background calm (very dark or very light), and make "hit", "near" and "off" easy to tell apart
from each other at a glance, still meaning right, close and wrong. Text must be easy to read on
the background.

Reply with JSON only: {{"emoji": "...", "colours": {{"bg": "#......", ...}}}}"""


class ThemeError(SingfitError):
    pass


def api_key() -> str | None:
    return os.environ.get(KEY_ENV) or None


def lyric_lines(lrc: Path, n: int = LYRIC_LINES) -> list[str]:
    """The first `n` sung lines of a generated .lrc, without its time tags."""
    if not lrc.is_file():
        return []
    lines = []
    for raw in lrc.read_text(encoding="utf-8").splitlines():
        text = " ".join(LRC_TAG.sub("", raw).split())
        if text and not re.match(r"^\w+:", text):  # skip [ar:...]-style headers left as text
            lines.append(text)
        if len(lines) >= n:
            break
    return lines


def _luminance(hex_colour: str) -> float:
    def channel(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def check(raw: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """The theme the page can use, or None and what is wrong with it."""
    if not isinstance(raw, dict):
        return None, ["the reply is not a JSON object"]
    problems = []
    emoji = raw.get("emoji")
    if not isinstance(emoji, str) or not emoji.strip() or len(emoji.strip()) > 12:
        problems.append('"emoji" must be one emoji')
    elif re.search(r"[A-Za-z0-9]", emoji):
        problems.append('"emoji" must be an emoji, not text')
    colours = raw.get("colours")
    if not isinstance(colours, dict):
        return None, problems + ['"colours" must be an object']
    for key in COLOURS:
        if not isinstance(colours.get(key), str) or not HEX.match(colours[key]):
            problems.append(f'colour "{key}" must be "#rrggbb"')
    if problems:
        return None, problems
    bg = colours["bg"]
    for key, (_, least) in COLOURS.items():
        if least is not None and (c := contrast(colours[key], bg)) < least:
            problems.append(f'"{key}" has contrast {c:.1f} with "bg"; it needs {least}')
    for a, b in (("hit", "near"), ("near", "off"), ("hit", "off")):
        if contrast(colours[a], colours[b]) < 1.15 and _hue_gap(colours[a], colours[b]) < 40:
            problems.append(f'"{a}" and "{b}" are too alike')
    if problems:
        return None, problems
    theme = {
        "emoji": emoji.strip(),
        "colours": {k: colours[k].lower() for k in COLOURS},
        "light": _luminance(bg) > 0.4,
    }
    return theme, []


def _hue_gap(a: str, b: str) -> float:
    import colorsys

    ha, hb = (
        colorsys.rgb_to_hsv(*(int(x[i : i + 2], 16) / 255 for i in (1, 3, 5)))[0] * 360
        for x in (a, b)
    )
    d = abs(ha - hb) % 360
    return min(d, 360 - d)


def _ask(messages: list[dict[str, str]], key: str, model: str) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": 0.7,
        }
    ).encode()
    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as reply:
            data = json.load(reply)
    except urllib.error.HTTPError as e:
        detail = e.read(300).decode("utf-8", "replace").strip()
        raise ThemeError(f"Mistral answered {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        raise ThemeError(f"could not reach Mistral: {e}") from e
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise ThemeError("unexpected reply from Mistral") from e


def make_theme(name: str, lyrics: list[str], key: str, model: str) -> dict[str, Any]:
    """Ask the model for a theme; one retry with what was wrong. Raises ThemeError."""
    keys = "\n".join(f'  "{k}": {what}' for k, (what, _) in COLOURS.items())
    words = "Lyrics (first lines):\n" + "\n".join(lyrics) + "\n" if lyrics else ""
    messages = [{"role": "user", "content": PROMPT.format(name=name, lyrics=words, keys=keys)}]
    problems: list[str] = []
    for _ in range(2):
        content = _ask(messages, key, model)
        try:
            raw = json.loads(content)
        except json.JSONDecodeError:
            raw = None
        theme, problems = check(raw)
        if theme is not None:
            theme["model"] = model
            return theme
        messages += [
            {"role": "assistant", "content": content},
            {
                "role": "user",
                "content": "Fix these and reply with the whole JSON again:\n- "
                + "\n- ".join(problems),
            },
        ]
    raise ThemeError("no usable theme: " + "; ".join(problems))


def load_theme(path: Path) -> dict[str, Any] | None:
    """A saved theme, checked again (it may have been edited by hand); None if unusable."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    theme, _ = check(raw)
    return theme


def save_theme(path: Path, theme: dict[str, Any]) -> None:
    path.write_text(json.dumps(theme, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
