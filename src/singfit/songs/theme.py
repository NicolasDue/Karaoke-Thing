"""A colour theme, a symbol and a visualizer mood for each song, chosen by a language model.

The karaoke page keeps its layout; a theme only gives it the song's colours (the same CSS
variables cat mode sets) and a symbol (any Unicode character) that rides the tip of your
voice, as the cat does. Asked once per song while preparing it, with the song's name and its
first lyric lines, and kept as `Song.theme.json` next to the song's other generated files.

The colours are checked before they are kept: text must be readable on the background (WCAG
contrast 4.5:1), the dim text and the three judgement colours visible on it. A theme that fails
is sent back once with what failed; if it fails again there is no theme, and the page keeps its
own colours.

The visualizer mood is a set of continuous targets (how bright, how fast-moving, how colourful,
which hue and how much it matters) that the page compares with each MilkDrop preset's measured
looks (karaoke/preset_traits.json) to favour the presets that fit, while still picking at
random; `wildcard` is the share of picks taken from any preset, and `hold_s` how long each stays.

The model is Mistral (MISTRAL_API_KEY; the default) or Claude (Haiku, through the `anthropic`
SDK; credentials as the SDK finds them: ANTHROPIC_API_KEY, or a signed-in `ant auth login`
profile), per `songs.theme_provider`. Keys are read from the environment and never written anywhere.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..errors import SingfitError

API_URL = "https://api.mistral.ai/v1/chat/completions"
KEY_ENV = "MISTRAL_API_KEY"
PROVIDERS = ("anthropic", "mistral")
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "mistral": "mistral-large-latest"}
TIMEOUT_S = 180  # reasoning models, with the whole lyrics, can take a minute or two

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
# The visualizer targets, each 0..1 unless said: (meaning, low, high).
VISUALIZER = {
    "brightness": ("how bright the visuals are: 0 the darkest presets, 1 the brightest", 0, 1),
    "motion": ("how fast they move: 0 slow drifting, 1 frantic", 0, 1),
    "colour": ("how colourful: 0 near grey, 1 saturated", 0, 1),
    "hue": ("the main hue wanted, in degrees (0 red, 60 yellow, 120 green, 240 blue)", 0, 360),
    "hue_weight": ("how much that hue matters: 0 not at all, 1 a lot", 0, 1),
    "wildcard": ("share of preset changes that jump to any preset at all, for surprise", 0, 0.5),
    "hold_s": ("seconds each preset stays before blending to the next", 10, 120),
}
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
LRC_TAG = re.compile(r"\[[^\]]*\]|<[^>]*>")

# Two calls per song. First a reading: what the song is about, its stance and the feeling it
# wants to evoke, so the design follows its meaning and not the literal surface of its words (a
# skateboard for a song that mentions one, a proud emblem for a song attacking it). Then the
# design, given the lyrics again and that reading.
READING_PROMPT = """Here is a song. Before anything is designed for it, describe what it is \
really about.

Song: {name}
{lyrics}
Write a short reading of the song, about 150 words, as a critic who knows it well would:
what it is about beneath the surface, and who is speaking to whom; its stance toward that
subject (sincere, longing, angry, mocking, ironic, celebratory...): if it criticises or mocks
something, say so plainly and say what; the emotion it is trying to make the listener feel,
in precise words rather than just "sad" or "happy" (for example "numb nostalgia", "gleeful
absurdity", "quiet dread under a bright pop surface"); its gravity (playful, earnest, solemn,
unsettling); the images it keeps returning to and what they stand for in the song; and the
obvious surface reading that would get it wrong, such as a word in the title taken literally,
or an emblem the song attacks taken as one it celebrates.

If you know the song, its artist, era and context, use that knowledge; if not, read the lyrics
closely. Write prose: no lists, no JSON."""

DESIGN_PROMPT = """You design the look of a karaoke screen for one song: its colours, a symbol \
that rides the singer's voice, and the mood of a faint visualizer behind the notes.

Song: {name}
{lyrics}
A reading of the song:
{reading}

Everything you choose should express that reading (the feeling the song wants to evoke and its
stance) rather than the literal surface of its words.

Choose, in this order:
- "colours": a palette in the song's feeling (and its era, album art or genre where they fit),
  as "#rrggbb" hex for each of these keys:
{keys}
- "visualizer": the mood of the faint MilkDrop (Winamp) visualizer behind the notes, which
  picks presets at random but favours ones near these targets:
{viz}
- "emoji", chosen last, to belong in the scene you have just designed: one symbol for the song.
  It rides the singer's pitch on screen, in front of that background and visualizer, so it
  must fit them; a plain symbol is drawn in the "hit", "near" and "off" colours as the singer
  is judged, a colour emoji in its own colours. It must be a single character or one emoji:
  any Unicode symbol will do, not only emoji: astronomical and weather signs, chess and card
  pieces, flowers and dingbats, stars and geometric figures, arrows, musical, alchemical or
  religious signs, as well as colour emoji. It must read as a symbol on its own: not a letter, a
  digit, punctuation or a piece of a line or box.
  Choose it for what the song means and makes you feel, not for a noun that happens to be in
  its title or lyrics. A song that criticises something must not get that
  thing's proud emblem, which would read as celebrating it; an ironic song gets a symbol that
  carries the irony, or the feeling underneath it. Match the song's gravity: a sad, serious or
  reflective song gets a restrained symbol, never a cartoon; only a playful or over-the-top song
  gets a playful one. When an abstract or symmetric symbol (a star, a geometric figure, a
  knot, a sign) and a pictorial one would fit about equally, lean slightly toward the abstract,
  symmetric one; a concrete picture is right when the song is truly about that thing.
  Symbols the listener liked:
  "Legendary Iron Hood" (the iron-masked villain of underground rap) 👑, "Down Under" (Australia,
  sung with a wink) 🦘, "The Ultimate Showdown of Ultimate Destiny" (an absurd all-out
  battle) 💥.{taken}
The screen is mostly background with thin note bars on it, used for minutes at a time: keep the
background calm (very dark or very light), and make "hit", "near" and "off" easy to tell apart
from each other at a glance, still meaning right, close and wrong. Text must be easy to read on
the background. A dark, brooding song wants dim, slow visuals with a little strangeness; a
manic, playful one bright, fast, colourful ones that change often.

Reply with JSON only, in this order: {{"colours": {{"bg": "#......", ...}}, "visualizer":
{{"brightness": 0.0, ...}}, "emoji": "..."}}"""


class ThemeError(SingfitError):
    pass


class NoCredentials(ThemeError):
    """No key or sign-in for the provider: asking again for the next song will not help."""

    pass


CLAUDE_SIGN_IN = (
    "sign in with `ant auth login` (Anthropic's CLI: brew install anthropics/tap/ant), or put an "
    "API key in ANTHROPIC_API_KEY (`make themes` reads it from the Keychain, service "
    "ANTHROPIC_API_KEY)"
)


def api_key() -> str | None:
    return os.environ.get(KEY_ENV) or None


def schema() -> dict[str, Any]:
    """The reply's JSON schema, for structured outputs (ranges are checked in `check`)."""
    obj = lambda props: {  # noqa: E731
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }
    return obj(
        {
            # In this order: models write JSON top to bottom, and the symbol is chosen to fit
            # the colours and the visualizer.
            "colours": obj({k: {"type": "string"} for k in COLOURS}),
            "visualizer": obj({k: {"type": "number"} for k in VISUALIZER}),
            "emoji": {"type": "string"},
        }
    )


def lyric_lines(lrc: Path, n: int | None = None) -> list[str]:
    """The sung lines of a generated .lrc (all, or the first `n`), without its time tags."""
    if not lrc.is_file():
        return []
    lines = []
    for raw in lrc.read_text(encoding="utf-8").splitlines():
        text = " ".join(LRC_TAG.sub("", raw).split())
        if text and not re.match(r"^\w+:", text):  # skip [ar:...]-style headers left as text
            lines.append(text)
        if n is not None and len(lines) >= n:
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
        problems.append('"emoji" must be one symbol')
    elif re.search(r"[A-Za-z0-9\s]", emoji.strip()):
        problems.append('"emoji" must be one symbol, not text')
    elif (
        unicodedata.category(emoji.strip()[0])[0] == "P" or "\u2500" <= emoji.strip()[0] <= "\u259f"
    ):
        problems.append('"emoji" must be a symbol, not punctuation or a piece of a line or box')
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
    viz = raw.get("visualizer")
    if isinstance(viz, dict) and all(isinstance(viz.get(k), int | float) for k in VISUALIZER):
        # Out of range is clamped, not refused: the colours are what must be right.
        theme["visualizer"] = {
            k: round(min(max(float(viz[k]), lo), hi), 3) for k, (_, lo, hi) in VISUALIZER.items()
        }
    for key in ("reading", "model"):  # kept for the reader: why this theme, and from what
        if isinstance(raw.get(key), str) and raw[key].strip():
            theme[key] = raw[key].strip()
    return theme, []


def _hue_gap(a: str, b: str) -> float:
    import colorsys

    ha, hb = (
        colorsys.rgb_to_hsv(*(int(x[i : i + 2], 16) / 255 for i in (1, 3, 5)))[0] * 360
        for x in (a, b)
    )
    d = abs(ha - hb) % 360
    return min(d, 360 - d)


def _ask(messages: list[dict[str, str]], provider: str, model: str, as_json: bool = True) -> str:
    """The model's text reply; as JSON in the theme's shape, or (as_json=False) prose."""
    if provider == "anthropic":
        return _ask_claude(messages, model, as_json)
    return _ask_mistral(messages, model, as_json)


def _ask_claude(messages: list[dict[str, str]], model: str, as_json: bool = True) -> str:
    try:
        import anthropic
    except ImportError as e:
        raise ThemeError("themes with Claude need the SDK: uv sync --extra theme") from e
    try:
        extra: dict[str, Any] = (
            {"output_config": {"format": {"type": "json_schema", "schema": schema()}}}
            if as_json
            else {}
        )
        reply = anthropic.Anthropic(timeout=TIMEOUT_S).messages.create(
            model=model, max_tokens=16000, messages=messages, **extra
        )
    except TypeError as e:  # how the SDK says it found no credentials at all
        if "authentication" not in str(e).lower():
            raise
        raise NoCredentials(f"no Anthropic credentials found: {CLAUDE_SIGN_IN}") from e
    except anthropic.AuthenticationError as e:
        raise NoCredentials(f"Anthropic refused the credentials: {CLAUDE_SIGN_IN}") from e
    except anthropic.APIStatusError as e:
        raise ThemeError(f"Claude answered {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise ThemeError(f"could not reach Claude: {e}") from e
    except anthropic.AnthropicError as e:  # e.g. no credentials found at all
        raise ThemeError(f"Claude: {e}") from e
    if reply.stop_reason == "refusal":
        raise ThemeError("Claude declined to theme this song")
    text = "".join(b.text for b in reply.content if b.type == "text")
    if not text:
        raise ThemeError(f"no answer from Claude (stopped: {reply.stop_reason})")
    return text


def _ask_mistral(messages: list[dict[str, str]], model: str, as_json: bool = True) -> str:
    key = api_key()
    if key is None:
        raise NoCredentials(f"themes with Mistral need your API key in {KEY_ENV}")
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.7}
    if as_json:
        payload["response_format"] = {"type": "json_object"}
    body = json.dumps(payload).encode()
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
        if e.code == 401:
            raise NoCredentials(f"Mistral refused the key in {KEY_ENV}: {detail}") from e
        raise ThemeError(f"Mistral answered {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        raise ThemeError(f"could not reach Mistral: {e}") from e
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise ThemeError("unexpected reply from Mistral") from e
    if isinstance(content, list):  # reasoning models answer in parts: thinking, then text
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    if not isinstance(content, str) or not content.strip():
        raise ThemeError("no text in Mistral's reply")
    return content


TAKEN = """
  Each song should be told apart at a glance, and other songs in this library already have
  these symbols: {symbols}. Choose a different one; repeat one of them only if nothing else
  comes close to being as right for this song."""


def make_theme(
    name: str,
    lyrics: list[str],
    provider: str = "mistral",
    model: str | None = None,
    taken: Sequence[str] = (),
) -> dict[str, Any]:
    """A reading of the song, then a theme designed from it (one retry with what was wrong).

    `taken` are the symbols of the library's other songs, to keep this one's its own.

    Raises ThemeError."""
    if provider not in PROVIDERS:
        raise ThemeError(f"unknown theme provider {provider!r}: one of {', '.join(PROVIDERS)}")
    model = model or DEFAULT_MODELS[provider]
    keys = "\n".join(f'  "{k}": {what}' for k, (what, _) in COLOURS.items())
    viz = "\n".join(f'  "{k}": {what}' for k, (what, _, _) in VISUALIZER.items())
    words = "Lyrics:\n" + "\n".join(lyrics) + "\n" if lyrics else "(no lyrics)\n"
    ask = [{"role": "user", "content": READING_PROMPT.format(name=name, lyrics=words)}]
    reading = _ask(ask, provider, model, as_json=False).strip()
    others = TAKEN.format(symbols=" ".join(dict.fromkeys(taken))) if taken else ""
    prompt = DESIGN_PROMPT.format(
        name=name, lyrics=words, reading=reading, keys=keys, viz=viz, taken=others
    )
    messages = [{"role": "user", "content": prompt}]
    problems: list[str] = []
    for _ in range(2):
        content = _ask(messages, provider, model)
        try:
            raw = json.loads(content)
        except json.JSONDecodeError:
            raw = None
        theme, problems = check(raw)
        if theme is not None:
            theme["reading"] = reading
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
