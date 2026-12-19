import json

import pytest

from singfit.songs import theme as themes

GOOD = {
    "emoji": "🌞",
    "colours": {
        "bg": "#10131f",
        "panel": "#181c2c",
        "line": "#262b40",
        "text": "#e8eaf2",
        "dim": "#8b91a8",
        "note": "#3d4570",
        "hit": "#4ade80",
        "near": "#fbbf24",
        "off": "#f87171",
        "accent": "#8ab4ff",
        "zone": "#2f5e44",
    },
}


def with_colour(**changes):
    return {"emoji": GOOD["emoji"], "colours": {**GOOD["colours"], **changes}}


def test_a_good_theme_is_kept_and_marked_dark():
    theme, problems = themes.check(GOOD)
    assert problems == []
    assert theme["emoji"] == "🌞" and theme["light"] is False
    assert set(theme["colours"]) == set(themes.COLOURS)


def test_unreadable_text_is_refused():
    theme, problems = themes.check(with_colour(text="#1a1d2a"))
    assert theme is None and any('"text"' in p for p in problems)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {"emoji": "sun", "colours": GOOD["colours"]},
        {"emoji": "🌞", "colours": {**GOOD["colours"], "bg": "dark blue"}},
        {"emoji": "🌞"},
    ],
)
def test_malformed_themes_are_refused(raw):
    theme, problems = themes.check(raw)
    assert theme is None and problems


def test_light_background_is_marked_light():
    theme, problems = themes.check(
        with_colour(
            bg="#fff8ea",
            text="#2b2d2b",
            dim="#6f675e",
            note="#e0a030",
            hit="#2e7d32",
            near="#b35c00",
            off="#b00020",
            accent="#7a4b00",
        )
    )
    assert problems == [] and theme["light"] is True


def test_lyric_lines_drop_time_tags(tmp_path):
    lrc = tmp_path / "Song.lrc"
    lrc.write_text("[ar:Someone]\n[00:01.00]<00:01.00>la <00:01.50>la\n\n[00:03.00]second\n")
    assert themes.lyric_lines(lrc) == ["la la", "second"]


def test_make_theme_reads_the_song_then_designs_from_the_reading(monkeypatch):
    replies = ["A quiet song of loss.", json.dumps(with_colour(text="#1a1d2a")), json.dumps(GOOD)]
    sent = []

    def fake_ask(messages, provider, model, as_json=True):
        sent.append((list(messages), as_json))
        return replies.pop(0)

    monkeypatch.setattr(themes, "_ask", fake_ask)
    theme = themes.make_theme("Song", ["a line", "another line"], "mistral", "m")
    assert theme["emoji"] == "🌞" and theme["model"] == "m"
    assert theme["reading"] == "A quiet song of loss."
    (reading_msgs, reading_json), (design_msgs, design_json), (retry_msgs, _) = sent
    assert reading_json is False and design_json is True
    assert "another line" in reading_msgs[0]["content"]  # all the lyrics, both times
    assert "another line" in design_msgs[0]["content"]
    assert "A quiet song of loss." in design_msgs[0]["content"]
    assert '"text"' in retry_msgs[-1]["content"]  # the retry says what failed


def test_make_theme_is_told_the_symbols_other_songs_have(monkeypatch):
    sent = []

    def fake_ask(messages, provider, model, as_json=True):
        sent.append(messages[0]["content"])
        return json.dumps(GOOD) if as_json else "A reading."

    monkeypatch.setattr(themes, "_ask", fake_ask)
    themes.make_theme("Song", ["a line"], "mistral", "m", taken=["☾", "🌀", "☾"])
    assert "already have\n  these symbols: ☾ 🌀." in sent[1]
    themes.make_theme("Song", ["a line"], "mistral", "m")
    assert "already have" not in sent[3]


def test_saved_theme_round_trips(tmp_path):
    theme, _ = themes.check(GOOD)
    path = tmp_path / "Song.theme.json"
    themes.save_theme(path, theme)
    assert themes.load_theme(path) == theme
    path.write_text("{broken")
    assert themes.load_theme(path) is None


def test_visualizer_targets_are_kept_and_clamped():
    viz = {
        "brightness": 0.2,
        "motion": 1.4,
        "colour": 0.5,
        "hue": 400,
        "hue_weight": 0.3,
        "wildcard": 0.9,
        "hold_s": 3,
    }
    theme, problems = themes.check({**GOOD, "visualizer": viz})
    assert problems == []
    v = theme["visualizer"]
    assert v["brightness"] == 0.2 and v["motion"] == 1 and v["hue"] == 360
    assert v["wildcard"] == 0.5 and v["hold_s"] == 10


def test_a_theme_without_visualizer_targets_still_has_its_colours():
    theme, problems = themes.check({**GOOD, "visualizer": {"brightness": "dark"}})
    assert problems == [] and "visualizer" not in theme


def test_schema_asks_for_every_key():
    s = themes.schema()
    assert s["required"] == ["colours", "visualizer", "emoji"]
    assert set(s["properties"]["colours"]["required"]) == set(themes.COLOURS)
    assert set(s["properties"]["visualizer"]["required"]) == set(themes.VISUALIZER)


def test_mistral_reply_in_parts_is_read_as_its_text(monkeypatch):
    reply = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]},
                        {"type": "text", "text": '{"emoji": "x"}'},
                    ]
                }
            }
        ]
    }

    class Fake:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a):
            return json.dumps(reply).encode()

    monkeypatch.setenv(themes.KEY_ENV, "k")
    monkeypatch.setattr(themes.urllib.request, "urlopen", lambda *a, **k: Fake())
    assert themes._ask_mistral([{"role": "user", "content": "q"}], "m") == '{"emoji": "x"}'


def test_unknown_provider_is_refused():
    with pytest.raises(themes.ThemeError):
        themes.make_theme("Song", [], "openai")


def test_missing_claude_credentials_say_how_to_sign_in(monkeypatch):
    anthropic = pytest.importorskip("anthropic")

    class NoCreds:
        def __init__(self, *a, **k):
            self.messages = self

        def create(self, **k):
            raise TypeError('"Could not resolve authentication method. Expected one of api_key"')

    monkeypatch.setattr(anthropic, "Anthropic", NoCreds)
    with pytest.raises(themes.NoCredentials, match="ant auth login"):
        themes._ask_claude([{"role": "user", "content": "q"}], "claude-haiku-5-5")


def test_missing_mistral_key_is_no_credentials(monkeypatch):
    monkeypatch.delenv(themes.KEY_ENV, raising=False)
    with pytest.raises(themes.NoCredentials):
        themes._ask_mistral([{"role": "user", "content": "q"}], "m")


@pytest.mark.parametrize(
    "symbol,ok",
    [
        ("☾", True),
        ("♜", True),
        ("👑", True),
        ("moon", False),
        ("☾ ✶", False),
        ("└", False),
        ("!", False),
    ],
)
def test_any_single_unicode_symbol_is_accepted(symbol, ok):
    theme, problems = themes.check({**GOOD, "emoji": symbol})
    assert (theme is not None) is ok
