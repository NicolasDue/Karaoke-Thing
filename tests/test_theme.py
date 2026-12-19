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


def test_make_theme_retries_once_with_what_was_wrong(monkeypatch):
    replies = [json.dumps(with_colour(text="#1a1d2a")), json.dumps(GOOD)]
    sent = []

    def fake_ask(messages, key, model):
        sent.append(list(messages))
        return replies.pop(0)

    monkeypatch.setattr(themes, "_ask", fake_ask)
    theme = themes.make_theme("Song", ["a line"], "k", "m")
    assert theme["emoji"] == "🌞" and theme["model"] == "m"
    assert len(sent) == 2 and '"text"' in sent[1][-1]["content"]


def test_saved_theme_round_trips(tmp_path):
    theme, _ = themes.check(GOOD)
    path = tmp_path / "Song.theme.json"
    themes.save_theme(path, theme)
    assert themes.load_theme(path) == theme
    path.write_text("{broken")
    assert themes.load_theme(path) is None
