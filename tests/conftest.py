"""Shared fixtures. Most tests use a hand-built profile; audio fixtures are session-scoped
because pYIN pitch tracking is the slow step."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from singfit.config import SongsConfig
from singfit.songs.model import Note, Song, build_song
from singfit.voice.profile import Evidence, PitchBin, PitchFeatures, TimingFeatures, VoiceProfile


def make_profile(
    lowest=48.0,
    comfort_low=52.0,
    comfort_high=62.0,
    highest=67.0,
    *,
    timing=True,
    edge_instability=None,
    fast_note_s=0.15,
    large_leap_st=9.0,
    longest_phrase_s=8.0,
    usage_shape=True,
) -> VoiceProfile:
    bins = []
    for m in range(int(lowest), int(highest) + 1):
        inst = 20.0
        if edge_instability is not None and (m < comfort_low or m > comfort_high):
            inst = edge_instability
        # Time sung: 5 s per semitone inside the comfortable range, falling off towards the
        # range limits, like a real singer's histogram.
        if m < comfort_low:
            frac = 1.0 - (comfort_low - m) / (comfort_low - lowest + 1.0)
        elif m > comfort_high:
            frac = 1.0 - (m - comfort_high) / (highest - comfort_high + 1.0)
        else:
            frac = 1.0
        seconds = 5.0 * frac if usage_shape else 5.0
        bins.append(PitchBin(midi=m, seconds=seconds, instability_cents=inst))
    return VoiceProfile(
        evidence=Evidence(voiced_seconds=120.0, note_count=200, recordings=("test.wav",)),
        pitch=PitchFeatures(
            lowest=lowest,
            highest=highest,
            comfort_low=comfort_low,
            comfort_high=comfort_high,
            bins=tuple(bins),
        ),
        timing=(
            TimingFeatures(
                longest_note_s=4.0,
                longest_phrase_s=longest_phrase_s,
                fast_note_s=fast_note_s,
                large_leap_st=large_leap_st,
            )
            if timing
            else None
        ),
    )


def make_song(
    pitches: Sequence[int],
    *,
    dur: float | Sequence[float] = 0.5,
    gap: float = 0.05,
    phrase_every: int | None = None,
    breath: float = 1.0,
    title: str = "song",
) -> Song:
    """Build a Song from pitches. A breath rest is inserted after every `phrase_every` notes."""
    durs = [dur] * len(pitches) if isinstance(dur, (int, float)) else list(dur)
    notes = []
    t = 0.0
    for i, (p, d) in enumerate(zip(pitches, durs, strict=True)):
        if i and phrase_every and i % phrase_every == 0:
            t += breath
        notes.append(Note(t, d, int(p)))
        t += d + gap
    return build_song(
        title=title,
        artist=None,
        path=f"{title}.mid",
        format="midi",
        notes=notes,
        config=SongsConfig(),
    )


@pytest.fixture
def profile() -> VoiceProfile:
    return make_profile()


@pytest.fixture
def easy_song() -> Song:
    # Stepwise, inside comfort range 52..62, moderate tempo, short phrases.
    pitches = [55, 57, 59, 57, 55, 57, 59, 60, 59, 57, 55, 57]
    return make_song(pitches, phrase_every=4, title="easy")


# ---- synthetic audio (session-scoped: pYIN is the slow step) --------------------------------

SR = 22050


@pytest.fixture(scope="session")
def singer():
    from singfit.synth.voice import SyntheticSinger

    return SyntheticSinger(seed=0)


@pytest.fixture(scope="session")
def demo_audio(singer):
    """The demo voice material rendered to audio: one array per recording."""
    from singfit.synth.songs import voice_material

    return [singer.render(notes, sr=SR) for notes in voice_material(singer)]


@pytest.fixture(scope="session")
def demo_analyses(demo_audio):
    from singfit.audio.segment import analyze_audio

    return [analyze_audio(y, SR, path=f"take_{i}.wav") for i, y in enumerate(demo_audio)]


@pytest.fixture(scope="session")
def demo_wavs(demo_audio, tmp_path_factory):
    from singfit.audio.io import write_wav

    d = tmp_path_factory.mktemp("recordings")
    paths = []
    for i, y in enumerate(demo_audio):
        p = d / f"take_{i}.wav"
        write_wav(p, y, SR)
        paths.append(p)
    return paths


@pytest.fixture(autouse=True)
def _no_installed_models(monkeypatch, tmp_path_factory):
    """Tests see no downloaded models: results must not depend on what this machine holds."""
    from singfit.audio import rmvpe, some, sounds
    from singfit.karaoke import transcribe

    missing = tmp_path_factory.getbasetemp() / "no-models"
    monkeypatch.setattr(some, "MODEL_DIR", missing)
    monkeypatch.setattr(sounds, "MODEL_DIR", missing)
    monkeypatch.setattr(rmvpe, "MODEL", missing / "rmvpe.pt")
    monkeypatch.setattr(transcribe, "MODEL_DIR", missing / "whisper")
    from singfit.karaoke import heard

    monkeypatch.setattr(heard, "CACHE", tmp_path_factory.getbasetemp() / "karaoke-cache")
