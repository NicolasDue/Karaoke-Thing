"""End-to-end demo on synthetic data, through the same code paths as the CLI."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from ..audio.io import write_wav
from ..config import Config
from ..report import fmt_range, print_profile, print_ranking
from ..scoring.engine import rank_songs
from ..scoring.results import SongResult
from ..songs.loader import load_song
from ..voice.build import build_profile
from ..voice.profile import VoiceProfile
from .songs import DemoSong, demo_songs, voice_material, write_demo_songs
from .voice import SyntheticSinger


@dataclass
class DemoResult:
    singer: SyntheticSinger
    profile: VoiceProfile
    results: list[SongResult]
    songs: list[DemoSong]
    directory: Path
    checks: list[tuple[str, bool]]


def check_expectations(results: list[SongResult], songs: list[DemoSong]) -> list[tuple[str, bool]]:
    by_title = {r.song.title: r for r in results}
    checks = []
    ballad, high = by_title["Easy Ballad"], by_title["Easy Ballad (High Key)"]
    top_two = {results[0].song.title, results[1].song.title}
    checks.append(
        ("Both ballads rank first and second", top_two == {ballad.song.title, high.song.title})
    )
    checks.append(("Easy Ballad needs no shift (±1)", abs(ballad.best.shift) <= 1))
    checks.append(("High-key ballad is shifted −7 (±1)", abs(high.best.shift + 7) <= 1))
    checks.append(
        ("Both ballads score within 1 point", abs(ballad.best.total - high.best.total) <= 1.0)
    )
    checks.append(
        (
            "High-key ballad is harder in its original key than transposed",
            high.original.total < high.best.total - 5,
        )
    )
    for s in songs:
        if s.weakest is None:
            continue
        r = by_title[s.title]
        weakest = min(r.best.components, key=lambda c: c.ease).name
        checks.append((f"{s.title}: weakest component is {s.weakest}", weakest == s.weakest))
    return checks


def run_demo(
    directory: Path | None = None,
    seed: int = 0,
    console: Console | None = None,
    config: Config | None = None,
) -> DemoResult:
    config = config or Config()
    console = console or Console()
    tmp = None
    if directory is None:
        tmp = tempfile.TemporaryDirectory(prefix="singfit-demo-")
        directory = Path(tmp.name)
    directory = Path(directory)
    rec_dir, song_dir = directory / "recordings", directory / "songs"
    rec_dir.mkdir(parents=True, exist_ok=True)

    try:
        singer = SyntheticSinger(seed=seed)
        sr = config.pitch_tracking.sample_rate
        console.print(
            "[bold]1. Synthesising a singer[/bold] "
            f"(true range {fmt_range(singer.lowest, singer.highest)}, "
            f"comfortable {fmt_range(singer.comfort_low, singer.comfort_high)})"
        )
        rec_paths = []
        for i, notes in enumerate(voice_material(singer), start=1):
            path = rec_dir / f"take_{i}.wav"
            write_wav(path, singer.render(notes, sr=sr), sr)
            rec_paths.append(path)

        songs = demo_songs()
        song_paths = write_demo_songs(song_dir, songs)
        console.print(
            f"   Wrote {len(rec_paths)} recordings and {len(song_paths)} songs to {directory}"
        )

        console.print("[bold]2. Profiling the recordings[/bold]")
        profile = build_profile(rec_paths, config)
        print_profile(console, profile)
        console.print(_truth_table(singer, profile))

        console.print("[bold]3. Ranking the songs[/bold]")
        results = rank_songs(profile, [load_song(p) for p in song_paths], config)
        print_ranking(console, results)

        checks = check_expectations(results, songs)
        console.print("[bold]4. Expected outcomes[/bold]")
        for text, ok in checks:
            console.print(f"   {'[green]✓[/green]' if ok else '[red]✗[/red]'} {text}")
        return DemoResult(singer, profile, results, songs, directory, checks)
    finally:
        if tmp is not None:
            tmp.cleanup()


def _truth_table(singer: SyntheticSinger, profile: VoiceProfile) -> Table:
    t = Table(title="True versus recovered", title_justify="left", header_style="bold")
    t.add_column("")
    t.add_column("True")
    t.add_column("Recovered")
    p = profile.pitch
    t.add_row("Range", fmt_range(singer.lowest, singer.highest), fmt_range(p.lowest, p.highest))
    t.add_row(
        "Comfortable",
        fmt_range(singer.comfort_low, singer.comfort_high),
        fmt_range(p.comfort_low, p.comfort_high),
    )
    t.add_row(
        "Lowest / highest (MIDI)",
        f"{singer.lowest:.1f} / {singer.highest:.1f}",
        f"{p.lowest:.1f} / {p.highest:.1f}",
    )
    return t
