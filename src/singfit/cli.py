"""Command-line interface: profile, show, rank, demo."""

from __future__ import annotations

import errno
import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from .config import Config
from .errors import SingfitError, SongParseError
from .report import Skipped, print_pitch_bars, print_profile, print_ranking, ranking_json
from .scoring.engine import rank_songs
from .songs.loader import discover_songs, load_song
from .songs.model import ParseOptions
from .voice.profile import VoiceProfile

app = typer.Typer(
    help="Profile your singing voice from recordings and rank songs by how easy they are to sing.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err = Console(stderr=True)

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="TOML file overriding default settings.")
]


def _fail(e: Exception) -> None:
    err.print(f"[red]error:[/red] {e}")
    raise typer.Exit(1)


@app.command()
def profile(
    recordings: Annotated[list[Path], typer.Argument(help="Audio files of you singing.")],
    output: Annotated[
        Path, typer.Option("-o", "--output", help="Where to write the profile.")
    ] = Path("voice.json"),
    config: ConfigOpt = None,
) -> None:
    """Build a voice profile from recordings."""
    from .voice.build import build_profile

    try:
        cfg = Config.load(config)
        with err.status("Analysing recordings...") as status:
            prof = build_profile(
                recordings, cfg, on_progress=lambda p: status.update(f"Analysing {Path(p).name}...")
            )
        prof.save(output)
    except SingfitError as e:
        _fail(e)
    print_profile(console, prof)
    console.print(f"Saved to {output}")


@app.command()
def show(profile_path: Annotated[Path, typer.Argument(help="A voice.json profile.")]) -> None:
    """Show a voice profile."""
    try:
        prof = VoiceProfile.load(profile_path)
    except SingfitError as e:
        _fail(e)
    print_profile(console, prof)
    print_pitch_bars(console, prof)


@app.command()
def rank(
    profile_path: Annotated[Path, typer.Argument(help="A voice.json profile.")],
    songs: Annotated[
        list[Path], typer.Argument(help="Song files or directories (searched recursively).")
    ],
    top: Annotated[int | None, typer.Option(help="Show only the N easiest songs.")] = None,
    max_shift: Annotated[
        int | None, typer.Option(help="Largest transposition to try, in semitones.")
    ] = None,
    track: Annotated[
        str | None, typer.Option(help="MIDI only: melody track index or name.")
    ] = None,
    sort: Annotated[
        str,
        typer.Option(
            help="'best': ease in each song's best key. "
            "'original': ease in its original key (whole octaves only)."
        ),
    ] = "best",
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of a table.")] = False,
    config: ConfigOpt = None,
) -> None:
    """Rank songs by how easy they would be for you to sing."""
    try:
        cfg = Config.load(config)
        if max_shift is not None:
            if max_shift < 0:
                raise SingfitError("--max-shift must be zero or positive")
            cfg = cfg.with_scoring(max_shift=max_shift)
        prof = VoiceProfile.load(profile_path)
        files = discover_songs(songs)
        if not files:
            raise SingfitError("no song files found (.mid, .midi, .txt)")
        options = ParseOptions(config=cfg.songs, track=track)
        loaded, skipped = [], []
        for f in files:
            try:
                loaded.append(load_song(f, options))
            except SongParseError as e:
                skipped.append((str(f), str(e)))
        results = rank_songs(prof, loaded, cfg, by=sort)
    except SingfitError as e:
        _fail(e)
    if not results:
        print_ranking(err, [], skipped)
        raise typer.Exit(1)
    shown = results[:top] if top is not None else results
    skipped_t: list[Skipped] = skipped
    if as_json:
        sys.stdout.write(
            json.dumps(ranking_json(shown, skipped_t), indent=2, ensure_ascii=False) + "\n"
        )
    else:
        print_ranking(console, shown, skipped_t, by=sort)


@app.command()
def accuracy(
    recording: Annotated[Path, typer.Argument(help="You singing along with the record.")],
    melody: Annotated[Path, typer.Argument(help="The song's melody file (MIDI or UltraStar).")],
    track: Annotated[
        str | None, typer.Option(help="MIDI only: melody track index or name.")
    ] = None,
    config: ConfigOpt = None,
) -> None:
    """Measure how accurately a sing-along recording follows the song's melody."""
    from .audio.segment import analyze_recording
    from .report import print_accuracy
    from .voice.accuracy import measure_song

    try:
        cfg = Config.load(config)
        song = load_song(melody, ParseOptions(config=cfg.songs, track=track))
        with console.status(f"Analysing {recording.name}..."):
            analysis = analyze_recording(recording, cfg, keep_audio=False)
            result = measure_song(analysis.track, song, cfg.accuracy, recording=recording.name)
    except SingfitError as e:
        _fail(e)
    print_accuracy(console, result)
    if not result.usable:
        raise typer.Exit(1)


@app.command()
def extract(
    audio: Annotated[list[Path], typer.Argument(help="Recorded songs (FLAC, MP3, M4A, WAV...).")],
    output: Annotated[
        Path, typer.Option("-o", "--output", help="Folder for the melody and instrumental.")
    ] = Path("songs/generated"),
    config: ConfigOpt = None,
) -> None:
    """Split recorded songs into the sung melody and an instrumental, for karaoke."""
    from .songs.from_audio import extract_song
    from .units import note_name

    failed = False
    try:
        cfg = Config.load(config)
    except SingfitError as e:
        _fail(e)
    for path in audio:
        try:
            with console.status(f"Separating the vocal of {path.name} (about a minute)..."):
                got = extract_song(path, output, cfg)
        except SingfitError as e:
            err.print(f"[red]error:[/red] {e}")
            failed = True
            continue
        console.print(
            f"[bold]{path.stem}[/bold]: {got.notes} notes, {got.sung_seconds:.0f} s of singing, "
            f"{note_name(got.low)}–{note_name(got.high)}"
            + (
                f"; lead singer not told apart for {got.lead_filled_s:.0f} s, all voices used"
                if got.lead_filled_s
                else ""
            )
        )
        console.print(f"  melody        {got.melody}")
        console.print(f"  instrumental  {got.instrumental}")
        console.print(f"  vocal         {got.vocals}")
    if failed:
        raise typer.Exit(1)
    console.print(f"Sing them with: singfit karaoke {output}")


@app.command()
def align(
    song: Annotated[Path, typer.Argument(help="A melody file written by `extract`.")],
    lyrics: Annotated[
        Path | None,
        typer.Argument(help="Lyrics as plain text or .lrc. Default: the .lrc or .txt next to it."),
    ] = None,
) -> None:
    """Time every word of a song's lyrics against its isolated vocal; writes a synced .lrc."""
    from .karaoke.align import UNSURE_SCORE, align_file, line_confidence
    from .songs.from_audio import refine_melody, vocals_for

    try:
        vocals = vocals_for(song)
        if vocals is None:
            raise SingfitError(
                f"no isolated vocal next to {song.name}; run `singfit extract` on the audio first"
            )
        out = song.with_suffix(".lrc")
        source = lyrics or next((p for p in (out, song.with_suffix(".txt")) if p.is_file()), None)
        if source is None or not source.is_file():
            raise SingfitError(f"no lyrics found; give a text file or put one at {out}")
        text = source.read_text(encoding="utf-8-sig", errors="replace")
        if out.is_file():  # keep what was there
            out.with_suffix(".lrc.bak").write_text(text if source == out else out.read_text())
        with console.status("Aligning the lyrics to the voice..."):
            words = align_file(vocals, source, out)
            dropped, _, _ = refine_melody(song, words, Config())
    except (SingfitError, OSError) as e:
        _fail(e)
    flat = [w for line in words for w in line]
    unsure = [line for line in words if line_confidence(line) < UNSURE_SCORE]
    console.print(f"{len(flat)} words in {len(words)} lines timed; written to {out}")
    if dropped:
        console.print(f"{dropped} note(s) with no lyrics under them removed from {song.name}")
    if unsure:
        console.print(
            f"[yellow]{len(unsure)} line(s) could not be heard clearly[/yellow] "
            "(often ad-libs over backing vocals); their timing may be off:"
        )
        for line in unsure:
            at = f"{int(line[0].start_s // 60)}:{line[0].start_s % 60:04.1f}"
            console.print(f"  {at}  {' '.join(w.text for w in line)[:70]}")


@app.command()
def prepare(
    library: Annotated[
        Path,
        typer.Argument(help="Folder holding `source/` (your files) and `generated/` (made here)."),
    ] = Path("songs"),
    redo: Annotated[
        bool, typer.Option("--redo", help="Also redo songs whose files have not changed.")
    ] = False,
    only: Annotated[
        list[str] | None,
        typer.Option("--only", help="Only songs whose name contains this text (repeatable)."),
    ] = None,
    theme: Annotated[
        bool,
        typer.Option(
            "--theme",
            help="Give songs without one their own colours, emoji and visualizer mood, chosen "
            "by Mistral (or Claude: songs.theme_provider). Also `theme = true` in [songs].",
        ),
    ] = False,
    retheme: Annotated[
        bool,
        typer.Option(
            "--retheme", help="With --theme: ask again for songs that already have a theme."
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Make every song in `source/` ready for karaoke, using all the files given for it."""
    from .songs import theme as themes
    from .songs.library import GENERATED, SOURCE, THEME_SUFFIX, find_given, made_paths
    from .songs.prepare import is_current, prepare_song

    source, generated = library / SOURCE, library / GENERATED
    try:
        cfg = Config.load(config)
        if not source.is_dir():
            raise SingfitError(
                f"no folder {source}: put each song's files there, with the same name "
                "(recording, .txt or .lrc lyrics, .mid melody; any of them)"
            )
        songs = find_given(source)
        if only:
            songs = [g for g in songs if any(o.lower() in g.name.lower() for o in only)]
            if not songs:
                raise SingfitError(f"no song in {source} matches {', '.join(only)}")
        theme = theme or cfg.songs.theme
        if theme and cfg.songs.theme_provider not in themes.PROVIDERS:
            raise SingfitError(f"songs.theme_provider must be one of {', '.join(themes.PROVIDERS)}")
    except (SingfitError, OSError) as e:
        _fail(e)
    failures = 0  # in a row: after two (no credentials, say), stop asking

    # Songs whose theme this run will ask for again: their old symbols are not "taken".
    stale = {g.name for g in songs} if redo or retheme else set()

    def taken_symbols(name: str) -> list[str]:
        found = []
        for path in sorted(generated.glob(f"*{THEME_SUFFIX}")):
            other = path.name[: -len(THEME_SUFFIX)]
            got = None if other == name or other in stale else themes.load_theme(path)
            if got:
                found.append(got["emoji"])
        return found

    def give_theme(name: str, label: str) -> None:
        nonlocal failures, theme
        made = made_paths(generated, name)
        out = generated / f"{name}{THEME_SUFFIX}"
        if not theme or not made.melody.is_file() or (out.is_file() and not (redo or retheme)):
            return
        try:
            with console.status(f"{name}: choosing its colours..."):
                got = themes.make_theme(
                    name,
                    themes.lyric_lines(made.lyrics),
                    cfg.songs.theme_provider,
                    cfg.songs.theme_model or None,
                    taken_symbols(name),
                )
            themes.save_theme(out, got)
            stale.discard(name)
            failures = 0
            console.print(f"{label}: theme {got['emoji']}")
        except themes.NoCredentials as e:
            err.print(f"[yellow]No themes:[/yellow] {e}")
            theme = False
        except (SingfitError, OSError) as e:
            err.print(f"[yellow]no theme[/yellow] for {name}: {e}")
            failures += 1
            if failures >= 2:
                err.print("[yellow]Stopped asking for themes[/yellow] after two failures.")
                theme = False

    names = {"audio": "recording", "words": "lyrics", "timed": "timed lyrics", "melody": "MIDI"}
    done = failed = 0
    for n, given in enumerate(songs, 1):
        label = f"[bold]{given.name}[/bold] ({n}/{len(songs)})"
        have = ", ".join(names[k] for k in given.files())
        if not redo and is_current(given, generated):
            console.print(f"{label}: up to date [dim]({have})[/dim]")
            give_theme(given.name, label)
            continue
        try:
            with console.status(f"{given.name} ({n}/{len(songs)}): working from {have}..."):
                out = prepare_song(given, generated, cfg)
        except (SingfitError, OSError) as e:
            err.print(f"[red]error:[/red] {given.name}: {e}")
            failed += 1
            continue
        if out.status == "skipped":
            console.print(f"{label}: skipped [dim]({have})[/dim]")
        else:
            lines = f", {out.lines} lyric lines" if out.lines else ""
            console.print(f"{label}: {out.notes} notes{lines} [dim](from {have})[/dim]")
            done += 1
            give_theme(given.name, label)
        for remark in out.remarks:
            console.print(f"  [yellow]·[/yellow] {remark}")
    if done:
        console.print(f"{done} song(s) prepared. Sing them with: singfit karaoke {generated}")
    if failed:
        raise typer.Exit(1)


@app.command()
def karaoke(
    songs: Annotated[
        list[Path], typer.Argument(help="Song files or directories (searched recursively).")
    ],
    profile_path: Annotated[
        Path | None,
        typer.Option("--profile", help="A voice.json profile: start each song in a key for you."),
    ] = None,
    track: Annotated[
        str | None, typer.Option(help="MIDI only: melody track index or name.")
    ] = None,
    port: Annotated[
        int,
        typer.Option(
            help="Port to serve on: 5010, SOLO. Fixed so the browser remembers the microphone "
            "permission; 0 picks a free one."
        ),
    ] = 5010,
    no_open: Annotated[bool, typer.Option("--no-open", help="Do not open the browser.")] = False,
    config: ConfigOpt = None,
) -> None:
    """Sing along in the browser: melody, lyrics and your live pitch from the microphone."""
    import webbrowser

    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TextColumn,
        TimeRemainingColumn,
    )

    from .karaoke.delay import DEFAULT_STORE
    from .karaoke.heard import original_targets
    from .karaoke.history import DEFAULT_STORE as SCORES
    from .karaoke.history import FLAGS_STORE
    from .karaoke.server import build_page, make_server, song_payload
    from .songs.from_audio import instrumental_for, vocals_for
    from .songs.library import THEME_SUFFIX
    from .songs.theme import load_theme

    try:
        cfg = Config.load(config)
        prof = VoiceProfile.load(profile_path) if profile_path else None
        payloads = []
        audio_files: list[Path] = []
        paths = discover_songs(songs)
        with Progress(
            TextColumn("Loading songs"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            TextColumn("[dim]{task.description}"),
            console=err,
            transient=True,
        ) as bar:
            task = bar.add_task("", total=len(paths))
            for path in paths:
                bar.update(task, description=path.stem)
                try:
                    song = load_song(path, ParseOptions(config=cfg.songs, track=track))
                except SongParseError as e:
                    bar.console.print(f"[yellow]Skipped[/yellow] {e}")
                    bar.advance(task)
                    continue
                voice = vocals_for(path)
                # The original voice's pitch line, syllables and loudness: cached, so slow
                # only the first time after a song is prepared.
                heard = original_targets(voice, song.notes) if voice is not None else {}
                data = song_payload(song, profile=prof, config=cfg, **heard)
                theme = load_theme(path.with_name(path.stem + THEME_SUFFIX))
                if theme is not None:
                    data["theme"] = theme
                backing = instrumental_for(path)
                if backing is not None:
                    data["audio"] = f"/audio/{len(audio_files)}"
                    audio_files.append(backing)
                payloads.append(data)
                bar.advance(task)
        if not payloads:
            raise SingfitError("no song could be loaded")
        payloads.sort(key=lambda p: (not p.get("audio"), not p["lines"], p["title"].lower()))
        try:
            server = make_server(
                build_page(payloads), port, audio_files, DEFAULT_STORE, SCORES, FLAGS_STORE
            )
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            raise SingfitError(
                f"port {port} is in use (is karaoke already running?). Stop the other one, "
                "or pick another port with --port (the browser will ask for the microphone again)."
            ) from e
    except (SingfitError, OSError) as e:
        _fail(e)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    with_lyrics = sum(1 for p in payloads if p["lines"])
    console.print(
        f"{len(payloads)} song(s): {len(audio_files)} with music, {with_lyrics} with lyrics."
    )
    console.print(f"Karaoke at [bold]{url}[/bold]")
    console.print("Use headphones, so the music does not reach the microphone.")
    console.print("Press Ctrl+C to stop.")
    if not no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@app.command()
def demo(
    keep: Annotated[
        Path | None, typer.Option(help="Keep the generated recordings and songs in this directory.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Random seed for the synthetic singer.")] = 0,
) -> None:
    """Run the full pipeline on a synthetic singer and synthetic songs."""
    from .synth.demo import run_demo

    try:
        result = run_demo(keep, seed=seed, console=console)
    except SingfitError as e:
        _fail(e)
    if not all(ok for _, ok in result.checks):
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
