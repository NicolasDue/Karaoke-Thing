"""Command-line interface: profile, show, rank, demo."""

from __future__ import annotations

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
    ] = Path("songs/extracted"),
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
    from .songs.from_audio import vocals_for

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
    except (SingfitError, OSError) as e:
        _fail(e)
    flat = [w for line in words for w in line]
    unsure = [line for line in words if line_confidence(line) < UNSURE_SCORE]
    console.print(f"{len(flat)} words in {len(words)} lines timed; written to {out}")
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
    folder: Annotated[
        Path, typer.Argument(help="Folder with songs as audio plus a .txt of the same name.")
    ] = Path("songs/extracted"),
    redo: Annotated[
        bool, typer.Option("--redo", help="Also redo songs that already have notes and lyrics.")
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Make every song that has audio and a lyrics .txt ready for karaoke, in one go."""
    from .karaoke.align import UNSURE_SCORE, align_file, line_confidence
    from .songs.from_audio import (
        AUDIO_EXTENSIONS,
        INSTRUMENTAL_SUFFIX,
        VOCALS_SUFFIX,
        extract_song,
    )
    from .songs.loader import load_song

    try:
        cfg = Config.load(config)
        if not folder.is_dir():
            raise SingfitError(f"not a folder: {folder}")
    except SingfitError as e:
        _fail(e)
    audio = sorted(
        p
        for p in folder.iterdir()
        if p.suffix.lower() in AUDIO_EXTENSIONS
        and not p.name.endswith((INSTRUMENTAL_SUFFIX, VOCALS_SUFFIX))
    )
    songs = [p for p in audio if p.with_suffix(".txt").is_file()]
    if len(audio) > len(songs):
        console.print(
            f"[dim]{len(audio) - len(songs)} audio file(s) have no .txt; left alone.[/dim]"
        )
    done = failed = 0
    for n, path in enumerate(songs, 1):
        mid, lrc = path.with_suffix(".mid"), path.with_suffix(".lrc")
        label = f"[bold]{path.stem}[/bold] ({n}/{len(songs)})"
        if mid.is_file() and lrc.is_file() and not redo:
            try:
                load_song(mid, ParseOptions(config=cfg.songs))
                console.print(f"{label}: already prepared")
            except SingfitError as e:
                console.print(f"{label}: prepared, but the karaoke cannot use it: {e}")
                console.print(f'  try: singfit extract "{path}" -o {folder}')
            continue
        try:
            with console.status(f"{path.stem} ({n}/{len(songs)}): finding the voice and notes..."):
                got = extract_song(path, folder, cfg)
            if lrc.is_file():  # keep what was there
                lrc.with_suffix(".lrc.bak").write_text(lrc.read_text())
            with console.status(f"{path.stem} ({n}/{len(songs)}): timing the lyrics..."):
                words = align_file(got.vocals, path.with_suffix(".txt"), lrc)
        except (SingfitError, OSError) as e:
            err.print(f"[red]error:[/red] {path.name}: {e}")
            failed += 1
            continue
        unsure = sum(line_confidence(line) < UNSURE_SCORE for line in words)
        note = f", [yellow]{unsure} unclear[/yellow]" if unsure else ""
        console.print(f"{label}: {got.notes} notes, {len(words)} lyric lines{note}")
        done += 1
    console.print(f"{done} song(s) prepared. Sing them with: singfit karaoke {folder}")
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
    port: Annotated[int, typer.Option(help="Port to serve on (0 picks a free one).")] = 0,
    no_open: Annotated[bool, typer.Option("--no-open", help="Do not open the browser.")] = False,
    config: ConfigOpt = None,
) -> None:
    """Sing along in the browser: melody, lyrics and your live pitch from the microphone."""
    import webbrowser

    from .karaoke.delay import DEFAULT_STORE
    from .karaoke.onsets import onsets_of_file
    from .karaoke.server import build_page, make_server, song_payload
    from .songs.from_audio import instrumental_for, vocals_for

    try:
        cfg = Config.load(config)
        prof = VoiceProfile.load(profile_path) if profile_path else None
        payloads = []
        audio_files: list[Path] = []
        for path in discover_songs(songs):
            try:
                song = load_song(path, ParseOptions(config=cfg.songs, track=track))
            except SongParseError as e:
                err.print(f"[yellow]Skipped[/yellow] {e}")
                continue
            voice = vocals_for(path)
            marks = onsets_of_file(voice) if voice is not None else None
            data = song_payload(song, profile=prof, config=cfg, onsets=marks)
            backing = instrumental_for(path)
            if backing is not None:
                data["audio"] = f"/audio/{len(audio_files)}"
                audio_files.append(backing)
            payloads.append(data)
        if not payloads:
            raise SingfitError("no song could be loaded")
        payloads.sort(key=lambda p: (not p.get("audio"), not p["lines"], p["title"].lower()))
        server = make_server(build_page(payloads), port, audio_files, DEFAULT_STORE)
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
