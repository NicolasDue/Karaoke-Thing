"""Human and machine output: rich tables and JSON."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rich.console import Console
from rich.table import Table

from .scoring.results import SongResult
from .units import note_name
from .voice.profile import VoiceProfile

Skipped = tuple[str, str]  # (path, reason)

SHORT_NAMES = {"tessitura": "Tess.", "breath": "Breath"}  # other names are capitalised


def fmt_shift(shift: int) -> str:
    if shift == 0:
        return "0"
    return f"{'+' if shift > 0 else '−'}{abs(shift)} st"


def fmt_range(low: float, high: float) -> str:
    return f"{note_name(low)}–{note_name(high)}"


def _ease_style(ease: float) -> str:
    if ease >= 80:
        return "green"
    if ease >= 50:
        return "yellow"
    return "red"


def fmt_octaves(shift: int) -> str:
    """A whole-octave shift in words: 0 -> 'as written', -12 -> '−1 oct'."""
    n = shift // 12
    if n == 0:
        return "as written"
    return f"{'+' if n > 0 else '−'}{abs(n)} oct"


def _out_of_range(score) -> int:
    for c in score.components:
        if c.name == "range":
            return int(c.detail.get("notes_out_of_range", 0))
    return 0


def ranking_table(
    results: Sequence[SongResult],
    title: str | None = "Songs ranked by ease",
    by: str = "best",
) -> Table:
    """Ranking table. `by` picks the primary score: 'best' key or 'original' key.

    The primary score gets the shift, sung range and component columns; the other one is
    shown as a single compact column.
    """
    original = by == "original"
    table = Table(title=title, title_justify="left", header_style="bold")
    table.add_column("#", justify="right")
    table.add_column("Song", overflow="fold", min_width=12)
    table.add_column("Score", justify="right")
    table.add_column("Octave" if original else "Shift", justify="right")
    table.add_column("Sung range")
    table.add_column("Best key" if original else "Orig. key", justify="right")
    names = [c.name for c in results[0].best.components] if results else []
    for name in names:
        table.add_column(SHORT_NAMES.get(name, name.capitalize()), justify="right")
    for i, r in enumerate(results, start=1):
        main, other = (r.original, r.best) if original else (r.best, r.original)
        sung = fmt_range(r.song.low + main.shift, r.song.high + main.shift)
        out = _out_of_range(main)
        if out:
            sung += f" [red]!{out}[/red]"
        if original:
            other_cell = (
                f"[{_ease_style(other.total)}]{other.total:.0f}[/] ({fmt_shift(other.shift)})"
            )
        else:
            other_cell = (
                f"[{_ease_style(other.total)}]{other.total:.0f}[/] ({fmt_octaves(other.shift)})"
            )
        cells = [
            str(i),
            r.song.title,
            f"[bold {_ease_style(main.total)}]{main.total:.0f}[/]",
            fmt_octaves(main.shift) if original else fmt_shift(main.shift),
            sung,
            other_cell,
        ]
        for c in main.components:
            cells.append(f"[{_ease_style(c.ease)}]{c.ease:.0f}[/]")
        table.add_row(*cells)
    return table


def print_ranking(
    console: Console,
    results: Sequence[SongResult],
    skipped: Sequence[Skipped] = (),
    title: str | None = "Songs ranked by ease",
    by: str = "best",
) -> None:
    if results:
        if by == "original" and title == "Songs ranked by ease":
            title = "Songs ranked by ease in their original key"
        console.print(ranking_table(results, title, by))
        if any(_out_of_range(r.original if by == "original" else r.best) for r in results):
            console.print(
                "[dim]![red]n[/red] after the sung range: n notes fall outside your measured "
                "range even at the best shift.[/dim]"
            )
        console.print(
            "[dim]Scores are ease from 0 (very hard) to 100 (effortless). "
            + (
                "Original key: sung as recorded, moved only by whole octaves. "
                "Best key: the score if you transpose freely."
                if by == "original"
                else "Shift is the transposition to apply to the file. "
                "Orig. key: the score without changing key (whole octaves only)."
            )
            + "[/dim]"
        )
    else:
        console.print("[yellow]No songs could be scored.[/yellow]")
    for r in results:
        for w in r.song.warnings:
            console.print(f"[dim]{r.song.title}: {w}[/dim]")
    if skipped:
        console.print(f"[yellow]Skipped {len(skipped)} file(s):[/yellow]")
        for path, reason in skipped:
            console.print(f"  [yellow]{path}[/yellow]: {reason}")


def ranking_json(results: Sequence[SongResult], skipped: Sequence[Skipped] = ()) -> dict[str, Any]:
    return {
        "results": [r.to_dict() for r in results],
        "skipped": [{"path": p, "reason": reason} for p, reason in skipped],
    }


def print_profile(console: Console, profile: VoiceProfile) -> None:
    ev = profile.evidence
    console.print(
        f"[bold]Voice profile[/bold]  ({ev.voiced_seconds:.0f} s of singing, "
        f"{ev.note_count} notes, {len(ev.recordings)} recording(s))"
    )
    if profile.pitch:
        p = profile.pitch
        console.print(
            f"  Range:             {fmt_range(p.lowest, p.highest)}  "
            f"({p.highest - p.lowest:.1f} semitones)"
        )
        console.print(f"  Comfortable range: {fmt_range(p.comfort_low, p.comfort_high)}")
    if profile.timing:
        t = profile.timing
        console.print(f"  Longest note:      {t.longest_note_s:.1f} s")
        console.print(f"  Longest phrase:    {t.longest_phrase_s:.1f} s")
        console.print(f"  Fast notes:        {t.fast_note_s:.2f} s between onsets")
        console.print(f"  Large leaps:       {t.large_leap_st:.0f} semitones")
    for key in profile.extra:
        console.print(f"  [dim]{key}: stored (not shown)[/dim]")
    for w in ev.warnings:
        console.print(f"  [yellow]Warning:[/yellow] {w}")


def print_pitch_bars(console: Console, profile: VoiceProfile, width: int = 40) -> None:
    if not profile.pitch or not profile.pitch.bins:
        return
    p = profile.pitch
    most = max(b.seconds for b in p.bins) or 1.0
    console.print("\n[bold]Time sung per semitone[/bold]  (wobble = pitch instability in cents)")
    for b in reversed(p.bins):
        n = int(round(width * b.seconds / most))
        comfy = p.comfort_low - 0.5 <= b.midi <= p.comfort_high + 0.5
        bar = f"[{'green' if comfy else 'yellow'}]{'█' * n}[/]"
        wobble = "" if b.instability_cents is None else f"  wobble {b.instability_cents:.0f}"
        console.print(
            f"  {note_name(b.midi):>4} {bar}{' ' * (width - n)} {b.seconds:5.1f} s{wobble}"
        )


def print_accuracy(console: Console, m) -> None:
    """Report one sing-along measurement (voice.accuracy.SongMeasurement)."""
    from .voice.accuracy import pool_accuracy

    s = m.summary
    console.print(f"[bold]{s.title}[/bold] against {s.recording}")
    console.print(
        f"Fit: {m.fit:.0%} of the melody lines up in the best key, "
        f"{m.runner_up_fit:.0%} in the next best key."
    )
    if not m.usable:
        console.print(
            f"[red]Not measurable:[/red] {m.reason}. The melody file probably does not follow "
            "the record you sang along with (other arrangement, missing sections)."
        )
        return
    anchored = sum(x.anchored for x in m.sections)
    sung = sum(x.attempted for x in m.sections)
    key = f"{s.key_offset:+d} st from the file" if s.key_offset else "the file's key"
    console.print(
        f"Sung in {key}, {fmt_octaves(12 * s.octave)}; "
        f"{anchored} of {sung} sung sections line up with the melody."
    )
    err = f", average pitch error {s.mean_abs_cents:.0f} cents" if s.mean_abs_cents else ""
    console.print(
        f"Accuracy [bold]{s.score:.0%}[/bold]: {s.matched_share:.0%} of the melody sung within "
        f"a semitone{err}."
    )
    table = Table(title="By pitch as you sang it", box=None, padding=(0, 1))
    for col, justify in (("Note", "left"), ("Time", "right"), ("Accuracy", "right"), ("", "left")):
        table.add_column(col, justify=justify)
    for b in reversed(pool_accuracy([m]).bins):
        if b.seconds >= 1.0:
            bar = "█" * round(b.score * 20)
            table.add_row(note_name(b.midi), f"{b.seconds:.0f} s", f"{b.score:.0%}", bar)
    console.print(table)
