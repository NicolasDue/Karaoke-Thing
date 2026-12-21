# singfit — software design

A CLI prototype that profiles a singing voice from recordings and ranks songs
by how easy they would be for that voice to sing, each with its best
transposition and a score breakdown.

This document is the specification for the implementer. Where it gives a
number, that number is the default and lives in `Config`; where it says
"decision", do not re-open it without a reason found in the code or data.

## 1. Scope

In scope:

- Voice input: audio recordings of one person singing, solo voice (no backing).
- Song input: vocal melodies as MIDI (`.mid`, `.midi`) or UltraStar (`.txt`).
- Output: a ranked list of songs, each with best transposition, total score and
  per-component breakdown.
- Features: pitch and timing only.
- A synthetic demo and a test suite that need no real data.

Out of scope for now, but the design must leave room for them:

- Timbre features (section 9 says where they plug in).
- Vocal separation from backing music.
- Scoring a recording against a known reference melody.
- Real-time use, GUI.

Known limits to state in the README:

- The score is a heuristic and is not validated against real singers.
- The profile only knows what the recordings demonstrate.
- UltraStar files often carry the melody in an arbitrary octave, so the shift is
  relative to the file, not to the original recording. The output therefore
  always shows the resulting sung range in note names, which is what matters.

## 2. Stack

| Concern | Choice | Note |
|---|---|---|
| Language | Python 3.12, pinned with `uv` (`.python-version`) | System Python is 3.15; audio libraries may not support it |
| Packaging | `pyproject.toml`, `src/` layout, entry point `singfit` | `uv sync`, `uv run singfit`, `uv run pytest` |
| Numerics | `numpy`, `scipy` | |
| Pitch tracking | `librosa.pyin` | Behind the `PitchTracker` protocol |
| Audio decoding | `librosa.load` (uses `soundfile`); fall back to an `ffmpeg` subprocess decoding to WAV on failure | |
| MIDI | `pretty_midi` | If its import fails on `pkg_resources`, add `setuptools` as a dependency; verify at install time |
| UltraStar | Own parser | Plain text format, section 6.2 |
| CLI | `typer` | |
| Output | `rich` table; `--json` for machine output | |
| Config | `tomllib` into frozen dataclasses | |
| Tests | `pytest`; `ruff` for lint | |

## 3. Architecture

Principles:

1. **Functional core, thin shell.** All analysis and scoring are pure functions
   over frozen dataclasses. File reading, audio decoding and printing happen
   only in `audio/io.py`, the song parsers, `voice/profile.py` (JSON) and
   `cli.py` / `report.py`.
2. **Strategy through `typing.Protocol`** for the three things expected to
   vary: `PitchTracker`, `SongParser`, `ScoreComponent`, plus
   `FeatureExtractor` for profile feature groups.
3. **Registries** (a dict filled by a decorator) for song parsers (keyed by file
   extension), feature extractors (keyed by group name) and score components
   (keyed by component name). Adding timbre means registering one extractor and
   one component; nothing else changes.
4. **One shared unit system.** Pitch is always MIDI semitones (float for sung
   pitch, int for song notes). Time is always seconds. Conversions live in
   `units.py` and nowhere else.
5. **Profile is factual, scoring is opinionated.** The profile stores what was
   measured. Floors, thresholds and weights are applied at scoring time from
   `Config`, so changing a weight never requires re-profiling.

Data flow:

```
recordings ──load──> audio ──PitchTracker──> PitchTrack ──segment──> SungNote[], phrases
                                                       └─> RecordingAnalysis (one per file)
RecordingAnalysis[] ──FeatureExtractor registry──> VoiceProfile ──> voice.json

song files ──SongParser registry──> Song

(VoiceProfile, Song, Config) ──ScoreComponent registry × shifts──> SongResult
SongResult[] ──sort──> report (table or JSON)
```

## 4. Directory layout

```
singing_thing/
├── pyproject.toml
├── .python-version
├── README.md
├── DESIGN.md
├── src/singfit/
│   ├── __init__.py
│   ├── cli.py               # typer app: profile, show, rank, demo
│   ├── config.py            # Config dataclasses, defaults, TOML loading
│   ├── errors.py            # SingfitError hierarchy
│   ├── units.py             # hz_to_midi, midi_to_hz, note_name, ramp, saturate
│   ├── audio/
│   │   ├── io.py            # load_audio(path, sr) -> mono float32
│   │   ├── pitch.py         # PitchTrack, PitchTracker, PyinTracker
│   │   └── segment.py       # SungNote, segment_notes, group_phrases, RecordingAnalysis
│   ├── voice/
│   │   ├── profile.py       # VoiceProfile + feature dataclasses, JSON round trip
│   │   ├── features.py      # FeatureExtractor protocol, registry, pitch + timing extractors
│   │   └── build.py         # build_profile(paths, config) orchestration
│   ├── songs/
│   │   ├── model.py         # Note, Song, transpose, phrase grouping
│   │   ├── midi.py          # MidiParser
│   │   ├── ultrastar.py     # UltraStarParser
│   │   ├── loader.py        # parser registry, load_song, discover_songs
│   │   ├── library.py       # source/ and generated/ folders, what was given per song
│   │   ├── prepare.py       # prepare_song: use everything given for a song
│   │   ├── match.py         # fit a given melody to the one heard in the recording
│   │   └── from_audio.py    # melody and stems from a recording
│   ├── scoring/
│   │   ├── comfort.py       # comfort table over MIDI pitch
│   │   ├── components.py    # ScoreComponent protocol, registry, five components
│   │   ├── engine.py        # score_song, best transposition, rank_songs
│   │   └── results.py       # ComponentScore, ShiftScore, SongResult
│   ├── report.py            # rich table, profile summary, JSON
│   └── synth/
│       ├── voice.py         # SyntheticSinger -> audio
│       ├── songs.py         # demo melodies, MIDI + UltraStar writers
│       └── demo.py          # run_demo()
└── tests/
    ├── conftest.py          # shared fixtures: hand-built profile, session-scoped synth audio
    ├── test_units.py
    ├── test_pitch.py
    ├── test_segment.py
    ├── test_profile.py
    ├── test_midi.py
    ├── test_ultrastar.py
    ├── test_comfort.py
    ├── test_components.py
    ├── test_engine.py
    ├── test_cli.py
    └── test_demo.py
```

## 5. Data types

All are `@dataclass(frozen=True, slots=True)`. Arrays are `numpy.ndarray`.

### 5.1 Audio side

```python
class PitchTrack:
    times: ndarray  # (N,) seconds, frame centres
    midi: ndarray  # (N,) float semitones, NaN where unvoiced
    voiced_prob: ndarray  # (N,) 0..1
    hop_s: float


class PitchTracker(Protocol):
    def track(self, audio: ndarray, sr: int) -> PitchTrack: ...


class SungNote:
    start_s: float
    end_s: float
    pitch: float  # median MIDI pitch of the note's frames
    instability_cents: float  # see 7.2; NaN if the note is too short to measure


class RecordingAnalysis:
    path: str
    duration_s: float
    track: PitchTrack
    notes: tuple[SungNote, ...]
    phrases: tuple[tuple[int, int], ...]  # half-open index ranges into notes
    audio: ndarray | None  # kept for future timbre extractors
    sr: int
```

### 5.2 Voice profile

```python
class PitchBin:
    midi: int
    seconds: float                    # sung time whose note pitch rounds to this semitone
    instability_cents: float | None   # None when evidence is below the minimum

class PitchFeatures:
    lowest: float          # 1st percentile, duration-weighted, of note pitch
    highest: float         # 99th percentile
    comfort_low: float     # 15th percentile
    comfort_high: float    # 85th percentile
    bins: tuple[PitchBin, ...]

class TimingFeatures:
    longest_note_s: float
    longest_phrase_s: float
    fast_note_s: float     # 10th percentile of inter-onset interval within phrases
    large_leap_st: float   # 95th percentile of |interval| between consecutive notes in a phrase

class Evidence:
    voiced_seconds: float
    note_count: int
    recordings: tuple[str, ...]
    warnings: tuple[str, ...]

class VoiceProfile:
    schema_version: int                 # start at 1
    created: str                        # ISO 8601
    evidence: Evidence
    pitch: PitchFeatures | None
    timing: TimingFeatures | None
    extra: Mapping[str, Any]            # unknown groups, preserved on round trip (timbre later)

    def has(self, group: str) -> bool
```

JSON shape: `{"schema_version": 1, "created": ..., "evidence": {...},
"features": {"pitch": {...}, "timing": {...}}}`. On load, any key under
`features` that is not a known group goes to `extra` unchanged and is written
back on save. A higher `schema_version` than the code knows is an error.

### 5.3 Song side

```python
class Note:
    start_s: float
    dur_s: float
    pitch: int  # MIDI


class Song:
    title: str
    artist: str | None
    path: str
    format: str  # "midi" | "ultrastar"
    notes: tuple[Note, ...]  # sorted by start, non-overlapping
    phrases: tuple[tuple[int, int], ...]  # half-open index ranges
    warnings: tuple[str, ...]


class SongParser(Protocol):
    extensions: tuple[str, ...]

    def parse(self, path: Path, options: ParseOptions) -> Song: ...
```

Invariants enforced in `Song` construction (`model.build_song`): at least
`min_notes` (8) notes, sorted, no overlap, every `dur_s > 0`, phrases cover all
notes. A violation raises `SongParseError`.

### 5.4 Scoring

```python
class ComponentScore:
    name: str
    cost: float  # 0 (effortless) .. 1 (worst)
    weight: float  # after renormalisation
    detail: Mapping[str, float]  # e.g. {"notes_out_of_range": 3}


class ShiftScore:
    shift: int  # semitones
    total: float  # 0..100, higher is easier
    components: tuple[ComponentScore, ...]


class SongResult:
    song: Song
    best: ShiftScore
    by_shift: tuple[ShiftScore, ...]  # every shift tried, for --json and debugging
    sung_low: int  # lowest song pitch after best shift
    sung_high: int
    notes_out_of_range: int  # at best shift


class ScoreComponent(Protocol):
    name: str
    requires: tuple[str, ...]  # profile groups needed, e.g. ("pitch",)
    shift_dependent: bool

    def cost(self, ctx: ScoreContext, shift: int) -> ComponentScore: ...


class ScoreContext:
    profile: VoiceProfile
    song: Song
    config: Config
    comfort: ndarray  # (128,) comfort table, section 8.1
    weights: ndarray  # (len(notes),) dur_s / sum(dur_s)
```

### 5.5 Config

`Config` is a frozen dataclass with nested sections `pitch_tracking`,
`segmentation`, `profile`, `songs`, `scoring`. Every number in this document is
a field with that default. `Config.load(path | None)` overlays a TOML file on
the defaults and rejects unknown keys.

### 5.6 Errors

```
SingfitError
├── AudioLoadError
├── InsufficientVoiceData      # nothing usable in the recordings
├── SongParseError
├── ProfileFormatError
└── ConfigError
```

`rank` reports a `SongParseError` for a file, skips it and continues. Every
other error ends the command with exit code 1 and a one-line message.

## 6. Song parsing

### 6.1 MIDI

1. `pretty_midi.PrettyMIDI(path)`; note times are already in seconds.
2. Track choice. If `--track` is given (index or name), use it. Otherwise,
   among non-drum instruments with at least `min_notes` notes:
   a. prefer a name matching `vocal|voice|melody|lead|sing` (case-insensitive);
   b. otherwise pick the highest monophony ratio (share of sounding time with
      one note sounding); tie goes to more notes.
   Record the chosen track in `Song.warnings` when it was chosen by heuristic.
3. Make it monophonic (skyline): sort by start then by descending pitch; at
   equal start keep the highest; when a note starts before the previous ends,
   truncate the previous at the new start. Drop notes shorter than 30 ms.
4. Title is the file stem.

### 6.2 UltraStar

- Read as `utf-8-sig`; on decode error retry `cp1252`.
- Header lines `#KEY:value`. Needed: `TITLE`, `ARTIST`, `BPM`, `GAP` (ms,
  default 0). `BPM` may use a decimal comma.
- Beat length in seconds is `60 / (BPM * 4)` (UltraStar beats are quarter
  beats).
- Note lines: `<type> <start_beat> <length_beats> <pitch> <text>`, type one of
  `:` normal, `*` golden, `F` freestyle, `R` rap, `G` golden rap.
  `start_s = GAP/1000 + start_beat * beat_s`, `dur_s = length * beat_s`,
  MIDI pitch `= pitch + 60` (0 is C4).
- Drop `F`, `R`, `G` notes (no meaningful pitch). Warn when more than 30% of
  notes are dropped.
- `- <beat>` is a lyric line break; ignored for phrasing (decision: phrases
  come from rests, 6.3, for both formats). `E` ends the file.
- `P1` / `P2` duet markers: keep `P1` only and add a warning.
- `#RELATIVE:yes`: raise `SongParseError("relative mode not supported")`.
- Malformed note lines raise `SongParseError` with the line number.

### 6.3 Phrases

For both formats: a new phrase starts when the rest between one note's end and
the next note's start is at least `breath_gap_s` (0.25 s). Phrase length is
last note end minus first note start.

## 7. Voice profiling

### 7.1 Pitch tracking

`PyinTracker`: resample to 22 050 Hz mono; `librosa.pyin` with `fmin` = C2,
`fmax` = C6, `frame_length` 2048, `hop_length` 256 (about 11.6 ms). Frames
where `voiced_flag` is false become NaN.

### 7.2 Note segmentation (`segment_notes`)

Input: `PitchTrack`. Output: `SungNote[]`.

1. Find runs of voiced frames. Bridge unvoiced gaps of up to 3 frames by linear
   interpolation.
2. Median-filter each run with a 5-frame window.
3. Greedy split within a run. Keep a running centre (median of the current
   note's frames; initialise from its first 4 frames). A frame deviates when it
   is more than 0.6 st from the centre. When 4 consecutive frames deviate,
   close the note at the first of them and start a new note there. Isolated
   deviating frames stay in the note.
4. Drop notes shorter than 80 ms. This is also the guard against pYIN octave
   jumps and against glides between notes.
5. `pitch` = median of the note's frames. `instability_cents` = standard
   deviation, in cents, of (frame − median) over the middle 70% of the note's
   frames; NaN for notes shorter than 200 ms.

Sung phrases: same rule as 6.3 applied to `SungNote`s.

Known bias: a re-articulated repeated pitch is one note here, so demonstrated
speed is underestimated. The scoring floors (8.2) absorb this.

### 7.3 Feature extractors

```python
class FeatureExtractor(Protocol):
    group: str

    def extract(self, recordings: Sequence[RecordingAnalysis], config: Config) -> Any: ...
```

Notes are pooled across recordings; phrases never span recordings.

`pitch` extractor:

- `lowest`, `comfort_low`, `comfort_high`, `highest` = 1st, 15th, 85th, 99th
  duration-weighted percentiles of note pitch.
- One `PitchBin` per semitone from `floor(lowest)` to `ceil(highest)`:
  `seconds` = total duration of notes whose pitch rounds to it;
  `instability_cents` = duration-weighted mean of the measurable notes'
  instability, or `None` when those notes total under 1.0 s.

`timing` extractor: the four fields as defined in 5.2. Percentiles are over
notes; with fewer than 20 notes use the min / max instead of the 10th / 95th
percentile.

`build_profile`:

- Raise `InsufficientVoiceData` when total voiced time is under 5 s or there
  are fewer than 10 notes.
- Add an evidence warning when voiced time is under 60 s or the sung range
  (`highest − lowest`) is under 7 st: the profile is thin and rankings will
  lean on the floors.

## 8. Scoring

Helpers: `ramp(x, a, b) = clip((x − a) / (b − a), 0, 1)`,
`saturate(x, full_at) = clip(x / full_at, 0, 1)`.

### 8.1 Comfort table (`comfort.py`)

A 128-entry array `comfort[p]` in 0..1 for integer MIDI pitch `p`, built from
the profile and config at scoring time:

- Shape: trapezoid through `(lowest − 1, 0)`, `(comfort_low, 1)`,
  `(comfort_high, 1)`, `(highest + 1, 0)`; zero outside.
- Control factor per semitone: let `ref` = 1.25 × the seconds-weighted median
  of the bins' `instability_cents`. For a bin with a value,
  `control = clip(ref / instability, 0.5, 1)`. For a bin without a value, or
  with no measurable bins at all, `control = 1`.
- `comfort[p] = trapezoid(p) × control(p)`.

The ratio form makes vibrato cancel out: only pitches that are wobblier than
this singer's norm are marked down.

### 8.2 Effective capabilities

Applied at scoring time, not stored (profile stays factual):

- `fast_note_s_eff = min(profile.fast_note_s, 0.20)`
- `large_leap_eff  = max(profile.large_leap_st, 7.0)`
- `breath_eff      = max(profile.longest_phrase_s, 5.0)`

### 8.3 Components

Each returns a cost in 0..1. With note pitches `p_i`, shift `k`,
duration weights `w_i` (summing to 1):

| Name | Needs | Shift-dependent | Cost |
|---|---|---|---|
| `range` | pitch | yes | `out_i = ramp(distance of p_i + k outside [lowest, highest], 0, 2)`; `cost = saturate(Σ w_i·out_i, 0.10)`. Detail: count of notes with `out_i > 0`. |
| `tessitura` | pitch | yes | `cost = Σ w_i · (1 − comfort[p_i + k])` |
| `leaps` | timing | no | For consecutive notes within a phrase, `a_j = |p_{j+1} − p_j|`, `e_j = ramp(a_j, large_leap_eff, large_leap_eff + 5)`; `cost = saturate(mean(e_j), 0.10)`. No intervals → 0. |
| `speed` | timing | no | Inter-onset interval `ioi_j` to the next note in the phrase (last note of a phrase uses its own duration); `f_j = 1 − ramp(ioi_j, 0.5·fast_note_s_eff, fast_note_s_eff)`; `cost = saturate(mean(f_j), 0.25)` |
| `breath` | timing | no | Per phrase of length `L`: `o = ramp(L, 0.8·breath_eff, 1.5·breath_eff)`; `cost = saturate(Σ L·o / Σ L, 0.50)` |

Default weights: `range` 0.35, `tessitura` 0.30, `speed` 0.15, `leaps` 0.10,
`breath` 0.10.

Decision: there is no separate "strain" component. Long notes at the extremes
are already penalised because `range` and `tessitura` are duration-weighted.

### 8.4 Engine (`engine.py`)

`score_song(profile, song, config) -> SongResult`:

1. Active components = registered components whose `requires` groups are all
   present in the profile. Renormalise their weights to sum to 1. No active
   component is an error.
2. Build `ScoreContext` once. Evaluate shift-independent components once.
3. For each integer shift `k` in `[−max_shift, +max_shift]` (default 12),
   evaluate shift-dependent components;
   `total = 100 × (1 − Σ weight_c · cost_c)`.
4. Best shift = highest total. Totals within 0.5 of the best count as tied;
   among ties choose the smallest `|k|`, then the negative shift.
5. Fill `sung_low`, `sung_high`, `notes_out_of_range` at the best shift.

`rank_songs` sorts by `best.total` descending, then title, for a stable order.

Cost is 25 shifts × a few passes over the notes; no optimisation is needed.
(If it ever matters, `range` and `tessitura` reduce to a correlation of the
song's duration-per-pitch histogram with a per-pitch cost table.)

## 9. Where timbre plugs in later

1. Register a `FeatureExtractor` with `group = "timbre"`; it reads
   `RecordingAnalysis.audio`. Its output is stored under `features.timbre`.
2. Add a typed field to `VoiceProfile` (until then the group survives in
   `extra`). Bump `schema_version` only if an existing group changes shape.
3. Register a `ScoreComponent` with `requires = ("timbre",)` and give it a
   weight. Old profiles without the group still work, because the engine drops
   components whose groups are missing and renormalises.
4. Song-side timbre data (a reference vocal) would go in a new optional field
   on `Song`; parsers that cannot supply it leave it `None`.

## 10. CLI

```
singfit profile REC [REC ...] -o voice.json [--config FILE]
singfit show voice.json
singfit rank voice.json SONG_OR_DIR [...] [--top N] [--max-shift 12]
             [--track NAME_OR_INDEX] [--json] [--config FILE]
singfit demo [--keep DIR] [--seed 0]
```

- `profile` prints a short summary and any evidence warnings.
- `show` prints range and comfortable range as note names, timing features and
  a one-line-per-semitone bar of sung time.
- `rank` walks directories recursively for `.mid`, `.midi`, `.txt`. Table
  columns: rank, title, score, shift (`−3 st`), sung range (`A2–F#4`), one
  column per component as 0–100 ease (`100 × (1 − cost)`), and a marker when
  `notes_out_of_range > 0`. Skipped files are listed below the table with the
  reason. `--json` emits the full `SongResult` list including `by_shift`.
- Exit codes: 0 success, 1 error, 2 usage (typer default).

## 11. Synthetic demo

`SyntheticSinger` (`synth/voice.py`) with fields `lowest`, `highest`,
`comfort_low`, `comfort_high`, `vibrato_hz` 5.5, `vibrato_cents` 25,
`base_jitter_cents` 8, `edge_jitter_cents` 60, and a seeded RNG.
`render(notes, sr=22050) -> ndarray`:

- Per note: fundamental plus 5 harmonics at amplitude `1/h`, 20 ms attack and
  release, phase-continuous frequency.
- Pitch = target + vibrato + low-pass-filtered noise whose size rises linearly
  from `base_jitter_cents` inside the comfortable range to `edge_jitter_cents`
  at the range limits.
- White noise at −40 dB over the whole signal.

Demo voice material (`synth/songs.py`): scales and arpeggios across the full
range, with about 70% of sung time inside the comfortable range, two long held
notes, one fast run; around 60 s in total, split into three recordings.

Demo songs, built relative to the demo singer so the expected outcome is known:

| Song | Format | Construction | Expected |
|---|---|---|---|
| Easy ballad | MIDI | Moderate tempo, stepwise, inside comfortable range | Top, shift 0 |
| Easy ballad, high key | UltraStar | Same melody + 7 st | Same score as above, shift −7 |
| Wide range | MIDI | Spans 5 st more than the singer's full range | Low `range` at every shift |
| Fast patter | UltraStar | Notes at half the singer's fast-note length | Low `speed` |
| Long phrases | MIDI | Phrases at twice the singer's longest phrase | Low `breath` |
| Leaps | UltraStar | Many leaps of an octave and more, in range | Low `leaps` |

`run_demo` writes everything to a temp dir (or `--keep DIR`), runs
`build_profile` then `rank_songs` through the same code paths as the CLI,
prints true versus recovered range, then the ranking table.

## 12. Tests

Most tests are pure and use a hand-built `VoiceProfile` fixture; only
`test_pitch`, `test_segment`, `test_profile` and `test_demo` synthesise audio.
Keep synthesised clips short and share them through session-scoped fixtures,
because pYIN is the slow step.

| File | Checks |
|---|---|
| `test_units` | Hz/MIDI round trip; A4 = 69 = 440 Hz; note names; `ramp`, `saturate` edges |
| `test_pitch` | Steady 220 Hz tone → median within 10 cents of MIDI 57; silence → all unvoiced |
| `test_segment` | Three-note synthetic sequence with rests → three notes, pitches within 0.2 st, onsets within 50 ms; vibrato of 25 cents does not split a note; an 40 ms blip is dropped |
| `test_profile` | Synthetic singer → `lowest` / `highest` within 1 st of truth; comfortable range inside full range; instability higher at the edges than in the middle; JSON round trip is lossless; unknown feature group survives a round trip; too little audio → `InsufficientVoiceData` |
| `test_midi` | Written-then-parsed melody matches; skyline on overlapping notes; drum track ignored; `--track` override; track heuristic picks the named vocal track |
| `test_ultrastar` | Beat-to-seconds with `GAP` and decimal-comma `BPM`; pitch 0 → MIDI 60; freestyle and rap dropped; duet keeps P1; relative mode and malformed line raise `SongParseError` with line number; `cp1252` fallback |
| `test_comfort` | 1 inside comfortable range, 0 beyond `lowest − 1` / `highest + 1`, monotone on the slopes; unstable bin is marked down but not below 0.5× |
| `test_components` | Each component is 0 on a trivially easy song and rises monotonically as its own difficulty knob is turned; shift-independent components return the same cost at every shift |
| `test_engine` | **Transposition invariance:** song shifted by +k gets best shift −k and the same total (k within the search range). Tie-break prefers smaller `|k|`. Missing `timing` group → components dropped, weights renormalised, totals still 0..100. Ranking order is stable |
| `test_cli` | `typer.testing.CliRunner`: `profile` → `rank --json` on generated files produces valid JSON; an unparseable song is skipped and reported; missing file → exit 1 |
| `test_demo` | `run_demo(seed=0)`: both ballads rank first and second with totals within 1 point; high-key ballad has shift −7 (±1); each of the four hard songs has its intended component as its lowest |

## 13. Build order

Each step ends with its tests passing.

1. Project skeleton, `units`, `errors`, `config`.
2. `songs/` (model, both parsers, loader) and the writers in `synth/songs.py`
   that the parser tests need.
3. `voice/profile.py` dataclasses and JSON; `scoring/` in full, tested against
   hand-built profiles. At this point `rank` works with a hand-written
   `voice.json`.
4. `synth/voice.py`, then `audio/` (io, pitch, segment).
5. `voice/features.py`, `voice/build.py`.
6. `cli.py`, `report.py`, `synth/demo.py`, README.

## 14. Refinements made during implementation

Found while testing on synthetic audio; the code is the reference for details.

- **Energy gate in the pitch tracker** (`pitch_tracking.silence_gate_db`, −30 dB relative to
  the 95th-percentile frame energy). Without it, pYIN reported pitches near C2 in the room noise
  after phrases; those fake notes pulled the profile's `lowest` down by 5 semitones and created
  fake large leaps.
- **Segmentation post-passes** inside one voiced run, after the greedy split of 7.2:
  1. Pieces shorter than `min_note_s` are folded into the neighbouring note instead of being
     dropped, so a brief glide or wobble leaves no fake gap and no fake onset.
  2. Adjacent pieces whose medians differ by no more than `split_threshold_st` are merged:
     a wobble that returns to the same pitch is not a new note.
- **Speed component** rounds inter-onset intervals to microseconds, so a note exactly at the
  threshold is not counted as fast because of float error.
- **Missing paths**: a song path that does not exist is an error (exit 1), as is a `rank` run
  where no song could be scored.
- **MIDI vocal-track selection** (replaces step 2 of 6.1), tested on real downloaded files:
  1. Karaoke lyrics: the track whose note onsets match at least 60% of the lyric events.
  2. Track name tiers: vocal/voc/melody names (3) > choir patches (2) > a bare "Lead" (1).
     Names that also mention an instrument or a backing part score 0, so "Lead Guitar",
     "Bass&Lead Chords" and "Backing Vocals" are never taken for the vocal.
  3. A track chosen by name must look like a lead line: monophony at least 0.75 and spanning
     at least half the song. This rejected choir pads and short hooks named "Melody".
  4. Otherwise the most monophonic track, as before (with a warning).
- **Transposition search widened to ±24** (8.4 said ±12). On real MIDI files, melodies stored an
  octave above the sung pitch hit the ±12 edge and lost 8–10 points.
- **Pitch-tracker hardening from real recordings** (Mac built-in mic, ordinary room):
  the energy gate now measures only energy above `gate_highpass_hz` (150 Hz), because a
  50–100 Hz room hum about 20 dB below the voice passed the broadband gate and was tracked as
  notes around C2–E2 in every pause; and pitches within `edge_margin_st` of `fmin`/`fmax` are
  discarded, because pYIN pins to the range edge when the real candidate lies outside it.
- **Demo leap statistic**: with the noise notes gone, the demo singer's measured
  `large_leap_st` is about 4 (fifths are under 5% of intervals), so the 7-semitone floor applies.
  The Big Leaps song is built from 12–14 semitone leaps to stay clearly above it.

## 15. Second iteration: making the ranking discriminate

Ranking 3,744 catalogue songs with the first scoring gave a median score of 97: almost any
melody can be transposed into range, and every component was pass/fail against demonstrated
ability. Changes:

- **Original-key score.** `SongResult.original` is the best `ShiftScore` over whole-octave
  shifts only (octaves stay free because song files store melodies in arbitrary octaves).
  `rank_songs(..., by="original")`, CLI `--sort original`, JSON `original_key_score`.
  The table always shows both scores.
- **Usage-based comfort** (replaces the trapezoid of 8.1, which stays as the fallback for
  profiles without bins). Time per semitone is smoothed with [0.25, 0.5, 0.25];
  `usage = clip(time / (usage_ref_share × median time inside the comfortable range), 0, 1)
  ^ usage_exponent`; `comfort = usage × control`, forced to zero beyond `lowest − 1` /
  `highest + 1`. Rationale: singers choosing their own key spend their time where singing is
  easy. Known bias: the fully comfortable zone can extend past the 15th–85th percentile range.
- **`holds` component** (pitch, shift-dependent):
  `strain_i = (1 − comfort) × ramp(dur_i, hold_min_s, hold_full_s)`,
  `cost = saturate(Σ w_i · strain_i, holds_full_at)`. Long notes where the voice is uneasy.
  This restores the "strain" idea dropped in 8.3, now that comfort is graded.
- **`span` component** (pitch, shift-independent): melody width between the duration-weighted
  5th and 95th percentiles; `cost = ramp(span, comfortable span, full range span)`.
- **Weights**: range 0.25, tessitura 0.30, holds 0.10, span 0.10, speed 0.10, leaps 0.10,
  breath 0.05. Breath is down-weighted because MIDI transcriptions often omit breathing rests
  while recordings split phrases at any 0.25 s pause.
- **Vocal-line plausibility** (`songs.model.clean_vocal_line`, called by both parsers before
  `build_song`): when the melody spans more than `max_span_st` (24), notes more than
  `stray_margin_st` outside the 10th–90th percentile pitch band are dropped if they take at
  most `max_stray_share` of the sung time, else the song is rejected; fewer than
  `min_distinct_pitches` (4) is rejected.

Still open: leaps, speed and breath remain pass/fail against demonstrated ability with floors;
weights are uncalibrated (plan: fit against measured accuracy on songs that have both a
recording and a melody file, and against the singer's own difficulty ratings).

## 16. Sing-along accuracy (measurement only)

The singer's recordings were sung along with the original records, so time per pitch says
which keys those songs are in, not where the voice is comfortable: `scoring.comfort_from_usage
= false` switches comfort back to range and steadiness. The same fact makes each recording
checkable against its melody file (`voice/accuracy.py`, CLI `singfit accuracy`).

- Free DTW between pitch contours was tried and rejected: it fitted wrong songs as well as
  right ones, and the key passed to it became self-fulfilling.
- Method: pitch-class-over-time matrices (50 ms cells) of recording and melody are
  cross-correlated for 12 keys over tempo 0.90–1.10 and all start offsets (rigid map
  `t_rec = tempo · t + start`). Accept only if the best key's fit is ≥ 1.5× the runner-up
  key's and ≥ 3 of the 15 s sections are anchored (match ≥ 2× the median wrong-key match
  within ±3 s). Sections without singing are excluded; other sections count, hit or miss.
  Note score = pitch factor (full ≤ 35 cents, zero ≥ 100, after removing the song's tuning
  offset, octave folded) × coverage factor.
- Control: all 20 wrong recording/melody pairings of the five available songs are rejected.
- Result on real data: 1 of 5 songs measurable (Surrender). The other melody files do not
  follow the record's timeline. One song is too little to calibrate comfort or weights, so
  `AccuracyFeatures` exists in the profile schema but nothing writes or scores with it yet.
- Better reference: the original record itself (vocal stem by source separation, then pitch
  tracking). Same timeline as the sing-along, works for every recorded song, no MIDI needed.

## 17. Karaoke practice page

`singfit karaoke` (package `karaoke/`): `lyrics.py` reads timed syllables (MIDI lyric events,
.kar text events, UltraStar note texts) into lines; `server.py` turns each `Song` into a JSON
payload (notes with their syllables, lyric lines, and with a profile the original-key and
best-key shifts from `score_song`), embeds it in `page.html` and serves that one document on
127.0.0.1 (browsers only give microphone access to secure origins, which localhost is).
`page.html` is dependency-free: Web Audio microphone input with processing turned off, YIN
pitch detection on 4096 samples per animation frame, median of 3, a canvas piano roll, a
guide tone from scheduled oscillators, and scoring as share of note time within 50 cents
(octave-folded by default). The `Note` model is unchanged; lyrics stay outside scoring.

## 18. Karaoke from the record

`singfit extract` (`audio/separate.py`, `songs/from_audio.py`): two Mel-Band RoFormer models run through
`audio-separator`: `vocals_mel_band_roformer` splits the record into voices and the rest, then
`mel_band_roformer_karaoke_aufr33_viperx` splits the voices into lead and backing. The
instrumental is the first model's "rest" stem, written as AAC; the lead stem goes through
the same pYIN + segmentation as voice recordings and is written as a one-track MIDI named
"Vocals", on the record's timeline. `karaoke` pairs `X.mid` with `X.instrumental.m4a` in the
same folder, serves it at `/audio/<n>`, and the page decodes it and starts it on the same
audio clock as the notes. `separate.fill_lead` guards the second split: in 0.5 s frames, where all voices are within
20 dB of their loud level and the lead stem is 10 dB or more below them, for 1 s or longer
with no frame of sung lead between, the lead is cross-faded to all voices. First made for
Feel at Home (86 s of 254 s handed to the backing; half the notes lost) with a 6 s minimum;
lowered to 1 s after Ordinary World's "Gone away" (sung by the backing voices alone, 1.5 s,
the lead stem 60–150 dB down) and its last chorus (lead 10–25 dB under the choir) were
flagged as having no notes. Backing "oohs" this lets in have no words under them and are
removed by `refine_melody`. The separation output is stored raw (`.lead.m4a`, `.voices.m4a`,
`.instrumental.m4a`); `extract_song` applies `fill_lead` on every run and writes the result as
`.vocals.m4a`, which alignment and the karaoke's onset marks use.

Notes after separation, in `from_audio`: `melody_with_soft` sets aside notes more than 14 dB
under the voice's loud level (leakage, or soft singing); `refine_melody` takes back those
inside a word of a clearly heard line (word −0.1 s to +0.3 s). `keep_worded_notes` keeps notes
that follow a kept note within 0.25 s, up to 2 s past the word's span (held words, which
the aligner ends early). `start_on_words` moves a note starting 0.08–0.6 s after a clear word,
with no note sounding at the word, back to the word (pYIN needs a clearly voiced frame; a
breathy "Passion" in Ordinary World was found 0.5 s late while the aligner had the word
within 10 ms of the voice's first sound).
`audio-separator` is an optional extra (`separate`) because of its size. On Ordinary World the lead-only stem cut the notes dropped by the one-voice band from 19.5 s to 2.8 s, compared with Demucs `htdemucs`.

## 19. Lyric alignment

`singfit align` (`karaoke/align.py`): torchaudio's `MMS_FA` (wav2vec2 CTC) gives letter
log-probabilities per 20 ms frame of the isolated vocal, computed in 30 s chunks with 2 s
overlap; `torchaudio.functional.forced_align` finds the best path of the lyrics' letters,
with a wildcard token between lines for singing that is not in the text. Without line times
the whole text is aligned in one pass; with line times (an existing .lrc) each line is aligned
inside `[hint − 2 s, next hint + 2 s]`, not before the previous line's end. Output is LRC
with `<mm:ss.xx>` word tags, read back by `lyrics.lrc_lyrics`. Lines with mean frame
probability below 0.1 are reported as unsure. On the one song tried, a single pass derailed in
the outro (lead ad-libs over a backing chorus); with hints every line stayed within 2 s of
the reference.

Voice and lyrics constrain each other. `silent_frames` marks 20 ms frames more than 35 dB below
the stem's 95th-percentile level (20 dB until soft lines, an echo at −27 dB and a sung
aside at −23 dB, were found squeezed out of their places) and not within 0.15 s of a sounding frame; `forbid_letters`
sets every letter's log-probability there to −30, leaving blank and wildcard. `sung_spans`
turns the timed lines into stretches (a clear line: its words ± 0.5 s; an unclear line:
everything between its clear neighbours), and `from_audio.refine_melody` drops the notes
outside them unless that removes more than `songs.max_dropped_share` of the sung time.

`place_unclear` then re-places lines below the 0.1 confidence. Aligning them again inside the
gap between their clear neighbours would return the same path (the first pass is already
optimal there), so each line is instead aligned alone in short windows (twice its expected
length at the clear lines' median seconds per letter, at least 1.5 s, stepped by 0.2 s
through the gap). A dynamic programme picks one window per line, in order, with the highest
total confidence, and it replaces the old placement only if that total is higher.

## 20. Timing and flow in the karaoke

Goal: for rap, score when syllables start, not only their pitch.

- **Onsets.** `karaoke/onsets.py`: 23 ms windows, hop a quarter of that, spectrum 150 Hz–8 kHz,
  loudness-normalised rise against the spectrum three hops earlier, peak picking (local maximum
  over ±35 ms, 1.6 × the mean of the preceding 120 ms, level gate relative to the recent peak,
  70 ms refractory). The page has the same detector in JavaScript, fed sample-exactly from the
  analyser (new samples per frame = clock advance × sample rate). A test runs both on one signal
  and requires the same onsets.
- **Targets.** With a vocal stem: its onsets that fall inside a note (±0.1 s). Otherwise the note
  starts. Using the same detector on both sides means the original scores about 100% on itself.
- **Phrases.** Targets split at gaps over 0.5 s, at most 16 per phrase; judged 0.5 s after the end.
- **On time.** One-to-one pairing, closest first; grade 1 within 35 ms, linear to 0 at 90 ms;
  onsets beyond the target count cost half a syllable each.
- **Flow.** The best such score over lags of ±200 ms in 10 ms steps (phrases of 4+ targets).
- **Chance level.** Fast lines have a syllable every ~150 ms, so anything lands near something.
  Each phrase is also scored with the same number of onsets placed at random (8 seeded trials);
  the totals are (score − chance) / (1 − chance). Free DTW was rejected earlier for the same
  reason: without a control, wrong material fits.
- **Delay.** Calibrated once by sounding along with a click every 0.6 s (opens on the first
  Start when nothing is stored; "Calibrate" reopens it). Each click takes the first onset from
  0.1 s before it to 0.45 s after; the delay is the median of the last 60 offsets, shown with
  their median absolute deviation ("steady" at ≤ 30 ms), savable from 8.
  Each saved calibration is a training row (`karaoke/delay.py`, `~/.singfit/calibrations.jsonl`)
  for a Bayesian ridge regression: delay = w · (output latency, base latency, input latency,
  load per core, frame time) + common shift + shift of the device pair. Priors make it the
  browser's estimate with no data, let one calibration fix a device pair (prior spread 150 ms,
  re-estimated from how much the pairs differ) and hold the load weights near zero until
  data move them. The server fits and serves it at `/delay`; the page predicts every second
  with the same formula. A neural net was not used: the data is a handful of rows. The median
  phrase lag is shown while singing when flow is at least 50%, and can be adopted.
  Pitch scoring uses the same delay plus 50 ms for its own analysis window.

Measured on the two extracted songs (simulation, not a microphone): the original voice 97–99%
on time and flow; 100 ms late 0% on time, 93–94% flow; each syllable ±40 ms random about 70%;
another part of the song or another song 13–29%; silence 0%. Through the whole page with a
shifted frame grid the original scored 89–90%, so some onsets are near the detection threshold.

## 21. Open points

- Recordings are solo voice (confirmed by the user). If backing music ever
  needs supporting, add a separation step (for example Demucs) in front of
  `PitchTracker`; nothing downstream changes.
- All thresholds and weights are first guesses. Expect to tune them against a
  handful of songs whose difficulty the singer already knows.

## 22. Results, progress and replay in the karaoke

- `karaoke/history.py`: one JSON line per finished song (`song`, `pitch`, `on_time`, `flow`,
  their mean `score`, `shift`, local time `at`, stamped by the server). `GET /scores` returns
  all rows, `POST /scores` appends one and returns all rows. The page posts when playback
  reaches the end and at least half of the notes' time was played through.
- Charts are inline SVG built in the page (`lineChart`): `songPoints` gives one point per
  finished attempt of the song, `dayPoints` the mean score per day, placed at real day
  distances. Fixed 0-100 axis, the last value labelled, nearest-point hover.
- Replay: an AudioWorklet taps the microphone in 2048-sample blocks stamped with the audio
  clock; each block is written into one Float32Array at the song time it was sung at
  (`offset + (at - startedAt) - micDelay`), so the take is aligned with the instrumental by
  construction and survives pauses and seeks. At the end it becomes an AudioBuffer started
  together with the instrumental. In replay mode nothing is scored or recorded; the stored
  pitch trail, note hits and lyrics are drawn as during singing.

## 23. Given files and generated files

`songs/source/` holds what the user provides and is only read; `songs/generated/` holds what
`prepare` makes and can be deleted. `songs/catalog/` holds the favourites list used for
ranking: `midi/` as downloaded, `vocals/` the vocal tracks taken from them, and the lists.

- `songs/library.py`: `find_given` groups the source files by name into a `Given` (audio,
  words, timed, melody; any may be missing); `made_paths` names the outputs; a JSON record per
  song stores the inputs' names, sizes and modification times, what was made and how.
  `prepare.is_current` compares that record with the files, so a song is made again exactly
  when a source file changed.
- `songs/prepare.py`: `prepare_song` runs the steps the inputs allow (table in the README) and
  returns remarks for everything it could not use.
- Timed lyrics: `library.timing_of` tells word-timed from line-timed. Line times are hints.
  The text is first aligned without them; the median distance between the clearly heard
  lines and their hints is taken as a whole-song shift, and if 60% of those lines are within
  2 s of their shifted hints, the text is aligned again line by line near the shifted hints.
  (Counting unclear lines instead was tried and is wrong: in Black Hole Sun the hints fit to
  0.05 s, yet the layered outro leaves many lines unclear either way.)
  Then `align.settle_on_hints` puts every line that is unclear, or starts more than 1 s
  from its hint, at the hint, with its words spread by length. (In Black Hole Sun's chorus a
  line was otherwise heard "clearly" on the next repeat of the same words, up to 7 s late;
  after settling, all 71 lines start within 0.74 s of the given times.)
- `songs/match.py`, `fit_melody(given, heard)`: both melodies become pitch classes on a 50 ms
  grid. For every key (12) and every single offset (FFT cross-correlation) the agreement is
  counted where both sound, a semitone off counting half, and only where they overlap for
  half of the given melody. The best key and offset must reach 55% and stand 20 points above
  the median over the twelve keys, or nothing is used. Then each given phrase (split at 1 s
  rests, at least 1.5 s of singing) is tried within 2 s of the phrase before it and used when
  70% of it agrees within a semitone; heard notes under a used phrase are replaced.
- Which track: `prepare._given_melodies` takes the track `find_vocal_track` identifies; with
  none, every non-drum track of 30+ notes and 5+ pitch classes is fitted and the best wins.
- Measured: true pairs reach 0.77 / standout 0.49 (Ordinary World, 122 of 138 s used) and
  0.59 / 0.23 (Black Hole Sun, an unnamed 44 s excerpt; 22 of 22 s used). Across five
  mismatched song pairs and every other track of the true files, the highest were 0.47 and
  0.17 with one exception: a harmony track of Ordinary World (0.65 / 0.28), which loses to
  the lead. The Virtual Insanity MIDI reaches 0.40 with its own recording (a simplified
  line) and is not used. Two true cases is thin evidence for the thresholds.


## 24. Measuring the processing, and trained models in place of rules

Hand-made rules (a level threshold, a band, a minimum gap) fix the spot they were made for
and break others; whether a change helps can only be told by measuring it on many songs.
`bench/` holds the measurements; trained models replace rules where they measure better.

### 24.1 What is measured

- **The singer's flags** (`bench/flags.py`). A flag raised in the karaoke, once the singer
  has said what is right there, becomes a check on the generated files: a line starts in a
  time window, notes cover (or do not cover) a stretch, a note starts in a window. Checks
  hold facts about the song, not about the processing, so they stay valid when it changes.
- **Human-made vocal lines** (`bench/melody.py pitch`). Lakh MIDI arrangements whose vocal
  track carries the lyrics are placed on the recording by dynamic time warping of the whole
  arrangement's chroma against the recording's (all twelve keys tried); stretches of the
  recording the MIDI lacks (one MIDI moment held for 3 s or more) are not scored. Each
  method may move each phrase by up to 0.3 s. Measured: recall (reference frames where a
  note is found), pitch accuracy within half a semitone, and seconds of notes far (over
  0.3 s) from every reference note. Placing the reference by fitting it to the heard melody
  (`match.fit_melody`) was tried first and favours the method it was fitted to; a catalog
  "vocal" picked as the most monophonic track (Virtual Insanity: a synth lead) is no reference.
- **Agreement between repeats** (`bench/variants.py`). Lines with the same words are
  usually sung to the same notes; the share of time the notes of two repeats agree, laid
  over each other at their word starts, needs no reference at all. Averaged per song.
- **JamendoLyrics** (`bench/jamendo.py`, `bench/melody.py voicing`): 20 songs (14 English,
  6 Spanish) with every word's start and end marked by hand. Lyric timing: mean absolute
  word-start error and the share within 0.3 s, per aligner. Voice activity: frames inside a
  marked word are sung, frames 0.3 s or more from every word are not.
- **Whole pipeline under different settings** (`bench/variants.py`): `prepare` runs into its
  own folder per variant, from the stored separation, and every measure above is taken.

### 24.2 Models

| step | before | model | why |
|---|---|---|---|
| notes | pYIN + `segment_notes` rules | SOME (`audio/some.py`), trained on annotated singing to mark note starts, ends and pitch | Ordinary World: recall 0.76 vs 0.68 of the reference line, overall 0.45 vs 0.43 (pYIN keeps a better pitch accuracy on the notes it finds, 0.63 vs 0.59); the flagged 4:16-4:30 chorus fully covered |
| voice or instrument | none (loudness only) | PANNs CNN14 (`audio/sounds.py`), AudioSet tagger, read by a gate learned on JamendoLyrics (§24.3) and by a hand-made voice/instrument share | pitch trackers (pYIN, RMVPE, SOME) all take a leaking guitar for a voice; the learned gate tells sung from not sung with AUC 0.982 on songs it was not trained on, the hand-made share 0.871 |
| pitch, frame by frame | pYIN | RMVPE (`audio/rmvpe.py`), as a `PitchTracker` | measured worse here for notes (pitch accuracy 0.47-0.54 vs 0.63); kept for benchmarks |
| soft notes | a fixed level threshold (14 dB under the voice's loud level) | a note filter learned on JamendoLyrics (`songs/sung.py`, §24.5) | F1 0.943 against 0.936 on songs it was not trained on, with 146 s of false voice against 187 s; the flagged Daydreaming intro (sung quietly) kept, the flagged Legendary Iron Hood background voice mostly dropped |
| lyric anchors | forced alignment alone | Whisper large-v3-turbo (`karaoke/transcribe.py`): words heard without the lyrics, matched to them | no way of combining it beat forced alignment on JamendoLyrics (§24.4); benchmark only |

### 24.3 The voice gate: learned, with one hand-made test kept

The first gate compared the largest of seven voice classes with the largest of thirteen
instrument classes, picked by hand. It missed what was on neither list, and decided on noise
when every class was near zero: in Black Hole Sun's guitar solo the top classes are "Music"
(0.31) and "Singing bowl" (0.26), and the share still came out 0.6-0.9, voice. The singer
flagged it, and a held note in Ordinary World's instrumental break for the same reason.

`bench/voice_gate.py` replaces the hand-picked lists with a logistic regression over all 527
class probabilities (as logs) and the window's level below the track's loud level. It is
trained on whether a lyric word is sung in each 1 s window of the separated vocals of the 20
JamendoLyrics songs (7829 windows; windows partly sung or near a word are left out). Scored
leave-one-song-out, it ranks sung windows above not-sung ones 98.2% of the time (AUC), the
hand-made share 87.1%. The model is 528 weights (`audio/voice_gate.json`); regularisation
(C = 0.003) was picked by the same cross-validation.

It answers whether lyrics are sung, which is not the whole question. In Legendary Iron Hood
a line is rapped under a loud guitar: lyrics are sung there (the gate says 0.4-0.7), but the
classifier hears only the guitar (no speech class at all) and SOME follows the guitar's F4.
The hand-made share catches exactly that case (0.04-0.11). So both run, each on its own
question: a note is dropped when the learned chance is below `min_sung_chance` or the share
below `min_voice_share`; notes copied from repeats (`prepare._heard_in`) need only the
learned chance, so the rapped line gets its notes from its repeats where the guitar's went.
That also showed a bug in `fill_from_repeats`: it checked overlap only against notes starting
inside the line, and copied the rap's notes under a guitar note begun 0.01 s before it.

SOME's notes on JamendoLyrics, gated note by note (20 songs, leave-one-song-out chances;
`bench/results/voice_gate.csv`):

| gate | recall | notes 0.3 s or more from every word | F1 |
|---|---|---|---|
| none | 0.966 | 289 s | 0.924 |
| hand-made share 0.5 (the earlier default) | 0.966 | 270 s | 0.927 |
| learned 0.1 | 0.966 | 251 s | 0.931 |
| learned 0.1 + share 0.5 (default) | 0.966 | 232 s | 0.935 |
| learned 0.2 + share 0.5 | 0.958 | 226 s | 0.932 |
| learned 0.3 + share 0.5 | 0.952 | 207 s | 0.932 |

Most of the remaining "false" time is real voice the annotation leaves out (backing lines,
ad-libs), which no voice gate should remove.

Whole pipeline, the singer's nine songs (`bench/variants.py`, `bench/results/variants.csv`;
16 flag checks):

| variant | checks passed | Ordinary World recall / overall / notes far from the reference | repeats agree (9 songs) |
|---|---|---|---|
| SOME, hand-made share 0.5 | 13 | 0.756 / 0.447 / 57 s | 45.0% |
| SOME, learned 0.1 + share 0.5 (default) | 14 | 0.756 / 0.447 / 57 s | 45.3% |
| SOME, learned 0.2 + share 0.5 | 14 | 0.727 / 0.426 / 54 s | 44.9% |
| SOME, learned 0.3 + share 0.5 | 15 | 0.707 / 0.415 / 52 s | 45.0% |

(Earlier, on seven songs: pYIN 12 and SOME 12 of the same checks; repeats 48.0% and 50.9%.)
The default fixes the Black Hole Sun solo and gives the rapped line its notes. 0.3 also
clears Ordinary World's held note before 3:20, but loses five points of that song's reference
melody, 1.4% of the sung time on JamendoLyrics, and the rapped line's notes. The check
still failing at every setting is a lyric one (Ordinary World's "And I don't").

Voice activity of each note finder on JamendoLyrics (`bench/melody.py voicing`, 20 songs):

| method | recall | false | F1 |
|---|---|---|---|
| pYIN notes | 0.84 | 134 s | 0.885 |
| RMVPE | 0.90 | 295 s | 0.885 |
| SOME | 0.97 | 288 s | 0.924 |
| SOME, both gates (default) | 0.97 | 232 s | 0.935 |

### 24.4 Lyric timing, and Whisper

Lyric timing on JamendoLyrics (`bench/jamendo.py`, 20 songs: 14 English, 6 Spanish; 5148
words; `bench/results/jamendo.csv`):

| variant | mean word-start error | within 0.3 s | within 1 s | mean line-start error |
|---|---|---|---|---|
| forced alignment (MMS) | 0.689 s | 90.3% | 92.4% | 0.658 s |
| + repeats (`retime_repeats`, default) | 0.684 s | 90.4% | 92.6% | 0.633 s |
| + phrase starts (`start_at_phrases`) | 0.740 s | 89.5% | 91.9% | 0.688 s |
| + both | 0.736 s | 89.7% | 92.0% | 0.682 s |

The phrase rule, added for one flagged line of Ordinary World, is worse on the benchmark and
off by default; retiming repeats helps line starts and is kept. The median word is 0.04 s
off: the mean comes from a few songs where whole lines are placed seconds away (LUNABLIND,
Lower Loveday, Rxbyn, Ridgway), mostly at the wrong repeat of a line.

Whisper (`karaoke/transcribe.py`) was to catch those. What was measured:

- Its word times are good (within 0.1 s where it matched the right word). Matching its words
  to the lyrics was not: difflib's matcher takes the longest runs first and paired a heard
  chorus with the wrong repeat (one song 17 s off). `evaluate.match_words` now finds the
  most pairs in order (longest common subsequence); that song is 0.11 s off.
- Still, filler words heard many times ("oh, oh, oh") get paired with the same filler a minute
  later, and line starts guessed from the first heard word are often a second or more off
  even in well-heard songs. Whisper alone: 2.13 s mean word error against 0.41 s (13 songs).
- Taking the better of the two for every line would halve the line error (0.53 to 0.27 s,
  16 songs): the information is there. But nothing tried finds those lines on songs it was
  not tuned on: Whisper's line times as hints for forced alignment (2.81 s against 0.45 s),
  a chooser learned per line (logistic regression over disagreement, confidences, share of
  rare words heard, neighbours; leave-one-song-out, no setting beat forced alignment alone),
  and picking per line by the aligner's own confidence (0.58-0.64 s against 0.45 s: two
  repeats of a line sound alike, so confidence cannot tell which one is meant).

So Whisper is not used by `prepare`; the benchmark keeps it (`align whisper`) for the next
attempt, which needs something that tells repeats apart (their order and spacing), not a
second opinion on how a line sounds. Ordinary World's "And I don't", placed 15 s early in an
instrumental break, is this kind of error. On a 16 GB Mac, Whisper's word timestamps in
batches of 4 grew past 18 GB and swapped for 40 minutes without finishing a song; one 30 s
piece at a time a song takes about a quarter of its length in under 8 GB.

**Repeats keep their place in the section.** A line the model barely hears is squeezed
against the line before it: Ordinary World's second "Gone away" (confidence 0.01) went on the
held end of the line before, 3 s early. `repeats.place_repeats` puts such a repeat where its
clear repeat sits against a neighbouring line that repeats with it ("Gone away" starts 1.56 s
before "But I won't cry" in the first chorus, and so in the second). On JamendoLyrics, taking
any clear neighbour moved six lines, three closer and three further; requiring neighbours heard
at confidence 0.2 or more, and pairs that agree within 0.5 s, moved three: two closer, one
0.4 s further, mean word error 0.684 s to 0.682 s. Neutral on the benchmark, then, and it fixes
the flagged line; it is kept for that. A line that has no repeat ("And I don't", squeezed on
"just blown away" with 14 s of silence after it) is not helped.

**A recording alone: lyrics heard in the voice.** Given no lyrics, `prepare` has Whisper
(large-v3-turbo) hear them in the separated voice, makes lines of its words (a sentence end,
a pause of 0.5 s, 12 words at most; words with no voice under them dropped), times them word by
word with forced alignment as given lyrics are (Whisper's line starts as hints), and splits
lines where the singer rests 0.6 s or more. Whisper's chunked decoding loops on music (2806 of
8122 words on JamendoLyrics were in 26 runs of one repeated word or phrase); its sequential
long-form decoding, with temperature fallback on repetitive or unlikely windows and no
conditioning on the window before, does not. On the 20 JamendoLyrics songs
(`bench/transcribed.py`):

| lyrics | words found | words right | start error (mean, median) | within 0.3 s |
|---|---|---|---|---|
| given | 100% | 100% | 0.68 s, 0.04 s | 90% |
| heard, chunked decoding | 81% | 57% | 1.51 s, 0.07 s | 71% |
| heard, long-form decoding | 79% | 84% | 0.90 s, 0.07 s | 73% |

The heard lines are also written as `Song.heard.txt`, to correct and give back as lyrics.

### 24.5 Soft notes: a learned note filter

After the instrument gates, a note may still not be the lead singing words: a breath, an
instrument leaking quietly, or a backing voice in a passage where the lead model lost the lead
and all voices were used (`fill_lead`). Such notes are "soft": kept only under clearly heard
words (`refine_melody`). A fixed level threshold picked them (14 dB under the loud level). Two
flags showed what it cannot do: Daydreaming's intro is sung, quietly, and was lost;
Legendary Iron Hood's background voice at 1:42 (C#4-D4 over a rap of G#2-D#3, the lead stem
silent) is as loud as the lead and was kept.

`bench/note_filter.py` labels SOME's notes on JamendoLyrics by the hand-timed words (the
share of each note's frames inside a word, against frames clear of words) and fits a logistic
regression over ten features: the voice gate's chance and the voice share, the note's level in
the voice track and in the lead stem, the lead stem against all voices, the pitch against the
song's and against its neighbours' (signed and absolute), and the length. Tested leaving one
song out, with keep_one_voice and the take-back under clearly heard words run as in the
pipeline:

| soft notes by | precision | recall | F1 | false voice | missed |
|---|---|---|---|---|---|
| level threshold, 14 dB (before) | 0.921 | 0.951 | 0.936 | 187 s | 112 s |
| none (every note kept) | 0.911 | 0.959 | 0.935 | 214 s | 94 s |
| learned, keep from 0.05 | 0.930 | 0.956 | 0.943 | 164 s | 100 s |
| **learned, keep from 0.1** | 0.937 | 0.949 | 0.943 | 146 s | 118 s |
| learned, keep from 0.2 | 0.940 | 0.938 | 0.940 | 136 s | 141 s |
| learned, keep from 0.5 | 0.958 | 0.923 | 0.940 | 93 s | 177 s |

A boosted-tree model and added hinge features did no better (F1 0.942-0.943). F1 barely moves
between 0.05 and 0.5, so the benchmark cannot pick the threshold; within 0.001 of the best F1
the highest is taken, for fewer notes that are not sung. On the singer's songs: 15 of 18 flag
checks, against 14 with the level threshold. Daydreaming's intro is now covered (75%), and of
the Iron Hood background voice one note is left (17% of the flagged stretch, against 80%):
it scores 0.18, while the benchmark itself has many passages where the lead stem is as
silent and the words are sung (a doubled or choir lead the lead model gave away), so these
features cannot drop it without dropping those.

### 24.6 Dynamics: a continuous loudness target

The karaoke scores whether the singer follows the original's dynamics (`karaoke/loudness.py`,
`page.html` "loudness"). Each note's target is the original voice's level in dB (the mean
power of its frames) against the singer's median over the song, measured with K weighting
(ITU-R BS.1770's high-pass and high-shelf, built from the same biquad formulas as Web Audio's,
so the microphone is measured the same way) and kept within 12 dB of the median. The page
smooths the targets and the singer's own note levels the same way (over the notes centred
within 0.5 s, weighted by how long the singer sang each) and scores their weighted
correlation, clipped at 0: the microphone's gain and distance do not change it.

Is there dynamics to follow in a separated voice of a mastered record? On the nine songs, the
voice keeps about 10 dB between its soft and loud notes (10th to 90th percentile) and 4 to 12 dB
between phrases. Repeated lines were compared with unrelated ones as a check that this is
the singer's and not noise: frame by frame the loudness shapes of repeats hardly agree
(correlation 0.12, against 0.00), smoothed over ±0.25 s 0.28, over ±0.5 s 0.32 (against 0.07),
and repeats sit closer in level (1.6 dB apart against 2.4 dB). So levels are smoothed, and a
singer is not expected to reach 100%. A first version smoothed the target over frames in
Python and the singer's levels over notes in the page; sung into the page, the original voice
then followed its own targets with a correlation of only 0.59-0.97 (§24.7). Smoothed alike,
0.96-1.00. The roll draws louder notes taller, because the original
voice is never played. Dynamics is stored with each result but not counted in the score yet.

### 24.7 Grading the original voice

If the grading is right, the original singer's isolated voice, sung into the page, should
score high: not 100% (a singer slides around a pitch, the page hears through simple
detectors), but where it scores low, the targets or the grading are wrong there.
`bench/self_score.py` builds each prepared song as the page gets it, and `bench/self_score.js`
runs the page's own judging code under Node on the voice at 48 kHz, one frame every 1/60 s as
the page's frame loop does, with no microphone delay. It lists the low spots: stretches of
notes mostly off pitch, phrases mostly off time, windows where the loudness does not follow.

First run, on the nine songs: on time 84-93% and flow 84-93% (the Python and page onset
detectors agree), but on pitch 34-63% and dynamics 59-97%. Two causes for pitch, measured
frame by frame: the page hears a pitch in only 61-86% of the note time (consonants, breath,
rap); and of that, 56-79% is within half a semitone of the written note, against 71-89% of the
pitch the singer sings on that note (records and singers are not tuned to whole semitones;
Black Hole Sun sits a third of a semitone flat). Grading options were compared on the
original and on the same voice detuned, which must still score low (over the original's
heard time):

| graded against | 0 st | +0.25 st | +0.5 st | +1 st | +2 st |
|---|---|---|---|---|---|
| the written note (before) | 0.66 | 0.61 | 0.45 | 0.13 | 0.03 |
| the sung pitch, if within 0.5 st | 0.70 | 0.67 | 0.45 | 0.11 | 0.03 |
| **the sung pitch, if within 1 st** | 0.76 | 0.71 | 0.46 | 0.08 | 0.02 |
| the sung pitch, any distance | 0.78 | 0.74 | 0.48 | 0.08 | 0.02 |

Credit graded by distance instead of a hit window raised the original's score a little but
let a voice half a semitone off score more (0.42-0.47). So the page now grades against the
pitch the original sings on each note (within a semitone of the written one; further, the
note and the voice disagree and the written pitch stays), over the part of each note in which
the original's pitch is heard; both measured by `karaoke/heard.py`, a Python port of the
page's pitch detector (tested to give the page's results). Dynamics: §24.6.

| original voice, nine songs | on pitch | on time | flow | dynamics |
|---|---|---|---|---|
| before | 34-63% | 87-93% | 87-92% | 59-97% |
| after | 67-88% | 87-93% | 87-92% | 96-99% |

Twelve low spots are left. Most are a few notes heard 2-5 semitones from where they are
written: in passages filled from all voices (a harmony heard instead of the lead) or a wrong
note, which only listening can tell apart. One was tried as a fix and reverted:
Legendary Iron Hood 3:20, a rapped line whose notes were copied from a repeat and heard 4.5
semitones away. Taking a copied line's key from the pitch heard in the voice track moved them
up to a guitar: the guitar is what drowns the rap in the voice track there (the reason the line
had no notes of its own), so the self-score hears the guitar, and the flag check "That's a
guitar" failed. A low spot can be the voice track's fault, not the notes'.

### 24.8 The original voice at 90% on every measure

The bar set for the processing: the original voice scores at least 90% on every measure in
every song, while wrong singing still scores low. `bench/self_score.py --contrast` measures
both sides with the page's code: each song's own voice, then that voice a semitone sharp, half
a semitone sharp, 0.15 s late, and the next song's voice in its place. Where the original lost
points was measured first, then fixed in the grading or in the notes, never by widening a
tolerance until the number passed.

**Pitch, graded note by note.** After §24.7 the original still lost 12-33% of its heard time.
By the note's own median pitch, three quarters of that loss was on notes the singer is on as
a whole: the pitch moves inside a note (it glides in, it wavers; the spread inside a note is
0.6-0.7 semitone), and a level bar with a half-semitone window is missed for part of every
note. The page now judges each note whole, by the median of the pitch sung on it: full credit
within 0.25 semitone of the target, none from 0.75, in proportion between, for the time the
original's pitch is heard in the note as far as the singer was heard for 80% of that. On the
same data it tells wrong singing apart better than the frame count did:

| pitch graded | original | +0.25 st | +0.5 st | +1 st | another song |
|---|---|---|---|---|---|
| frame by frame, within 0.5 st | 0.68-0.88 | 0.71 | 0.42 | 0.08 | 0.06 |
| by the note's median | 0.89-0.99 | 0.93 | 0.46 | 0.01 | 0.06 |

**Notes at the wrong pitch.** What was left were notes heard more than a semitone from where
they are written. RMVPE as a referee split them: on 1-5% of the sung time it agrees with the
page's detector against the note (the note is wrong), on 2-8% it agrees with the note (the
page's detector mishears: an overtone, another voice in the stem). `songs/retune.py` moves a
note where both trackers hear the voice more than a semitone away and within 0.7 of each other,
in RMVPE's octave, and asks about long notes in quarter-second pieces: one note written over a
held syllable whose pitch steps (Down Under 2:01, "Bombay": 1.4 s at G3, sung on D4 for the
first half second) becomes two. It runs before lines are copied between repeats, so copied
notes are never retuned to what plays under them (§24.7, the guitar). It moved 1-3% of the
sung time; the 18 flag checks are unchanged (14 pass). Changing how the page's detector picks
a period (sub-multiples, the shortest period near the deepest dip) was tried against the
second kind and changed under half a percent of notes: left as it was.

**Timing: marks that are heard every time.** The Python and page onset detectors are the same
method, and at the same sample rate they agree exactly; at 48 kHz against 44.1 kHz, 2-4% of
the marks are not found and 2-5% land more than 35 ms away, and the score above chance
magnifies that (a random voice already matches 45-75% of marks in dense singing). Those marks
are borderline in the voice itself. `onsets.steady_onsets` keeps the marks found again with
the sound moved by a quarter, half and three quarters of a hop and at the other usual
microphone rate; the rest, and the onsets outside the melody, go to the page as "other
sounds": not asked for, and not counted as extra syllables when made (before, the original
was charged for its own sounds between notes). The bench starts the page's frames 137 samples
into the voice, so it does not test on the framing the marks were chosen with.

| original voice, nine songs | on pitch | on time | flow | dynamics |
|---|---|---|---|---|
| after §24.7 | 67-88% | 87-93% | 87-92% | 96-99% |
| now | 90-98% | 98-100% | 99-100% | 96-99% |

With the pitch line (below), the same bench, every song (`--contrast`):

| singing | on pitch | by the line | on time | flow | dynamics |
|---|---|---|---|---|---|
| the original voice | 90-98% | 90-98% | 98-100% | 99-100% | 96-99% |
| a semitone sharp | 0-2% | 0-3% | | | |
| half a semitone sharp | 41-47% | 47-57% | | | |
| 0.15 s late | | | 0-26% | | |
| level notes, slides ignored | 99-100% | 77-93% | | | |
| another song's voice | 1-11% | 2-11% | 3-23% | 6-32% | 0-24% |

**Blind mode** hides the song and shows, behind the playhead, only the notes sung too far off:
by pitch when the note earns less than half credit, by volume when the voice's mean level over
the note is more than 5 dB from the singer's line, the usual distance taken out. These are
switches on top of continuous measures, not scores. Share of the notes heard that would be
shown, lowest to highest over the nine songs:

| singing | pitch shown | volume shown |
|---|---|---|
| the original voice | 0-5% | 0-5% |
| half a semitone sharp | 22-47% | |
| a semitone sharp | 96-100% | |
| no ups and downs in volume at all (worked out from the targets) | | 6-39% |
| another song's voice | 79-91% | 16-42% |

The rhythm is hidden but never shown as missed: "on time" is judged a phrase at a time, above
chance, and does not say which syllable was wrong. That measure has to come first.

While you sing, your own trail gives one bit of feedback: it is green where you are on the note
(within half a semitone) or, in the loudness lane, on the singer's volume (within 3 dB, your
usual level taken out), and the theme's accent colour elsewhere. Hitting is felt live; how far
off you are, and so where the hidden note sits, is not shown.

**The pitch line.** A second way to grade pitch, for voices that move between notes: the
target is the original's pitch as a line (`heard.note_curve`: RMVPE's pitch inside each note,
every 20 ms, in the note's octave, blips and points further than 3.5 semitones from the note
removed, put on the page's clock, which runs 30 ms behind RMVPE's on every song measured). A
note is judged whole against the line: the median distance between the singer's pitch and the
line, same credit as above, with the whole note free to sit one step (20 ms) early or late.
Two things were measured before settling on that. Matching each moment to the nearest point
of the line within 40 ms scored a singer holding level notes above the original (0.96-0.99
against 0.91-0.99): any pitch finds a near point on a moving line. And averaging credit over
moments, not taking the note's median, cost the original 3-5 points to the page's detector
slipping for a few frames. Where the page's own detector does not hear the original on the
line (median further than 0.75 semitone), the note keeps a level target: 3-7% of note time.
A level stretch of line is judged as a note (by the middle pitch, so vibrato around it is
fine). On a moving line, a moment further than 1.5 semitones from it is not counted, as not
heard: the page's detector slips by an octave and a fifth on rough sound (Down Under 2:06,
"say", heard at 40 for 59 most of the note), and note grading absorbs those slips in its
median; the line has to as well. Down Under went from 88% to 90% by the line with these two.

Models are vendored as inference-only code with their MIT notices; weights load with
`torch.load(weights_only=True)` (or safetensors), so no code runs from them. Each is
optional: without its weights, the rule-based step runs instead. Tests point the model
folders at an empty directory, so results never depend on what a machine has downloaded.
