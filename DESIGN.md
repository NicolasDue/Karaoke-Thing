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
│   │   └── loader.py        # parser registry, load_song, discover_songs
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

`singfit extract` (`audio/separate.py`, `songs/from_audio.py`): Demucs `htdemucs` splits the
record; the instrumental is mix minus vocal stem, written as AAC; the vocal stem goes through
the same pYIN + segmentation as voice recordings and is written as a one-track MIDI named
"Vocals", on the record's timeline. `karaoke` pairs `X.mid` with `X.instrumental.m4a` in the
same folder, serves it at `/audio/<n>`, and the page decodes it and starts it on the same
audio clock as the notes. Demucs is an optional extra (`separate`) because of its size.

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
