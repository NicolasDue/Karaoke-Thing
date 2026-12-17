# singfit

Profile your singing voice from recordings, then rank songs by how easy they would be for you
to sing. Each song gets its best transposition and a score breakdown.

This is a prototype: it uses pitch and timing only. The design (`DESIGN.md`) leaves room for
timbre.

## Install

Needs [uv](https://docs.astral.sh/uv/). `ffmpeg` is optional; it is used to decode formats such
as m4a that the default audio library can't read.

```sh
uv sync
uv run singfit --help
```

## Try it without real data

```sh
uv run singfit demo
```

This synthesises a singer with a known range, profiles their "recordings", ranks six demo
songs that are each hard in a different way, and checks the expected outcomes. Add
`--keep DIR` to keep the generated audio and song files.

## Use it

```sh
# 1. Build your profile from recordings of you singing (solo voice, any common audio format)
uv run singfit profile take1.wav take2.m4a -o voice.json

# 2. Look at it
uv run singfit show voice.json

# 3. Rank songs: MIDI (.mid/.midi) or UltraStar (.txt) files, or folders of them
uv run singfit rank voice.json songs/ --top 20
uv run singfit rank voice.json songs/ --json > ranking.json
```

`rank` options: `--sort best|original` picks the ranking (see below), `--max-shift N` limits transposition (default 24 semitones, since song files often store the melody an octave away from where it is sung), `--track` picks
the melody track in MIDI files (index or name; by default a track named like "vocal" or
"melody" is used, else the most monophonic one), `--config FILE` overrides settings.

### Recording tips

The profile only knows what your recordings show.

- Sing at least a minute in total; several minutes is better.
- Include your lowest and highest notes you can sing comfortably, a few long held notes, one
  long phrase on one breath, and something quick. Scales, arpeggios and songs you know all work.
- Record solo voice in a quiet room. Backing music is not supported.

## Reading the output

| Column | Meaning |
|---|---|
| Score | Overall ease, 0 (very hard) to 100 (effortless), in the song's best key |
| Shift | Transposition to apply to the file, in semitones |
| Sung range | The notes you would sing at that shift. `!n` means n notes are outside your measured range |
| Orig. key | The score if you don't change key and only move by whole octaves, i.e. singing along with the record |
| Range | Time spent outside your measured range |
| Tess. | Tessitura: how much of the song sits where you rarely sing, or where your pitch control gets shaky |
| Holds | Long held notes at uncomfortable pitches |
| Span | How wide the melody is, compared with your comfortable range (free) and your full range (hardest) |
| Leaps | Intervals larger than the ones you demonstrated |
| Speed | Notes faster than you demonstrated |
| Breath | Phrases longer than your longest phrase on one breath |

Range, tessitura and holds depend on the key; the others do not.

`--sort original` ranks by the original-key score instead and shows its breakdown; the
best-key score moves to a single column.

Comfort is learned from where you actually spend your singing time: a pitch you rarely sing
counts as less comfortable, even if it is inside your range. That only holds if you sang in
keys you chose yourself. If you sang along with the original records, the time per pitch
reflects those songs' keys instead, so turn it off; comfort then comes from your measured
range and pitch steadiness:

```toml
[scoring]
comfort_from_usage = false
```

UltraStar files often store the melody in an arbitrary octave, so read the shift together with
the sung range.

## Karaoke practice

```
singfit karaoke songs/midi --profile voice.json
```

Opens a page in your browser (served from your own machine) with a song picker. It shows the
melody as scrolling bars, the lyrics when the file has them, and the pitch of your microphone
as a line drawn over the bars: green within half a semitone of the note, amber within a
semitone, red beyond. The header shows the note you are singing, whether you are flat or
sharp, and the share of note time you were on pitch.

- **Key**: `−` / `+` move the melody by semitones. Each song starts as written. With
  `--profile`, "Your octave" moves it to the original key at the octave that suits your voice,
  and "Your best key" jumps to the easiest key.
- **Guide**: a synthetic tone plays the melody. Wear headphones, or the microphone hears the
  guide and scores it as you. Set it to 0 to sing unaccompanied.
- **Any octave**: on by default, so singing an octave below the melody counts as right.
- Keys: space plays and pauses, ←/→ skip 5 s, ↑/↓ change key.

Lyrics come from karaoke MIDI files (lyric or text events) and UltraStar files; other files
show the notes only. There is no backing track, only the guide tone. Use Chrome, Edge,
Firefox or Safari and allow microphone access when asked.

### With the real music

If you have the song as an audio file, `extract` separates the lead vocal and writes two
files to `songs/extracted/`: the sung melody (read from the isolated voice, so it follows the
record exactly) and the instrumental.

```
uv sync --extra separate          # once: installs the separation model (large)
singfit extract "songs/audio/Virtual Insanity (Remastered 2006).flac"
singfit karaoke songs/extracted
```

Instruments leak quietly into the isolated voice; notes more than 14 dB below the voice's loud
level are taken for leakage and left out. Running `extract` again on a song that is already
separated only works the notes out again, which takes a few seconds.

The karaoke then plays the instrumental under the notes, with its own volume slider; the
guide tone starts silent. Extracting takes about a minute per song. Changing the key moves
only the notes, not the music.

**Several songs at once.** Put each song's audio and a plain-text lyrics file with the same
name in one folder (`Song.flac` and `Song.txt`), then run `singfit prepare <folder>` (default
`songs/extracted`). It does `extract` and `align` for every such pair, skips songs that already
have their `.mid` and `.lrc` (`--redo` does them again) and leaves audio without a `.txt` alone.

**Lyrics.** Put the lyrics next to the melody with the same name, `songs/extracted/<name>.lrc`,
as plain text (one sung line per line) or as an existing LRC file, then run:

```
singfit align "songs/extracted/<name>.mid"
```

It listens to the isolated vocal and rewrites the file with a time for every word (the old
file is kept as `.lrc.bak`). If the file already had line times, each line is searched near
its own time, which keeps one unclear passage from throwing off the rest. Lines the model
could not hear clearly are listed; ad-libs over backing vocals are the usual cause. The first
run downloads a 1.2 GB speech model. The notes are an automatic
transcription: expect some wrong or missing ones, mostly where backing vocals overlap.

### Timing and flow

Next to "on pitch" the page shows two more scores, meant for rap and other fast, rhythmic singing:

- **On time**: the share of syllables you started at the right moment. A start within 35 ms of the
  original's counts in full, and nothing beyond 90 ms.
- **Flow**: the same, after sliding each phrase to where it fits best. Being steadily a little
  late or early costs "on time" but not "flow"; uneven rhythm and missing or extra syllables
  cost both.

Both are measured above chance: 0% is what random sounds would get, 100% is the original. Under
the roll, the "beat" lane shows the original's syllable starts as bars and yours as dots.

For a song made with `singfit extract`, the syllable starts are heard in the original voice; for
a MIDI or UltraStar file, every note start is one.

**Mic delay.** Your voice reaches the page late: headphones and microphone both add delay, and
Bluetooth can add 0.2 s. Timing can only be judged once that delay is known, so the first time
you press Start the page asks you to set it:

1. Wear the headphones you will sing with.
2. A click plays on a steady beat. Say "ta" (or clap) exactly on each click.
3. After 8 sounds you can **Save**. You can also keep going: the number is the middle value of
   your last 60 sounds, and the page says when it is steady (within ±30 ms).

This is asked once for each pair of headphones and microphone. **Calibrate** in the bottom bar
runs it again whenever you like; every run adds to what the delay model knows (see below).
**Skip** keeps the model's prediction for these devices. You can also nudge the delay by hand with − and +, or, after singing for a while,
press **Use my average** to make your average timing so far count as exactly on time.

The calibration measures the equipment plus your own habit of landing a little before or after a
click, so it is as exact as your "ta" is.

**The delay learns.** Each calibration you save is kept as a training row in
`~/.singfit/calibrations.jsonl`: the measured delay, the delays the browser reports for its
audio output and microphone, which headphones and microphone were in use, the computer's load
and the page's frame time. A small linear model (Bayesian ridge regression) is refitted from all
rows after every calibration, and the page uses it to set the delay again every second. So:

- on headphones and a microphone you have calibrated, the delay is right without asking, and it
  follows any change the browser reports while you sing;
- when you switch devices, the delay switches with them; a pair never calibrated gets the
  browser's estimate, corrected by what your other devices had in common, and the page asks for
  a calibration once;
- the load readings only change the delay once enough calibrations show that they matter.

The − / + buttons and **Use my average** add a correction on top, kept per pair of devices.
Delete the file to start over.

## Checking a sing-along against the melody

If you recorded yourself singing along with the record, you can measure how closely you
followed the melody file:

```
singfit accuracy recordings/Surrender.m4a "songs/vocals/Cheap Trick - Surrender.mid"
```

It finds where the melody sits in your recording (tempo and start), reports the share of the
melody you sang within a semitone, and breaks accuracy down by the pitch you sang. It only
answers when the melody file really follows the record: the right key has to fit clearly
better than the 11 wrong ones. Many MIDI files are shortened or rearranged and are reported
as "not measurable" instead. The result is not used in the ranking yet.

## Settings

Every threshold and weight has a default in `src/singfit/config.py` and can be overridden with
a TOML file:

```toml
[scoring]
max_shift = 7

[scoring.weights]
range = 0.4
tessitura = 0.3
speed = 0.1
leaps = 0.1
breath = 0.1
```

Scoring assumes some minimum ability even when your recordings don't show it (0.2 s notes,
7-semitone leaps, 5 s phrases), so a profile made only from slow songs doesn't rank every fast
song as hard. These floors are settings too.

## Limits

- The score is a heuristic and has not been validated against real singers. The weights are
  first guesses; tune them against songs you already know are easy or hard for you.
- If you never sing high in your recordings, the profile assumes you can't.
- MIDI files need the vocal melody on one track. Melodies that cannot be a sung line are
  skipped (fewer than 4 different pitches, or wider than two octaves); a few stray notes far
  outside the melody are dropped with a warning.
- UltraStar duets use singer 1 only; freestyle and rap notes are ignored; relative mode is not
  supported.

## Development

```sh
uv run pytest        # ~15 s; all test data is synthetic
uv run ruff check src tests
```

Code layout and design decisions are in `DESIGN.md`. In short: `audio/` turns recordings into
notes, `voice/` builds the profile, `songs/` parses song files, `scoring/` ranks, `synth/`
makes the demo. Pitch trackers, song parsers, profile feature groups and score components each
sit behind a small protocol with a registry, so timbre can be added as one more feature group
and one more score component.
