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
singfit karaoke songs/catalog/vocals --profile voice.json
```

Opens a page in your browser (served from your own machine) with a song picker. It shows the
melody as scrolling bars, the lyrics when the file has them, and the pitch of your microphone
as a line drawn over the bars: green within half a semitone of the note, amber within a
semitone, red beyond. The header shows the note you are singing, whether you are flat or
sharp, and your pitch score.

Pitch is scored note by note: each note is judged by the middle (median) pitch you sang on it,
in full within a quarter of a semitone, nothing from three quarters, in proportion between. A
voice glides into a note and wavers on it, the original singer's too, so the score does not ask
you to sit on the bar at every moment; the colours of the line still show every moment.

For a song prepared from a recording, "the note" is the pitch the original singer actually
sings on it, which can be up to a semitone off the written whole-semitone note (records and
singers are rarely exactly in tune with a piano); the bars are drawn there. And only the part
of each note in which the original singer's pitch can be heard counts: consonants and
breath have none, for them as for you. Both are measured with the page's own pitch detector,
run on the isolated original voice when the karaoke starts.

- **Song**: type in the box at the top left (or press `/`) to search. Each word typed counts
  where it matches best: the song's name weighs most, then the artist, then the lyrics, so a
  line you remember finds a song whose title you forgot (the matching line is shown under it).
  Words sung in the order typed count more. ↑ / ↓ and Enter pick, Esc closes. Each song shows
  its symbol and, once you have finished it, your best score and how many times you sang it.
  The song open when you left is open when you come back.
- **Options** (bottom right) holds what is set once and left alone: Pitch line, Any octave,
  Song theme, Visualizer, Cat mode, the mic delay with **Calibrate**, the delay of another screen
  with **Sync**, and the list of keys.
- **Visualizer** (on by default): the music drives a MilkDrop visualizer (Winamp's, as
  [Butterchurn](https://github.com/jberg/butterchurn) runs it in the browser) behind the
  notes, barely visible, starting at the first Start. A random classic preset per song, blending
  into another every 45 s. The button turns it off.
- **Song theme**: songs prepared with `--theme` (or `make themes`) have their own colours, an
  emoji that rides your voice as the cat does in cat mode, and a visualizer mood: targets for
  how bright, fast-moving and colourful the presets are and which hue, how long each stays, and
  a wildcard share of picks from any preset. Presets are still picked at random, but each is
  weighed by how close its measured looks (`karaoke/preset_traits.json`, from
  `bench/preset_traits.js`) are to the targets, so a dark song mostly gets dim, slow ones with
  the odd surprise. The button (with the emoji) turns the theme off; cat mode wins over its
  colours. Mistral chooses it in two steps, each given the song's name and all its lyrics
  (`theme_provider = "anthropic"` in `[songs]` sends them to Claude Haiku): first a short
  reading of the song (what it is about, its stance and feeling, and the surface reading that
  would get it wrong), then the colours, the visualizer mood and last the symbol, designed
  from that reading and told which symbols the other songs already have, so that each gets its
  own. The reading is kept beside the theme;
  the colours are checked for readable contrast before they are kept, in
  `songs/generated/Song.theme.json` (edit it by hand, or delete it to ask again). Mistral needs
  `MISTRAL_API_KEY`; Claude needs `uv sync --extra theme` and credentials: `ant auth login`, or
  an `ANTHROPIC_API_KEY`. `make themes` reads either key from the macOS Keychain (services
  `ANTHROPIC_API_KEY`, `MISTRAL_API_KEY`). `theme = true` in `[songs]` does it on every `prepare`.
- **Key**: `−` / `+` move the melody by semitones. Each song starts as written. With
  `--profile`, "Your octave" moves it to the original key at the octave that suits your voice,
  and "Your best key" jumps to the easiest key.
- **Blind mode** (the button in the bottom row): sing from memory. The notes, the pitch line, the
  volume and the rhythm marks are hidden, as are the countdowns and the tuner's needle; the lyrics
  stay. Your own voice is drawn in the theme's accent colour, turning green while you are on
  the note (within half a semitone) and, in the loudness lane, while your volume follows the
  singer's (within 3 dB, your usual level taken out): hitting is felt as it happens, but how far
  off you are is still not shown. A note is shown only once it is behind the playhead, and only if you sang it too far
  off: its pitch when your pitch on it earns less than half credit (half a semitone off), the
  singer's volume over it when yours was more than 5 dB from it (your usual level taken out, once
  you have been heard for 5 s). Each shows only itself, and a note you did not sing shows
  nothing. A note longer than a second is judged from its first second on. The rhythm is still
  scored but never shown: its measure has to get better first. Blind takes have their own bests
  and charts (`"blind": true` in the scores file), turning the mode on or off starts the score
  again, and a replay shows everything.
- **Guide**: a synthetic tone plays the melody. Wear headphones, or the microphone hears the
  guide and scores it as you. Set it to 0 to sing unaccompanied.
- **Broadcast voice** (bottom row): plays your microphone out loud with the music, through the
  computer's sound output, with its own volume. It is off each time the page opens, and silent
  during a replay or a calibration. You hear yourself late by the mic delay, so it suits wired
  or built-in sound better than Bluetooth. With speakers, keep the microphone away from them:
  it can howl (a limiter holds it down), and the microphone hears the speakers as well as you,
  which can upset the scores.
- **Any octave**: on by default, so singing an octave below the melody counts as right.
- **Pitch line** (on by default, for songs prepared from a recording; the button turns it off): the target becomes the original singer's
  pitch as it moves, slides and bends included, drawn as a line with the notes faint behind it,
  in place of level bars. A note is still judged whole, but against the line: by the middle
  (median) distance between your pitch and the line over the note, in full within a quarter of
  a semitone, nothing from three quarters. The whole note may sit up to 20 ms early or late on
  the line; holding a level pitch through a slide is off it. Where the line cannot be trusted
  (little pitch heard in a note, or a pitch far from the note: another voice, an instrument) it
  is level at the note. The line comes from RMVPE, or from the page's own detector without its
  weights. Both pitch scores are worked out whichever is shown, so the button only switches
  what you see, and both are saved with the take (`pitch_notes`, `pitch_line`; `pitch` is the
  one shown).
- **Effects** (under Options: None, Low, Medium, High, CRAZY; Medium to begin with): the
  setting is one number that multiplies every effect below (0, 0.45, 1, 1.7, 3), and the less
  essential ones wait for a higher setting. Low: a few sparks, the sung word lifting, line
  scores, the visualizer coming forward. Medium adds the rings, beat flashes, count-in, the
  symbol behind the notes, the slides and jumps, and the celebration. High is all of it
  stronger, with the notes jolting on the beat and visualizer presets changing sooner. CRAZY
  adds rainbow sparks, bursts on every beat, a spinning symbol, colours going round, and a
  visualizer that takes over the page. The page answers how you sing. A "heat" from 0
  to 1 follows how close to the pitch you have been lately (up over about 2.5 s on pitch, down
  over 4 s off it), and everything moves with it without steps: sparks fly from your voice
  (more the closer you are and the hotter it is, with the odd copy of the song's symbol when
  hot), your symbol and its halo grow, and the visualizer comes forward, up to 2.6 times its
  faint resting strength. The visualizer also moves with your voice, not only the music. As
  each lyric line ends its pitch score pops up beside the playhead, coloured from off through
  close to right. A new best on a song rains its symbol over the results, and the score counts
  up to itself. A ring opens from each note you sang as it ends, as large and clear as the
  note's credit. The word being sung lifts and glows. The page's edges glow in the song's accent
  colour, a little with the heat and in a flash on each beat (a jump of the music's low end
  over its recent level). After a silence of 7 s or more in the lyrics, a new part of the
  song, the visualizer changes preset. The sparks take their manner from the mood the theme
  gave the visualizer: fast songs scatter them wide and short-lived, slow ones let them linger;
  in bright songs they rise, in dark ones they fall; colourful songs tint some around their hue.
  A note held on pitch charges a ring around you, wider the longer you hold it. A line's score
  pops with a burst of sparks, as many as the line earned. After a break, 3, 2, 1 counts you
  into the next line. The song's symbol sits huge and barely there behind the notes, breathing
  with the beat, and the visualizer comes forward on each beat too. The score in the header
  jumps when it goes up, and each lyric line slides in.
- **Cat mode**: the colours of the 🐈 emoji (cream, its yellow coat for the notes, brown for
  what you hit, orange for close, its dark nose for off), and a 🐱 at the tip of your voice.
- Keys: space plays and pauses, ←/→ skip 5 s, ↑/↓ change key, F flags a wrong spot, `/`
  searches. They go on working after a click on a button or a slider.

Lyrics come from karaoke MIDI files (lyric or text events) and UltraStar files; other files
show the notes only. There is no backing track, only the guide tone. Use Chrome, Edge,
Firefox or Safari and allow microphone access when asked.

### With the real music

Song files live in two folders, and the difference matters:

```
songs/source/      what you provide. singfit only reads these files, never changes them.
songs/generated/   what singfit makes from them. Safe to delete: it can be made again.
```

Put everything you have for a song in `songs/source/`, all with the same name. Any of these
may be there, and each one you add makes the result better:

| File | What it is | How it is used |
|---|---|---|
| `Song.flac` (or `.mp3`, `.m4a`, `.wav`...) | the recording | split into the lead voice and the instrumental; the melody is read from the voice |
| `Song.txt` | the lyrics, one sung line per line | every word is timed by listening to the voice. Without lyrics, they are heard in the voice (below) |
| `Song.lrc` | lyrics with times | per word: used as they are. Per line: the text is first timed without them; if most clearly heard lines are within 2 s of their given times (after moving all times by one amount, for a different release), each line is then looked for near its own time, and a line that is not heard clearly, or is heard more than a second away (usually the next repeat of the same words), is put at its given time. Otherwise the times are ignored |
| `Song.mid` | the melody as MIDI | with a recording: its phrases replace the heard ones where the two agree. Alone: used as the melody |

**A recording alone is enough.** Given no lyrics, `prepare` hears them in the separated voice
with Whisper (large-v3-turbo, run on your machine), makes lines of them, and times every word
by listening to the voice, as it does given lyrics; lines are split where the singer rests.
Heard lyrics have mistakes (on JamendoLyrics, 79% of the sung words are found and 84% of the words found are right; with the lyrics given, every word is), so the plain lines are also written to
`songs/generated/Song.heard.txt`: correct them, save the file as `songs/source/Song.txt`, and
the next `prepare` uses your lyrics. This needs `uv sync --extra ml` and Whisper's weights in
`~/.cache/singfit/models/whisper-large-v3-turbo`; without them, the song has no lyrics.
`transcribe = false` in `[songs]` turns it off.

Then, from the project folder:

```
uv sync --extra separate          # once: installs the separation packages (large)
make                              # prepare new or changed songs, then open the karaoke
```

`make prepare` and `make sing` do the two steps on their own. They pass `voice.json` and
`singfit.toml` when those files exist. The full commands are `singfit prepare` and
`singfit karaoke songs/generated`.

`prepare` works out what was given for each song, says what it used and what it could not
use, and writes a `Song.json` record next to the results. A song is made again only when one
of its source files changed (`--redo` forces it; `--only "part of a name"` limits the run).
A recording takes about 12 minutes on an M2 Mac the first time; after that only the notes and
lyrics are redone, which takes a minute or two.

What can and cannot be combined:

- **A MIDI with a recording** is checked against the melody heard in the voice. The track
  named as the vocal, or carrying the lyrics, is tried; if there is none, every track that
  could be a tune (30 notes or more) is tried and the one that matches the voice best is
  taken. A track counts as matching when it agrees with the voice at 55% or more, at one
  key and one position, and clearly better there than in other keys. Then each of its
  phrases is moved in time (not stretched) to where at least 70% of it agrees, and replaces
  the heard notes there; the rest of the melody stays as heard. The key and octave are
  matched automatically. The MIDI has to keep the recording's tempo, and may cover only a
  part of the song.
- **No recording:** the MIDI and the timed lyrics are passed on as they are, and the karaoke
  plays a guide tone. Plain lyrics cannot be timed without the recording.
- **UltraStar files** are not taken from `songs/source/`; give them to `singfit karaoke` directly.

The separation runs two models on your computer, one after the other: the first takes all
voices out of the record, the second keeps only the lead singer. Backing voices end up in
neither the notes nor the instrumental. Sometimes the second model hands sung lyrics to the
backing voices: a line only a second voice sings ("Gone away" answering the lead), a doubled
voice, or a chorus sung by a whole choir. Where the lead goes missing for a second or more
while voices keep singing, all voices are used there, and `prepare` says for how many
seconds. What the backing voices sing with no lyrics under it is removed by the lyrics.
The separation is stored (`.lead.m4a`, `.voices.m4a`, `.instrumental.m4a`), so improvements
to the steps after it do not need the slow part again. The first run downloads the two models (about 1.8 GB)
to `~/.cache/audio-separator-models`, and the lyric timing a 1.2 GB speech model.

Instruments leak quietly into the isolated voice; notes more than 14 dB below the voice's loud
level are taken for leakage and left out, unless they sound while words of a clearly heard
line are sung (a line sung softly). Notes that go on without a break after a word (a held
last word) stay with it, and a note found up to 0.6 s after its word starts (a breathy or soft
start, where the pitch cannot be read yet) is moved back to start with the word.

The karaoke plays the instrumental under the notes, with its own volume slider; the guide
tone starts silent. Changing the key moves only the notes, not the music.

The voice and the lyrics check each other. No word is placed where the isolated voice is
silent. A line the model could not hear clearly is then looked for again as one
compact unit between its clear neighbours, which stops a repeated hook line from being
stretched across several repeats. And once the words are timed, notes with no lyrics under
them (more than half a second outside every line) are removed from the melody; if that would
remove more than 30% of the singing, the lyrics are taken to be incomplete and nothing is
removed. Lines the model could not hear clearly are counted in the output; ad-libs over
backing vocals are the usual cause. The notes are an automatic transcription: expect some
wrong or missing ones.

Repeated lines help each other. A line sung several times (a chorus, a hook) is usually sung
the same way each time: where one repeat was heard unclearly, or is outvoted by three or more
clear ones, its words are retimed to match the others; a repeat barely heard at all is moved
to where its section puts it (as far from a well-heard neighbour that repeats with it as in the
clear repeat); and notes missing under one repeat are
copied from the repeat sung most clearly (moved to its key), but only where the voice is
actually heard.

`singfit extract` and `singfit align` still do the two steps by hand for single files.

### Trained models

Besides separation and lyric timing, three trained models can take over steps that are
otherwise done by hand-made rules. They are optional: without them, singfit falls back to
pitch tracking (pYIN) and rules. Install their packages with `uv sync --extra separate
--extra ml`, then put the weights in `~/.cache/singfit/models/`:

| model | what it does | folder | from |
|---|---|---|---|
| SOME (OpenVPI, MIT) | the notes of a sung voice: where each starts and ends, and its pitch | `some/0119_continuous256_5spk/` | `0119_continuous128_5spk.zip` from the openvpi/SOME releases on GitHub (435 MB) |
| PANNs CNN14 (MIT) | tells a voice from an instrument leaking into the voice track | `panns/` | `Cnn14_mAP=0.431.pth` from Zenodo record 3987831 (327 MB) and `class_labels_indices.csv` from qiuqiangkong/audioset_tagging_cnn |
| RMVPE (MIT) | pitch of a voice in music, frame by frame | `rmvpe/rmvpe.pt` | lj1995/VoiceConversionWebUI on Hugging Face (181 MB) |
| Whisper large-v3-turbo (MIT) | what is sung, word by word, without the lyrics | `whisper-large-v3-turbo/` | openai/whisper-large-v3-turbo on Hugging Face (1.6 GB) |

Weights are loaded as plain tensors (no code runs from them). With SOME and PANNs installed,
the notes come from SOME, and notes PANNs hears as not sung are dropped: solos and instrumental
breaks, by a small gate trained on JamendoLyrics' hand-timed words (`audio/voice_gate.json`,
made by `bench/voice_gate.py`; it ships with singfit), and an instrument heard far louder than
any voice. Of the notes left, a second small model (`songs/note_filter.json`, made by
`bench/note_filter.py`) picks the ones that may not be the lead singing words, which are then
kept only under clearly heard words: a breath, a quiet leak, a backing voice where the lead
model lost the lead. It weighs each note's level, how much of it the lead stem carries, its
pitch against the song's and its neighbours', and the gate's view, where a fixed level
threshold used to decide alone. The `[songs]` settings `note_model`, `min_sung_chance`,
`min_voice_share` and `note_filter` change all this (see Settings); the song's `.json` record
says which note finder was used. Last, notes are checked against the pitch heard in the
voice by two unrelated pitch trackers (the karaoke's own and RMVPE): where both hear it
elsewhere, and agree, the note moves there, long notes piece by piece (`retune`). On the
singer's nine songs, prepared this way, 14 of 18 flag checks pass (12 with plain pitch
tracking); see DESIGN.md §24 for the measurements.

### Flagging wrong spots

Press **F** (or **Flag**) when the lyrics, the notes or their timing look wrong. The song,
the moment (a second before the key press) and the line shown are added to
`~/.singfit/flags.jsonl`, so that the processing of that spot can be looked at later.
Once it is clear what is right at a flagged spot, it becomes a check in `bench/flags.py`, so
that every later change to the processing is tested against it (`uv run python
bench/flags.py`). Fixes are made to the processing for all songs, never for one song.

### After a song: score, progress, replay

When a song reaches its end, a panel shows your score for it: the average of on pitch, on time
and flow (whichever were measured). Dynamics is shown and saved beside it, not counted in it
yet, while it is new. The result is saved to `~/.singfit/scores.jsonl`, unless
less than half of the song was played through. Two line charts show progress: this song each
time you finished it, and the average score of all songs for each day.

**Watch replay** plays the song again with your recorded voice over the music, while the
notes, the lyrics and the line of what you sang scroll by as they did. "Your voice" and
"Music" set the mix; you can pause and seek. Your voice is kept in the page's memory only,
for the last time through the current song; nothing is written to disk or sent anywhere.
Use headphones while singing, or the recording will contain the music too.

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
a MIDI or UltraStar file, every note start is one. Only the starts heard every time count
(with the sound analysed from slightly different moments and at both usual microphone rates):
about a tenth are too faint to be heard reliably, in the original's voice as in yours. Those,
and the original's sounds outside the melody, are not asked of you, and making them too costs
nothing; other extra sounds still do.

### Dynamics

**Dynamics** scores whether you sing louder and softer where the original singer does. It is
continuous, not soft/loud classes: for every note, the singer's level in dB against their usual
level in the song (worked out from the isolated voice when the karaoke starts), against your
own level on that note against your usual level. The score is how closely the two go up and
down together (their correlation, from 0% to 100%), so your microphone's volume and how far
you stand from it do not matter. Both are measured as loudness meters do (K weighting) and
smoothed over about a second: note to note, levels mostly follow consonants and vowels, not
dynamics.

The original voice is never played, so the page shows the dynamics. Under the roll, the "loud"
lane draws the singer's loudness as a line (12 dB up and down from their usual level) and
yours over it as you sing, against your own average so far: green within 3 dB of theirs, amber
within 6, red beyond. Your first seconds can sit off the line until your average settles. On
the roll, a note is also drawn taller the louder the singer sings it (full height at 6 dB over
their usual level, half at 9 dB under).
Songs without an isolated voice (MIDI, UltraStar) have no dynamics score.

**Mic delay.** Your voice reaches the page late: headphones and microphone both add delay, and
Bluetooth can add 0.2 s. Timing can only be judged once that delay is known, so the first time
you press Start the page asks you to set it:

1. Wear the headphones you will sing with.
2. A click plays on a steady beat. Say "ta" (or clap) exactly on each click.
3. After 8 sounds you can **Save**. You can also keep going: the number is the middle value of
   your last 60 sounds, and the page says when it is steady (within ±30 ms).

This is asked once for each pair of headphones and microphone. **Calibrate** under **Options**
runs it again whenever you like; every run adds to what the delay model knows (see below).
**Skip** keeps the model's prediction for these devices. You can also nudge the delay by hand with − and + (under **Options**). After singing for a
while, if you are a steady bit early or late, **Fix mic delay** appears in the bottom bar: it
makes your average timing so far count as exactly on time.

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

The − / + buttons and **Fix mic delay** add a correction on top, kept per pair of devices.
Delete the file to start over.

**Another screen.** If you watch the page on another device (a TV, a cast or a shared screen)
while the music plays from here, the picture arrives late. **Sync** under **Options** measures
by how much, with the same test as the mic delay but a silent flash in place of the click: watch
the circle on the other screen, and say "ta" when it lights up after 3, 2, 1. The microphone's
own delay is in both tests and cancels out. The notes and lyrics are then drawn that much ahead,
so that they reach the other screen with the music; delays up to 1.8 s can be measured. If your
mic delay is not known yet, that test runs first. **Other screen** turns it off when you go back
to this one, and − and + nudge it. Scores are not affected.

## Checking a sing-along against the melody

If you recorded yourself singing along with the record, you can measure how closely you
followed the melody file:

```
singfit accuracy recordings/Surrender.m4a "songs/catalog/vocals/Cheap Trick - Surrender.mid"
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

How `prepare` finds the notes of a recording:

```toml
[songs]
note_model = "some"     # the trained note extractor; "pyin" for pitch tracking and rules
min_sung_chance = 0.1   # drop notes where the learned gate hears no lyrics sung; 0 keeps them
min_voice_share = 0.5   # drop notes where an instrument drowns out any voice; 0 keeps them
note_filter = true      # the learned note filter picks soft notes; false: a fixed level threshold
retune = true           # move notes to the pitch two pitch trackers both hear in the voice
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
uv run pytest        # ~30 s; all test data is synthetic, and tests see no downloaded models
uv run ruff check src tests bench
```

`bench/` measures the processing on real songs (see DESIGN.md §24):

```sh
uv run python bench/flags.py                 # the singer's flags as pass/fail checks
uv run python bench/variants.py run|score    # prepare under different settings, scored
uv run python bench/melody.py pitch|voicing  # note extractors against references
uv run python bench/jamendo.py separate|align <aligner>|score   # lyric timing, JamendoLyrics
uv run python bench/voice_gate.py            # train and test the voice gate, JamendoLyrics
uv run python bench/note_filter.py           # train and test the note filter, JamendoLyrics
uv run python bench/self_score.py --contrast # grade each song's own original voice, and wrong
                                             # singing that must score low (needs Node)
uv run python bench/progress.py --watch      # progress bars of the runs above, read-only
```

The JamendoLyrics benchmark needs the dataset in `~/.cache/singfit/bench/jamendolyrics`
(`git clone https://github.com/f90/jamendolyrics`; that copy is the deprecated version, the
maintained one is on Hugging Face as `jamendolyrics/jamendolyrics`).

Code layout and design decisions are in `DESIGN.md`. In short: `audio/` turns recordings into
notes, `voice/` builds the profile, `songs/` parses song files, `scoring/` ranks, `synth/`
makes the demo. Pitch trackers, song parsers, profile feature groups and score components each
sit behind a small protocol with a registry, so timbre can be added as one more feature group
and one more score component.

## License

singfit is free software under the GNU Affero General Public License, version 3 (see
`LICENSE`). If you run a modified version for others over a network, you must offer them its
source. The model code vendored under `src/singfit/audio/` (SOME, RMVPE, PANNs) keeps its
original MIT notices.
