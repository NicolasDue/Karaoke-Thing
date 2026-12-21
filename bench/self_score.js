// Grade a recorded voice with the karaoke page's own code, offline: what the page would score if
// that voice came in through the microphone. Used by bench/self_score.py on the original
// singer's isolated voice, which should score high wherever notes, syllables and loudness are
// right.
//
//   node bench/self_score.js page.html payload.json voice.f32 weighted.f32 > result.json
//
// voice.f32 is the voice as mono float32 at 48 kHz (a common microphone rate); weighted.f32 is
// the same through the K weighting filters (singfit.karaoke.loudness.weighted), which the page
// gets from Web Audio's biquads. The functions that judge (pitch detection, onset detection,
// timing, dynamics) are taken from the page as they are; only the loop that feeds them is
// written here, following the page's frame(): one frame every 1/60 s, the voice in step with
// the song (no microphone delay).
"use strict";
const fs = require("fs");
const [pagePath, payloadPath, voicePath, weightedPath] = process.argv.slice(2);
const html = fs.readFileSync(pagePath, "utf8");

function grab(name) {   // a function's source, by brace counting from its "function name("
  const start = html.indexOf(`function ${name}(`);
  if (start < 0) throw new Error(`no function ${name} in the page`);
  let depth = 0;
  for (let i = html.indexOf("{", start); i < html.length; i++) {
    if (html[i] === "{") depth++;
    else if (html[i] === "}" && --depth === 0) return html.slice(start, i + 1);
  }
  throw new Error(`unbalanced function ${name}`);
}
function constant(name) {   // a top-level const statement, by name
  const m = html.match(new RegExp(`const ${name}\\b[^;]*;`));
  if (!m) throw new Error(`no const ${name} in the page`);
  return m[0];
}
const consts = ["PITCH_LAG", "HIT_ST", "DYN_SMOOTH_S", "DYN_MIN_VOICED_S", "DYN_MIN_NOTES",
  "DYN_CLIP_DB", "PITCH_FULL_ST", "PITCH_COVER", "CURVE_SLACK_S", "CURVE_SLIP_ST", "TOL_S", "CHANCE_TRIALS", "hzToMidi",
  "LOUD_SMOOTH_S", "BLIND_PITCH", "BLIND_USUAL_S", "pitchShare"].map(constant);
const fns = ["detectPitch", "fft", "makeOnsetDetector", "grade", "splitPhrases", "matchScore",
  "otherSounds", "bestLag", "judgePhrase", "timingTotals", "smoothLevels", "dynamicsScore", "noteCredit", "curveAt", "curveWant", "curveCredit", "lineCredit", "shareOf", "levelAt", "pitchMissed", "loudMissed"].map(grab);
const page = new Function(`let notes = [];\n${consts.join("\n")}\n${fns.join("\n")}
  return { setNotes: n => { notes = n; }, detectPitch, makeOnsetDetector, splitPhrases, otherSounds,
    judgePhrase, timingTotals, dynamicsScore, pitchShare, noteCredit, curveAt, curveWant, curveCredit, lineCredit, hzToMidi, smoothLevels, levelAt,
    pitchMissed, loudMissed, LOUD_SMOOTH_S, BLIND_USUAL_S, PITCH_LAG, HIT_ST, MAX_LAG_S,
    JUDGE_AFTER_S };`)();

const readF32 = p => { const b = fs.readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
const song = JSON.parse(fs.readFileSync(payloadPath, "utf8"));
const x = readF32(voicePath), wx = readF32(weightedPath);
const SR = 48000, HOP = SR / 60, PITCH_WIN = 4096, LEVEL_WIN = 4096;
// The page's frames start where they start, not on the sample the targets were measured from.
const START = 137;
// Wrong singing, to check that it scores low: the voice this many semitones off, this late.
const DETUNE = +process.env.SELF_SCORE_DETUNE || 0, LATE = +process.env.SELF_SCORE_LATE || 0;
// LEVEL: sing each note exactly at its level pitch wherever the voice is heard, slides ignored.
const LEVEL = !!+process.env.SELF_SCORE_LEVEL;

const notes = song.notes.map((n, i) => ({ t: n[0], d: n[1], p: n[2], text: n[3] || "", sung: 0,
  off: [], ut: 0, credit: null, lf: [], lc: null, lv: song.levels ? song.levels[i] : null, pw: 0, vt: 0, ls: 0, lt: 0, lm: null, heard: [],
  r: n[2] + (song.tune ? song.tune[i] : 0), vs: song.voiced ? song.voiced[i] : 1 }));
page.setNotes(notes);
const phrases = page.splitPhrases(song.onsets && song.onsets.length ? song.onsets : notes.map(n => n.t));
page.otherSounds(phrases, song.others);
// Blind mode: the singer's loudness line as loadSong draws it, and the voice's level against it.
const known = notes.filter(n => n.lv != null);
const smoothed = page.smoothLevels(known.map(n => n.t + n.d / 2), known.map(n => n.lv), known.map(n => n.d));
const levelPts = known.map((n, i) => [n.t + n.d / 2, smoothed[i]]);
let ema = null, emaAt = -1, loudSum = 0, loudS = 0, settled = 0;
const line = song.curve ? { cv: song.curve, shift: 0, fold: true } : null;
const detector = page.makeOnsetDetector(SR);
const voiced = [], recent = [], frames = [];
let k = 0;   // notes are in order; the note under ts2 is found from the last one
function noteAt(t) {
  while (k < notes.length && notes[k].t + notes[k].d <= t) k++;
  return k < notes.length && notes[k].t <= t ? notes[k] : null;
}
for (let e = START + HOP; e <= x.length; e += HOP) {
  const t = e / SR + LATE, dt = HOP / SR;
  for (const at of detector.push(x.subarray(e - HOP, e), t)) voiced.push(at);
  const f = e >= PITCH_WIN ? page.detectPitch(x.subarray(e - PITCH_WIN, e), SR) : null;
  recent.push(f ? page.hzToMidi(f) + DETUNE : null); if (recent.length > 3) recent.shift();
  const v = recent.filter(m => m != null).sort((a, b) => a - b);
  const heardMidi = v.length >= 2 ? v[Math.floor(v.length / 2)] : null;
  const target = noteAt(t - page.PITCH_LAG);
  if (heardMidi != null && e >= LEVEL_WIN) {
    let s = 0;
    for (let i = e - LEVEL_WIN; i < e; i++) s += wx[i] * wx[i];
    const db = 10 * Math.log10(s / LEVEL_WIN + 1e-12), at = t - page.PITCH_LAG;
    ema = ema == null || at - emaAt > 0.3 ? db : ema + (db - ema) * Math.min(1, dt / page.LOUD_SMOOTH_S);
    emaAt = at;
    const theirs = page.levelAt(levelPts, at);
    if (theirs != null) {
      loudSum += (ema - theirs) * dt; loudS += dt;
      if (target) { target.ls += (ema - theirs) * dt; target.lt += dt; }
    }
  }
  for (; settled < notes.length && notes[settled].t + notes[settled].d <= t - page.PITCH_LAG; settled++)
    page.loudMissed(notes[settled], t, loudS >= page.BLIND_USUAL_S ? loudSum / loudS : null);
  if (!target) continue;
  const midi = LEVEL && heardMidi != null ? target.r : heardMidi;
  target.sung += dt;
  if (song.curve && midi != null) target.lf.push([t - page.PITCH_LAG, midi, dt]);   // against the pitch line
  if (midi == null) continue;
  const shown = midi + 12 * Math.round((target.r - midi) / 12);   // any octave, as the page's default
  target.off.push(shown - target.r); target.ut += dt; target.credit = null;
  target.heard.push(Math.round(shown * 100) / 100);
  if (process.env.SELF_SCORE_FRAMES) frames.push([Math.round(t * 1000) / 1000, k, Math.round(midi * 100) / 100]);
  if (e >= LEVEL_WIN) {
    let s = 0;
    for (let i = e - LEVEL_WIN; i < e; i++) s += wx[i] * wx[i];
    target.pw += s / LEVEL_WIN * dt; target.vt += dt;
  }
}
for (const p of phrases) {   // as judgeTiming, once everything has been heard
  const a = p.T[0], b = p.T[p.T.length - 1];
  if (a - page.MAX_LAG_S < 0) continue;
  const U = voiced.filter(u => u > a - page.JUDGE_AFTER_S && u < b + page.JUDGE_AFTER_S);
  Object.assign(p, page.judgePhrase(p.T, U, p.O));
}
const timing = page.timingTotals(phrases);
// Blind mode: of the notes the voice was heard on, the share it would show for pitch and volume.
const heardNotes = notes.filter(n => n.ut >= 0.1), shareWhere = f => heardNotes.length ? heardNotes.filter(f).length / heardNotes.length : null;
const median = a => { if (!a.length) return null; const s = [...a].sort((p, q) => p - q); return s[s.length >> 1]; };
console.log(JSON.stringify({
  pitch: page.pitchShare(null),
  pitch_line: song.curve ? page.pitchShare({ cv: song.curve, shift: 0, fold: true }) : null, on_time: timing.on, flow: timing.flow, lag: timing.lag,
  dynamics: page.dynamicsScore(),
  blind_pitch: shareWhere(n => page.pitchMissed(n, Infinity, line)),
  blind_loud: levelPts.length ? shareWhere(n => page.loudMissed(n, Infinity, null)) : null,
  notes: notes.map(n => ({ t: n.t, d: n.d, p: n.p, text: n.text, sung: n.sung, credit: page.noteCredit(n), ut: n.ut,
    line: song.curve ? page.lineCredit(n, song.curve, 0, true) : null,
    r: n.r, vs: n.vs, heard: median(n.heard), lv: n.lv, level: n.vt > 0 ? 10 * Math.log10(n.pw / n.vt + 1e-12) : null,
    vt: n.vt, off_db: n.lt > 0 && loudS > 0 ? n.ls / n.lt - loudSum / loudS : null })),
  phrases: phrases.map(p => ({ a: p.T[0], b: p.T[p.T.length - 1], n: p.T.length, on: p.on ?? null,
    flow: p.flow ?? null, chance_on: p.chanceOn ?? null, chance_flow: p.chanceFlow ?? null,
    heard: voiced.filter(u => u > p.T[0] - 0.09 && u < p.T[p.T.length - 1] + 0.09).length })),
  onsets: voiced.map(u => Math.round(u * 1000) / 1000),
  frames: process.env.SELF_SCORE_FRAMES ? frames : undefined,
}));
