// How each MilkDrop preset looks, measured: paste into the karaoke page's console (or run it
// with the browser tool) and save what it returns as src/singfit/karaoke/preset_traits.json.
//
// Each preset is rendered offline (Butterchurn's render() given the audio, not the speakers) at
// 192x108 on a few of the library's songs, 4 s from 30% into each, after 1 s to settle, and
// sampled every 6th frame:
//   brightness  mean luminance (0..1)
//   colour      mean saturation, weighted by luminance (0..1): how colourful what is lit is
//   motion      mean absolute change between samples (0..1): how fast it moves
//   hue         circular mean hue of the coloured, lit pixels (degrees), and hue_strength
//               (0..1) how much one hue dominates
// Then each of brightness, colour and motion is also given as a rank over all presets (0..1),
// which is what the page compares a song's targets with.
async function measurePresets(songIdx = [0, 3, 5], seconds = 4, settle = 1) {
  const BCm = butterchurn.default || butterchurn;
  const presets = (butterchurnPresets.default || butterchurnPresets).getPresets();
  const names = Object.keys(presets);
  const ac = new AudioContext();
  const clips = [];
  for (const i of songIdx) {
    const url = DATA.songs[i].audio;
    if (!url) continue;
    const buf = await ac.decodeAudioData(await (await fetch(url)).arrayBuffer());
    clips.push(buf);
  }
  const W = 192, H = 108, FPS = 60;
  const canvas = document.createElement("canvas"); canvas.width = W; canvas.height = H;
  const viz = BCm.createVisualizer(ac, canvas, { width: W, height: H, pixelRatio: 1 });
  const grab = document.createElement("canvas"); grab.width = W; grab.height = H;
  const g = grab.getContext("2d", { willReadFrequently: true });
  const bytes = (ch, at) => {  // 1024 samples as Butterchurn's unsigned bytes, centred on 128
    const out = new Uint8Array(1024);
    for (let k = 0; k < 1024; k++) out[k] = Math.max(0, Math.min(255, 128 + 128 * (ch[at + k] || 0)));
    return out;
  };
  const out = {};
  for (const name of names) {
    let lum = 0, sat = 0, satW = 0, mot = 0, motN = 0, n = 0, hx = 0, hy = 0, hw = 0;
    for (const buf of clips) {
      viz.loadPreset(presets[name], 0);
      const L = buf.getChannelData(0), R = buf.numberOfChannels > 1 ? buf.getChannelData(1) : L;
      let at = Math.floor(buf.length * 0.3), prev = null;
      const step = Math.round(buf.sampleRate / FPS);
      for (let f = 0; f < (settle + seconds) * FPS; f++, at += step) {
        const l = bytes(L, at), r = bytes(R, at), m = new Uint8Array(1024);
        for (let k = 0; k < 1024; k++) m[k] = (l[k] + r[k]) >> 1;
        viz.render({ audioLevels: { timeByteArray: m, timeByteArrayL: l, timeByteArrayR: r }, elapsedTime: 1 / FPS });
        if (f < settle * FPS || f % 6) continue;
        g.drawImage(canvas, 0, 0);
        const px = g.getImageData(0, 0, W, H).data;
        const cur = new Float32Array(W * H);
        for (let p = 0, q = 0; p < px.length; p += 4, q++) {
          const r8 = px[p] / 255, g8 = px[p + 1] / 255, b8 = px[p + 2] / 255;
          const mx = Math.max(r8, g8, b8), mn = Math.min(r8, g8, b8), y = 0.2126 * r8 + 0.7152 * g8 + 0.0722 * b8;
          cur[q] = y; lum += y; n++;
          const s = mx > 0 ? (mx - mn) / mx : 0;
          sat += s * mx; satW += mx;
          if (mx > mn) {
            let h = mx === r8 ? (g8 - b8) / (mx - mn) : mx === g8 ? 2 + (b8 - r8) / (mx - mn) : 4 + (r8 - g8) / (mx - mn);
            h = (h * 60 + 360) % 360 * Math.PI / 180;
            const w = s * mx; hx += w * Math.cos(h); hy += w * Math.sin(h); hw += w;
          }
        }
        if (prev) { let d = 0; for (let q = 0; q < cur.length; q++) d += Math.abs(cur[q] - prev[q]); mot += d / cur.length; motN++; }
        prev = cur;
      }
    }
    const hue = (Math.atan2(hy, hx) * 180 / Math.PI + 360) % 360;
    out[name] = { brightness: lum / n, colour: satW ? sat / satW : 0, motion: motN ? mot / motN : 0,
      hue: Math.round(hue), hue_strength: hw ? Math.hypot(hx, hy) / hw : 0 };
  }
  for (const k of ["brightness", "colour", "motion"]) {  // ranks: 0 the least of all presets, 1 the most
    const order = names.slice().sort((a, b) => out[a][k] - out[b][k]);
    order.forEach((nm, i) => { out[nm][k + "_rank"] = i / (order.length - 1); });
  }
  for (const nm of names) for (const k in out[nm]) if (typeof out[nm][k] === "number" && k !== "hue") out[nm][k] = Math.round(out[nm][k] * 1000) / 1000;
  ac.close();
  return out;
}
