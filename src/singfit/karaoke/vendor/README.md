# Vendored libraries

Served by the karaoke server at `/vendor/<file>`, so the page needs no network.

| File | Package | License |
|---|---|---|
| `butterchurn.min.js` | [butterchurn](https://github.com/jberg/butterchurn) 2.6.7, `lib/butterchurn.min.js`: MilkDrop (Winamp's visualizer) in WebGL 2 | MIT, © 2013-2018 Jordan Berg |
| `butterchurnPresets.min.js` | [butterchurn-presets](https://github.com/jberg/butterchurn-presets) 2.4.7, `lib/butterchurnPresets.min.js`: classic MilkDrop presets | MIT, © 2013-2018 Jordan Berg; presets by their authors |

To update: `npm pack butterchurn butterchurn-presets` and copy the two files from `package/lib/`.
