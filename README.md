# Upscale Studio

**Live demo → https://cj-upscale-studio.vercel.app**

AI image & video enhancer that runs **100% in your browser** — nothing is uploaded. Real super-resolution (ESRGAN-slim via TensorFlow.js), not a blurry stretch.

## Run

```bash
python3 -m http.server 8779
```

Then open http://localhost:8779/ — Chrome or Edge (video export needs WebCodecs H.264).

## Features

- **Images** — PNG / JPG / WebP at 2×, 3×, 4×. Slider, side-by-side and result-only compare views. Downloads as PNG.
- **Video** — MP4 / WebM / MOV upscaled frame-by-frame and re-encoded to MP4 (capped at 2× for practicality). Synced before/after players.
- **Batch** — drop many files, download all as a ZIP.
- **Private** — model weights load once; pixels never leave the device.

## Files

| File | What it is |
|---|---|
| `index.html` | UI shell |
| `app.js` | All app logic — ingest, image path, video path, queue, downloads |
| `upscale-engine.js` | esbuild bundle: `upscaler` + `@tensorflow/tfjs` + `@upscalerjs/esrgan-slim` (2x/3x/4x) + `mediabunny` |
| `styles.css` | Theme (dark/light), shared base from the watermark-remover UI + Upscale Studio overrides |
| `zip.js` | fflate bundle for the "Download all" ZIP |
| `samples/` | `sample.jpg`, `sample.mp4` for one-click demos |

## Rebuilding the engine bundle

```bash
npm init -y
npm install upscaler @tensorflow/tfjs @upscalerjs/esrgan-slim mediabunny@^1.46.0
# _entry.js re-exports Upscaler, x2/x3/x4, tf, and the mediabunny pieces
npx esbuild@0.24.0 _entry.js --bundle --format=esm --platform=browser \
  --target=es2022 --outfile=upscale-engine.js
```

## Gotchas learned the hard way

- **`toPixels` range error.** `upscale(..., {output:'tensor'})` returns **float32 in 0–255**, but `tf.browser.toPixels` only accepts float32 in `[0,1]` or **int32** in `[0,255]`. Cast before drawing:
  `tf.tidy(() => tf.cast(tf.clipByValue(t, 0, 255), 'int32'))` — this was the bug that broke the whole video path.
- Dispose every tensor (`t.dispose()` / `px.dispose()`) inside the frame loop or RAM climbs fast — 4× on a 900px image alone pushes Chrome past 4 GB.
- Video is genuinely heavy: one forward pass **per frame**. Keep clips short and `patchSize` small (48 for video, 64 for images).
- `CanvasSource.add(timestamp, duration)` needs monotonically increasing timestamps — the loop nudges `ts` forward by one frame time whenever a sample repeats.
