# Fractal Explorer — Design Spec
Date: 2026-04-23

## Overview

A single-file WebGPU fractal explorer running in the browser. Renders the Mandelbrot set with a toggleable Julia set view, using double-double precision for deep zoom. Targets the RTX 5080 via Chrome/Edge WebGPU.

## File Structure

```
fractal-explorer/
  index.html   — everything: HTML, CSS, WGSL shaders, JS all inline
```

No build tools, no dependencies, no server required. Open directly in Chrome 113+ or serve with `npx serve .`.

## Rendering Pipeline

### WebGPU Setup
- Single render pipeline with a full-screen triangle (no vertex buffer)
- Fragment shader runs per-pixel in parallel on the GPU
- Uniform buffer updated each frame with: viewport center (x, y), zoom, max iterations, color offset, Julia `c` parameter (cx, cy), and a mode flag (Mandelbrot=0, Julia=1)

### Precision: Double-Double Arithmetic
WGSL natively supports only `f32`. To enable deep zoom beyond ~10⁷×, all fractal coordinates are represented as paired `f32` values (hi + lo) using double-double arithmetic. This gives ~30 decimal digits of precision, supporting zoom to ~10¹⁴× before breakdown. Performance cost is ~4x per pixel vs plain f32 — acceptable given RTX 5080 headroom.

### Fractal Math
- **Mandelbrot mode:** for each pixel, `c = pixel_coord`, `z = 0`. Iterate `z → z² + c` up to max iterations.
- **Julia mode:** `c = frozen parameter`, `z = pixel_coord`. Same iteration.
- Escape condition: `|z|² > 4`
- Smooth coloring: `iteration + 1 - log2(log2(|z|))` to eliminate banding

### Coloring
- Default palette: HSV cycling (psychedelic/rainbow)
- Hue = `(smooth_iter * color_speed + color_offset) mod 1.0`
- Interior (non-escaping points) = black
- Saturation and value fixed at 1.0

## Interaction

### Navigation
- **Scroll wheel** — zoom in/out centered on cursor (zoom factor ~1.1× per tick)
- **Left-click drag** — pan the view
- **`R` key** — reset to default view (center: -0.5+0i, zoom shows full set: real axis -2.5 to 1.0, imaginary -1.25 to 1.25)

### Julia Toggle
- **`J` key** — toggle between Mandelbrot and Julia modes
- On switch to Julia: freeze `c` at current cursor position in complex plane
- Julia mode is independent — user can pan/zoom the Julia view separately

### HUD (bottom bar, semi-transparent)
- **Iterations slider** — range 100–5000, default 500
- **Color speed slider** — controls HSV cycle rate per iteration band
- **Screenshot button** — captures canvas → downloads as `fractal-YYYY-MM-DD-HH-MM-SS.png`
- **Mode indicator** — shows "Mandelbrot" or "Julia | c = (x, y)" and current zoom level (e.g. "1.2×10⁸")
- HUD fades to near-invisible (opacity ~0.15) after 3 seconds of mouse inactivity; returns to full opacity on mouse move

### Additional Keyboard Shortcuts
- **`S`** — screenshot (same as button)

## Error Handling

- **WebGPU unsupported** — on `navigator.gpu` missing or adapter request failure, replace canvas with a clear error message: "WebGPU is required. Use Chrome 113+ or Edge 113+."
- **Extreme zoom breakdown** — at depths beyond ~10¹⁴×, double-double precision exhausts and pixels go blocky. Allowed to happen gracefully with no message or crash.
- Shader compile errors surface in DevTools console only (personal tool).

## Browser Requirements

- Chrome 113+ or Edge 113+ (WebGPU)
- No polyfills, no fallback renderer
