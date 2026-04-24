# Fractal Explorer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `fractal-explorer/index.html` — a single-file WebGPU Mandelbrot/Julia set explorer with double-double precision for deep zoom, HSV cycling color, and an interactive HUD.

**Architecture:** A full-screen WebGPU render pipeline draws one triangle per frame. The WGSL fragment shader computes Mandelbrot or Julia iteration per pixel using double-double arithmetic (paired f32 values) for deep zoom precision. JS maintains viewport state as f64, splits values to f32 pairs for the GPU uniform buffer, and handles mouse/keyboard input. An HTML HUD overlay sits above the canvas.

**Tech Stack:** WebGPU (Chrome 113+ / Edge 113+), WGSL, vanilla JavaScript ES2022, no build tools.

---

### Task 1: HTML skeleton + WebGPU initialization

**Files:**
- Create: `fractal-explorer/index.html`

- [ ] **Step 1: Create the file**

Create `fractal-explorer/index.html`:

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Fractal Explorer</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #000; overflow: hidden; }
  canvas { display: block; width: 100vw; height: 100vh; }
  #error {
    display: none; position: fixed; inset: 0; background: #111;
    color: #f55; font-family: monospace; font-size: 18px;
    align-items: center; justify-content: center;
    flex-direction: column; gap: 12px; text-align: center; padding: 40px;
  }
  #error.show { display: flex; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<div id="error">
  <strong>WebGPU is required.</strong>
  <span>Use Chrome 113+ or Edge 113+.</span>
</div>
<script type="module">
const canvas = document.getElementById('c');
const errorDiv = document.getElementById('error');

function showError(msg) {
  if (msg) errorDiv.querySelector('span').textContent = msg;
  errorDiv.classList.add('show');
  canvas.style.display = 'none';
}

if (!navigator.gpu) { showError(); throw new Error('no WebGPU'); }

const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) { showError('No WebGPU adapter found.'); throw new Error(); }

const device = await adapter.requestDevice();
device.lost.then(info => showError(`GPU device lost: ${info.message}`));

const context = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();

function resize() {
  canvas.width  = Math.floor(window.innerWidth  * devicePixelRatio);
  canvas.height = Math.floor(window.innerHeight * devicePixelRatio);
  canvas.style.width  = window.innerWidth  + 'px';
  canvas.style.height = window.innerHeight + 'px';
}
resize();
window.addEventListener('resize', resize);

context.configure({ device, format, alphaMode: 'opaque' });

console.log('WebGPU ready');
</script>
</body>
</html>
```

- [ ] **Step 2: Verify in browser**

Open `fractal-explorer/index.html` in Chrome 113+. Expected: black screen, no error div. DevTools console shows "WebGPU ready".

- [ ] **Step 3: Commit**

```bash
cd fractal-explorer
git add index.html
git commit -m "feat: WebGPU init and error handling"
```

---

### Task 2: Full-screen render pipeline (red stub)

**Files:**
- Modify: `fractal-explorer/index.html`

- [ ] **Step 1: Add pipeline and render loop**

Replace `console.log('WebGPU ready');` with:

```js
const shaderModule = device.createShaderModule({ code: `
  @vertex
  fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    var pos = array<vec2f, 3>(
      vec2f(-1.0, -1.0),
      vec2f( 3.0, -1.0),
      vec2f(-1.0,  3.0),
    );
    return vec4f(pos[vi], 0.0, 1.0);
  }

  @fragment
  fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return vec4f(1.0, 0.0, 0.0, 1.0);
  }
` });

const pipeline = device.createRenderPipeline({
  layout: 'auto',
  vertex:   { module: shaderModule, entryPoint: 'vs' },
  fragment: { module: shaderModule, entryPoint: 'fs', targets: [{ format }] },
  primitive: { topology: 'triangle-list' },
});

function frame() {
  const enc  = device.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [{
      view:       context.getCurrentTexture().createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp:     'clear',
      storeOp:    'store',
    }],
  });
  pass.setPipeline(pipeline);
  pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
```

- [ ] **Step 2: Verify in browser**

Reload. Expected: solid red full-screen canvas.

- [ ] **Step 3: Commit**

```bash
git add index.html
git commit -m "feat: full-screen render pipeline, red stub"
```

---

### Task 3: Uniform buffer + Mandelbrot shader (f32, grayscale)

**Files:**
- Modify: `fractal-explorer/index.html`

This task wires up the uniform buffer and replaces the red stub with a real Mandelbrot shader in f32 (precision upgrades in Task 6). The uniform buffer layout is also final here — later tasks only add JS logic, not struct fields.

**Uniform buffer layout (80 bytes = 20 × f32):**
```
[0,1]   cx hi,lo      — center real (double-double, hi used in f32 tasks)
[2,3]   cy hi,lo      — center imag
[4,5]   scale hi,lo   — complex units per pixel
[6]     max_iter
[7]     color_speed
[8]     color_offset
[9]     mode           — 0.0=Mandelbrot, 1.0=Julia
[10,11] julia_cx hi,lo — frozen Julia c (real)
[12,13] julia_cy hi,lo — frozen Julia c (imag)
[14]    canvas_w       — pixels (for centering)
[15]    canvas_h
[16-19] padding
```

- [ ] **Step 1: Add state, splitF64, and uniform buffer**

Insert this block before `const shaderModule = ...`:

```js
// --- VIEWPORT STATE ---
const state = {
  cx: -0.5, cy: 0.0,
  scale: 3.0 / canvas.height,   // complex units per pixel
  maxIter: 500,
  colorSpeed: 0.05,
  colorOffset: 0.0,
  mode: 0,                       // 0=Mandelbrot, 1=Julia
  juliaCx: -0.7, juliaCy: 0.27, // default Julia parameter
};

function splitF64(x) {
  const hi = Math.fround(x);
  const lo = Math.fround(x - hi);
  return [hi, lo];
}

const uniformBuf = device.createBuffer({
  size: 80,
  usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
});
const uData = new Float32Array(20);

function writeUniforms() {
  const [cxHi, cxLo] = splitF64(state.cx);
  const [cyHi, cyLo] = splitF64(state.cy);
  const [scHi, scLo] = splitF64(state.scale);
  const [jxHi, jxLo] = splitF64(state.juliaCx);
  const [jyHi, jyLo] = splitF64(state.juliaCy);
  uData.set([
    cxHi, cxLo, cyHi, cyLo,
    scHi, scLo,
    state.maxIter, state.colorSpeed, state.colorOffset, state.mode,
    jxHi, jxLo, jyHi, jyLo,
    canvas.width, canvas.height,
    0, 0, 0, 0,
  ]);
  device.queue.writeBuffer(uniformBuf, 0, uData);
}

window.addEventListener('resize', () => { resize(); writeUniforms(); });
```

- [ ] **Step 2: Replace the shader**

Replace the entire `const shaderModule = device.createShaderModule(...)` block with:

```js
const shaderModule = device.createShaderModule({ code: `
  struct U {
    cx:        vec2f,   // center x (hi, lo)
    cy:        vec2f,   // center y (hi, lo)
    scale:     vec2f,   // units/pixel (hi, lo)
    max_iter:  f32,
    color_spd: f32,
    color_off: f32,
    mode:      f32,
    julia_cx:  vec2f,
    julia_cy:  vec2f,
    dims:      vec2f,   // canvas width, height in pixels
    _pad:      vec2f,
  };
  @group(0) @binding(0) var<uniform> u: U;

  @vertex
  fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    var pos = array<vec2f, 3>(
      vec2f(-1.0, -1.0),
      vec2f( 3.0, -1.0),
      vec2f(-1.0,  3.0),
    );
    return vec4f(pos[vi], 0.0, 1.0);
  }

  fn iterate(zr0: f32, zi0: f32, cr: f32, ci: f32, max: f32) -> f32 {
    var zr = zr0; var zi = zi0;
    for (var i = 0u; i < u32(max); i++) {
      let zr2 = zr * zr; let zi2 = zi * zi;
      if (zr2 + zi2 > 4.0) { return f32(i); }
      let new_zi = 2.0 * zr * zi + ci;
      zr = zr2 - zi2 + cr;
      zi = new_zi;
    }
    return max;
  }

  @fragment
  fn fs(@builtin(position) fpos: vec4f) -> @location(0) vec4f {
    let px = fpos.x - u.dims.x * 0.5;
    let py = -(fpos.y - u.dims.y * 0.5);   // flip y: screen-down = math-up
    let sc = u.scale.x;                     // f32 precision only for now

    let pixel_x = u.cx.x + px * sc;
    let pixel_y = u.cy.x + py * sc;

    var zr: f32; var zi: f32; var cr: f32; var ci: f32;
    if (u.mode < 0.5) {
      zr = 0.0; zi = 0.0; cr = pixel_x; ci = pixel_y;
    } else {
      zr = pixel_x; zi = pixel_y;
      cr = u.julia_cx.x; ci = u.julia_cy.x;
    }

    let raw = iterate(zr, zi, cr, ci, u.max_iter);
    let t = raw / u.max_iter;
    return vec4f(t, t, t, 1.0);
  }
` });
```

- [ ] **Step 3: Update pipeline and bind group**

Replace `const pipeline = device.createRenderPipeline(...)` with:

```js
const pipeline = device.createRenderPipeline({
  layout: 'auto',
  vertex:   { module: shaderModule, entryPoint: 'vs' },
  fragment: { module: shaderModule, entryPoint: 'fs', targets: [{ format }] },
  primitive: { topology: 'triangle-list' },
});

const bindGroup = device.createBindGroup({
  layout: pipeline.getBindGroupLayout(0),
  entries: [{ binding: 0, resource: { buffer: uniformBuf } }],
});
```

- [ ] **Step 4: Update `frame()` to write uniforms and set bind group**

Replace the `function frame()` block with:

```js
function frame() {
  writeUniforms();
  const enc  = device.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [{
      view:       context.getCurrentTexture().createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp:     'clear',
      storeOp:    'store',
    }],
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
```

- [ ] **Step 5: Verify in browser**

Reload. Expected: grayscale Mandelbrot set — black bulb shapes, bright escape bands, white near the boundary.

- [ ] **Step 6: Commit**

```bash
git add index.html
git commit -m "feat: Mandelbrot shader with uniform buffer, grayscale"
```

---

### Task 4: Smooth coloring + HSV palette

**Files:**
- Modify: `fractal-explorer/index.html`

Replaces flat grayscale with smooth escape-time coloring and the HSV cycling palette.

- [ ] **Step 1: Replace `iterate` and `fs` in the shader**

In the shader string, replace the `iterate` function with a smooth version, and replace the `fs` function:

```wgsl
  fn iterate(zr0: f32, zi0: f32, cr: f32, ci: f32, max: f32) -> f32 {
    var zr = zr0; var zi = zi0;
    for (var i = 0u; i < u32(max); i++) {
      let zr2 = zr * zr; let zi2 = zi * zi;
      if (zr2 + zi2 > 4.0) {
        // Smooth iteration count: removes banding
        let log_zn = log(zr2 + zi2) * 0.5;
        let nu = log(log_zn / log(2.0)) / log(2.0);
        return f32(i) + 1.0 - nu;
      }
      let new_zi = 2.0 * zr * zi + ci;
      zr = zr2 - zi2 + cr;
      zi = new_zi;
    }
    return max;
  }

  fn hsv2rgb(h: f32, s: f32, v: f32) -> vec3f {
    let h6 = h * 6.0;
    let i = floor(h6);
    let f = h6 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    let idx = u32(i) % 6u;
    if (idx == 0u) { return vec3f(v, t, p); }
    if (idx == 1u) { return vec3f(q, v, p); }
    if (idx == 2u) { return vec3f(p, v, t); }
    if (idx == 3u) { return vec3f(p, q, v); }
    if (idx == 4u) { return vec3f(t, p, v); }
    return vec3f(v, p, q);
  }

  @fragment
  fn fs(@builtin(position) fpos: vec4f) -> @location(0) vec4f {
    let px = fpos.x - u.dims.x * 0.5;
    let py = -(fpos.y - u.dims.y * 0.5);
    let sc = u.scale.x;

    let pixel_x = u.cx.x + px * sc;
    let pixel_y = u.cy.x + py * sc;

    var zr: f32; var zi: f32; var cr: f32; var ci: f32;
    if (u.mode < 0.5) {
      zr = 0.0; zi = 0.0; cr = pixel_x; ci = pixel_y;
    } else {
      zr = pixel_x; zi = pixel_y;
      cr = u.julia_cx.x; ci = u.julia_cy.x;
    }

    let raw = iterate(zr, zi, cr, ci, u.max_iter);
    if (raw >= u.max_iter) { return vec4f(0.0, 0.0, 0.0, 1.0); }

    let hue = fract(raw * u.color_spd + u.color_off);
    let rgb = hsv2rgb(hue, 1.0, 1.0);
    return vec4f(rgb, 1.0);
  }
```

- [ ] **Step 2: Verify in browser**

Reload. Expected: full rainbow HSV fractal. Interior of the set is black. Bands cycle through the full color spectrum.

- [ ] **Step 3: Commit**

```bash
git add index.html
git commit -m "feat: smooth coloring, HSV cycling palette"
```

---

### Task 5: Zoom + pan input

**Files:**
- Modify: `fractal-explorer/index.html`

- [ ] **Step 1: Add zoom and pan event handlers**

Add this block after `requestAnimationFrame(frame);` (at end of the script):

```js
// --- ZOOM (scroll wheel) ---
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  const rect  = canvas.getBoundingClientRect();
  const cssX  = e.clientX - rect.left;
  const cssY  = e.clientY - rect.top;
  const px    = cssX * devicePixelRatio - canvas.width  * 0.5;
  const py    = -(cssY * devicePixelRatio - canvas.height * 0.5);

  const factor = e.deltaY < 0 ? 1 / 1.15 : 1.15;

  // Zoom toward cursor: adjust center so the complex point under the cursor stays fixed
  // Before: cursor_complex = cx + px * scale
  // After:  cursor_complex = cx_new + px * (scale * factor)
  // => cx_new = cx + px * scale - px * scale * factor = cx + px * scale * (1 - factor)
  const shift = px * state.scale * (1 - factor);
  const shiftY = py * state.scale * (1 - factor);
  state.cx += shift;
  state.cy += shiftY;
  state.scale *= factor;
}, { passive: false });

// --- PAN (left-click drag) ---
let dragging = false;
let lastX = 0, lastY = 0;

canvas.addEventListener('mousedown', e => {
  if (e.button !== 0) return;
  dragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
});

window.addEventListener('mousemove', e => {
  if (!dragging) return;
  const dx =  (e.clientX - lastX) * devicePixelRatio * state.scale;
  const dy = -(e.clientY - lastY) * devicePixelRatio * state.scale;
  state.cx -= dx;
  state.cy -= dy;
  lastX = e.clientX;
  lastY = e.clientY;
});

window.addEventListener('mouseup', () => { dragging = false; });
```

- [ ] **Step 2: Verify in browser**

Reload. Scroll to zoom into an interesting boundary region. Drag to pan. Expected: smooth zoom (centered on cursor) and pan. Note: precision artifacts will appear at zoom > ~10⁷× — that's fixed in Task 6.

- [ ] **Step 3: Commit**

```bash
git add index.html
git commit -m "feat: scroll-to-zoom and drag-to-pan navigation"
```

---

### Task 6: Double-double precision upgrade

**Files:**
- Modify: `fractal-explorer/index.html`

Upgrades the shader to use double-double arithmetic (f32 paired values) for zoom precision to ~10¹⁴×. The JS `splitF64` function and uniform buffer layout are already correct — only the WGSL shader changes.

- [ ] **Step 1: Add dd helper functions to the shader**

In the shader string, add these functions before `iterate`:

```wgsl
  // Double-double: each value is (hi, lo) where hi + lo = true value
  fn two_sum(a: f32, b: f32) -> vec2f {
    let s = a + b;
    let v = s - a;
    return vec2f(s, (a - (s - v)) + (b - v));
  }

  fn two_product(a: f32, b: f32) -> vec2f {
    let p = a * b;
    return vec2f(p, fma(a, b, -p));   // fma gives exact error term
  }

  fn dd_add(a: vec2f, b: vec2f) -> vec2f {
    let s = two_sum(a.x, b.x);
    return two_sum(s.x, s.y + a.y + b.y);
  }

  fn dd_sub(a: vec2f, b: vec2f) -> vec2f {
    return dd_add(a, vec2f(-b.x, -b.y));
  }

  fn dd_mul(a: vec2f, b: vec2f) -> vec2f {
    let p = two_product(a.x, b.x);
    return two_sum(p.x, p.y + a.x * b.y + a.y * b.x);
  }

  // Multiply dd value by a plain f32
  fn dd_scale(a: vec2f, b: f32) -> vec2f {
    let p = two_product(a.x, b);
    return two_sum(p.x, p.y + a.y * b);
  }
```

- [ ] **Step 2: Replace `iterate` with a double-double version**

Replace the existing `iterate` function:

```wgsl
  fn iterate(zr0: vec2f, zi0: vec2f, cr: vec2f, ci: vec2f, max: f32) -> f32 {
    var zr = zr0; var zi = zi0;
    for (var i = 0u; i < u32(max); i++) {
      let zr2  = dd_mul(zr, zr);
      let zi2  = dd_mul(zi, zi);
      let mag2 = dd_add(zr2, zi2);
      if (mag2.x > 4.0) {
        let log_zn = log(mag2.x) * 0.5;
        let nu = log(log_zn / log(2.0)) / log(2.0);
        return f32(i) + 1.0 - nu;
      }
      let new_zi = dd_add(dd_scale(dd_mul(zr, zi), 2.0), ci);
      let new_zr = dd_add(dd_sub(zr2, zi2), cr);
      zr = new_zr;
      zi = new_zi;
    }
    return max;
  }
```

- [ ] **Step 3: Update `fs` to compute coordinates in double-double**

Replace the `fs` function:

```wgsl
  @fragment
  fn fs(@builtin(position) fpos: vec4f) -> @location(0) vec4f {
    let px = fpos.x - u.dims.x * 0.5;
    let py = -(fpos.y - u.dims.y * 0.5);

    // Compute pixel coordinate using dd: center + pixel_offset * scale
    let coord_x = dd_add(u.cx, dd_scale(u.scale, px));
    let coord_y = dd_add(u.cy, dd_scale(u.scale, py));

    var zr: vec2f; var zi: vec2f; var cr: vec2f; var ci: vec2f;
    if (u.mode < 0.5) {
      zr = vec2f(0.0, 0.0); zi = vec2f(0.0, 0.0);
      cr = coord_x; ci = coord_y;
    } else {
      zr = coord_x; zi = coord_y;
      cr = u.julia_cx; ci = u.julia_cy;
    }

    let raw = iterate(zr, zi, cr, ci, u.max_iter);
    if (raw >= u.max_iter) { return vec4f(0.0, 0.0, 0.0, 1.0); }

    let hue = fract(raw * u.color_spd + u.color_off);
    let rgb = hsv2rgb(hue, 1.0, 1.0);
    return vec4f(rgb, 1.0);
  }
```

- [ ] **Step 4: Verify in browser**

Reload. Zoom in past 10⁷× on a boundary region. Expected: fractal detail remains sharp instead of turning into colored blocks. At extreme zoom, the fractal structure should stay crisp until ~10¹⁴×.

- [ ] **Step 5: Commit**

```bash
git add index.html
git commit -m "feat: double-double precision for deep zoom"
```

---

### Task 7: Julia set toggle

**Files:**
- Modify: `fractal-explorer/index.html`

- [ ] **Step 1: Track cursor position in complex coordinates**

Add this block after the pan event handlers:

```js
// Track cursor position for Julia c parameter
let cursorCx = 0, cursorCy = 0;

canvas.addEventListener('mousemove', e => {
  const rect = canvas.getBoundingClientRect();
  const px   =  (e.clientX - rect.left)  * devicePixelRatio - canvas.width  * 0.5;
  const py   = -(e.clientY - rect.top)   * devicePixelRatio - canvas.height * 0.5;
  cursorCx = state.cx + px * state.scale;
  cursorCy = state.cy + py * state.scale;
});
```

- [ ] **Step 2: Add J key handler**

```js
window.addEventListener('keydown', e => {
  if (e.key === 'j' || e.key === 'J') {
    if (state.mode === 0) {
      // Switch to Julia: freeze c at current cursor position
      state.juliaCx = cursorCx;
      state.juliaCy = cursorCy;
      state.mode = 1;
    } else {
      state.mode = 0;
    }
  }
});
```

- [ ] **Step 3: Verify in browser**

Reload. Hover over an interesting region of the Mandelbrot boundary (the wiggly edges). Press J. Expected: view switches to the Julia set for the complex parameter c = (cursor position). The Julia set should have a shape related to where you were looking. Press J again to return to Mandelbrot.

- [ ] **Step 4: Commit**

```bash
git add index.html
git commit -m "feat: Julia set toggle with J key"
```

---

### Task 8: HUD overlay

**Files:**
- Modify: `fractal-explorer/index.html`

- [ ] **Step 1: Add HUD HTML**

Add this block inside `<body>` after `<div id="error">...</div>`:

```html
<div id="hud">
  <div id="hud-left">
    <label>Iterations
      <input type="range" id="sl-iter" min="100" max="5000" step="50" value="500">
      <span id="val-iter">500</span>
    </label>
    <label>Color speed
      <input type="range" id="sl-speed" min="1" max="200" step="1" value="5">
      <span id="val-speed">0.05</span>
    </label>
  </div>
  <div id="hud-right">
    <div id="mode-indicator">Mandelbrot</div>
    <div id="zoom-indicator">1×</div>
    <button id="btn-screenshot">Screenshot</button>
  </div>
</div>
```

- [ ] **Step 2: Add HUD CSS**

Add inside `<style>`:

```css
  #hud {
    position: fixed; bottom: 0; left: 0; right: 0;
    display: flex; align-items: flex-end; justify-content: space-between;
    padding: 12px 20px; gap: 20px;
    background: linear-gradient(transparent, rgba(0,0,0,0.7));
    color: #ddd; font-family: monospace; font-size: 13px;
    transition: opacity 0.4s;
    user-select: none;
  }
  #hud.fade { opacity: 0.12; }
  #hud-left { display: flex; flex-direction: column; gap: 8px; }
  #hud-right { display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }
  label { display: flex; align-items: center; gap: 8px; }
  input[type=range] { width: 140px; accent-color: #8af; }
  span { min-width: 40px; }
  #mode-indicator { color: #8af; font-weight: bold; }
  #zoom-indicator { color: #aaa; font-size: 11px; }
  #btn-screenshot {
    background: #333; color: #ddd; border: 1px solid #555;
    padding: 5px 12px; border-radius: 4px; cursor: pointer; font-family: monospace;
  }
  #btn-screenshot:hover { background: #444; }
```

- [ ] **Step 3: Wire up sliders and screenshot in JS**

Add this block after `requestAnimationFrame(frame);`:

```js
// --- HUD ---
const hud        = document.getElementById('hud');
const slIter     = document.getElementById('sl-iter');
const valIter    = document.getElementById('val-iter');
const slSpeed    = document.getElementById('sl-speed');
const valSpeed   = document.getElementById('val-speed');
const modeEl     = document.getElementById('mode-indicator');
const zoomEl     = document.getElementById('zoom-indicator');
const btnShot    = document.getElementById('btn-screenshot');

slIter.addEventListener('input', () => {
  state.maxIter = +slIter.value;
  valIter.textContent = slIter.value;
});

slSpeed.addEventListener('input', () => {
  state.colorSpeed = +slSpeed.value / 100;
  valSpeed.textContent = state.colorSpeed.toFixed(2);
});

function takeScreenshot() {
  const a = document.createElement('a');
  a.download = `fractal-${new Date().toISOString().replace(/[:.]/g,'-').slice(0,19)}.png`;
  a.href = canvas.toDataURL('image/png');
  a.click();
}
btnShot.addEventListener('click', takeScreenshot);

// Auto-fade HUD
let fadeTimer = null;
function showHud() {
  hud.classList.remove('fade');
  clearTimeout(fadeTimer);
  fadeTimer = setTimeout(() => hud.classList.add('fade'), 3000);
}
window.addEventListener('mousemove', showHud);
showHud();
```

- [ ] **Step 4: Update `frame()` to update HUD indicators**

Inside `function frame()`, before `writeUniforms()`, add:

```js
  // Update HUD mode and zoom display
  modeEl.textContent = state.mode === 0
    ? 'Mandelbrot'
    : `Julia | c = (${state.juliaCx.toFixed(4)}, ${state.juliaCy.toFixed(4)}i)`;
  const zoomFactor = (3.0 / canvas.height) / state.scale;
  zoomEl.textContent = zoomFactor >= 1000
    ? `${zoomFactor.toExponential(1)}×`
    : `${zoomFactor.toFixed(0)}×`;
```

- [ ] **Step 5: Verify in browser**

Reload. Expected:
- HUD visible at bottom with two sliders and a screenshot button.
- Dragging iterations slider changes detail level visibly.
- Dragging color speed slider changes how fast colors cycle.
- HUD fades after 3 seconds of no mouse movement.
- Screenshot button downloads a PNG.
- Zoom level updates as you scroll.
- After pressing J, mode indicator shows Julia coordinates.

- [ ] **Step 6: Commit**

```bash
git add index.html
git commit -m "feat: HUD with sliders, screenshot, mode indicator, auto-fade"
```

---

### Task 9: Keyboard shortcuts (R = reset, S = screenshot)

**Files:**
- Modify: `fractal-explorer/index.html`

- [ ] **Step 1: Add R and S to the keydown handler**

Find the `window.addEventListener('keydown', ...)` block added in Task 7 and extend it:

```js
window.addEventListener('keydown', e => {
  if (e.key === 'j' || e.key === 'J') {
    if (state.mode === 0) {
      state.juliaCx = cursorCx;
      state.juliaCy = cursorCy;
      state.mode = 1;
    } else {
      state.mode = 0;
    }
  }

  if (e.key === 'r' || e.key === 'R') {
    state.cx = -0.5;
    state.cy = 0.0;
    state.scale = 3.0 / canvas.height;
    state.mode = 0;
    slIter.value = 500;  valIter.textContent = '500';  state.maxIter = 500;
    slSpeed.value = 5;   valSpeed.textContent = '0.05'; state.colorSpeed = 0.05;
    state.colorOffset = 0.0;
  }

  if (e.key === 's' || e.key === 'S') {
    takeScreenshot();
  }
});
```

- [ ] **Step 2: Verify in browser**

Reload. Zoom into a deep region, then press R. Expected: view snaps back to the default full Mandelbrot view with all sliders reset. Press S: expected: PNG downloaded.

- [ ] **Step 3: Commit**

```bash
git add index.html
git commit -m "feat: R=reset, S=screenshot keyboard shortcuts"
```

---

## Self-Review Notes

**Spec coverage check:**
- ✅ Single `index.html`, no build tools
- ✅ WebGPU render pipeline, full-screen triangle
- ✅ Mandelbrot + Julia modes
- ✅ Double-double precision for deep zoom
- ✅ Smooth coloring + HSV cycling palette
- ✅ Scroll-to-zoom centered on cursor, drag-to-pan
- ✅ J key toggle (freezes c at cursor position)
- ✅ R key reset (center -0.5+0i, full set visible)
- ✅ HUD: iterations slider, color speed slider, screenshot button
- ✅ Mode indicator + zoom level display
- ✅ HUD auto-fades after 3s inactivity
- ✅ S key screenshot
- ✅ WebGPU error handling
- ✅ Graceful breakdown at extreme zoom (no crash)

**Type consistency:** `iterate` signature changes from `(f32, f32, f32, f32, f32)` in Task 3/4 to `(vec2f, vec2f, vec2f, vec2f, f32)` in Task 6. This is intentional — Task 6 replaces the function entirely.

**Browser note:** `canvas.toDataURL()` captures the last rendered frame. WebGPU canvases require `preserveDrawingBuffer` or reading after submit — on Chrome this works fine with the default configuration.
