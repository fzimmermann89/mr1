// The playhead is in milliseconds. Block numbers and ADC indices are zero-based.
const api = acquireVsCodeApi();
const $ = (id) => document.getElementById(id);
const send = (kind, fields = {}) => api.postMessage({ kind, ...fields });
const form = document.querySelector("form");
const theme = (name) =>
  getComputedStyle(document.body)
    .getPropertyValue("--" + name)
    .trim();
const lanes = ["RF", "Gx", "Gy", "Gz", "ADC"];
const clamp = (x, lo, hi) => Math.max(lo, Math.min(x, hi));
let data,
  blocks,
  trace,
  hasNegativeMz = false,
  peak,
  colors,
  selected = -1,
  time = 0,
  left = 0,
  span = 1,
  playing = false,
  previous,
  projected = [],
  stale = false;
const stops = new Set();
let beforeRF = false,
  background;
// The projected sample cloud is static while stepping. Only redraw its overlay.
const cloud = document.createElement("canvas");
const overview = document.createElement("canvas");
let overviewKey;
let sourceStops = new Set(),
  resume,
  hover,
  hoverY,
  rulerHover,
  frame;
const hasStop = (i) => stops.has(i) || sourceStops.has(i);
let settings = { xyz: [0, 0, 0], offset: 0, t1: 1000, t2: 80 };

// First sample strictly later than x, including the post-RF side at a duplicate time.
function upper(array, x, get = (v) => v) {
  let lo = 0,
    hi = array.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (get(array[mid]) <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
const blockAt = (t) => Math.max(0, upper(blocks, t, (b) => b.start) - 1);

function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight,
    d = devicePixelRatio;
  if (!w || !h) return null;
  if (el.width !== Math.round(w * d) || el.height !== Math.round(h * d)) {
    el.width = Math.round(w * d);
    el.height = Math.round(h * d);
  }
  const c = el.getContext("2d");
  c.setTransform(d, 0, 0, d, 0, 0);
  c.clearRect(0, 0, w, h);
  c.lineWidth = 1;
  c.font = "11px " + theme("vscode-editor-font-family");
  c.textBaseline = "middle";
  function line(x, y, x1, y1, color, width = 1) {
    c.beginPath();
    c.strokeStyle = color;
    c.lineWidth = width;
    c.moveTo(x, y);
    c.lineTo(x1, y1);
    c.stroke();
  }
  function text(label, x, y, color = theme("text"), align = "left") {
    c.textAlign = align;
    c.fillStyle = color;
    c.fillText(label, x, y);
  }
  return { c, w, h, line, text };
}
const gutter = 82;

// Linear gradient ramps and held RF samples both use pairs of time/value
// knots. For vertical edges, upper() chooses the value after the jump.
function amplitude(wave, t) {
  if (!wave || t < wave[0][0] || t > wave.at(-1)[0]) return 0;
  const i = upper(wave, t, (p) => p[0]);
  if (i === wave.length) return wave.at(-1)[1];
  const [a, u] = wave[i - 1],
    [b, v] = wave[i];
  return u + ((v - u) * (t - a)) / (b - a);
}
// Keep markers in sequence time so they survive panning, zoom and playback.
let marks = [],
  dragging = -1;
function snap(t, free = false) {
  t = clamp(t, 0, data.duration);
  const i = blockAt(t),
    b = blocks[i];
  const options = [
    [b.start, "Start"],
    [b.start + b.duration, "End"],
  ];
  if (b.center != null) options.push([b.start + b.center, "RF"]);
  if (b.count)
    options.push([
      (data.adc[b.first] + data.adc[b.first + b.count - 1]) / 2,
      "ADC",
    ]);
  let hit = { ms: t },
    distance = (7 * span) / ($("wave").clientWidth - gutter);
  if (!free)
    for (const [ms, kind] of options) {
      if (Math.abs(t - ms) <= distance) {
        hit = { ms, landmark: kind + " · block " + i };
        distance = Math.abs(t - ms);
      }
    }
  return hit;
}
function displayMoments(result) {
  $("moments").textContent = "";
  if (!result) return;
  const xyz = (v) => v.map((x) => Number(x.toFixed(3))).join(", ");
  $("moments").textContent = "M₀ (" + xyz(result.m0_xyz_per_m) + ") /m";
  $("moments").title =
    "Physical gradients (x, y, z) · M₁ about A (" +
    xyz(result.m1_xyz_ms_per_m) +
    ") ms/m";
}
function mark(points, result) {
  displayMoments(result);
  if (!result && points.length === 2 && dragging < 0)
    send("measure", { interval: { times_ms: points.map((p) => p.ms) } });
  marks = points;
  $("measurement").hidden = !points.length;
  $("ruler").setAttribute("aria-pressed", !!points.length);
  for (const [i, id] of ["a", "b"].entries()) {
    const item = points[i];
    $(id).textContent = item
      ? id.toUpperCase() + " " + Number(item.ms.toFixed(6)) + " ms"
      : "Set B with M or click";
    $(id).title = item?.landmark ?? "";
  }
  const dt = points.length === 2 ? points[1].ms - points[0].ms : 0;
  $("delta").hidden = points.length !== 2;
  $("delta").disabled = !dt;
  $("delta").textContent = "Δt " + Number(dt.toFixed(6)) + " ms";
  $("frequency").textContent = dt
    ? (1000 / Math.abs(dt)).toFixed(2) + " Hz"
    : "";
  timeline();
}
function fitMarks() {
  hover = null;
  const a = marks[0].ms,
    b = marks[1].ms;
  span = Math.min(
    data.duration,
    Math.max(data.duration / 100000, 1.3 * Math.abs(b - a)),
  );
  left = clamp((a + b - span) / 2, 0, data.duration - span);
  draw();
}
$("delta").onclick = fitMarks;
$("clear").onclick = () => {
  dragging = -1;
  mark([]);
};
$("ruler").onclick = () => {
  pause();
  const here = snap(time, true);
  mark(marks.length === 1 ? [marks[0], here] : [here]);
};
// The cursor inspects a lane without moving the playhead or the spin probe.
function laneDetails(index, at, lane) {
  const b = blocks[index],
    dt = at - b.start;
  const lines = ["Block " + index + " · +" + dt.toFixed(3) + " ms"];
  const key = lanes[lane],
    wave = b.waves[key];
  if (lane === 5 && trace) {
    const [t, x, y, z] = sampleAt(trace, at, false);
    lines.push(
      "Mz " + z.toFixed(3) + " · |Mxy| " + Math.hypot(x, y).toFixed(3),
      "Probe at " + t.toFixed(3) + " ms",
    );
  } else if (key === "ADC" && b.count) {
    const i = upper(data.adc, at) - 1;
    if (i >= b.first && at <= data.adc[b.first + b.count - 1]) {
      lines.push("ADC index " + (i - b.first) + " of " + b.count);
      if (b.adc_phase_deg != null)
        lines.push("Receiver offset " + b.adc_phase_deg.toFixed(2) + "°");
      if (data.points[i])
        lines.push(
          "k (" + data.points[i].map((v) => +v.toFixed(2)).join(", ") + ") /m",
        );
    }
  } else if (wave) {
    const value = amplitude(wave, dt);
    if (key === "RF") {
      lines.push(
        "RF " + value.toFixed(1) + " Hz" + (b.use ? " · " + b.use : ""),
      );
      if (b.rf_phase_deg != null)
        lines.push("Carrier " + b.rf_phase_deg.toFixed(2) + "°");
      if (b.center != null)
        lines.push("Center " + (b.start + b.center).toFixed(3) + " ms");
    } else {
      const i = upper(wave, dt, (p) => p[0]);
      const slope =
        i && i < wave.length
          ? (wave[i][1] - wave[i - 1][1]) / (wave[i][0] - wave[i - 1][0])
          : 0;
      lines.push(
        key + " " + value.toFixed(3) + " mT/m",
        "Slew " + slope.toFixed(2) + " T/m/s",
      );
    }
  }
  if (lines.length === 1)
    lines.push("Duration " + b.duration.toFixed(3) + " ms");
  return lines;
}
function timeline() {
  if (!blocks) return;
  $("fit").disabled = span >= data.duration - 1e-9;
  const plot = canvas("wave");
  if (!plot || plot.w <= gutter) return;
  const { c, w, h, line, text } = plot,
    grid = theme("grid"),
    fg = theme("text"),
    accent = theme("accent");
  const dx = (w - gutter) / span,
    X = (t) => gutter + (t - left) * dx,
    height = (h - 46) / 6;
  const first = blockAt(left),
    last = blockAt(left + span);
  const b = blocks[selected];
  c.save();
  c.beginPath();
  c.rect(gutter, 0, w - gutter, h);
  c.clip();
  c.fillStyle = theme("selection");
  c.fillRect(X(b.start), 0, b.duration * dx, h - 21);
  c.globalAlpha = 1;
  const rough = (span * 72) / (w - gutter),
    power = 10 ** Math.floor(Math.log10(rough));
  const step = ([1, 2, 5].find((n) => n * power >= rough) || 10) * power;
  for (let i = Math.ceil(left / step); i * step <= left + span; i++) {
    const x = X(i * step);
    line(x, 22, x, h - 21, grid);
    const tick = String(+(i * step).toPrecision(8));
    const half = c.measureText(tick).width / 2 + 2;
    if (x >= gutter + half && x < w - half) text(tick, x, h - 10, fg, "center");
  }
  let labelEnd = gutter;
  for (let i = first; i <= last; i++) {
    const b = blocks[i],
      x = X(b.start);
    line(x, 0, x, 19, grid);
    const marker = hasStop(i) || i === rulerHover;
    if (marker) {
      c.globalAlpha = hasStop(i) ? 1 : 0.45;
      c.fillStyle = theme("breakpoint");
      c.beginPath();
      c.arc(x + 5, 9, 4, 0, 2 * Math.PI);
      c.fill();
      c.globalAlpha = 1;
    }
    if (
      x >= labelEnd - 1e-6 &&
      b.duration * dx > String(i).length * 7 + (marker ? 22 : 8)
    ) {
      text(
        i,
        x + (b.duration * dx) / 2,
        11,
        i === selected ? theme("y") : fg,
        "center",
      );
      labelEnd = x + b.duration * dx;
    }
  }
  line(gutter, 21, w, 21, grid);
  for (let j = 0; j < 5; j++) {
    const key = lanes[j],
      y = 22 + height * (j === 0 ? 0.85 : j + 0.5),
      color = colors[j];
    line(gutter, y, w, y, grid);
    c.strokeStyle = color;
    c.lineWidth = Number(theme("stroke"));
    c.beginPath();
    for (let i = first; i <= last; i++) {
      const { start, waves, count, first: s } = blocks[i];
      if (j === 4 && count) {
        const a = X(data.adc[s]),
          end = X(data.adc[s + count - 1]);
        c.fillStyle = color;
        c.globalAlpha = 0.36;
        c.fillRect(a, y - height * 0.24, Math.max(1, end - a), height * 0.48);
        c.globalAlpha = 1;
        if (end - a > count * 3)
          for (let k = s; k < s + count; k++) {
            const x = X(data.adc[k]);
            c.moveTo(x, y - height * 0.24);
            c.lineTo(x, y + height * 0.24);
          }
        else c.rect(a, y - height * 0.24, Math.max(1, end - a), height * 0.48);
      } else if (waves[key]) {
        const scale = (height * (j === 0 ? 0.7 : 0.4)) / peak[j];
        const [t0, firstValue] = waves[key][0];
        c.moveTo(X(start + t0), j === 0 || t0 > 0 ? y : y - firstValue * scale);
        for (const [t, value] of waves[key])
          c.lineTo(X(start + t), y - value * scale);
        const end = waves[key].at(-1)[0];
        if (j === 0 || end < blocks[i].duration - 1e-6)
          c.lineTo(X(start + end), y);
      }
    }
    c.stroke();
  }
  const y = 22 + (hasNegativeMz ? 5.5 : 5.88) * height;
  line(gutter, y, w, y, grid);
  if (trace) {
    const from = Math.max(0, upper(trace, left, (p) => p[0]) - 1),
      to = Math.min(trace.length, upper(trace, left + span, (p) => p[0]) + 1);
    for (const axis of [3, 1]) {
      c.beginPath();
      c.strokeStyle = theme(axis === 3 ? "mz" : "spin");
      for (let i = from; i < to; i++) {
        const [t, x, y0, z] = trace[i];
        c.lineTo(
          X(t),
          y -
            (axis === 3 ? z : Math.hypot(x, y0)) *
              height *
              (hasNegativeMz ? 0.43 : 0.77),
        );
      }
      c.stroke();
    }
  }
  line(X(time), 21, X(time), h - 21, fg, 1.3);
  if (marks.length === 2) {
    c.globalAlpha = 0.1;
    c.fillStyle = accent;
    c.fillRect(X(marks[0].ms), 21, (marks[1].ms - marks[0].ms) * dx, h - 42);
    c.globalAlpha = 1;
  }
  marks.forEach(({ ms }, i) => {
    const x = X(ms);
    line(x, 21, x, h - 21, accent, 1.5);
    c.fillStyle = accent;
    c.fillRect(x - 7, 3, 14, 16);
    text(i ? "B" : "A", x, 11, theme("plot"), "center");
  });
  if (hover != null && hover >= left && hover <= left + span) {
    c.setLineDash([3, 3]);
    line(X(hover), 21, X(hover), h - 21, fg);
    c.setLineDash([]);
    const x = clamp(X(hover), gutter + 48, w - 48);
    c.fillStyle = theme("plot");
    c.fillRect(x - 48, h - 21, 96, 21);
    text(hover.toFixed(3) + " ms", x, h - 10, fg, "center");
  }
  c.restore();
  line(gutter, 0, gutter, h - 21, grid);
  text("Block", 9, 11);
  text("ms", 9, h - 10);
  const at = time,
    active = blocks[blockAt(at)];
  const sample = upper(data.adc, at) - active.first;
  for (let j = 0; j < 5; j++) {
    const mid = 22 + (j + 0.5) * height;
    text(lanes[j], 9, mid - 7, colors[j]);
    const value = amplitude(active.waves[lanes[j]], at - active.start);
    text(
      j === 4
        ? sample > 0 &&
          sample <= active.count &&
          at <= data.adc[active.first + active.count - 1]
          ? "i = " + (sample - 1)
          : "—"
        : value.toFixed(j === 0 ? 0 : 2) + (j === 0 ? " Hz" : " mT/m"),
      9,
      mid + 7,
    );
  }
  text("Mz", 9, 22 + 5.5 * height - 7, theme("mz"));
  text("|Mxy|", 9, 22 + 5.5 * height + 7, theme("spin"));
  if (hover != null && hover >= left && hover <= left + span) {
    const lines = laneDetails(
      blockAt(hover),
      hover,
      Math.floor((hoverY - 22) / height),
    );
    const width = Math.min(
      w,
      Math.ceil(Math.max(...lines.map((s) => c.measureText(s).width))) + 16,
    );
    const size = 10 + 16 * lines.length;
    const x =
      X(hover) + width + 14 < w
        ? X(hover) + 14
        : Math.max(0, X(hover) - width - 14);
    const y = clamp(hoverY - size - 10, 0, h - size);
    c.fillStyle = theme("vscode-editorHoverWidget-background") || theme("plot");
    c.fillRect(x, y, width, size);
    c.lineWidth = 1;
    c.strokeStyle = theme("vscode-editorHoverWidget-border") || grid;
    c.strokeRect(x, y, width, size);
    for (const [i, s] of lines.entries())
      text(s, x + 8, y + 13 + 16 * i, i ? theme("vscode-foreground") : fg);
  }
  const mini = canvas("overview");
  if (!mini) return;
  const ratio = mini.w / data.duration;
  const key = [mini.w, mini.h, devicePixelRatio, ...colors].join();
  if (overviewKey !== key) {
    overviewKey = key;
    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i],
        x = b.start * ratio;
      if (hasStop(i)) mini.line(x, 0, x, mini.h, theme("breakpoint"), 2);
      if (b.center != null) mini.line(x, 3, x, mini.h / 2, colors[0]);
      if (b.count) mini.line(x, mini.h / 2, x, mini.h - 3, colors[4]);
    }
    overview.width = mini.c.canvas.width;
    overview.height = mini.c.canvas.height;
    overview.getContext("2d").drawImage(mini.c.canvas, 0, 0);
  } else mini.c.drawImage(overview, 0, 0, mini.w, mini.h);
  const [x0, x1] = overviewEdges(mini.w);
  mini.c.fillStyle = accent;
  mini.c.globalAlpha = 0.25;
  mini.c.fillRect(x0, 0, x1 - x0, mini.h);
  mini.c.globalAlpha = 1;
  mini.c.strokeStyle = accent;
  mini.c.strokeRect(x0, 0.5, x1 - x0, mini.h - 1);
  mini.line(time * ratio, 0, time * ratio, mini.h, fg, 2);
  for (const point of marks)
    mini.line(point.ms * ratio, 0, point.ms * ratio, mini.h, accent, 2);
  for (const edge of [x0, x1]) {
    const x = clamp(edge, 2, mini.w - 2);
    mini.line(x, 1, x, mini.h - 1, accent, 4);
    mini.line(x, 7, x, mini.h - 7, theme("plot"));
  }
}

function trajectory() {
  const plot = canvas("trajectory");
  if (!plot) return;
  const { c, w, h, line, text } = plot;
  if (!data.points.length) {
    $("sample").textContent = "";
    text("No ADC trajectory", w / 2, h / 2, theme("text"), "center");
    return;
  }
  const [a, b] = [
    [0, 1],
    [0, 2],
    [1, 2],
  ][$("plane").selectedIndex];
  const block = blocks[selected],
    end = block.first + block.count;
  const key = [w, h, devicePixelRatio, a, b, theme("y")].join();
  if (background !== key) {
    background = key;
    let max = 1;
    for (const p of data.points)
      max = Math.max(max, Math.abs(p[a]), Math.abs(p[b]));
    const scale = (Math.min(w, h) - 32) / 2 / max;
    line(14, h / 2, w - 14, h / 2, theme("grid"));
    line(w / 2, 9, w / 2, h - 9, theme("grid"));
    text("k" + "xyz"[a], w - 24, h / 2 - 10);
    text("k" + "xyz"[b], w / 2 + 6, 10);
    text("±" + max.toFixed(1) + " m⁻¹", 10, h - 13);
    c.fillStyle = theme("y");
    c.globalAlpha = 0.53;
    projected = data.points.map((p) => {
      const x = w / 2 + p[a] * scale,
        y = h / 2 - p[b] * scale;
      c.fillRect(x - 0.65, y - 0.65, 1.3, 1.3);
      return [x, y];
    });
    c.globalAlpha = 1;

    cloud.width = c.canvas.width;
    cloud.height = c.canvas.height;
    cloud.getContext("2d").drawImage(c.canvas, 0, 0);
  } else c.drawImage(cloud, 0, 0, w, h);
  if (block.count) {
    c.fillStyle = colors[4];
    for (let i = block.first; i < end; i++) {
      const [x, y] = projected[i];
      c.fillRect(x - 1, y - 1, 2, 2);
    }
    const i = clamp(upper(data.adc, time) - 1, block.first, end - 1);
    const [x, y] = projected[i];
    c.beginPath();
    c.arc(x, y, 4, 0, Math.PI * 2);
    c.fill();
    $("sample").textContent = "i = " + (i - block.first);
    $("sample").title = "Zero-based index · " + block.count + " samples";
  } else $("sample").textContent = "";
}
function sampleAt(samples, at = time, before = beforeRF, tissue = settings) {
  // The trace stores two samples at each pulse center. Read the actual
  // left limit, not the preceding uniform-grid sample.
  let idx = Math.max(0, upper(samples, at + 1e-8, (p) => p[0]) - 1);
  if (before && idx > 0 && samples[idx - 1][0] === samples[idx][0]) idx--;
  const [t, x, y, z] = samples[idx],
    dt = at - t;
  if (dt <= 1e-8) return samples[idx];
  // Every block boundary and RF center is in the trace. Between samples
  // integrate the local linear ramps; interpolating Mxy would alias fast spins.
  const b = blocks[blockAt(at)];
  let cycles = (dt * tissue.offset) / 1000;
  for (const [j, key] of ["Gx", "Gy", "Gz"].entries()) {
    const wave = b.waves[key];
    if (!wave || !tissue.xyz[j]) continue;
    let area = 0;
    for (
      let i = Math.max(
        1,
        upper(wave, t - b.start, (p) => p[0]),
      );
      i < wave.length;
      i++
    ) {
      const [a, u] = wave[i - 1],
        [end, v] = wave[i];
      if (a >= at - b.start) break;
      const lo = Math.max(t - b.start, a),
        hi = Math.min(at - b.start, end);
      if (hi > lo)
        area += (hi - lo) * (u + ((v - u) * ((lo + hi) / 2 - a)) / (end - a));
    }
    cycles += area * data.system.gamma_hz_t * tissue.xyz[j] * 1e-9;
  }
  const phi = 2 * Math.PI * cycles,
    c = Math.cos(phi),
    s = Math.sin(phi),
    r = Math.exp(-dt / tissue.t2);
  return [
    at,
    r * (x * c - y * s),
    r * (x * s + y * c),
    1 + (z - 1) * Math.exp(-dt / tissue.t1),
  ];
}
function spin() {
  const plot = canvas("vector");
  if (!plot || !trace) return;
  const { c, w, h, line, text } = plot;
  const sample = sampleAt(trace);
  $("spin").title =
    "Sample at " + sample[0].toFixed(5) + " ms · Center-referenced RF";
  const [, x, y, z] = sample,
    r = Math.max(1, Math.min(w, h) * 0.38),
    cx = w / 2,
    cy = h / 2;
  const project = (x, y, z) => [
    cx + r * (-0.5 * x + Math.sqrt(0.75) * y),
    cy +
      r *
        (0.38 * (Math.sqrt(0.75) * x + 0.5 * y) - Math.sqrt(1 - 0.38 ** 2) * z),
  ];
  const grid = theme("grid");
  c.strokeStyle = grid;
  c.beginPath();
  c.arc(cx, cy, r, 0, Math.PI * 2);
  c.stroke();
  c.beginPath();
  c.ellipse(cx, cy, r, 0.38 * r, 0, 0, Math.PI * 2);
  c.stroke();
  for (let i = 0; i < 3; i++) {
    const axis = [0, 0, 0];
    axis[i] = 1;
    line(...project(...axis.map((v) => -v)), ...project(...axis), grid);
    text(
      "xyz"[i],
      ...project(...axis.map((v) => v * 1.14)),
      theme("text"),
      "center",
    );
  }
  const end = project(x, y, z),
    base = project(x, y, 0);
  line(cx, cy, ...base, theme("spin"), 2);
  c.setLineDash([3, 3]);
  line(...base, ...end, theme("mz"));
  c.setLineDash([]);
  line(cx, cy, ...end, theme("y"), 2.5);
  c.fillStyle = theme("y");
  c.beginPath();
  c.arc(...end, 4, 0, Math.PI * 2);
  c.fill();
  const values = [
    x,
    y,
    z,
    Math.hypot(x, y),
    (Math.atan2(y, x) * 180) / Math.PI,
  ];
  $("values").replaceChildren(
    ...["Mx", "My", "Mz", "|Mxy|", "φ"].map((key, i) => {
      const row = document.createElement("div"),
        value = document.createElement("span");
      value.textContent =
        i === 4
          ? values[3] < 1e-6
            ? "—"
            : values[i].toFixed(1) + "°"
          : values[i].toFixed(3);
      row.append(key, value);
      return row;
    }),
  );
}
// A layer is the last RF snapshot, not an interpolation at the cursor.
const inspector = $("inspector");
let rfBlocks = [],
  stateLayer,
  stateTimer,
  stateVersion = 0;
function layerAt(t, before = false) {
  return upper(
    rfBlocks,
    t + (before ? -1 : 1) * 1e-8,
    (i) => blocks[i].start + blocks[i].center,
  );
}
function inspectorMode(mode) {
  inspector.value = mode;
  $("spin").hidden = mode === "states";
  $("states").hidden = mode !== "states";
  draw();
}
inspector.onchange = () => inspectorMode(inspector.value);

function updateStates() {
  const layer = layerAt(time, beforeRF);
  if (stateLayer === layer || stale || !trace) return;
  stateLayer = layer;
  const version = ++stateVersion;
  clearTimeout(stateTimer);
  $("states").textContent = "Loading RF layer " + layer + "…";
  stateTimer = setTimeout(
    () => send("states", { layer, settings, version }),
    60,
  );
}
function renderStates(result) {
  const { layer, states, pruning } = result;
  const pane = $("states");
  const heading = document.createElement("div");
  heading.textContent =
    (layer ? "After RF · block " + rfBlocks[layer - 1] : "Equilibrium") +
    "  ·  " +
    states.length +
    " retained  ·  " +
    states.filter((s) => s.measured).length +
    " measured";
  heading.title =
    "Reference voxel · 64 × 64 × 1 · state cap " +
    pruning.max_state_count +
    " · minimum emitted fraction " +
    pruning.min_emitted_signal;
  pane.replaceChildren(heading);
  for (const row of states) {
    const details = document.createElement("details"),
      summary = document.createElement("summary");
    if (row.measured) summary.className = "ADC";
    summary.title = row.measured
      ? "Measured transverse state"
      : "Retained state";
    const bar = document.createElement("meter");
    bar.value = Math.min(1, row.magnitude);
    summary.append(
      row.kind + row.id,
      bar,
      row.magnitude.toFixed(4) + "   " + row.phase_deg.toFixed(1) + "°",
    );
    const info = document.createElement("div");
    info.textContent =
      "k (" +
      row.k_xyz_per_m.map((x) => +x.toFixed(2)).join(", ") +
      ") /m · τ " +
      +row.tau_ms.toFixed(3) +
      " ms";
    if (row.parents.length) info.append(document.createElement("br"), "From ");
    for (const edge of row.parents) {
      const button = document.createElement("button");
      button.textContent = edge.id + " " + edge.relation;
      button.title = "Inspect parent state in the preceding layer";
      button.onclick = () => {
        parentId = edge.id;
        const i = rfBlocks[layer - 1];
        select(blocks[i].start + blocks[i].center, i, true);
      };
      info.append(button);
    }
    details.append(summary, info);
    pane.append(details);
    if (row.id === parentId) {
      details.open = true;
      details.scrollIntoView({ block: "nearest" });
    }
  }
  parentId = null;
}
let parentId;
function draw() {
  if (!blocks || selected < 0 || $("timeline").hidden) return;
  colors = ["rf", "x", "y", "z", "adc"].map(theme);
  timeline();
  trajectory();
  if (inspector.value === "states") updateStates();
  else spin();
}
function select(t, i = blockAt(t), before = false) {
  hover = rulerHover = null;
  beforeRF = before;
  $("side").hidden = blocks[i].center == null;
  $("side").textContent = before ? "Before RF" : "After RF";
  time = clamp(t, 0, data.duration);
  if (
    !before &&
    blocks[i].center != null &&
    time < blocks[i].start + blocks[i].center
  ) {
    $("side").textContent = "Before RF";
  }
  left = clamp(
    time < left || time > left + span ? time - 0.25 * span : left,
    0,
    data.duration - span,
  );
  const b = blocks[i];
  if (selected !== i) {
    selected = i;
    send("select", { index: i, reveal: !playing });
    $("block").value = i;
    $("duration").textContent = Number(b.duration.toFixed(5)) + " ms";
    const events = $("events");
    events.replaceChildren();
    for (const key of lanes) {
      if (
        key === "ADC"
          ? !b.count
          : !b.waves[key] && !(key === "RF" && b.center != null)
      )
        continue;
      const label = document.createElement("span");
      label.textContent =
        key === "ADC" ? b.count + " ADC" : key === "RF" ? b.use || key : key;
      label.className = key;
      events.append(label);
    }
    if (!events.childElementCount) events.textContent = "Delay";
    $("labels").textContent = b.labels.join(" ");
    $("source").hidden = !b.sites.length;
    $("library").hidden = b.sites.length < 2;
    if (b.sites.length)
      $("source").textContent =
        b.sites[0][0].split(/[\\/]/).at(-1) + ":" + (b.sites[0][1] + 1);
    $("back").disabled = i === 0;
    $("next").disabled = i === blocks.length - 1;
  }
  $("stopLabel").textContent = sourceStops.has(i)
    ? "Python breakpoint"
    : hasStop(i)
      ? "Remove breakpoint"
      : "Add breakpoint";
  $("stop").title = sourceStops.has(i)
    ? "Python breakpoint · edit in the gutter"
    : "Toggle block breakpoint (B)";
  $("time").textContent = time.toFixed(3) + " ms";
  draw();
}
function playbackButton() {
  const title = playing ? "Pause" : "Play";
  $("play").setAttribute("aria-label", title);
  $("play").title = title + " (Space)";
  $("play").setAttribute("aria-pressed", playing);
}
function pause() {
  playing = false;
  cancelAnimationFrame(frame);
  playbackButton();
}
function jump(i) {
  pause();
  i = clamp(i, 0, blocks.length - 1);
  const b = blocks[i];
  if (b.start + b.duration > left + span || b.start < left)
    left = clamp(b.start - span * 0.25, 0, data.duration - span);
  select(
    b.count
      ? data.adc[b.first + Math.floor(b.count / 2)]
      : b.start + (b.center ?? b.duration / 2),
    i,
  );
}
function advance(test, direction) {
  for (let j = 1; j <= blocks.length; j++) {
    const i = (selected + direction * j + blocks.length) % blocks.length;
    if (test(blocks[i])) return jump(i);
  }
}
function tick(now) {
  if (!playing) return;
  const t =
    time +
    (Math.min(now - previous, 80) * span * Number($("speed").value)) / 6000;
  previous = now;
  for (let i = selected + 1; i <= blockAt(t); i++) {
    if (hasStop(i)) {
      pause();
      select(blocks[i].start, i);
      return;
    }
  }
  if (t > left + span * 0.85)
    left = Math.min(t - span * 0.85, data.duration - span);
  select(t);
  if (time >= data.duration) pause();
  else frame = requestAnimationFrame(tick);
}
$("play").onclick = () => {
  if (playing) return pause();
  if (time >= data.duration) select(0);
  playing = true;
  previous = performance.now();
  hover = null;
  playbackButton();
  frame = requestAnimationFrame(tick);
};
$("back").onclick = () => jump(selected - 1);
$("next").onclick = () => jump(selected + 1);
$("block").onchange = (e) => {
  const value = e.target.valueAsNumber;
  if (Number.isFinite(value)) jump(Math.round(value));
  e.target.value = selected;
};
$("rf").onclick = (e) => advance((b) => b.center != null, e.shiftKey ? -1 : 1);
$("adc").onclick = (e) => advance((b) => b.count, e.shiftKey ? -1 : 1);
function toggle(i) {
  overviewKey = null;
  if (sourceStops.has(i))
    return message("Remove this breakpoint in the editor gutter.");
  if (stops.has(i)) stops.delete(i);
  else stops.add(i);
  select(time, selected, beforeRF);
}
$("actions").onclick = (e) => {
  if (e.target.closest("button") && $("actions").matches(":popover-open"))
    $("actions").hidePopover();
};
$("speed").onchange = () => $("actions").hidePopover();
$("stop").onclick = () => toggle(selected);
$("side").onclick = () => {
  pause();
  const b = blocks[selected];
  const center = b.start + b.center;
  select(center, selected, time >= center && !beforeRF);
};
$("source").onclick = () => send("source", { site: 0 });
$("library").onclick = () => send("source", { site: 1 });
$("plane").onchange = trajectory;
function zoom(factor, anchor = time) {
  hover = null;
  const next = clamp(span * factor, data.duration / 100000, data.duration);
  left = clamp(
    anchor - ((anchor - left) * next) / span,
    0,
    data.duration - next,
  );
  span = next;
  draw();
}
$("out").onclick = () => zoom(2);
$("in").onclick = () => zoom(0.5);
$("fit").onclick = () => zoom(Infinity);
const cursor = (e) =>
  left + (span * (e.offsetX - gutter)) / ($("wave").clientWidth - gutter);
$("wave").onwheel = (e) => {
  e.preventDefault();
  hover = null;
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
    left = clamp(
      left + ((e.deltaX || e.deltaY) * span) / 600,
      0,
      data.duration - span,
    );
    draw();
  } else zoom(e.deltaY > 0 ? 1.3 : 1 / 1.3, cursor(e));
};
// Keep the opposite edge fixed during resize. Dragging inside the window
// preserves the grab offset, while a click outside centers it there.
const strip = $("overview");
let dragWindow;
// Keep a usable pan target even when the true window is subpixel.
function overviewEdges(width) {
  const scale = width / data.duration,
    size = Math.max(18, span * scale);
  const x = clamp((left + span / 2) * scale - size / 2, 0, width - size);
  return [x, x + size];
}
function edgeAt(x) {
  const [a, b] = overviewEdges(strip.clientWidth);
  if (x >= a - 6 && x <= a + 4) return "left";
  if (x <= b + 6 && x >= b - 4) return "right";
  return null;
}
strip.onpointerdown = (e) => {
  if (!blocks || e.button !== 0 || !e.isPrimary) return;
  pause();
  const edge = edgeAt(e.offsetX);
  const t = (e.offsetX * data.duration) / strip.clientWidth;
  const [a, b] = overviewEdges(strip.clientWidth);
  if (!edge && (e.offsetX < a || e.offsetX > b))
    left = clamp(t - span / 2, 0, data.duration - span);
  dragWindow = { edge, x: e.offsetX, start: left, end: left + span };
  strip.setPointerCapture(e.pointerId);
  strip.style.cursor = edge ? "ew-resize" : "grabbing";
  timeline();
};
strip.onpointermove = (e) => {
  if (!blocks || !e.isPrimary) return;
  if (!dragWindow) {
    strip.style.cursor = edgeAt(e.offsetX) ? "ew-resize" : "grab";
    return;
  }
  const { edge, x, start, end } = dragWindow;
  const delta = ((e.offsetX - x) * data.duration) / strip.clientWidth;
  const min = data.duration / 100000;
  if (edge === "left") {
    left = clamp(start + delta, 0, end - min);
    span = end - left;
  } else if (edge === "right") {
    span = clamp(end + delta, start + min, data.duration) - start;
  } else left = clamp(start + delta, 0, data.duration - span);
  timeline();
};
strip.onlostpointercapture = () => {
  dragWindow = null;
  strip.style.cursor = "";
};

const wave = $("wave");
function scrub(e) {
  if (dragging >= 0) {
    marks[dragging] = snap(cursor(e), e.altKey);
    mark(marks);
  } else select(clamp(cursor(e), 0, data.duration));
}
wave.onpointerdown = (e) => {
  if (!blocks || e.button !== 0 || e.offsetX < gutter) return;
  pause();
  hover = rulerHover = null;
  const t = cursor(e);
  if (e.shiftKey) {
    marks = [snap(t, e.altKey)];
    dragging = 1;
  } else if (marks.length === 1) dragging = 1;
  else
    dragging = marks.findIndex(
      (p) => (Math.abs(p.ms - t) * (wave.clientWidth - gutter)) / span < 6,
    );
  if (dragging < 0 && e.offsetY < 21) return toggle(blockAt(t));
  wave.setPointerCapture(e.pointerId);
  scrub(e);
};
wave.onlostpointercapture = () => {
  if (dragging < 0) return;
  dragging = -1;
  mark(marks);
};
wave.onpointermove = (e) => {
  if (!blocks || playing) return;
  if (wave.hasPointerCapture(e.pointerId)) return scrub(e);
  rulerHover =
    e.offsetX >= gutter && e.offsetY < 21 ? blockAt(cursor(e)) : null;
  wave.style.cursor = rulerHover == null ? "" : "pointer";
  hoverY = e.offsetY;
  hover =
    e.offsetX >= gutter && hoverY >= 22 && hoverY < wave.clientHeight - 24
      ? cursor(e)
      : null;
  timeline();
};
wave.onpointerleave = () => {
  rulerHover = null;
  wave.style.cursor = "";
  hover = null;
  timeline();
};
$("trajectory").onclick = (e) => {
  let best = 12 ** 2,
    index;
  projected.forEach(([x, y], i) => {
    const d = (e.offsetX - x) ** 2 + (e.offsetY - y) ** 2;
    if (d < best) {
      best = d;
      index = i;
    }
  });
  if (index != null) {
    pause();
    select(data.adc[index]);
  }
};
window.onkeydown = (e) => {
  if (e.key === "Escape" && $("actions").matches(":popover-open")) return;
  if (e.key === "Escape" && !form.hidden) {
    edit(false);
    $("edit").focus();
    return;
  }
  if (
    e.target.role === "tab" &&
    ["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)
  ) {
    e.preventDefault();
    const recon =
      e.key === "End" || (e.key !== "Home" && e.target.id === "sequence");
    page(recon);
    $(recon ? "images" : "sequence").focus();
    return;
  }
  if (
    e.defaultPrevented ||
    (e.key === " " && e.target.matches("button:focus-visible"))
  )
    return;

  if (
    !blocks ||
    $("timeline").hidden ||
    !form.hidden ||
    e.target.matches("input,select") ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey
  )
    return;
  const key = {
    " ": "play",
    arrowright: "next",
    arrowleft: "back",
    a: "adc",
    r: "rf",
    b: "stop",
    f: "fit",
    m: "ruler",
    escape: "clear",
    "+": "in",
    "=": "in",
    "-": "out",
  }[e.key.toLowerCase()];
  if (key) {
    e.preventDefault();
    $(key).dispatchEvent(new MouseEvent("click", { shiftKey: e.shiftKey }));
  }
};
function message(str) {
  $("alert").hidden = !str;
  $("notice").textContent = str;
}
$("dismiss").onclick = () => message("");
$("rerun").onclick = () => send("rerun");
let issue = -1;
$("check").onclick = () => {
  const err = data.issues[++issue % data.issues.length];
  if (err) {
    page(false);
    message(
      (issue % data.issues.length) +
        1 +
        " / " +
        data.issues.length +
        " · " +
        err.message,
    );
    if (err.block >= 0) jump(err.block);
  }
};
function page(recon) {
  pause();
  hover = rulerHover = null;
  if ($("timeline").hidden !== recon) annotate("", "");
  $("transport").hidden = $("timeline").hidden = recon;
  $("solver").hidden = $("recon").hidden = !recon;
  if (recon) send("refreshMethods");
  for (const tab of [$("sequence"), $("images")]) {
    const active = (tab.id === "images") === recon;
    tab.setAttribute("aria-selected", active);
    tab.tabIndex = active ? 0 : -1;
  }
  draw();
}
$("sequence").onclick = () => page(false);
$("images").onclick = () => page(true);
// The solver registry describes only the parameters that apply to simulated data.
const method = $("method");
let options = {};
const simulation = $("simulation");
let started, replayImage, resultImage, acquired, running;
function simulations() {
  const items = { ...data.simulations };
  for (const name of data.savedSimulations ?? []) items[name] = name;
  return items;
}
function listSimulations(preferred = simulation.value) {
  simulation.replaceChildren(
    ...Object.entries(simulations()).map(
      ([key, title]) => new Option(title, key),
    ),
  );
  simulation.value = Object.hasOwn(simulations(), preferred)
    ? preferred
    : "geometric";
}
function blocked() {
  if (stale) return "Replay the edited sequence before simulating.";
  if (data.issues.length) return "Resolve sequence issues before simulating.";
  if (!data.adc.length) return "Simulation requires ADC samples.";
  return "";
}
function simulationControls() {
  const cached = acquired === simulation.value;
  const reason = blocked();
  for (const field of [
    simulation,
    method,
    $("editMethod"),
    $("editSimulation"),
    $("slice"),
  ])
    field.disabled = !!running;
  $("simulate").disabled = !running && !!reason;
  $("simulate").textContent = running
    ? "Cancel"
    : cached
      ? "Reconstruct"
      : "Simulate";
  $("simulate").title = running
    ? "Stop the Python worker"
    : reason ||
      (cached ? "Reconstruct cached k-space" : "Simulate and reconstruct");
  $("recon").setAttribute("aria-busy", String(!!running));
  const status = $("status");
  if (running) {
    status.textContent =
      running.simulation === acquired
        ? "Reconstructing…"
        : "Simulating and reconstructing…";
  } else {
    status.textContent =
      reason ||
      (method.value === "snraware"
        ? "SNRAware downloads weights on first use."
        : simulation.value === "brainweb" && !cached
          ? "Need data? Run MR1: Download BrainWeb Subject."
          : resultImage
            ? ""
            : "2D preview · Select a simulation and click Simulate.");
  }
}
simulation.onchange = simulationControls;
$("editSimulation").onclick = () =>
  send("editMethod", { simulation: simulation.value });
function catalog() {
  const entries = { ...data.methods };
  for (const name of data.saved)
    entries[name] = { name, fields: {}, custom: true };
  return entries;
}
function methods(preferred) {
  const entries = catalog();
  method.replaceChildren();
  for (const [id, item] of Object.entries(entries))
    method.add(new Option(item.name, id));
  method.value = Object.hasOwn(entries, preferred)
    ? preferred
    : "direct_reconstruction";
  configure(preferred === method.value ? options : {});
}
function configure(values = {}) {
  options = values;
  const entry = catalog()[method.value];
  method.title = entry.name;
  $("editMethod").title = entry.custom
    ? "Open " + method.value
    : "Copy the built-in Python function with its default parameters";
  simulationControls();
}
method.onchange = () => configure();
$("editMethod").onclick = () => {
  send("editMethod", { method: method.value, options });
};
// The displayed result owns its settings even if the next solver has been selected.
function frameInfo(result, frame, includeImage = false) {
  const { frames, peaks } = result;
  if (!frames[frame])
    throw Error("Choose a frame from 0 to " + (frames.length - 1) + ".");
  return {
    simulation: result.simulation,
    method: result.method,
    options: result.options,
    cached: result.cached,
    frames: frames.length,
    frame,
    frame_labels: result.frame_labels,
    peak: peaks[frame],
    shape: result.shape,
    device: result.device,
    image: includeImage ? frames[frame] : undefined,
  };
}
function showFrame(frame) {
  $("slice").selectedIndex = frame;
  $("image").src = "data:image/png;base64," + resultImage.frames[frame];
  $("image").title =
    "Peak magnitude: " + resultImage.peaks[frame].toPrecision(5);
}
$("slice").onchange = () => showFrame($("slice").selectedIndex);
$("simulate").onclick = () => {
  if (running) return send("cancelSimulation");
  simulate(undefined, {
    method: method.value,
    options,
    simulation: simulation.value,
  });
};
function simulate(id, config) {
  message("");
  started = performance.now();
  running = config;
  simulationControls();
  send("simulate", { id, ...config });
}
function edit(visible) {
  if (visible) {
    const {
      xyz: [x, y, z],
      offset,
      t1,
      t2,
    } = settings;
    for (const [name, v] of Object.entries({ x, y, z, offset, t1, t2 }))
      form.elements[name].value = v;
  }
  $("edit").setAttribute("aria-expanded", visible);
  if (!visible && !form.hidden) $("edit").focus();
  form.hidden = !visible;
  if (visible) form.elements.x.focus();
  else spin();
}
$("edit").onclick = () => {
  if (!$("edit").hasAttribute("aria-disabled")) edit(form.hidden);
};
$("cancel").onclick = () => edit(false);
function probe(id) {
  stateLayer = null;
  stateVersion++;
  clearTimeout(stateTimer);
  $("edit").setAttribute("aria-disabled", "true");
  trace = null;
  $("states").textContent = $("values").textContent = "Computing…";
  if (!stale) message("");
  draw();
  send("probe", { settings, id });
}
form.onsubmit = (e) => {
  e.preventDefault();
  const value = (name) => Number(form.elements[name].value);
  settings = {
    xyz: ["x", "y", "z"].map(value),
    offset: value("offset"),
    t1: value("t1"),
    t2: value("t2"),
  };
  edit(false);
  probe();
};
// The displayed playhead is authoritative, including manual scrubs and RF side.
function state() {
  const b = blocks[selected];
  const sample = b.count
    ? clamp(upper(data.adc, time) - 1 - b.first, 0, b.count - 1)
    : null;
  return {
    adc_sample: sample,
    k_xyz_per_m:
      sample == null ? null : (data.points[b.first + sample] ?? null),
    labels: b.labels,
    source: b.sites.map(([file, line]) => ({ file, line: line + 1 })),
    block: selected,
    time_ms: time,
    before_rf: beforeRF || (b.center != null && time < b.start + b.center),
    range_ms: [left, left + span],
    markers: marks,
    plane: ["xy", "xz", "yz"][$("plane").selectedIndex],
    note: $("note").textContent,
    reconstruction_method: method.value,
    simulation: simulation.value,
    reconstruction: !resultImage
      ? null
      : frameInfo(resultImage, $("slice").selectedIndex),
    view: $("timeline").hidden ? "reconstruction" : "sequence",
    stale,
    snapshot: !!data.snapshot,
    duration_ms: data.duration,
    blocks: blocks.length,
    adc_samples: data.adc.length,
    issues: data.issues.slice(0, 20),
    issue_count: data.issues.length,
    system: data.system,
    settings,
    inspector: inspector.value,
    rf_layer: layerAt(time, beforeRF),
    spin: trace ? spinResult(sampleAt(trace)) : null,
  };
}
function spinResult([sample_ms, mx, my, mz]) {
  return { sample_ms, mx, my, mz };
}
function annotate(anchor, note) {
  $("annotation").hidden = !note;
  $("anchor").textContent = anchor;
  $("note").textContent = note;
}
$("unpin").onclick = () => annotate("", "");
function focusView({ view, block, sample, context, plane, note }) {
  if (
    sample != null &&
    (!Number.isInteger(sample) ||
      sample < 0 ||
      !(sample < blocks[block]?.count))
  )
    throw Error("Choose an ADC block and a sample within its readout.");
  const recon = view === "reconstruction";
  hover = null;
  page(recon);
  annotate(
    recon ? "Reconstruction" : block == null ? "Sequence" : "Block " + block,
    note,
  );
  if (recon) return;
  if (plane) $("plane").selectedIndex = ["xy", "xz", "yz"].indexOf(plane);
  if (block != null) {
    const previous = selected;
    const first = blocks[Math.max(0, block - context)];
    const last = blocks[Math.min(blocks.length - 1, block + context)];
    const width = Math.max(
      data.duration / 100000,
      last.start + last.duration - first.start,
    );
    span = Math.min(data.duration, width * 1.1);
    left = clamp(first.start - width * 0.05, 0, data.duration - span);
    if (sample != null) select(data.adc[blocks[block].first + sample], block);
    else jump(block);
    if (previous === block) send("select", { index: block, reveal: true });
  }
  draw();
}
let computation;
function agent({ id, action, args }) {
  try {
    if (!blocks) throw Error("No sequence loaded.");
    if (action === "simulations")
      return send("reply", { id, result: { simulations: simulations() } });
    if (action === "methods")
      return send("reply", {
        id,
        result: { methods: catalog() },
      });
    if (stale && action !== "state")
      throw Error("Source changed or worker stopped. Play again.");
    if (
      ["probe", "measure", "states", "simulate"].includes(action) &&
      (running || computation || $("edit").hasAttribute("aria-disabled"))
    )
      throw Error("Player busy. Try again shortly.");
    const { block, time: at, before, start, end, show } = args;
    if (block != null && (!Number.isInteger(block) || !blocks[block]))
      throw Error("Block out of range.");
    switch (action) {
      case "state":
        break;
      case "focus":
        focusView(args);
        break;
      case "seek":
        if (
          (block == null) === (at == null) ||
          (at != null && !(at >= 0 && at <= data.duration))
        )
          throw Error("Choose one block or time in the sequence.");
        if (before && blocks[block]?.center == null)
          throw Error("Choose an RF block for before_rf.");
        page(false);
        if (block == null) select(at);
        else if (before)
          select(blocks[block].start + blocks[block].center, block, true);
        else jump(block);
        break;
      case "states": {
        if (!rfBlocks.length) throw Error("The sequence has no RF pulses.");
        const layer =
          block == null ? layerAt(time, beforeRF) : upper(rfBlocks, block);
        if (show) {
          page(false);
          if (block != null) jump(block);
          clearTimeout(stateTimer);
          stateLayer = layer;
          stateVersion++;
          inspectorMode("states");
        }
        send("states", {
          id,
          layer,
          settings,
          version: show ? stateVersion : null,
        });
        return;
      }
      case "measure": {
        const { show, ...interval } = args;
        send("measure", { id, show, interval });
        return;
      }
      case "zoom":
        if (!(
          start >= 0 &&
          end - start >= data.duration / 100000 &&
          end <= data.duration + 1e-8
        ))
          throw Error("Invalid zoom range.");
        page(false);
        left = start;
        span = end - start;
        draw();
        break;
      case "image": {
        if (!resultImage) throw Error("Reconstruct an image first.");
        const frame = args.frame ?? $("slice").selectedIndex;
        const result = frameInfo(resultImage, frame, true);
        if (show) {
          page(true);
          showFrame(frame);
        }
        return send("reply", {
          id,
          result,
        });
      }
      case "probe":
      case "simulate":
        if (action === "simulate" && blocked()) throw Error(blocked());
        if (action === "probe" && !form.hidden)
          throw Error("Finish editing probe settings first.");
        let config;
        if (action === "simulate") {
          const name = args.method ?? method.value;
          const entries = catalog();
          if (!Object.hasOwn(entries, name))
            throw Error("Unknown reconstruction. Use list_reconstructions.");
          const defaults = args.method == null ? options : {};
          const preset = args.simulation ?? simulation.value;
          if (!Object.hasOwn(simulations(), preset))
            throw Error("Unknown simulation. Use list_simulations.");
          config = {
            simulation: preset,
            method: name,
            options: { ...defaults, ...args.options },
          };
          if (
            Object.keys(config.options).some(
              (key) => !Object.hasOwn(entries[name].fields, key),
            )
          )
            throw Error("Unknown solver parameter.");
        }
        computation = {
          id,
          show,
          time,
          beforeRF,
          settings: args.settings,
          frame: args.frame,
          method: config?.method,
        };
        if (!show) send(action, { id, settings: args.settings, ...config });
        else if (action === "simulate") {
          page(true);
          simulate(id, config);
        } else {
          page(false);
          inspectorMode("spin");
          settings = args.settings;
          probe(id);
        }
        return;
      default:
        throw Error("Unknown player tool.");
    }
    send("reply", { id, result: state() });
  } catch (err) {
    send("reply", { id, error: err.message });
  }
}
window.onmessage = ({ data: m }) => {
  if (m.kind === "measure") {
    const r = m.result;
    if (m.id) {
      if (r && m.show) {
        page(false);
        mark([snap(r.from_ms, true), snap(r.to_ms, true)], r);
        if (r.interval_ms) fitMarks();
      }
      send("reply", { id: m.id, result: r, error: m.error });
    } else if (
      r &&
      Math.abs(marks[0]?.ms - r.from_ms) < 1e-8 &&
      Math.abs(marks[1]?.ms - r.to_ms) < 1e-8
    )
      displayMoments(r);
    return;
  }
  if (m.kind === "saved" && blocks) {
    data.savedSimulations = m.savedSimulations;
    listSimulations(m.selectSimulation ?? simulation.value);
    if (m.simulationChanged && acquired?.endsWith(".py")) acquired = null;
    simulationControls();
    if (m.select || JSON.stringify(data.saved) !== JSON.stringify(m.saved)) {
      data.saved = m.saved;
      methods(m.select ?? method.value);
      if (m.select) configure();
    }
    return;
  }
  if (m.kind === "simulate") {
    if (m.error) {
      const stage =
        m.stage === "simulation"
          ? "Simulation"
          : (catalog()[running?.method ?? computation?.method]?.name ??
            "Reconstruction");
      m.error = stage + " · " + m.error;
      if ("acquired" in m) acquired = m.acquired;
    } else acquired = m.simulation;
    simulationControls();
  }
  if (m.kind === "agent") return agent(m);
  if (m.id && m.id === computation?.id) {
    const job = computation;
    computation = null;
    try {
      if (m.error) throw Error(m.error);
      const result =
        m.kind === "probe"
          ? spinResult(sampleAt(m.trace, job.time, job.beforeRF, job.settings))
          : frameInfo(m, job.frame, true);
      m.frame = job.frame;
      send("reply", { id: m.id, result });
    } catch (error) {
      // A bad frame selection should not discard a successful reconstruction.
      send("reply", { id: m.id, error: error.message });
    }
    if (!job.show) return;
  }
  if (m.kind === "action" && blocks) {
    if ($("timeline").hidden) page(false);
    $(m.action).click();
  }
  if (m.kind === "breakpoints") {
    sourceStops = new Set(m.indices);
    overviewKey = null;
    if (blocks) select(time, selected, beforeRF);
  }
  if (m.kind === "states") {
    if (m.id) send("reply", { id: m.id, result: m.result, error: m.error });
    if (m.version === stateVersion) {
      if (m.error) $("states").textContent = m.error;
      else renderStates(m.result);
    }
    return;
  }
  if (m.kind === "restart") {
    clearTimeout(stateTimer);
    stateVersion++;
    stateLayer = null;
    pause();
    computation = null;
    $("clear").click();
    annotate("", "");
    if (blocks) resume = { selected, left, span, time, beforeRF };
    if (resultImage && !$("recon").hidden) {
      replayImage = {
        method: resultImage.method,
        simulation: resultImage.simulation,
        options: resultImage.options,
        frame: $("slice").selectedIndex,
      };
    }
    resultImage = null;
    if (!m.sameFile || $("recon").hidden) replayImage = null;
    if (!m.sameFile) resume = null;
    if (!m.sameFile) {
      inspector.value = "spin";
      simulation.replaceChildren();
      method.replaceChildren();
      options = {};
      stops.clear();
      form.reset();
      settings = { xyz: [0, 0, 0], offset: 0, t1: 1000, t2: 80 };
      page(false);
    }
    sourceStops.clear();
    issue = -1;
    stale = false;
    selected = -1;
    hover = null;
    blocks = null;
    trace = null;
    projected = [];
    $("sample").textContent = "";
    left = 0;
    message("");
    $("rerun").hidden = true;
    $("library").disabled = $("source").disabled = false;

    $("tiles").hidden = true;
    running = null;
    document.querySelector("main").hidden = true;
    $("loading").hidden = false;
    $("loading").setAttribute("aria-busy", "true");
    $("recon").removeAttribute("aria-busy");
    $("loading").textContent = "Building sequence…";
    send("ready");
    return;
  }
  if (m.kind === "error") {
    computation = null;
    $("recon").removeAttribute("aria-busy");
    running = null;
    if (!trace) $("values").textContent = "Unavailable";
    if (blocks) {
      pause();
      stale = true;
      $("rerun").hidden = !!m.snapshot;
      simulationControls();
      $("edit").setAttribute("aria-disabled", "true");
      message(m.error);
      return;
    }
    $("loading").hidden = false;
    document.querySelector("main").hidden = true;
    const log = document.createElement("button");
    log.className = "primary";
    log.textContent = "Show Python output";
    log.onclick = () => send("log");
    $("loading").removeAttribute("aria-busy");
    $("loading").replaceChildren(m.error, log);
    return;
  }
  if (m.kind === "stale") {
    annotate("", "");
    stale = true;
    $("rerun").hidden = false;
    pause();
    message("Source changed · Showing the previous run");
    $("source").disabled = $("library").disabled = true;
    if (blocks) simulationControls();
  }
  if (m.kind === "sequence") {
    data = m;
    acquired = null;
    resultImage = null;
    running = null;
    $("slice").hidden = true;
    listSimulations();

    blocks = m.blocks;
    rfBlocks = blocks.flatMap((b, i) => (b.center == null ? [] : [i]));
    inspector.options[1].disabled = !rfBlocks.length;
    if (!rfBlocks.length) inspector.value = "spin";
    $("spin").hidden = inspector.value === "states";
    $("states").hidden = inspector.value !== "states";
    background = null;
    overviewKey = null;
    for (const b of blocks) if (b.shape != null) b.waves.RF = m.shapes[b.shape];
    peak = lanes.slice(0, 4).map((k) => {
      let max = 0;
      for (const wave of k === "RF"
        ? m.shapes
        : blocks.map((b) => b.waves[k] || []))
        for (const [, v] of wave) max = Math.max(max, Math.abs(v));
      return max || 1;
    });
    $("loading").hidden = true;
    document.querySelector("main").hidden = false;
    $("block").max = blocks.length - 1;
    $("block").title = "Block index (0–" + $("block").max + ")";
    $("summary").textContent =
      data.duration.toFixed(2) + " ms · " + blocks.length + " blocks";
    $("passed").title = "Checks passed · " + $("summary").textContent;
    $("check").title = "Inspect issues · " + $("summary").textContent;
    $("snapshot").hidden = !m.snapshot;
    $("passed").hidden = !!m.issues.length;
    $("check").hidden = !m.issues.length;
    $("check").textContent =
      m.issues.length + (m.issues.length === 1 ? " issue" : " issues");
    methods(method.value || m.defaultMethod);
    $("adc").disabled = !m.adc.length;
    $("rf").disabled = !blocks.some((b) => b.center != null);
    const start = blocks.findIndex((b) => b.center != null);
    const read = blocks.findIndex((b, i) => i >= start && b.count);
    span = Math.min(
      data.duration,
      (blocks[Math.max(0, start) + 12]?.start ?? data.duration) -
        blocks[Math.max(0, start)].start || data.duration,
    );
    if (resume) {
      span = Math.min(resume.span, data.duration);
      left = clamp(resume.left, 0, data.duration - span);
      for (const i of stops) if (i >= blocks.length) stops.delete(i);
      if (
        resume.selected < blocks.length &&
        resume.time >= blocks[resume.selected].start &&
        resume.time <
          blocks[resume.selected].start + blocks[resume.selected].duration
      )
        select(resume.time, resume.selected, resume.beforeRF);
      else jump(resume.selected);
    } else jump(read >= 0 ? read : Math.max(0, start));
    edit(false);
    probe("loaded");
    if (
      m.agentPlay ||
      (replayImage && !Object.hasOwn(catalog(), replayImage.method))
    )
      replayImage = null;
    if (
      replayImage &&
      !blocked() &&
      !$("recon").hidden &&
      Object.hasOwn(simulations(), replayImage.simulation)
    ) {
      const { method, options, simulation } = replayImage;
      simulate(undefined, { method, options, simulation });
    }
  }
  if (m.kind === "probe") {
    $("edit").removeAttribute("aria-disabled");
    $("position").textContent =
      settings.xyz.join(", ") + " mm · " + settings.offset + " Hz";
    if (m.error) {
      $("states").textContent = $("values").textContent = "Unavailable";
      message(m.error);
    } else {
      trace = m.trace;
      hasNegativeMz = trace.some((p) => p[3] < -1e-5);
      draw();
    }
    if (m.id === "loaded") send("reply", { id: m.id, result: state() });
  }
  if (m.kind === "simulate") {
    const frame = m.frame ?? replayImage?.frame ?? 0;
    replayImage = null;
    running = null;
    if (m.error) {
      simulationControls();
      message(m.error);
      return;
    }
    if (!stale) message("");
    simulation.value = m.simulation;
    $("reference").textContent =
      "Reference · " + (simulations()[m.simulation] ?? m.simulation);
    $("tiles").hidden = false;
    // A rejected agent request must not change the next manual run.
    method.value = m.method;
    resultImage = m;
    configure(m.options);
    $("slice").replaceChildren(
      ...m.frames.map(
        (_, i) => new Option(m.frame_labels[i] || "Frame " + (i + 1), i),
      ),
    );
    $("slice").hidden = m.frames.length === 1;
    showFrame(m.frames[frame] ? frame : 0);

    for (const name of ["kspace", "phantom"])
      $(name).src = "data:image/png;base64," + m[name];
    $("shape").textContent =
      [
        catalog()[m.method]?.name ?? m.method,
        ...Object.entries(m.options ?? {}).map(([k, v]) => k + "=" + v),
      ].join(" · ") +
      " · " +
      m.shape.join(" × ") +
      " · " +
      m.device +
      " · " +
      ((performance.now() - started) / 1000).toFixed(1) +
      " s";
    $("shape").title =
      $("shape").textContent + " · Magnitudes normalized per frame";
  }
  if (m.kind === "seek" && blocks && !$("timeline").hidden) jump(m.index);
};
// Store ratios so the split survives editor resizing. Each sash is also
// operable with the arrow keys, Home/End and a double click to reset.
function sash(id, horizontal) {
  const grip = $(id),
    panes = grip.parentElement;
  const first = horizontal ? $("wave") : panes.querySelector("article");
  const second = horizontal ? panes : first.nextElementSibling;
  const axis = horizontal ? "clientY" : "clientX";
  const length = horizontal ? "offsetHeight" : "offsetWidth";
  // Use measured sizes, including any minimum the grid has enforced.
  function bounds() {
    const total = first[length] + second[length];
    if (!total || !grip.offsetWidth) return;
    const min = horizontal
      ? (100 * parseFloat(getComputedStyle(first).minHeight)) / total
      : 35;
    const max = horizontal
      ? 100 - (100 * parseFloat(getComputedStyle(second).minHeight)) / total
      : 60;
    const value = (100 * first[length]) / total;
    return { total, min, max, value };
  }
  const observer = new ResizeObserver(() => {
    const size = bounds();
    if (!size) return;
    for (const [attr, key] of [
      ["min", "min"],
      ["max", "max"],
      ["now", "value"],
    ])
      grip.setAttribute("aria-value" + attr, Math.round(size[key]));
  });
  observer.observe(first);
  observer.observe(second);
  function set(percent, size) {
    const value = clamp(percent, size.min, size.max);
    if (horizontal)
      $("timeline").style.setProperty("--upper", value / (100 - value) + "fr");
    else panes.style.setProperty("--share", value + "%");
  }
  grip.onpointerdown = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const start = e[axis],
      size = bounds();
    grip.setPointerCapture(e.pointerId);
    grip.classList.add("moving");
    grip.onpointermove = (event) =>
      set(size.value + (100 * (event[axis] - start)) / size.total, size);
  };
  grip.onlostpointercapture = () => {
    grip.onpointermove = null;
    grip.classList.remove("moving");
  };
  grip.ondblclick = () =>
    horizontal
      ? $("timeline").style.removeProperty("--upper")
      : panes.style.removeProperty("--share");
  grip.onkeydown = (e) => {
    const size = bounds();
    const next = {
      Home: size.min,
      End: size.max,
      [horizontal ? "ArrowDown" : "ArrowRight"]: size.value + 3,
      [horizontal ? "ArrowUp" : "ArrowLeft"]: size.value - 3,
    }[e.key];
    if (next != null) {
      e.preventDefault();
      set(next, size);
    }
  };
}
sash("split", true);
sash("columns", false);

// Delegate sizing to the grid. Invalidate raster caches when a theme changes
// even if VS Code keeps the same theme class (e.g. Dark+ to Dark Modern).
const resize = new ResizeObserver(draw);
for (const id of ["wave", "trajectory", "vector"]) resize.observe($(id));
const themes = new MutationObserver(() => {
  background = overviewKey = null;
  draw();
});
themes.observe(document.documentElement, {
  attributes: true,
  attributeFilter: ["style"],
});
themes.observe(document.body, {
  attributes: true,
  attributeFilter: ["class", "data-vscode-theme-id"],
});
send("ready");
