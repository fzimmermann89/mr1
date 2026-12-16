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
  c.font = "11px monospace";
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
function timeline() {
  if (!blocks) return;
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
  c.fillStyle = accent;
  c.globalAlpha = 0.12;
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
    if (hasStop(i)) {
      c.fillStyle = "#ef5350";
      c.beginPath();
      c.arc(x + 5, 9, 4, 0, 2 * Math.PI);
      c.fill();
    }
    if (x >= labelEnd - 1e-6 && b.duration * dx > String(i).length * 7 + 8) {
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
    c.lineWidth = 1.35;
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
  if (hover != null) {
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
  const at = hover ?? time,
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
          ? "#" + sample
          : "—"
        : value.toFixed(j === 0 ? 0 : 2) + (j === 0 ? " Hz" : " mT/m"),
      9,
      mid + 7,
    );
  }
  text("Mz", 9, 22 + 5.5 * height - 7, theme("mz"));
  text("|Mxy|", 9, 22 + 5.5 * height + 7, theme("spin"));
  const mini = canvas("overview");
  if (!mini) return;
  const ratio = mini.w / data.duration;
  const key = [mini.w, mini.h, devicePixelRatio, ...colors].join();
  if (overviewKey !== key) {
    overviewKey = key;
    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i],
        x = b.start * ratio;
      if (hasStop(i)) mini.line(x, 0, x, mini.h, "#ef5350", 2);
      if (b.center != null) mini.line(x, 3, x, mini.h / 2, colors[0]);
      if (b.count) mini.line(x, mini.h / 2, x, mini.h - 3, colors[4]);
    }
    overview.width = mini.c.canvas.width;
    overview.height = mini.c.canvas.height;
    overview.getContext("2d").drawImage(mini.c.canvas, 0, 0);
  } else mini.c.drawImage(overview, 0, 0, mini.w, mini.h);
  mini.c.fillStyle = accent;
  mini.c.globalAlpha = 0.25;
  mini.c.fillRect(left * ratio, 0, span * ratio, mini.h);
  mini.c.globalAlpha = 1;
  mini.c.strokeStyle = accent;
  mini.c.strokeRect(left * ratio, 0.5, span * ratio, mini.h - 1);
  mini.line(time * ratio, 0, time * ratio, mini.h, fg, 2);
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
    $("sample").textContent = i - block.first + 1 + " / " + block.count;
  } else $("sample").textContent = "";
}
function spin() {
  const plot = canvas("vector");
  if (!plot || !trace) return;
  const { c, w, h, line, text } = plot;
  // The trace stores two samples at each pulse center. Read the actual
  // left limit, not the preceding uniform-grid sample.
  let idx = Math.max(0, upper(trace, time + 1e-8, (p) => p[0]) - 1);
  if (beforeRF && idx > 0 && trace[idx - 1][0] === trace[idx][0]) idx--;
  $("spin").title =
    "Sample at " + trace[idx][0].toFixed(5) + " ms · Center-referenced RF";
  const [, x, y, z] = trace[idx],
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
  line(cx, cy, ...end, theme("adc"), 2.5);
  c.fillStyle = theme("adc");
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
function draw() {
  if (!blocks || selected < 0 || $("timeline").hidden) return;
  colors = ["rf", "x", "y", "z", "adc"].map(theme);
  timeline();
  trajectory();
  spin();
}
function select(t, i = blockAt(t), before = false) {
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
    $("events").textContent =
      ([
        b.use || (b.center != null ? "RF" : ""),
        ...Object.keys(b.waves).filter((k) => k !== "RF"),
        b.count ? b.count + " ADC" : "",
      ]
        .filter(Boolean)
        .join(" · ") || "Delay") +
      " · " +
      Number(b.duration.toFixed(5)) +
      " ms";
    $("labels").textContent = b.labels.join(" ");
    $("source").hidden = !b.sites.length;
    $("library").hidden = b.sites.length < 2;
    if (b.sites.length)
      $("source").textContent =
        b.sites[0][0].split(/[\\/]/).at(-1) + ":" + (b.sites[0][1] + 1) + " ↗";
    $("back").disabled = i === 0;
    $("next").disabled = i === blocks.length - 1;
  }
  $("stop").setAttribute("aria-pressed", hasStop(i));
  $("stop").title = sourceStops.has(i)
    ? "Python breakpoint · edit in the gutter"
    : "Toggle block breakpoint (B)";
  $("time").textContent = time.toFixed(3) + " ms";
  draw();
}
function pause() {
  playing = false;
  cancelAnimationFrame(frame);
  $("play").textContent = "▶";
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
  $("play").textContent = "Ⅱ";
  frame = requestAnimationFrame(tick);
};
$("back").onclick = () => jump(selected - 1);
$("next").onclick = () => jump(selected + 1);
$("block").onchange = (e) => jump(Math.round(Number(e.target.value)));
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
for (const el of [$("wave"), $("overview")]) {
  function scrub(e) {
    if (el === $("overview")) {
      left = clamp(
        (e.offsetX / el.clientWidth) * data.duration - span / 2,
        0,
        data.duration - span,
      );
      draw();
    } else select(clamp(cursor(e), 0, data.duration));
  }
  el.onpointerdown = (e) => {
    pause();
    hover = null;
    if (el === $("wave") && e.offsetX < gutter) return;
    if (el === $("wave") && e.offsetY < 21) return toggle(blockAt(cursor(e)));
    el.setPointerCapture(e.pointerId);
    scrub(e);
  };
  el.onpointermove = (e) => {
    if (el.hasPointerCapture(e.pointerId)) scrub(e);
    else if (el === $("wave") && !playing) {
      hover = e.offsetX >= gutter && e.offsetY > 21 ? cursor(e) : null;
      timeline();
    }
  };
}
$("wave").onpointerleave = () => {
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
  $("timeline").hidden = recon;
  $("recon").hidden = !recon;
  $("sequence").setAttribute("aria-pressed", !recon);
  $("images").setAttribute("aria-pressed", recon);
  draw();
}
$("sequence").onclick = () => page(false);
$("images").onclick = () => page(true);
$("simulate").onclick = () => {
  $("simulate").disabled = true;
  $("status").hidden = false;
  $("tiles").hidden = true;
  $("status").textContent = "Simulating the phantom and reconstructing…";
  send("simulate");
};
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
  form.hidden = !visible;
  $("spin").hidden = visible;
  if (!visible) spin();
}
$("edit").onclick = () => edit(form.hidden);
$("cancel").onclick = () => edit(false);
function probe() {
  $("edit").disabled = true;
  trace = null;
  $("values").textContent = "Computing…";
  if (!stale) message("");
  draw();
  send("probe", { settings });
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
window.onmessage = ({ data: m }) => {
  if (m.kind === "action" && blocks) {
    if ($("timeline").hidden) page(false);
    $(m.action).click();
  }
  if (m.kind === "breakpoints") {
    sourceStops = new Set(m.indices);
    overviewKey = null;
    if (blocks) select(time, selected, beforeRF);
  }
  if (m.kind === "restart") {
    pause();
    if (blocks) resume = { selected, left, span, time, beforeRF };
    if (!m.sameFile) resume = null;
    if (!m.sameFile) {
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
    $("status").hidden = false;
    $("tiles").hidden = true;
    $("status").textContent = "64 × 64 phantom · Single 2D acquisition";
    document.querySelector("main").hidden = true;
    $("loading").hidden = false;
    $("loading").textContent = "Building sequence…";
    send("ready");
    return;
  }
  if (m.kind === "error") {
    if (blocks) {
      pause();
      stale = true;
      $("rerun").hidden = !!m.snapshot;
      $("simulate").disabled = $("edit").disabled = true;
      message(m.error);
      return;
    }
    $("loading").hidden = false;
    document.querySelector("main").hidden = true;
    const log = document.createElement("button");
    log.className = "primary";
    log.textContent = "Show Python output";
    log.onclick = () => send("log");
    $("loading").replaceChildren(m.error, log);
    return;
  }
  if (m.kind === "stale") {
    stale = true;
    $("rerun").hidden = false;
    pause();
    message("Source changed · Showing the previous run");
    $("source").disabled =
      $("library").disabled =
      $("simulate").disabled =
        true;
  }
  if (m.kind === "sequence") {
    data = m;
    blocks = m.blocks;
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
    $("total").textContent = "/ " + (blocks.length - 1);
    $("summary").textContent =
      data.duration.toFixed(2) + " ms · " + blocks.length + " blocks";
    $("check").textContent = m.issues.length
      ? m.issues.length + (m.issues.length === 1 ? " issue" : " issues")
      : "Checks passed";
    $("check").disabled = !m.issues.length;
    $("check").classList.toggle("invalid", !!m.issues.length);
    $("simulate").disabled = stale || !!m.issues.length || !m.adc.length;
    if ($("simulate").disabled)
      $("status").textContent = m.issues.length
        ? "Resolve sequence issues before simulating."
        : "Simulation requires ADC samples.";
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
    probe();
  }
  if (m.kind === "probe") {
    $("edit").disabled = false;
    $("edit").textContent =
      settings.xyz.join(", ") + " mm · " + settings.offset + " Hz ⌄";
    if (m.error) {
      $("values").textContent = "Unavailable";
      message(m.error);
    } else {
      trace = m.trace;
      hasNegativeMz = trace.some((p) => p[3] < -1e-5);
      draw();
    }
  }
  if (m.kind === "simulate") {
    $("simulate").disabled = stale;
    if (m.error) {
      $("status").textContent = m.error;
      return;
    }
    $("status").hidden = true;
    $("tiles").hidden = false;
    for (const name of ["image", "kspace", "phantom"])
      $(name).src = "data:image/png;base64," + m[name];
    $("shape").textContent =
      "Magnitude · " + m.shape.join(" × ") + " · " + m.device;
  }
  if (m.kind === "seek") {
    page(false);
    jump(m.index);
  }
};
new ResizeObserver(draw).observe($("timeline"));
new MutationObserver(draw).observe(document.body, {
  attributes: true,
  attributeFilter: ["class"],
});
send("ready");
