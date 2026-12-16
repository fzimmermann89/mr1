const $ = (id) => document.getElementById(id);
// Times are in milliseconds. Waveform arrays follow this order, with ADC stored separately.
const channels = ["RF", "Gx", "Gy", "Gz", "ADC"];
const mono = '11px "Geist Mono", monospace';
let dotColor,
  data,
  index,
  left,
  span,
  peaks,
  cursor,
  colors,
  ink,
  grid,
  zero,
  accent,
  strip;

export function themePlots(dark) {
  dotColor = dark ? "#cbd5e18f" : "#34415499";
  colors = dark
    ? ["#bb9bff", "#58d5dd", "#fc899f", "#ffa75b", "#f9d35b"]
    : ["#7c3aed", "#007b85", "#be295a", "#bf5208", "#976700"];
  ink = dark ? "#abb2bf" : "#586170";
  grid = dark ? "#202125" : "#e2e5e9";
  zero = dark ? "#383a40" : "#cbd0d8";
  strip = dark ? "#15161a" : "#f1f3f6";
  accent = dark ? "#3b82f6" : "#2563eb";
  if (data) select(index, false);
}
function setup(id) {
  const canvas = $(id),
    { width: w, height: h } = canvas.getBoundingClientRect();
  canvas.width = w * devicePixelRatio;
  canvas.height = h * devicePixelRatio;
  const c = canvas.getContext("2d");
  c.scale(devicePixelRatio, devicePixelRatio);
  c.font = mono;
  c.textBaseline = "middle";
  return { c, w, h };
}

function line(c, x, y, u, v, color) {
  c.strokeStyle = color;
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(u, v);
  c.stroke();
}

// First point at or after the requested time in a sorted channel.
function lowerBound(array, time, getTime) {
  let lo = 0,
    hi = array.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (getTime(array[mid]) < time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
const atPoint = (p) => p[0],
  adcEnd = (block) => block.adcStart + block.samples,
  atBlock = (b) => b.start;
function interpolate(points, t) {
  const i = lowerBound(points, t, atPoint);
  if (!points.length || i === points.length) return 0;
  if (points[i][0] === t) return points[i][1];
  if (!i) return 0;
  const [x, y] = points[i - 1],
    [u, v] = points[i];
  return y + ((v - y) * (t - x)) / (u - x);
}
let frame;
function schedule() {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(timeline);
}
const gutter = 92,
  right = 23,
  ruler = 21;
function timeline() {
  if (!data || !$("wave").clientWidth) return;
  const { c, w, h } = setup("wave");
  const width = w - gutter - right,
    height = h - 26,
    row = (height - ruler) / 5;
  const x = (t) => gutter + (width * (t - left)) / span;
  const selected = data.blocks[index],
    a = Math.max(gutter, x(selected.start)),
    b = Math.min(w - right, x(selected.start + selected.duration));
  if (b > a) {
    c.fillStyle = accent + "1c";
    c.fillRect(a, 0, b - a, height);
    for (const u of [a, b]) line(c, u, 0, u, height, accent + "a0");
  }
  const rough = span / Math.max(2, width / 78),
    power = 10 ** Math.floor(Math.log10(rough));
  const step = power * ([1, 2, 5].find((n) => n * power >= rough) || 10);
  c.textAlign = "center";
  c.fillStyle = ink;
  for (let t = Math.ceil(left / step) * step; t <= left + span; t += step) {
    line(c, x(t), ruler, x(t), height, grid);
    c.fillText(+t.toPrecision(7), x(t), height + 13);
  }
  c.fillText("ms", gutter - 21, height + 13);
  c.fillText("Block", gutter - 32, ruler / 2);
  const first = Math.max(0, lowerBound(data.blocks, left, atBlock) - 1),
    last = lowerBound(data.blocks, left + span, atBlock);
  if (last - first < width / 3) {
    let labelEnd = gutter;
    for (let j = first; j < last; j++) {
      const block = data.blocks[j],
        start = Math.max(gutter, x(block.start)),
        end = Math.min(w - right, x(block.start + block.duration));
      const label = String(block.number);
      if (end <= start) continue;
      c.fillStyle = j === index ? "#2563eb" : strip;
      c.fillRect(start, 0, Math.max(0, end - start - 1), ruler - 1);
      c.fillStyle = j === index ? "#fff" : ink;
      const half = c.measureText(label).width / 2,
        center = (start + end) / 2;
      if (center - half > labelEnd && end - start >= 2 * half) {
        c.fillText(label, center, ruler / 2);
        labelEnd = center + half + 5;
      }
    }
  }
  for (const [i, name] of channels.entries()) {
    const y = ruler + row * (i + 0.5),
      color = colors[i],
      base = i === 0 || i === 4 ? y + 0.27 * row : y;
    c.textAlign = "right";
    c.font = "600 13px Geist, sans-serif";
    c.fillStyle = color;
    c.fillText(name, gutter - 13, y - 8);
    c.font = mono;
    c.fillStyle = ink;
    const value =
      i === 4
        ? (selected.samples || 0) + " samples"
        : Number(
            (cursor == null
              ? peaks[i]
              : interpolate(data.waves[i], cursor)
            ).toPrecision(3),
          ) + (i ? " mT/m" : " Hz");
    c.fillText(value, gutter - 13, y + 10, gutter - 20);
    line(c, gutter, base, w - right, base, zero);
    c.save();
    c.beginPath();
    c.rect(gutter, ruler, width, height - ruler);
    c.clip();
    if (i === 4) {
      for (let j = first; j < last; j++) {
        const block = data.blocks[j];
        if (!block.samples) continue;
        const offset = block.adcStart;
        const pitch = (block.dwell * width) / span / 1000;
        const x0 = x(data.adc[offset]) - pitch / 2;
        c.fillStyle = color + "4d";
        c.fillRect(x0, base - row * 0.53, pitch * block.samples, row * 0.53);
        line(
          c,
          x0,
          base - row * 0.53,
          x0 + pitch * block.samples,
          base - row * 0.53,
          color,
        );
        if (pitch > 3) {
          c.fillStyle = color;
          for (let k = offset; k < offset + block.samples; k++)
            c.fillRect(x(data.adc[k]), base - row * 0.53, 1, row * 0.53);
        }
      }
    } else {
      const points = data.waves[i],
        scale = (row * (i === 0 ? 0.6 : 0.37)) / (peaks[i] || 1);
      c.strokeStyle = color;
      c.lineWidth = 1.25;
      c.beginPath();
      c.moveTo(gutter, base);
      for (
        let j = Math.max(0, lowerBound(points, left, atPoint) - 1);
        j < points.length;
        j++
      ) {
        const [t, value] = points[j];
        c.lineTo(x(t), base - value * scale);
        if (t > left + span) break;
      }
      c.lineTo(w - right, base);
      c.stroke();
      c.fillStyle = color + "10";
      c.fill();
    }
    c.restore();
  }
  if (cursor != null) line(c, x(cursor), ruler, x(cursor), height, ink);
  $("cursor").textContent =
    cursor == null
      ? left.toFixed(2) + " – " + (left + span).toFixed(2) + " ms"
      : cursor.toFixed(4) + " ms";
  overview();
}

function overview() {
  if (!data || !$("overview").clientWidth) return;
  const { c, w, h } = setup("overview");
  const scale = w / data.duration;
  c.fillStyle = ink + "75";
  for (const b of data.blocks) {
    const y = b.samples ? 5 : b.events.includes("rf") ? 8 : 12;
    c.fillRect(
      scale * b.start,
      y,
      Math.max(0.5, b.duration * scale - 1),
      h - 2 * y,
    );
  }
  const x = left * scale,
    width = Math.max(3, span * scale);
  c.fillStyle = accent + "44";
  c.fillRect(x, 1, width, h - 2);
  c.strokeStyle = accent;
  c.strokeRect(x + 0.5, 1.5, width - 1, h - 3);
  $("overview").setAttribute(
    "aria-valuenow",
    Math.round((left * 100) / (data.duration - span || 1)),
  );
}
let dragOffset;
function overviewTime(e) {
  return (e.offsetX * data.duration) / e.target.clientWidth;
}
$("overview").onpointerdown = (e) => {
  e.target.setPointerCapture(e.pointerId);
  const t = overviewTime(e);
  dragOffset = t >= left && t <= left + span ? t - left : span / 2;
  pan(t - dragOffset);
};
$("overview").onpointermove = (e) => {
  if (e.target.hasPointerCapture(e.pointerId))
    pan(overviewTime(e) - dragOffset);
};
$("overview").onkeydown = (e) => {
  if (e.key === "ArrowLeft") pan(left - span / 4);
  if (e.key === "ArrowRight") pan(left + span / 4);
};
/** Use one scale for both axes so oblique readouts keep their true angles. */
function trajectory() {
  if (!data || !$("trajectory").clientWidth) return;
  const { c, w, h } = setup("trajectory"),
    [a, b] = [
      [0, 1],
      [0, 2],
      [1, 2],
    ][$("projection").selectedIndex];
  const points = data.trajectory,
    block = data.blocks[index];
  const limit =
    points.reduce((m, p) => Math.max(m, Math.abs(p[a]), Math.abs(p[b])), 0) ||
    1;
  const scale = Math.max(0, Math.min(w - 76, h - 42)) / 2 / limit;
  const cx = w / 2,
    cy = h / 2;
  line(c, cx - scale * limit - 7, cy, cx + scale * limit + 7, cy, zero);
  line(c, cx, 4, cx, h - 5, zero);
  c.fillStyle = ink;

  c.fillText("k" + "xyz"[a], cx + limit * scale + 10, cy - 7);
  c.fillText("k" + "xyz"[b], cx + 8, 10);
  c.fillText("±" + Number(limit.toPrecision(4)) + " 1/m", 12, h - 14);
  $("trajectory").onclick = null;
  if (!points.length) {
    c.fillText("No ADC trajectory", 16, 20);
    return;
  }
  $("trajectory").onclick = (e) => {
    let nearest = -1,
      distance = 16 ** 2;
    points.forEach((point, i) => {
      const d =
        (cx + scale * point[a] - e.offsetX) ** 2 +
        (cy - scale * point[b] - e.offsetY) ** 2;
      if (d < distance) {
        nearest = i;
        distance = d;
      }
    });
    if (nearest >= 0) select(lowerBound(data.blocks, nearest + 1, adcEnd));
  };
  const highlight = [];
  c.fillStyle = dotColor;
  points.forEach((p, i) => {
    const x = cx + scale * p[a],
      y = cy - scale * p[b];
    if (i >= block.adcStart && i < adcEnd(block)) highlight.push([x, y]);
    else c.fillRect(x - 0.75, y - 0.75, 1.5, 1.5);
  });
  c.fillStyle = "#3b82f6";
  for (const [x, y] of highlight) c.fillRect(x - 1, y - 1, 2.4, 2.4);
}

/** Synchronize the block inspector, waveform selection and highlighted ADC samples. */
function select(n, center = true) {
  index = Math.max(0, Math.min(data.blocks.length - 1, n));
  const b = data.blocks[index];
  $("block").value = index;
  $("selected").textContent = "Block " + index;
  $("prev").disabled = !index;
  $("next").disabled = index === data.blocks.length - 1;
  const rows = [
    ["Start", b.start.toFixed(3) + " ms"],
    ["Duration", b.duration.toFixed(3) + " ms"],

    ["Events", "Delay"],
    ...(b.labels.length ? [["Labels", b.labels.join(" · ")]] : []),
    ...(b.samples
      ? [["ADC", b.samples + " × " + Number(b.dwell.toPrecision(5)) + " µs"]]
      : []),
    ...Object.entries(b.stats).map(([axis, [peak, slew]]) => [
      "G" + axis[1] + " peak / slew",
      Number(peak.toPrecision(3)) +
        " mT/m · " +
        (slew === null ? "∞" : Number(slew.toPrecision(3))) +
        " T/m/s",
    ]),
  ];
  $("details").replaceChildren(
    ...rows.map(([key, value]) => {
      const row = document.createElement("div");
      row.append(document.createElement("dt"), document.createElement("dd"));
      row.firstChild.textContent = key;
      if (key === "Events" && b.events.length) {
        for (const name of b.events) {
          const tag = document.createElement("span"),
            i = channels.findIndex((c) => c.toLowerCase() === name);
          tag.textContent = channels[i];
          tag.style.color = colors[i];
          row.lastChild.append(tag);
        }
      } else row.lastChild.textContent = value;
      return row;
    }),
  );
  if (center && (b.start < left || b.start + b.duration > left + span))
    pan(b.start + (b.duration - span) / 2);
  else timeline();
  trajectory();
}
function pan(t) {
  left = Math.max(0, Math.min(t, data.duration - span));
  timeline();
}
function zoom(factor, ratio = 0.5) {
  const before = span;
  span = Math.min(data.duration, Math.max(0.001, span * factor));
  pan(left + (before - span) * ratio);
}
function ratio(e) {
  return Math.max(
    0,
    Math.min(1, (e.offsetX - gutter) / (e.target.clientWidth - gutter - right)),
  );
}
// Keep the time under the fingers fixed during a pinch or horizontal drag.
const pointers = new Map();
let gesture;
function anchor() {
  const [x, y = x] = pointers.values();
  const mid = (x + y) / 2;
  return { mid, distance: Math.abs(y - x), time: left + mid * span, span };
}
$("wave").onpointerdown = (e) => {
  e.target.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, ratio(e));
  gesture = { ...anchor(), moved: pointers.size > 1 };
};
$("wave").onpointermove = (e) => {
  if (!pointers.has(e.pointerId)) {
    cursor = left + ratio(e) * span;
    schedule();
    return;
  }
  pointers.set(e.pointerId, ratio(e));
  const { mid, distance } = anchor();
  if (!gesture.moved && Math.abs(gesture.mid - mid) * e.target.clientWidth < 4)
    return;
  gesture.moved = true;
  cursor = null;
  if (gesture.distance && distance)
    span = Math.min(
      data.duration,
      Math.max(0.001, (gesture.span * gesture.distance) / distance),
    );
  pan(gesture.time - mid * span);
};
$("wave").onpointerup = (e) => {
  if (!pointers.has(e.pointerId)) return;
  if (!gesture.moved) {
    const t = left + ratio(e) * span;
    const i = lowerBound(data.blocks, t, atBlock);
    cursor = t;
    select(data.blocks[i]?.start === t ? i : i - 1, false);
  }
};
$("wave").onlostpointercapture = (e) => {
  pointers.delete(e.pointerId);
  if (pointers.size) gesture = { ...anchor(), moved: true };
};
$("wave").onpointerleave = () => {
  cursor = null;
  schedule();
};
$("wave").onwheel = (e) => {
  e.preventDefault();
  zoom(e.deltaY > 0 ? 1.3 : 1 / 1.3, ratio(e));
  cursor = left + ratio(e) * span;
};
$("in").onclick = () => zoom(0.5);
$("out").onclick = () => zoom(2);
$("fit").onclick = () => zoom(Infinity);
$("prev").onclick = () => select(index - 1);
$("next").onclick = () => select(index + 1);
$("block").onchange = (e) => select(Math.round(+e.target.value));
$("projection").onchange = trajectory;
new ResizeObserver(timeline).observe($("wave"));
new ResizeObserver(trajectory).observe($("trajectory"));

/** Reset the viewport and channel scales for a newly inspected sequence. */
export function render(result) {
  data = result;
  // ADC and trajectory samples follow block order even at shared time boundaries.
  let offset = 0;
  for (const block of data.blocks) {
    block.adcStart = offset;
    offset += block.samples;
  }
  left = 0;
  span = Math.min(
    matchMedia("(max-width: 560px)").matches ? 13 : 25,
    data.duration,
  );
  peaks = data.waves.map((points) =>
    points.reduce((m, p) => Math.max(m, Math.abs(p[1])), 0),
  );
  panel(false);
  $("block").max = data.blocks.length - 1;
  $("count").textContent = "0–" + (data.blocks.length - 1);
  $("metrics").replaceChildren();
  for (const [name, value] of [
    ["Duration", data.duration.toFixed(2) + " ms"],
    ...Object.entries(data.timing).map(([label, t]) => [
      label,
      Number(t.toFixed(3)) + " ms",
    ]),
    ["Blocks", data.blocks.length],
    ["ADC samples", data.adc.length.toLocaleString()],
  ]) {
    const metric = document.createElement("div"),
      b = document.createElement("b");
    b.textContent = value;
    metric.append(name, b);
    $("metrics").append(metric);
  }
  const status = document.createElement("button");
  status.textContent = data.issues.length
    ? data.issues.length + " issues"
    : "✓ Checks passed";
  status.disabled = !data.issues.length;
  if (data.issues.length) {
    status.className = "warn";
    status.title = "Jump to first timing or gradient issue";
    status.onclick = () => {
      select(data.issues[0].block);
      if (matchMedia("(max-width: 840px)").matches) $("code").click();
      if ($("log").hidden) $("console").click();
    };
  }
  $("metrics").append(status);
  select(
    Math.max(
      0,
      data.blocks.findIndex(
        (b) => b.samples && !b.labels.includes("NOISE SET 1"),
      ),
    ),
    true,
  );
}
function panel(block) {
  $("bottom").classList.toggle("block", block);
  $("selected").classList.toggle("active", block);
  $("samples").classList.toggle("active", !block);
}
$("selected").onclick = () => panel(true);
$("samples").onclick = () => panel(false);
