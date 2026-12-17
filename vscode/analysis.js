// Read-only queries over the same physical waveforms and ADC samples as the UI.
function describe(scan, index) {
  const b = scan.blocks[index];
  if (!Number.isInteger(index) || !b) throw Error("Block out of range.");
  const result = {
    block: index,
    start_ms: b.start,
    end_ms: b.start + b.duration,
    labels: b.labels,
    source: b.sites.map(([file, line]) => ({ file, line: line + 1 })),
    gradients: Object.keys(b.waves),
  };
  if (b.center != null) {
    result.rf_center_ms = b.start + b.center;
    result.rf_use = b.use;
  }
  if (b.count) {
    result.adc_samples = b.count;
    result.adc_center_ms =
      (scan.adc[b.first] + scan.adc[b.first + b.count - 1]) / 2;
  }
  return result;
}

function find(scan, { event, label, start, limit }) {
  if (start < 0 || limit < 1 || limit > 50)
    throw Error("Use a nonnegative start and a limit of 1–50.");
  const issues = new Set(scan.issues.map((i) => i.block));
  const matches = [];
  for (let i = start; i < scan.blocks.length && matches.length < limit; i++) {
    const b = scan.blocks[i];
    if (label && !b.labels.includes(label)) continue;
    if (event === "RF" && b.center == null) continue;
    if (event === "ADC" && !b.count) continue;
    if (event === "issue" && !issues.has(i)) continue;
    if (event.startsWith("G") && !b.waves[event]) continue;
    matches.push(describe(scan, i));
  }
  return { matches };
}

function measure(scan, { first, last, from_event, to_event }) {
  const a = describe(scan, first)[from_event + "_ms"],
    b = describe(scan, last)[to_event + "_ms"];
  if (a == null || b == null)
    throw Error("Selected block lacks the requested event.");
  return { from_ms: a, to_ms: b, interval_ms: b - a };
}

// Keep summaries exact for the displayed samples, even when paging a long shape.
function inspect(scan, index, offset) {
  const result = describe(scan, index),
    b = scan.blocks[index];
  if (offset < 0) throw Error("Use a nonnegative point offset.");
  const waves = {};
  for (const [name, points] of Object.entries(b.waves)) {
    let peak = 0,
      area = 0,
      slew = 0;
    for (let i = 0; i < points.length; i++) {
      const [t, v] = points[i];
      peak = Math.max(peak, Math.abs(v));
      if (!i) continue;
      const [t0, v0] = points[i - 1];
      area += ((v + v0) * (t - t0)) / 2;
      if (v !== v0) slew = Math.max(slew, Math.abs((v - v0) / (t - t0)));
    }
    waves[name] = {
      peak_mT_m: peak,
      area_mT_ms_m: area,
      peak_slew_T_m_s: Number.isFinite(slew) ? slew : "step",
      count: points.length,
      points: points.slice(offset, offset + 256),
    };
  }
  if (b.shape != null) {
    const rf = scan.shapes[b.shape];
    waves.RF = { count: rf.length, points: rf.slice(offset, offset + 256) };
  }
  const start = b.first + offset,
    end = Math.min(start + 256, b.first + b.count);
  return {
    ...result,
    issues: scan.issues.filter((i) => i.block === index),
    waves,
    adc_ms: scan.adc.slice(start, end),
    trajectory: scan.points.slice(start, end),
  };
}

module.exports = { find, inspect, measure };
