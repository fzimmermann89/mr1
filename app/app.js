import * as monaco from "monaco-editor/esm/vs/editor/edcore.main.js";
import "monaco-editor/esm/vs/basic-languages/python/python.contribution.js";
import {
  createElement,
  CodeXml,
  Pin,
  LogOut,
  Archive,
  Library,
  Save,
  X,
  Search,
  ChevronUp,
  ZoomOut,
  ZoomIn,
  Play,
  FolderOpen,
  Download,
  Trash2,
  Plus,
  Maximize,
  ChevronLeft,
  ChevronRight,
  Terminal,
  FileCode2,
  Sun,
  Moon,
  Minimize,
} from "lucide";
import { zipSync, strToU8 } from "fflate";
import "./style.css";
import { connectPython } from "./python.js";
import { explorer } from "./explorer.js";
import { render, themePlots } from "./plots.js";

const icons = {
  CodeXml,
  Pin,
  LogOut,
  Archive,
  Library,
  Save,
  X,
  Search,
  ChevronUp,
  ZoomOut,
  ZoomIn,
  Play,
  FolderOpen,
  Download,
  Trash2,
  Plus,
  Maximize,
  ChevronLeft,
  ChevronRight,
  Terminal,
  FileCode2,
};
for (const el of document.querySelectorAll("[data-icon]"))
  el.replaceWith(createElement(icons[el.dataset.icon]));
const $ = (id) => document.getElementById(id);
self.MonacoEnvironment = { getWorker: () => new Worker("/worker.js") };
monaco.languages.register({ id: "pulseq" });
monaco.languages.setMonarchTokensProvider("pulseq", {
  tokenizer: {
    root: [
      [/#.*/, "comment"],
      [/\[\w+\]/, "keyword"],
      [/[+-]?[\d.]+(?:e[+-]?\d+)?/i, "number"],
      [/\w+/, "string"],
    ],
  },
});
monaco.editor.defineTheme("night", {
  base: "vs-dark",
  inherit: true,
  rules: [
    { token: "keyword", foreground: "C398FF" },
    { token: "string", foreground: "FAC58F" },
    { token: "number", foreground: "7CDBCB" },
    { token: "comment", foreground: "8194A7", fontStyle: "italic" },
    { token: "identifier", foreground: "C4DBF9" },
  ],
  colors: {
    "editor.background": "#15161a",
    "editor.lineHighlightBackground": "#1d1f24",
    "editorLineNumber.foreground": "#858b98",
    "editorCursor.foreground": "#3b82f6",
  },
});
const editor = monaco.editor.create($("editor"), {
  model: null,
  automaticLayout: true,
  occurrencesHighlight: "off",
  theme: "night",
  fontFamily: "Geist Mono, monospace",
  minimap: { enabled: false },
  fontSize: 12,
  lineHeight: 20,
  scrollBeyondLastLine: false,
  wordWrap: "off",
  wrappingIndent: "indent",
  lineNumbersMinChars: 3,
  renderLineHighlight: "all",
  overviewRulerLanes: 0,
});
monaco.editor.defineTheme("day", {
  base: "vs",
  inherit: true,
  rules: [
    { token: "keyword", foreground: "7236b3" },
    { token: "number", foreground: "006967" },
    { token: "string", foreground: "984408" },
    { token: "comment", foreground: "586170", fontStyle: "italic" },
  ],
  colors: {
    "editor.background": "#f7f8fa",
    "editor.lineHighlightBackground": "#eef1f6",
    "editorCursor.foreground": "#2563eb",
  },
});
function setTheme(dark) {
  const mode = dark ? "dark" : "light";
  document.documentElement.style.colorScheme = mode;
  $("theme").replaceChildren(createElement(dark ? Sun : Moon));
  monaco.editor.setTheme(dark ? "night" : "day");
  themePlots(dark);
  try {
    localStorage.setItem("mr1.theme", mode);
  } catch {}
}
let dark = true;
try {
  dark = localStorage.getItem("mr1.theme") !== "light";
} catch {}
setTheme(dark);
$("theme").onclick = () => setTheme((dark = !dark));
document.fonts.ready.then(() => {
  monaco.editor.remeasureFonts();
  themePlots(dark);
});
function consoleOpen(open) {
  $("log").hidden = !open;
  $("console").setAttribute("aria-expanded", String(open));
}
$("console").onclick = () => consoleOpen($("log").hidden);
const main = document.querySelector("main");
function expand() {
  const expanded = main.classList.toggle("expanded");
  for (const button of [$("expand"), $("sim-expand")]) {
    button.replaceChildren(createElement(expanded ? Minimize : Maximize));
    button.title = expanded ? "Restore editor" : "Expand viewer";
  }
}
$("expand").onclick = $("sim-expand").onclick = expand;
document.addEventListener("keydown", (event) => {
  if (
    event.key !== "Escape" ||
    $("explorer").open ||
    $("file-menu").matches(":popover-open")
  )
    return;
  const tile = document.querySelector(".enlarged button");
  if (tile && !$("sim").hidden) tile.click();
  else if (main.classList.contains("expanded")) expand();
});
$("split").onpointerdown = (e) => e.target.setPointerCapture(e.pointerId);
$("split").onpointermove = (e) => {
  if (!e.target.hasPointerCapture(e.pointerId)) return;
  const { bottom, height } = $("analysis").getBoundingClientRect();
  $("bottom").style.setProperty(
    "--lower",
    Math.min(height * 0.6, Math.max(194, bottom - e.clientY - 28)) + "px",
  );
};
// Shared links get a tab-local copy so opening one cannot replace the normal workspace.
const draft = new URLSearchParams(location.hash.slice(1)).get("draft");
window.addEventListener("hashchange", () => location.reload());
const models = new Map(),
  views = new Map(),
  key = draft ? "mr1.draft." + draft : "mr1.workspace.native.v1";
if (!navigator.platform.includes("Mac"))
  document.querySelector("kbd").textContent = "Ctrl ↵";
const originals = new Set();
let pinned,
  job,
  active,
  result,
  revision = 0;
function target() {
  return pinned || active;
}
function files() {
  return Object.fromEntries(
    [...models].map(([name, m]) => [name, m.getValue()]),
  );
}
function persist(explicit = false) {
  try {
    (draft ? sessionStorage : localStorage).setItem(
      key,
      JSON.stringify({ files: files(), pinned, active }),
    );
    if (explicit && !job) status(draft ? "Saved in this tab" : "Saved");
  } catch {
    status("Storage full · download your files", true);
  }
}
function status(text, warn = false) {
  $("state").textContent = text;
  $("state").classList.toggle("warn", warn);
}
// A change in any sibling can affect imports, even when the entry is pinned.
function invalidate() {
  revision++;
  changesPending();
  enable();
}
function changesPending() {
  const progress = job ? "Running previous version…" : "";
  status(progress);
  $("message").title = "";
  $("message").textContent = progress;
  $("empty").textContent = progress || "Run to inspect your changes.";
}
let timer;
/** Keep one Monaco model per file so replacing an open file remains undoable. */
function add(name, text) {
  if (models.has(name)) {
    const model = models.get(name);
    model.pushStackElement();
    model.pushEditOperations(
      [],
      [{ range: model.getFullModelRange(), text }],
      () => null,
    );
    model.pushStackElement();
    return;
  }
  const model = monaco.editor.createModel(
    text,
    name.endsWith(".py") ? "python" : "pulseq",
    monaco.Uri.file("/" + name),
  );
  model.onDidChangeContent(() => {
    invalidate();
    clearTimeout(timer);
    timer = setTimeout(persist, 300);
  });
  models.set(name, model);

  const tab = document.createElement("button");
  tab.append(createElement(FileCode2), name);
  tab.onclick = () => activate(name);
  $("tabs").append(tab);
}
function activate(name) {
  closeSource();
  if (active && models.has(active)) {
    if (!pinned && active !== name) invalidate();
    views.set(active, editor.saveViewState());
  }
  active = name;
  editor.setModel(models.get(name));
  if (views.has(name)) editor.restoreViewState(views.get(name));
  else if (originals.has(editor.getValue())) {
    const lineNumber = editor.getModel().getLineCount();
    editor.setPosition({ lineNumber, column: 1 });
    editor.revealLine(lineNumber, monaco.editor.ScrollType.Immediate);
  }
  for (const tab of $("tabs").children) {
    tab.classList.toggle("active", tab.textContent === name);
    if (tab.classList.contains("active"))
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  $("language").textContent = "";
  $("language").title = "";
  $("remove").disabled = models.size === 1;
  enable();
  persist();
}
editor.onDidChangeCursorPosition(({ position: p }) => {
  $("position").textContent = "Ln " + p.lineNumber + ", Col " + p.column;
});
window.addEventListener("pagehide", () => {
  if (active) persist();
});
$("file-actions").onclick = () => {
  $("file-menu").style.setProperty(
    "--menu-x",
    Math.max(
      4,
      Math.min(
        innerWidth - 248,
        $("file-actions").getBoundingClientRect().left,
      ),
    ) + "px",
  );
};
$("file-menu").onclick = (e) => {
  if (e.target.closest("button")) $("file-menu").hidePopover();
};
$("pin").onclick = () => {
  const previous = target();
  pinned = pinned ? undefined : active;
  if (previous !== target()) invalidate();
  enable();
  persist();
};
$("add").onclick = () => {
  const name = prompt("New .py or .seq filename", "helper.py");
  if (!name) return;
  if (!/^[^/\\]+\.(py|seq)$/.test(name) || models.has(name))
    return alert("Choose a unique .py or .seq filename.");
  add(name, "");
  invalidate();
  activate(name);
  showCode();
  editor.focus();
};
$("remove").onclick = () => {
  closeSource();
  const name = active;
  const text = models.get(name).getValue();
  $("restore").hidden = false;
  $("restore").onclick = () => {
    $("restore").hidden = true;
    $("restore").onclick = null;
    let restored = name;
    for (let i = 2; models.has(restored); i++)
      restored = name.replace(/\.(py|seq)$/, `_${i}.$1`);
    add(restored, text);
    invalidate();
    activate(restored);
    showCode();
  };
  const i = [...models.keys()].indexOf(active);
  models.get(active).dispose();
  models.delete(active);
  views.delete(active);
  $("tabs").children[i].remove();
  if (pinned === active) pinned = undefined;
  invalidate();
  activate(pinned || [...models.keys()][Math.max(0, i - 1)]);
  showCode();
};
$("open").onclick = () => $("files").click();
editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyO, () =>
  $("open").click(),
);
$("files").onchange = async (e) => {
  const input = [...e.target.files];
  e.target.value = "";
  if (!input.length) return;
  if (input.some((f) => !f.name.match(/\.(py|seq)$/)))
    return alert("Choose .py or .seq files.");
  const contents = await Promise.all(input.map((f) => f.text()));
  input.forEach((f, i) => add(f.name, contents[i]));
  pinned = undefined;
  invalidate();
  activate(input[0].name);
  if (input[0].name.endsWith(".seq")) {
    page(false);
    run();
  } else showCode();
};
function download(name, text, type = "text/plain") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("zip").onclick = () =>
  download(
    "mr1-workspace.zip",
    zipSync(
      Object.fromEntries(
        Object.entries(files()).map(([name, value]) => [name, strToU8(value)]),
      ),
    ),
    "application/zip",
  );
$("download").onclick = () => download(active, models.get(active).getValue());
$("export").onclick = () =>
  download(target().replace(/\.py$/, ".seq"), result.source);

const phone = matchMedia("(max-width: 840px)");
function showCode() {
  if (!phone.matches) return;
  main.classList.add("coding");
  $("code").classList.add("active");
  $("inspect").classList.remove("active");
  $("simulation").classList.remove("active");
  enable();
}
$("code").onclick = showCode;
phone.addEventListener("change", () => {
  if (!phone.matches) page(!$("sim").hidden);
});
function page(sim) {
  main.classList.remove("coding");
  $("code").classList.remove("active");
  if (main.classList.contains("expanded") && !sim && !result) expand();
  $("analysis").hidden = sim || !result;
  $("empty").hidden = sim || !!result;
  $("sim").hidden = !sim;
  $("inspect").classList.toggle("active", !sim);
  $("simulation").classList.toggle("active", sim);
  enable();
}
$("inspect").onclick = () => page(false);
$("simulation").onclick = () => page(true);
function canSimulate() {
  return result?.source && result.adc.length && !result.issues.length;
}
/** Derive available actions and stale indicators from the last successful run. */
function enable() {
  const busy = !!job;
  const stale = result?.revision !== revision;
  document.body.classList.toggle("running", busy);
  const sim = $("simulation").classList.contains("active");
  const invalid = !stale && !canSimulate();
  $("action").textContent = sim ? "Simulate" : "Run";
  $("run").title = (sim ? "Simulate and reconstruct " : "Run ") + target();
  $("run").disabled = busy || !active || (sim && invalid);
  $("images").dataset.prompt = invalid
    ? "Inspect the sequence before simulating."
    : "Select Simulate to reconstruct the current sequence.";
  $("cancel").hidden = !busy;
  $("browse").disabled = $("open").disabled = $("size").disabled = busy;
  $("export").disabled = stale || !result?.source || !!result.issues.length;
  $("pin").hidden = models.size < 2 && !pinned;
  $("pin").lastElementChild.textContent = pinned
    ? "Unpin " + pinned
    : "Pin as run target";
  $("target").hidden =
    !pinned && !(phone.matches && !main.classList.contains("coding"));
  $("target").textContent = (pinned ? "Pinned · " : "") + target();
  $("target").title = $("target").textContent;
  const outdated = sim
    ? $("images").childElementCount &&
      (stale || result.grid !== $("size").value)
    : stale && result;
  $("stale").hidden = !outdated || busy;
  $("stale").textContent = !sim
    ? "Previous sequence · Run to update"
    : invalid
      ? "Previous image · Check sequence"
      : "Previous image · Simulate to update";
  $("results").classList.toggle("outdated", !!outdated);
}
function showImages(data) {
  $("images").replaceChildren();
  for (const [id, title] of [
    ["phantom", "Phantom · M₀"],
    ["kspace", "K-space · " + data.readouts.join(" × ")],
    ["image", "Reconstruction · " + data.shape.join(" × ")],
  ]) {
    const figure = document.createElement("figure"),
      caption = document.createElement("figcaption"),
      img = new Image();
    caption.textContent = title;
    if (id === "kspace") caption.title = "Log magnitude by readout and sample";
    if (id === "image")
      caption.title = "MR2 direct reconstruction · Voronoi DCF";
    img.alt = title;
    img.src = "data:image/png;base64," + data[id];
    if (id === "image") {
      const link = document.createElement("a");
      link.href = img.src;
      link.download = "reconstruction.png";
      link.title = "Save PNG";
      link.setAttribute("aria-label", link.title);
      link.append(createElement(Download));
      caption.append(link);
    }
    const tile = document.createElement("button");
    tile.title = "Enlarge " + title;
    tile.setAttribute("aria-pressed", "false");
    tile.append(img);
    tile.onclick = () => {
      const enlarged = figure.classList.toggle("enlarged");
      tile.setAttribute("aria-pressed", String(enlarged));
      tile.title = enlarged ? "Show all images" : "Enlarge " + title;
    };
    figure.append(caption, tile);
    $("images").append(figure);
  }
}
/** Ignore a response when the user has edited or switched the run target. */
async function execute(path, payload, message, display) {
  const version = revision;
  job = crypto.randomUUID();
  $("message").title = "";
  enable();
  $("log").textContent = message;
  const start = performance.now();
  try {
    const data = await post(path, { ...payload, job });
    if (version !== revision) return;
    display(data, ((performance.now() - start) / 1000).toFixed(2) + " s");
    return true;
  } catch (err) {
    if (version !== revision) return;
    $("log").textContent = err.message;
    if (err.message.endsWith("Cancelled.")) {
      status("Cancelled");
      $("message").textContent = "Cancelled";
      if (!result) $("empty").textContent = "Cancelled · Run to inspect";
      return;
    }
    if (path === "/api/inspect") {
      if (result) result.revision = undefined;
      $("empty").textContent = "Inspection failed. See console.";
    }
    if (main.classList.contains("expanded")) expand();
    consoleOpen(true);
    status("Failed", true);
    $("log").scrollTop = $("log").scrollHeight;
    $("message").textContent = "Failed · See console";
    showCode();
  } finally {
    job = undefined;
    if (version !== revision) {
      changesPending();
      $("log").textContent =
        "Workspace changed during the run. Results discarded.";
    }
    enable();
  }
}
function inspect() {
  const entry = target();
  const text = models.get(entry).getValue();
  // Never stage arbitrary sibling modules for an automatically run library script.
  const isolated = entry.endsWith(".seq") || originals.has(text);
  const message = "Inspecting " + entry + "…";
  if (!result) $("empty").textContent = message;
  status(result ? message : "");
  $("message").textContent = message;
  return execute(
    "/api/inspect",
    { entry, files: isolated ? { [entry]: text } : files() },
    message,
    (data, elapsed) => {
      result = { ...data, revision };
      if (!$("simulation").classList.contains("active")) page(false);

      render(data);
      const summary = data.issues.length
        ? data.issues.length + " sequence issues"
        : "Timing and gradients passed";
      if (data.issues.length || data.notes.length) consoleOpen(true);
      status(data.issues.length ? summary : "", !!data.issues.length);
      $("log").textContent = [
        entry + " · " + data.blocks.length + " blocks · " + elapsed,
        summary,
        ...data.issues.map(
          ({ block, event, field, message }) =>
            `${block < 0 ? "Sequence" : block} · ${event}.${field} · ${message}`,
        ),
        ...data.notes,
        data.log,
      ].join("\n");
      $("message").textContent = data.issues.length
        ? "Check the sequence issues in the console."
        : !data.source
          ? "Export unavailable. See the console."
          : data.adc.length
            ? ""
            : "Simulation requires ADC samples.";
    },
  );
}
function simulate() {
  const grid = $("size").value;
  $("message").textContent = "Simulating…";
  return execute(
    "/api/simulate",
    { source: result.source, size: +grid },
    "Simulating and reconstructing…",
    (data, elapsed) => {
      result.grid = grid;
      showImages(data);
      $("message").textContent =
        elapsed + " · " + (data.device === "CPU" ? "CPU" : "GPU");
      $("message").title = data.device;
      $("log").textContent =
        data.device +
        " · MR2 direct reconstruction · Voronoi DCF · " +
        data.shape.join(" × ") +
        "\n" +
        data.log;
      status("");
    },
  );
}
async function run() {
  if (job || !active) return;
  if (!$("simulation").classList.contains("active")) return inspect();
  if (result?.revision !== revision && !(await inspect())) return;
  if ($("simulation").classList.contains("active") && canSimulate())
    return simulate();
}
$("run").onclick = run;
editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, run);
$("size").onchange = () => {
  $("message").title = "";
  if ($("images").childElementCount && !$("run").disabled)
    $("message").textContent = "";
  enable();
};
$("divider").onpointerdown = (e) => e.target.setPointerCapture(e.pointerId);
$("divider").onpointermove = (e) => {
  if (e.target.hasPointerCapture(e.pointerId))
    main.style.setProperty(
      "--left",
      Math.min(62, Math.max(28, (e.clientX / innerWidth) * 100)) + "%",
    );
};
const headers = {
  "Content-Type": "application/json",
  "X-MR1-Token": document.querySelector('meta[name="mr1-token"]').content,
};
async function api(url, options) {
  const response = await fetch(url, options);
  if (response.status === 401) {
    if (active) persist();
    location.reload();
    throw Error("Session expired. Sign in again.");
  }
  return response;
}
async function post(url, payload, keepalive = false) {
  const response = await api(url, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
    keepalive,
  });
  if (!response.headers.get("Content-Type")?.includes("application/json"))
    throw Error("Reload the app to reconnect.");
  const data = await response.json();
  if (data.error || !response.ok)
    throw Error(data.error || response.statusText);
  return data;
}
$("logout").onclick = async () => {
  try {
    if (job) await cancel();
    await post("/logout");
    location.replace("/");
  } catch {
    status("Sign out failed", true);
  }
};
function checkSession() {
  if (!document.hidden) api("/session").catch(() => {});
}
document.addEventListener("visibilitychange", checkSession);
setInterval(checkSession, 60000);
function cancel() {
  if (job)
    return post("/cancel", { job }, true).catch(() =>
      status("Cancel failed", true),
    );
}
$("cancel").onclick = cancel;
window.addEventListener("pagehide", cancel);
function openExample(name) {
  pinned = undefined;
  invalidate();
  activate(name);
  page(false);
  run();
}
const closeSource = connectPython({
  post,
  editor,
  models,
  activate,
  persist: () => {
    clearTimeout(timer);
    persist(true);
  },
  report: (message) => {
    consoleOpen(true);
    $("log").textContent = message;
  },
});
async function init() {
  const catalog = await (await api("/library")).json();
  const entry = "radial_flash.py";
  explorer({ catalog, models, add, openExample });
  let saved;
  try {
    saved = JSON.parse((draft ? sessionStorage : localStorage).getItem(key));
  } catch {}
  for (const item of Object.values(catalog)) originals.add(item.code);
  if (!Object.keys(saved?.files || {}).length) saved = null;
  if (draft && !saved) {
    const snapshot = await post("/api/read", { draft });
    saved = { files: snapshot.files, active: snapshot.entry };
  }
  const project = saved?.files || { [entry]: catalog.radial_flash.code };
  for (const [name, text] of Object.entries(project)) add(name, text);
  pinned = models.has(saved?.pinned) ? saved.pinned : undefined;
  activate(
    models.has(saved?.active) ? saved.active : models.keys().next().value,
  );
  if (draft) {
    document.title = target() + " · Draft · MR1";
    $("empty").textContent = "Temporary draft · Run to inspect " + target();
    $("log").textContent =
      "This draft stays in this tab. Download your files to keep them.";
    status("Temporary draft");
    showCode();
    return;
  }
  if (
    originals.has(models.get(target()).getValue()) ||
    target().endsWith(".seq")
  )
    run();
  else {
    $("empty").textContent = "Workspace restored · Run to inspect " + target();
    page(false);
    $("log").textContent = "Local workspace restored. Run trusted code only.";
  }
}
init().catch((err) => {
  $("empty").textContent = "Could not load the workspace. " + err.message;
});
function mobileSizing() {
  if (active) enable();
  editor.updateOptions({
    fontSize: phone.matches ? 14 : 12,
    lineHeight: phone.matches ? 22 : 20,
    wordWrap: phone.matches ? "on" : "off",
    lineNumbersMinChars: phone.matches ? 2 : 3,
  });
  if (phone.matches && main.classList.contains("expanded")) expand();
}
mobileSizing();
phone.addEventListener("change", mobileSizing);
