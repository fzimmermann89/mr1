// One editor companion and one Python process per playback session.
const vscode = require("vscode");
const { spawn } = require("node:child_process");
const { readFileSync, mkdtempSync, rmSync, existsSync } = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");
const { window, workspace, Uri } = vscode;

async function interpreter(uri) {
  const configured = workspace.getConfiguration("mr1", uri).get("python");
  if (configured) return configured;
  try {
    const python = await vscode.extensions
      .getExtension("ms-python.python")
      ?.activate();
    const env = python?.environments;
    const selected = await env?.resolveEnvironment(
      env.getActiveEnvironmentPath(uri),
    );
    if (selected?.executable?.uri) return selected.executable.uri.fsPath;
  } catch (err) {
    console.warn("MR1 could not resolve the selected environment", err);
  }
  return process.platform === "win32" ? "python" : "python3";
}

function html(view) {
  const asset = (name) =>
    view.asWebviewUri(Uri.file(path.join(__dirname, name))).toString();
  return readFileSync(path.join(__dirname, "index.html"), "utf8")
    .replaceAll("$origin", view.cspSource)
    .replace("$css", asset("player.css"))
    .replace("$js", asset("player.js"));
}

function activate(context) {
  const log = window.createOutputChannel("MR1");
  const problems = vscode.languages.createDiagnosticCollection("MR1");
  const marker = window.createTextEditorDecorationType({
    isWholeLine: true,
    backgroundColor: new vscode.ThemeColor("editor.rangeHighlightBackground"),
    borderWidth: "0 0 0 2px",
    borderStyle: "solid",
    borderColor: new vscode.ThemeColor("focusBorder"),
  });
  let current,
    request = 0;
  const command = (name, action) =>
    vscode.commands.registerCommand("mr1." + name, () =>
      current?.send({ kind: "action", action }),
    );
  context.subscriptions.push(
    command("nextBlock", "next"),
    command("previousBlock", "back"),
    command("pause", "play"),
    log,
    problems,
    marker,
    { dispose: () => current?.panel.dispose() },
    vscode.commands.registerCommand("mr1.example", async () => {
      const content = readFileSync(path.join(__dirname, "radial.py"), "utf8");
      await window.showTextDocument(
        await workspace.openTextDocument({ language: "python", content }),
      );
    }),
    vscode.commands.registerCommand("mr1.play", async () => {
      const doc = window.activeTextEditor?.document;
      if (
        !doc ||
        (![".py", ".seq"].includes(path.extname(doc.fileName).toLowerCase()) &&
          !(doc.isUntitled && doc.languageId === "python"))
      )
        return window.showInformationMessage(
          "Open an MR1 Python script or Pulseq file first.",
        );
      if (doc.isUntitled) {
        await vscode.commands.executeCommand("workbench.action.files.save");
        if (
          !window.activeTextEditor ||
          window.activeTextEditor.document.isUntitled
        )
          return;
        return vscode.commands.executeCommand("mr1.play");
      }
      if (doc.uri.scheme !== "file" || (doc.isDirty && !(await doc.save())))
        return;
      await open(doc);
    }),
    vscode.commands.registerCommand("mr1.snapshot", async () => {
      const frame = vscode.debug.activeStackItem;
      const doc = window.activeTextEditor?.document ?? current?.doc;
      if (
        frame?.frameId == null ||
        !["python", "debugpy"].includes(frame.session.type)
      )
        return window.showInformationMessage(
          "Pause Python and select the frame containing seq or sequence.",
        );
      // Explicitly export the paused value through MR1. No Python source is
      // re-executed and no user expression is interpolated into the request.
      const dir = mkdtempSync(
        path.join(require("node:os").tmpdir(), "mr1-snapshot-"),
      );
      const file = path.join(dir, "paused.seq");
      try {
        const result = await frame.session.customRequest("evaluate", {
          frameId: frame.frameId,
          context: "repl",
          expression: `__import__('mr1.seq',fromlist=['Sequence']).Sequence.write(seq if 'seq' in locals() or 'seq' in globals() else sequence, ${JSON.stringify(file)})`,
        });
        if (!existsSync(file))
          throw new Error(
            result.result ||
              "The Python debugger and MR1 must share a filesystem.",
          );
        await open(doc, { file, dir });
      } catch (err) {
        rmSync(dir, { recursive: true, force: true });
        window.showErrorMessage(
          "Could not export the paused sequence. " + err.message,
        );
      }
    }),
  );
  async function open(doc, snapshot) {
    const id = ++request;
    const python = await interpreter(
      doc?.uri ?? workspace.workspaceFolders?.[0]?.uri,
    );
    if (id !== request) {
      if (snapshot) rmSync(snapshot.dir, { recursive: true, force: true });
      return;
    }
    const previous = current;
    const panel =
      previous?.panel ??
      window.createWebviewPanel(
        "mr1.sequence",
        "MR1",
        { viewColumn: vscode.ViewColumn.Beside, preserveFocus: true },
        {
          enableScripts: true,
          retainContextWhenHidden: true,
          localResourceRoots: [Uri.file(__dirname)],
        },
      );
    previous?.dispose();
    panel.title = snapshot
      ? "MR1 · Paused snapshot"
      : "MR1 · " + path.basename(doc.fileName);
    panel.reveal(panel.viewColumn, true);
    current = play(
      panel,
      doc,
      python,
      previous?.doc === doc && !snapshot && !previous.snapshot,
      snapshot,
    );
    vscode.commands.executeCommand("setContext", "mr1.active", true);
  }

  // Listeners and worker belong to a single run, even when the panel is reused.
  function play(panel, doc, python, sameFile, snapshot) {
    const view = panel.webview;
    const column =
      window.visibleTextEditors.find((editor) => editor.document === doc)
        ?.viewColumn ?? vscode.ViewColumn.One;
    let child,
      blocks = [],
      index = 0,
      stale = false,
      error = "";
    const send = (message) => view.postMessage(message);
    const subscriptions = [];
    const sourceFocus = () =>
      vscode.commands.executeCommand(
        "setContext",
        "mr1.sourceFocus",
        !snapshot && window.activeTextEditor?.document === doc,
      );
    sourceFocus();
    const isSource = (document) =>
      document === doc ||
      blocks.some((b) => b.sites.some(([file]) => file === document.fileName));
    function markStale() {
      stale = true;
      problems.clear();
      highlight();
      send({ kind: "stale" });
    }
    function dispose() {
      child?.kill();
      if (snapshot) rmSync(snapshot.dir, { recursive: true, force: true });
      for (const sub of subscriptions) sub.dispose();
      problems.clear();
      for (const editor of window.visibleTextEditors)
        editor.setDecorations(marker, []);
    }
    function sourceStops() {
      // Only unconditional breakpoints can be interpreted without a Python debugger.
      const lines = vscode.debug.breakpoints
        .filter(
          (b) =>
            b.enabled &&
            b instanceof vscode.SourceBreakpoint &&
            !b.condition &&
            !b.hitCondition &&
            !b.logMessage,
        )
        .map((b) => b.location);
      const indices = [];
      for (let i = 0; i < blocks.length; i++) {
        if (
          blocks[i].sites.some(([file, line]) =>
            lines.some(
              (loc) => loc.uri.fsPath === file && loc.range.start.line === line,
            ),
          )
        )
          indices.push(i);
      }
      send({ kind: "breakpoints", indices });
    }
    function highlight(reveal = false) {
      for (const editor of window.visibleTextEditors) {
        const site = blocks[index]?.sites.find(
          ([file]) => file === editor.document.fileName,
        );
        if (reveal === true && site && !stale)
          editor.revealRange(
            editor.document.lineAt(
              Math.min(site[1], editor.document.lineCount - 1),
            ).range,
            vscode.TextEditorRevealType.InCenterIfOutsideViewport,
          );
        editor.setDecorations(
          marker,
          !stale && site
            ? [
                editor.document.lineAt(
                  Math.min(site[1], editor.document.lineCount - 1),
                ).range,
              ]
            : [],
        );
      }
    }
    function receive(line) {
      let data;
      try {
        data = JSON.parse(line);
      } catch {
        log.appendLine(line);
        return;
      }
      if (data.kind === "failure") {
        error = data.error;
        if (!snapshot && !stale && data.line != null) {
          const range = doc.lineAt(
            Math.min(data.line, doc.lineCount - 1),
          ).range;
          problems.set(doc.uri, [
            new vscode.Diagnostic(
              range,
              data.error,
              vscode.DiagnosticSeverity.Error,
            ),
          ]);
          window.visibleTextEditors
            .find((e) => e.document === doc)
            ?.revealRange(
              range,
              vscode.TextEditorRevealType.InCenterIfOutsideViewport,
            );
        }
        return;
      }
      if (data.kind === "sequence") {
        // The serialized snapshot has Pulseq row numbers, not script lines.
        if (snapshot) {
          data.snapshot = true;
          for (const b of data.blocks) b.sites = [];
        }
        blocks = data.blocks;
        sourceStops();
        if (
          !snapshot &&
          workspace.textDocuments.some((d) => d.isDirty && isSource(d))
        )
          markStale();
        if (!snapshot && !stale)
          problems.set(
            doc.uri,
            data.issues.map((issue) => {
              const site = blocks[issue.block]?.sites.find(
                ([file]) => file === doc.fileName,
              );
              return new vscode.Diagnostic(
                doc.lineAt(Math.min(site?.[1] ?? 0, doc.lineCount - 1)).range,
                issue.message,
                vscode.DiagnosticSeverity.Error,
              );
            }),
          );
      }
      send(data);
    }
    function start() {
      log.clear();
      log.appendLine(python + " · " + (snapshot?.file ?? doc.fileName));
      child = spawn(
        python,
        [
          "-u",
          path.join(__dirname, "player.py"),
          snapshot?.file ?? doc.fileName,
        ],
        {
          cwd: snapshot?.dir ?? path.dirname(doc.fileName),
          windowsHide: true,
          env: { ...process.env, PYTHONIOENCODING: "utf-8" },
        },
      );
      child.stderr.setEncoding("utf8").on("data", (text) => {
        error = (error + text).slice(-2000);
        log.append(text);
      });
      child.on("error", (err) => {
        error = err.message;
        log.appendLine(error);
        if (current?.dispose === dispose) send({ kind: "error", error });
      });
      child.stdin.on("error", (err) => log.appendLine(err.message));
      const lines = readline.createInterface({ input: child.stdout });
      lines.on("line", receive);
      subscriptions.push({
        dispose: () => {
          lines.removeListener("line", receive);
          lines.close();
        },
      });
      child.on("close", () => {
        if (current?.dispose === dispose)
          send({
            kind: "error",
            snapshot: !!snapshot,
            error:
              error.trim().split("\n").at(-1) ||
              "Python stopped. Run again to restart.",
          });
      });
    }
    subscriptions.push(
      panel.onDidDispose(() => {
        dispose();
        current = undefined;
        vscode.commands.executeCommand("setContext", "mr1.sourceFocus", false);
        vscode.commands.executeCommand("setContext", "mr1.active", false);
      }),
      vscode.debug.onDidChangeBreakpoints(sourceStops),
      window.onDidChangeVisibleTextEditors(highlight),
      window.onDidChangeActiveTextEditor(sourceFocus),
      workspace.onDidChangeTextDocument(({ document, contentChanges }) => {
        if (contentChanges.length && !snapshot && !stale && isSource(document))
          markStale();
      }),
      window.onDidChangeTextEditorSelection(
        ({ textEditor, selections, kind }) => {
          if (stale || !kind) return;
          const matches = (b) =>
            b.sites.some(
              ([file, line]) =>
                file === textEditor.document.fileName &&
                line === selections[0].active.line,
            );
          if (blocks[index] && !matches(blocks[index])) {
            let i = blocks.findIndex((b, i) => i > index && matches(b));
            if (i < 0) i = blocks.findIndex(matches);
            if (i >= 0) send({ kind: "seek", index: i });
          }
        },
      ),
      view.onDidReceiveMessage(async (m) => {
        if (m.kind === "ready" && !child) start();
        if (m.kind === "rerun" && !snapshot) {
          const helper = workspace.textDocuments.find(
            (d) => d !== doc && d.isDirty && isSource(d),
          );
          if (helper) {
            window.showInformationMessage(
              "Save " + path.basename(helper.fileName) + " before rerunning.",
            );
            await window.showTextDocument(helper, { viewColumn: column });
            return;
          }
          await window.showTextDocument(doc.uri, {
            viewColumn: column,
          });
          await vscode.commands.executeCommand("mr1.play");
        }
        if (m.kind === "log") log.show();
        if (m.kind === "select" && blocks[m.index]) {
          index = m.index;
          highlight(m.reveal);
        }
        if (m.kind === "source" && !stale) {
          const site = blocks[index]?.sites[m.site];
          if (site) {
            const pos = new vscode.Position(site[1], 0);
            await window.showTextDocument(Uri.file(site[0]), {
              viewColumn: column,
              selection: new vscode.Range(pos, pos),
            });
          }
        }
        if (["probe", "simulate"].includes(m.kind) && child?.stdin.writable)
          child.stdin.write(JSON.stringify(m) + "\n");
      }),
    );
    // VS Code can skip reloading identical HTML. Reuse the live page so an
    // edit keeps its zoom, probe and block stops.
    if (view.html) send({ kind: "restart", sameFile });
    else view.html = html(view);
    return { panel, doc, dispose, send, snapshot };
  }
}
module.exports = { activate };
