// One editor companion and one Python process per playback session.
const analysis = require("./analysis");
const bridge = require("./bridge");
const vscode = require("vscode");
const { promisify } = require("node:util");
const { spawn, execFile } = require("node:child_process");
const {
  readFileSync,
  mkdtempSync,
  rmSync,
  existsSync,
  statSync,
} = require("node:fs");
const presets = require("./presets");
const path = require("node:path");
const readline = require("node:readline");
const { window, workspace, Uri } = vscode;

function samePath(a, b) {
  return (
    a === b ||
    (process.platform === "win32" && a.toLowerCase() === b.toLowerCase())
  );
}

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
  const windows = process.platform === "win32";
  const root = uri && workspace.getWorkspaceFolder(uri);
  if (root) {
    const local = path.join(
      root.uri.fsPath,
      ".venv",
      windows ? "Scripts/python.exe" : "bin/python",
    );
    if (existsSync(local)) return local;
  }
  return windows ? "python" : "python3";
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
  let connection;
  const setup = window.createOutputChannel("MR1 AI");

  // Only release VSIXs contain wheels. Ask once per interpreter before changing it.
  const wheels = path.join(__dirname, "wheels");
  const version = context.extension.packageJSON.version;
  const checked = new Set();

  async function ensurePackage(python, explicit = false) {
    if (!existsSync(wheels)) {
      if (explicit)
        window.showInformationMessage(
          "Install MR1 from your source checkout. Release VSIXs include wheels.",
        );
      return true;
    }
    if (!explicit && checked.has(python)) return true;
    try {
      if (!explicit) {
        const { stdout } = await promisify(execFile)(
          python,
          [
            "-c",
            "from importlib.metadata import distributions; print(next((d.version for d in distributions() if d.name == 'mrone'), 'missing'))",
          ],
          { windowsHide: true },
        );
        const installed = stdout.trim();
        if (installed === version) {
          checked.add(python);
          return true;
        }
        const choice = await window.showInformationMessage(
          `MR1 Python package: ${installed}. Install mrone[ai] ${version} into ${python}?`,
          "Install",
          "Use current environment",
        );
        if (!choice) return false;
        if (choice !== "Install") {
          checked.add(python);
          return true;
        }
      }
      log.clear();
      log.appendLine("Installing mrone[ai] " + version + " into " + python);
      const args = [
        "-m",
        "pip",
        "install",
        "--quiet",
        "--find-links",
        wheels,
        "--only-binary=mrone",
        `mrone[ai]==${version}`,
        "mrtwo>=0.261213",
      ];
      await window.withProgress(
        {
          location: vscode.ProgressLocation.Notification,
          title: "Installing MR1 " + version + "…",
        },
        () => promisify(execFile)(python, args, { windowsHide: true }),
      );
      checked.add(python);
      const download = "Download BrainWeb subject";
      window
        .showInformationMessage(
          "Installed MR1 " +
            version +
            " into " +
            python +
            ". Optional BrainWeb phantom (up to 630 MB on disk).",
          download,
        )
        .then((choice) => {
          if (choice === download) downloadBrainweb(python);
        });
      return true;
    } catch (error) {
      log.appendLine(error.message);
      log.show(true);
      window.showErrorMessage(
        "Check Python: Select Interpreter. See MR1 output for details.",
      );
      return false;
    }
  }

  // Run separately so a slow or unavailable data server never blocks Play.
  let brainwebDownload;
  function downloadBrainweb(python) {
    brainwebDownload ??= window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: "Preparing one BrainWeb subject…",
      },
      async () => {
        try {
          const script = path.join(__dirname, "simulations", "brainweb.py");
          await promisify(execFile)(python, [script], {
            windowsHide: true,
          });
          window.showInformationMessage(
            "BrainWeb is ready. Select it in Reconstruction.",
          );
        } catch (error) {
          log.appendLine(error.message);
          log.show(true);
          window.showErrorMessage(
            "BrainWeb download failed. See MR1 output for details.",
          );
        } finally {
          brainwebDownload = undefined;
        }
      },
    );
    return brainwebDownload;
  }

  function disconnect() {
    connection?.then((service) => service.dispose());
    connection = undefined;
    setup.clear();
    setup.appendLine("Disconnected.");
  }
  async function agent(action, args) {
    if (!workspace.isTrusted) throw Error("Trust the workspace first.");
    if (action === "play") {
      const roots = workspace.workspaceFolders.map(
        (folder) => folder.uri.fsPath,
      );
      const doc = await workspace.openTextDocument(
        Uri.file(bridge.entry(args.file, roots)),
      );
      if (doc.isDirty) throw Error("Save the script before playing.");
      await window.showTextDocument(doc, {
        viewColumn: vscode.ViewColumn.One,
        preserveFocus: false,
      });
      const run = await open(doc);
      if (!run) throw Error("Another sequence opened.");
      return run.call("play", {});
    }
    if (!current) throw Error("Play a sequence first.");
    if (!current.snapshot && !workspace.getWorkspaceFolder(current.doc.uri))
      throw Error("Play a sequence inside this workspace.");
    if (
      args.show !== false &&
      [
        "focus",
        "states",
        "probe",
        "simulate",
        "image",
        "zoom",
        "seek",
        "measure",
      ].includes(action)
    )
      current.panel.reveal(current.panel.viewColumn, true);
    return current.call(action, args);
  }
  async function connect() {
    if (
      !context.storageUri ||
      !workspace.workspaceFolders?.length ||
      !workspace.isTrusted
    )
      return window.showErrorMessage("Open a trusted workspace folder first.");
    const root = workspace.workspaceFolders[0].uri;
    try {
      const python = await interpreter(root);
      if (!(await ensurePackage(python))) return;
      const { command, args } = await window.withProgress(
        {
          location: vscode.ProgressLocation.Notification,
          title: "Checking MR1 MCP…",
        },
        () => bridge.launcher(python),
      );
      connection ??= bridge
        .connect(context.storageUri.fsPath, agent)
        .catch((err) => {
          connection = undefined;
          throw err;
        });
      const service = await connection;
      const { codex, claude } = bridge.instructions(command, [
        ...args,
        service.script,
      ]);
      setup.clear();
      setup.appendLine("Codex · .codex/config.toml in this trusted project");
      setup.appendLine(codex);
      setup.appendLine("Claude Code · run in the workspace folder");
      setup.appendLine(claude);
      setup.appendLine(
        "\nRestart the client after setup. Keep these machine-specific paths local.",
      );
      const choice = await window.showInformationMessage(
        "MR1 MCP is listening. Connected agents can run workspace scripts. Use MR1: Disconnect AI to stop.",
        "Set up Codex",
        "Copy Claude command",
        "Show instructions",
      );
      if (choice === "Show instructions") setup.show();
      if (choice === "Copy Claude command")
        await vscode.env.clipboard.writeText(claude);
      if (choice !== "Set up Codex") return;

      const dir = Uri.joinPath(root, ".codex");
      const file = Uri.joinPath(dir, "config.toml");
      await workspace.fs.createDirectory(dir);
      if (!existsSync(file.fsPath)) {
        const create = new vscode.WorkspaceEdit();
        create.createFile(file, { ignoreIfExists: true });
        if (!(await workspace.applyEdit(create)))
          throw Error("Could not create .codex/config.toml.");
      }
      const doc = await workspace.openTextDocument(file);
      if (doc.getText().replaceAll("\r\n", "\n").includes(codex.trim()))
        return window.showInformationMessage(
          "MR1 is already configured for this project.",
        );
      if (doc.isDirty || /mcp_servers\s*\.\s*["']?mr1\b/.test(doc.getText())) {
        await window.showTextDocument(doc);
        setup.show(true);
        return window.showWarningMessage(
          "Check the existing Codex configuration against the MR1 AI output.",
        );
      }
      const edit = new vscode.WorkspaceEdit();
      edit.insert(file, doc.lineAt(doc.lineCount - 1).range.end, "\n" + codex);
      if (!(await workspace.applyEdit(edit)) || !(await doc.save()))
        throw Error("Could not save .codex/config.toml.");
      window.showInformationMessage(
        "Restart Codex in this trusted project to load MR1. Keep .codex/config.toml local.",
      );
    } catch (error) {
      window.showErrorMessage(error.message);
    }
  }
  const command = (name, action) =>
    vscode.commands.registerCommand("mr1." + name, () =>
      current?.send({ kind: "action", action }),
    );
  context.subscriptions.push(
    vscode.commands.registerCommand("mr1.install", async () => {
      const uri =
        window.activeTextEditor?.document.uri ??
        workspace.workspaceFolders?.[0]?.uri;
      await ensurePackage(await interpreter(uri), true);
    }),
    vscode.commands.registerCommand("mr1.downloadBrainweb", async () => {
      const uri =
        current?.doc?.uri ??
        window.activeTextEditor?.document.uri ??
        workspace.workspaceFolders?.[0]?.uri;
      return downloadBrainweb(await interpreter(uri));
    }),
    vscode.commands.registerCommand("mr1.connect", connect),
    vscode.commands.registerCommand("mr1.disconnect", disconnect),
    { dispose: () => connection?.then((service) => service.dispose()) },
    setup,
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
      const doc =
        window.activeTextEditor?.document ??
        (current?.panel.active && !current.snapshot
          ? await workspace.openTextDocument(current.doc.uri)
          : undefined);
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
      if (doc.uri.scheme !== "file")
        return window.showInformationMessage(
          "Open the working file to play this sequence.",
        );
      if (doc.isDirty && !(await doc.save())) return;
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
          expression: `(seq if isinstance(locals().get('seq', globals().get('seq')), __import__('mr1.seq',fromlist=['Sequence']).Sequence) else sequence).write(${JSON.stringify(file)})`,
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
    if (!snapshot && !(await ensurePackage(python))) return;
    if (id !== request) {
      if (snapshot) rmSync(snapshot.dir, { recursive: true, force: true });
      return;
    }
    const previous = current;
    const sameFile =
      !!previous &&
      !snapshot &&
      !previous.snapshot &&
      samePath(previous.doc.fileName, doc.fileName);
    if (sameFile && previous?.reload(python)) return previous;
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
    current = play(panel, doc, python, sameFile, snapshot);
    vscode.commands.executeCommand("setContext", "mr1.active", true);
    return current;
  }

  // Reuse the interpreter only for an idle player on the same document.
  function play(panel, doc, python, sameFile, snapshot) {
    const view = panel.webview;
    const config = () => workspace.getConfiguration("mr1", doc?.uri);
    const root =
      (doc && workspace.getWorkspaceFolder(doc.uri)?.uri.fsPath) ??
      workspace.workspaceFolders?.[0]?.uri.fsPath ??
      (doc && path.dirname(doc.fileName));
    const folder = () =>
      root && path.resolve(root, config().get("reconstructionFolder"));
    const simulationFolder = () =>
      root && path.resolve(root, config().get("simulationFolder"));
    const scripts = () => ({
      saved: presets.list(folder()),
      savedSimulations: presets.list(simulationFolder()),
    });
    const refresh = (extra = {}) =>
      send({ kind: "saved", ...scripts(), ...extra });
    const column =
      window.visibleTextEditors.find((editor) => editor.document === doc)
        ?.viewColumn ?? vscode.ViewColumn.One;
    let child,
      outstanding = 1,
      scan,
      blocks = [],
      index = 0,
      stale = false,
      error = "";
    const send = (message) => view.postMessage(message);
    // Only one agent call can be in flight. Replies belong to this playback
    // session, so closing the panel or rerunning cannot return another scan.
    let pending;
    function finish({ error, result }) {
      if (!pending) return;
      clearTimeout(pending.timer);
      if (error) pending.reject(Error(error));
      else
        pending.resolve({
          file: snapshot ? "Paused snapshot" : doc.fileName,
          ...result,
        });
      pending = undefined;
      if (queued) scheduleReplay();
    }
    function call(action, args) {
      // An agent may edit files outside VS Code immediately before asking about them.
      if (scan && !stale && [...sources.keys()].some(changedOnDisk))
        markStale();
      if (["inspect", "find"].includes(action)) {
        if (!scan || stale) throw Error("Play the updated sequence first.");
        if (action === "inspect")
          return analysis.inspect(scan, args.block ?? index, args.offset);
        return analysis.find(scan, args);
      }
      if (["methods", "simulate", "simulations"].includes(action)) refresh();
      return new Promise((resolve, reject) => {
        if (pending) return reject(Error("Player busy."));
        const id = require("node:crypto").randomUUID();
        const timer = setTimeout(
          () => finish({ error: "Player timed out." }),
          170000,
        );
        pending = { id, resolve, reject, timer, action };
        if (action !== "play") send({ kind: "agent", id, action, args });
      });
    }
    const subscriptions = [];
    const isEntry = (document) =>
      !!document &&
      !!doc &&
      document.uri.scheme === "file" &&
      samePath(document.fileName, doc.fileName);
    const sourceFocus = () =>
      vscode.commands.executeCommand(
        "setContext",
        "mr1.sourceFocus",
        !snapshot && isEntry(window.activeTextEditor?.document),
      );
    sourceFocus();
    const sources = new Map();
    const modified = (file) =>
      statSync(file, { throwIfNoEntry: false })?.mtimeMs;
    const changedOnDisk = (file) =>
      sources.has(file) && sources.get(file) !== modified(file);
    const isSource = (document) =>
      isEntry(document) ||
      sources.has(document.fileName) ||
      blocks.some((b) =>
        b.sites.some(([file]) => samePath(file, document.fileName)),
      );
    function markStale() {
      stale = true;
      problems.clear();
      highlight();
      send({ kind: "stale" });
    }
    // Coalesce Save All and wait for an in-flight probe or simulation to finish.
    let queued = false,
      timer;
    function scheduleReplay() {
      clearTimeout(timer);
      timer = setTimeout(async () => {
        if (!queued || outstanding || pending || !stale || current?.doc !== doc)
          return;
        if (workspace.textDocuments.some((d) => d.isDirty && isSource(d)))
          return;
        const selected = await interpreter(doc.uri);
        if (queued && !pending && current?.reload === reload)
          reload(selected, false);
      }, 200);
    }
    function reload(interpreter, reveal = true) {
      if (interpreter !== python || outstanding || !child?.stdin.writable)
        return false;
      queued = false;
      finish({ error: "Playback session ended." });
      for (const file of sources.keys()) sources.set(file, modified(file));
      scan = undefined;
      blocks = [];
      index = 0;
      stale = false;
      error = "";
      problems.clear();
      highlight();
      log.clear();
      log.appendLine(python + " · " + doc.fileName);
      if (reveal) panel.reveal(panel.viewColumn, true);
      send({ kind: "restart", sameFile: true });
      outstanding++;
      child.stdin.write('{"kind":"reload"}\n');
      return true;
    }
    function dispose() {
      queued = false;
      clearTimeout(timer);
      finish({ error: "Playback session ended." });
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
              (loc) =>
                samePath(loc.uri.fsPath, file) && loc.range.start.line === line,
            ),
          )
        )
          indices.push(i);
      }
      send({ kind: "breakpoints", indices });
    }
    function highlight(reveal = false) {
      for (const editor of window.visibleTextEditors) {
        const site = blocks[index]?.sites.find(([file]) =>
          samePath(file, editor.document.fileName),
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
      if (!data?.kind) return;
      outstanding--;
      if (queued && !outstanding) scheduleReplay();
      if (data.kind === "failure") {
        for (const file of data.imports)
          sources.set(Uri.file(file).fsPath, modified(file));
        error = data.error;
        const location =
          data.line == null ? "" : `${doc.fileName}:${data.line + 1}\n`;
        finish({ error: location + (data.detail || error) });
        send({ kind: "error", error, snapshot: !!snapshot });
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
        data.agentPlay = pending?.action === "play";
        sources.clear();
        if (!snapshot) {
          for (const file of [doc.fileName, ...data.imports]) {
            const name = Uri.file(file).fsPath;
            sources.set(name, modified(name));
          }
        }
        delete data.imports;
        Object.assign(data, scripts());
        data.defaultMethod = config().get("reconstruction");
        scan = data;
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
              const site = blocks[issue.block]?.sites.find(([file]) =>
                samePath(file, doc.fileName),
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
          snapshot?.dir ?? root,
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
      function stopped(message) {
        stale = true;
        finish({ error: message });
        if (current?.dispose === dispose)
          send({ kind: "error", error: message, snapshot: !!snapshot });
      }
      child.on("error", (err) => {
        log.appendLine(err.message);
        child.off("close", onClose);
        stopped(err.message);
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
      function onClose() {
        stopped(error.trim().split("\n").at(-1) || "Python stopped.");
      }
      child.on("close", onClose);
    }
    if (!snapshot) {
      const watcher = workspace.createFileSystemWatcher("**/*.{py,seq}");
      const check = (uri) => {
        if (!stale && changedOnDisk(uri.fsPath)) markStale();
        const dir = path.dirname(uri.fsPath);
        if (dir === folder() || dir === simulationFolder())
          refresh({ simulationChanged: dir === simulationFolder() });
      };
      watcher.onDidChange(check);
      watcher.onDidCreate(check);
      watcher.onDidDelete(check);
      subscriptions.push(
        watcher,
        workspace.onDidOpenTextDocument((document) => {
          if (isEntry(document)) doc = document;
        }),
        workspace.onDidSaveTextDocument((document) => {
          if (
            stale &&
            isSource(document) &&
            workspace.getConfiguration("mr1", doc.uri).get("replayOnSave")
          ) {
            queued = true;
            scheduleReplay();
          }
        }),
      );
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
                samePath(file, textEditor.document.fileName) &&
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
        if (
          m.kind === "reply" &&
          pending &&
          (m.id === pending.id ||
            (m.id === "loaded" && pending.action === "play"))
        )
          finish(m);
        if (m.kind === "ready" && !child) start();
        if (m.kind === "rerun" && !snapshot) {
          const helper = workspace.textDocuments.find(
            (d) => !isEntry(d) && d.isDirty && isSource(d),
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
        if (m.kind === "cancelSimulation" && child) {
          error = "Simulation cancelled. Play again to restart Python.";
          child.kill();
        }
        if (m.kind === "editMethod") {
          try {
            const file = await presets.open(
              m.simulation ? simulationFolder() : folder(),
              m,
            );
            if (file) {
              await window.showTextDocument(Uri.file(file), {
                viewColumn: column,
              });
              refresh({
                [m.simulation ? "selectSimulation" : "select"]:
                  path.basename(file),
              });
            }
          } catch (err) {
            refresh();
            window.showErrorMessage(err.message);
          }
        }
        if (m.kind === "refreshMethods") refresh();
        if (
          ["states", "probe", "simulate", "measure"].includes(m.kind) &&
          child?.stdin.writable
        ) {
          if (m.kind === "simulate") {
            let stage = "simulation";
            try {
              m.simulationScript = presets.script(
                simulationFolder(),
                m.simulation,
              );
              stage = "reconstruction";
              m.script = presets.script(folder(), m.method);
            } catch (err) {
              refresh();
              send({ kind: m.kind, id: m.id, stage, error: err.message });
              return;
            }
          }
          outstanding++;
          child.stdin.write(JSON.stringify(m) + "\n");
        }
      }),
    );
    // VS Code can skip reloading identical HTML. Reuse the live page so an
    // edit keeps its zoom, probe and block stops.
    if (view.html) send({ kind: "restart", sameFile });
    else view.html = html(view);
    return {
      panel,
      get doc() {
        return doc;
      },
      dispose,
      send,
      snapshot,
      call,
      reload,
    };
  }
}
module.exports = { activate };
