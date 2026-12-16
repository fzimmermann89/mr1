import * as monaco from "monaco-editor/esm/vs/editor/edcore.main.js";

// Monaco positions start at one. Pyright uses zero-based LSP positions.
const range = ({ start, end }) =>
  new monaco.Range(
    start.line + 1,
    start.character + 1,
    end.line + 1,
    end.character + 1,
  );
const position = (p) => ({ line: p.lineNumber - 1, character: p.column - 1 });
const severity = [
  null,
  monaco.MarkerSeverity.Error,
  monaco.MarkerSeverity.Warning,
  monaco.MarkerSeverity.Info,
  monaco.MarkerSeverity.Hint,
];
const kinds = [
  "Text",
  "Text",
  "Method",
  "Function",
  "Constructor",
  "Field",
  "Variable",
  "Class",
  "Interface",
  "Module",
  "Property",
  "Unit",
  "Value",
  "Enum",
  "Keyword",
  "Snippet",
  "Color",
  "File",
  "Reference",
  "Folder",
  "EnumMember",
  "Constant",
  "Struct",
  "Event",
  "Operator",
  "TypeParameter",
];

/** Attach language services and return a way to leave read-only source navigation. */
export function connectPython({
  editor,
  models,
  activate,
  post,
  report,
  persist,
}) {
  const saveButton = document.getElementById("save-file");
  const indicator = document.getElementById("language");
  const bar = document.getElementById("source-bar");
  const path = document.getElementById("source-path");
  const definition = document.getElementById("definition");
  // Keep library definitions separate from editable files and worker inputs.
  const sources = new Map();
  const history = [];
  function display(model, state) {
    const source = sources.has(model.uri.path.slice(1));
    bar.hidden = !source;
    path.textContent = source ? model.uri.path.slice(1) : "";
    path.title = path.textContent;
    saveButton.hidden = source;
    editor.updateOptions({ readOnly: source });
    editor.setModel(model);
    if (state) editor.restoreViewState(state);
    editor.focus();
  }
  function back() {
    const previous = history.pop();
    if (previous) display(previous.model, previous.state);
  }
  function closeSource() {
    if (!history.length) return;
    history.length = 1;
    back();
  }
  document.getElementById("source-back").onclick = back;
  document.getElementById("source-close").onclick = closeSource;
  definition.onclick = () => {
    editor.focus();
    editor.trigger("toolbar", "editor.action.revealDefinition", {});
  };
  const python = (model) => model?.getLanguageId() === "python";
  async function send(method, model, p) {
    const files = {};
    for (const [name, item] of models)
      if (python(item)) files[name] = item.getValue();
    const entry = model.uri.path.slice(1);
    const data = await post("/language", {
      files,
      entry,
      method,
      position: p && position(p),
    });
    return data.result;
  }
  const provider = monaco.languages;
  provider.registerCompletionItemProvider("python", {
    triggerCharacters: ["."],
    async provideCompletionItems(model, p, context, token) {
      const result = await send("completion", model, p);
      if (!result || token.isCancellationRequested) return;
      const word = model.getWordUntilPosition(p);
      const fallback = new monaco.Range(
        p.lineNumber,
        word.startColumn,
        p.lineNumber,
        p.column,
      );
      return {
        suggestions: (result.items || result).map((item) => ({
          label: item.label,
          insertText: item.textEdit?.newText || item.insertText || item.label,
          detail: item.detail,
          sortText: item.sortText,
          kind: provider.CompletionItemKind[kinds[item.kind] || "Text"],
          range: item.textEdit?.range ? range(item.textEdit.range) : fallback,
        })),
      };
    },
  });
  provider.registerHoverProvider("python", {
    async provideHover(model, p) {
      const info = await send("hover", model, p);
      if (info?.contents)
        return {
          contents: [{ value: info.contents.value || String(info.contents) }],
          range: info.range && range(info.range),
        };
    },
  });
  provider.registerSignatureHelpProvider("python", {
    signatureHelpTriggerCharacters: ["(", ","],
    async provideSignatureHelp(model, p) {
      const value = await send("signatureHelp", model, p);
      if (value?.signatures?.length)
        return {
          value: { activeSignature: 0, activeParameter: 0, ...value },
          dispose() {},
        };
    },
  });
  provider.registerDefinitionProvider("python", {
    async provideDefinition(model, p) {
      const found = await send("definition", model, p);
      return found.flatMap((loc) => {
        if (loc.source !== undefined && !sources.has(loc.name)) {
          const uri = monaco.Uri.file("/" + loc.name);
          sources.set(
            loc.name,
            monaco.editor.createModel(loc.source, "python", uri),
          );
        }
        const target = sources.get(loc.name) || models.get(loc.name);
        return target ? [{ uri: target.uri, range: range(loc.range) }] : [];
      });
    },
  });
  monaco.editor.registerEditorOpener({
    openCodeEditor(_, resource, selection) {
      const name = resource.path.slice(1);
      if (sources.has(name)) {
        history.push({
          model: editor.getModel(),
          state: editor.saveViewState(),
        });
        display(sources.get(name));
      } else if (models.has(name)) activate(name);
      else return false;
      if (selection) {
        const p = selection.startLineNumber
          ? {
              lineNumber: selection.startLineNumber,
              column: selection.startColumn,
            }
          : selection;
        editor.setPosition(p);
        editor.revealPositionInCenter(p);
      }
      editor.focus();
      return true;
    },
  });
  let timer,
    revision = 0;
  function check() {
    const model = editor.getModel(),
      id = ++revision;
    clearTimeout(timer);
    definition.hidden = !python(model);
    if (!python(model) || !bar.hidden) {
      indicator.textContent = indicator.title = "";
      return;
    }
    timer = setTimeout(async () => {
      try {
        const issues = await send("diagnostics", model);
        if (id !== revision || model.isDisposed()) return;
        monaco.editor.setModelMarkers(
          model,
          "pyright",
          issues.map((issue) => ({
            ...range(issue.range),
            message: issue.message,
            severity: severity[issue.severity] || severity[1],
            source: "Pyright",
          })),
        );
        indicator.textContent = issues.length
          ? "Pyright · " + issues.length
          : "";
        indicator.title = issues.length
          ? issues[0].message
          : "Python language server connected";
      } catch (error) {
        if (id === revision) {
          indicator.textContent = "Pyright offline";
          indicator.title = error.message;
        }
      }
    }, 450);
  }
  editor.onDidChangeModel(check);
  editor.onDidChangeModelContent(check);
  /** Apply Ruff as one undoable edit only if the submitted buffer is still current. */
  async function save() {
    const model = editor.getModel();
    if (!model || saveButton.disabled || !bar.hidden) return;
    saveButton.disabled = true;
    try {
      const version = model.getVersionId();
      if (python(model)) {
        const text = await send("format", model);
        if (model !== editor.getModel() || model.getVersionId() !== version)
          return;
        if (text !== model.getValue()) {
          const cursor = editor.getPosition();
          editor.pushUndoStop();
          editor.executeEdits("ruff", [
            { range: model.getFullModelRange(), text },
          ]);
          editor.pushUndoStop();
          if (cursor) editor.setPosition(cursor);
        }
      }
      persist();
    } catch (error) {
      persist();
      report("Formatting failed. " + error.message);
    } finally {
      saveButton.disabled = false;
    }
  }
  saveButton.onclick = save;
  window.addEventListener(
    "keydown",
    (event) => {
      if (
        (event.ctrlKey || event.metaKey) &&
        !event.altKey &&
        !event.shiftKey &&
        event.key.toLowerCase() === "s"
      ) {
        event.preventDefault();
        save();
      }
    },
    true,
  );
  return closeSource;
}
