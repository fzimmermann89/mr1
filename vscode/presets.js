// Only enumerate filenames. Never execute Python while listing simulations or reconstructions.
const fs = require("node:fs");
const path = require("node:path");
const { window, workspace } = require("vscode");

function list(folder) {
  if (!folder) return [];
  try {
    return fs
      .readdirSync(folder, { withFileTypes: true })
      .filter(
        (entry) =>
          entry.isFile() &&
          entry.name.endsWith(".py") &&
          !entry.name.startsWith("_"),
      )
      .map((entry) => entry.name)
      .sort();
  } catch (err) {
    if (err.code !== "ENOENT") window.showWarningMessage(err.message);
    return [];
  }
}
function script(folder, name) {
  if (!name.endsWith(".py")) return;
  if (!list(folder).includes(name))
    throw Error("Saved script missing. Choose another file.");
  const file = path.join(folder, name);
  if (
    workspace.textDocuments.some(
      (doc) => doc.isDirty && path.relative(doc.uri.fsPath, file) === "",
    )
  )
    throw Error("Save " + name + " before running it.");
  return file;
}
async function open(folder, { method, options, simulation }) {
  const kind = simulation ? "simulation" : "reconstruction";
  if (simulation) method = simulation;
  if (!folder) throw Error("Open a workspace folder to store Python scripts.");
  if (method.endsWith(".py")) {
    if (!list(folder).includes(method)) throw Error("Script not found.");
    return path.join(folder, method);
  }
  const target = (s) => path.join(folder, s.endsWith(".py") ? s : s + ".py");
  let suggestion = method + ".py";
  for (let n = 2; fs.existsSync(target(suggestion)); n++)
    suggestion = method + "_" + n + ".py";
  const name = await window.showInputBox({
    title: `Save ${kind} as Python`,
    prompt: folder,
    value: suggestion,
    validateInput: (s) => {
      if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]*(\.py)?$/.test(s))
        return "Use letters, numbers, underscores or hyphens.";
      return fs.existsSync(target(s)) ? "Choose an unused filename." : null;
    },
  });
  if (!name) return;
  const file = target(name);
  const builtins = path.join(__dirname, kind + "s");
  const source =
    !simulation && method === "direct_reconstruction" && options.dcf === "pipe"
      ? "pipe"
      : method;
  if (!list(builtins).includes(source + ".py")) throw Error("Unknown script.");
  await fs.promises.mkdir(folder, { recursive: true });
  await fs.promises.copyFile(
    path.join(builtins, source + ".py"),
    file,
    fs.constants.COPYFILE_EXCL,
  );
  return file;
}
module.exports = { open, list, script };
