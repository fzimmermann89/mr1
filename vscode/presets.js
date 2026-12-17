// Only enumerate filenames. Custom Python runs on an explicit reconstruction.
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
    throw Error("Saved reconstruction missing. Refresh the list.");
  const file = path.join(folder, name);
  if (
    workspace.textDocuments.some(
      (doc) => doc.uri.fsPath === file && doc.isDirty,
    )
  )
    throw Error("Save " + name + " before running it.");
  return file;
}
async function open(folder, { method, options }) {
  if (!folder) throw Error("Open a workspace folder to store reconstructions.");
  if (method.endsWith(".py")) {
    if (!list(folder).includes(method))
      throw Error("Reconstruction not found.");
    return path.join(folder, method);
  }
  const name = await window.showInputBox({
    title: "Save reconstruction as Python",
    prompt: folder,
    value: method + ".py",
    validateInput: (s) =>
      /^[a-zA-Z0-9][a-zA-Z0-9_-]*(\.py)?$/.test(s)
        ? null
        : "Use letters, numbers, underscores or hyphens.",
  });
  if (!name) return;
  const file = path.join(folder, name.endsWith(".py") ? name : name + ".py");
  const settings = Object.entries(options).map(([key, value]) => {
    if (!/^[a-zA-Z_]\w*$/.test(key)) throw Error("Invalid parameter name.");
    return "        " + key + "=" + JSON.stringify(value) + ",";
  });
  const source = `from mr1_player_reco import run


def reconstruct(kdata):
    """Return MR2 IData or a tensor ending in (y, x)."""
    return run(
        kdata,
        ${JSON.stringify(method)},
${settings.join("\n")}
    )
`;
  await fs.promises.mkdir(folder, { recursive: true });
  await fs.promises.writeFile(file, source, { flag: "wx" });
  return file;
}
module.exports = { open, list, script };
