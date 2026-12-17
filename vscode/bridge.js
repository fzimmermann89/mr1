// Only the opt-in workspace adapter knows the per-window connection secret.
const { randomBytes } = require("node:crypto");
const fs = require("node:fs");
const net = require("node:net");
const path = require("node:path");

function connect(directory, handle) {
  fs.mkdirSync(directory, { recursive: true, mode: 0o700 });
  const script = path.join(directory, "agent.py");
  fs.copyFileSync(path.join(__dirname, "agent.py"), script);
  const session = path.join(directory, "session.json");
  const token = randomBytes(32).toString("hex");
  let busy = false;
  const server = net.createServer((socket) => {
    socket.setTimeout(5000, () => socket.destroy());
    socket.on("error", () => socket.destroy());
    let line = "";
    socket.setEncoding("utf8").on("data", async (chunk) => {
      line += chunk;
      if (line.length > 16384) return socket.destroy();
      if (!line.includes("\n")) return;
      socket.removeAllListeners("data");
      socket.setTimeout(0);
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        return socket.destroy();
      }
      if (message?.token !== token || !server.listening)
        return socket.destroy();
      if (busy)
        return socket.end('{"error":"Player busy. Try again shortly."}\n');
      busy = true;
      try {
        const result = await handle(message.action, message.args);
        socket.end(JSON.stringify({ result }) + "\n");
      } catch (err) {
        socket.end(JSON.stringify({ error: err.message }) + "\n");
      } finally {
        busy = false;
      }
    });
  });
  return new Promise((resolve, reject) => {
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      try {
        fs.writeFileSync(
          session,
          JSON.stringify({ port: server.address().port, token }),
          { mode: 0o600 },
        );
        resolve({
          script,
          dispose() {
            server.close();
            fs.rmSync(session, { force: true });
          },
        });
      } catch (err) {
        server.close();
        reject(err);
      }
    });
  });
}

// Resolve symlinks before deciding whether an agent may run a workspace file.
function entry(file, roots) {
  if (!file || !roots.length)
    throw Error("Open a workspace folder and specify a file.");
  const name = fs.realpathSync(path.resolve(roots[0], file));
  if (
    !/\.(py|seq)$/i.test(name) ||
    !roots.some((root) => {
      const rel = path.relative(fs.realpathSync(root), name);
      return !path.isAbsolute(rel) && rel.split(path.sep)[0] !== "..";
    }) ||
    !fs.statSync(name).isFile()
  )
    throw Error("Choose a .py or .seq file inside this workspace.");
  return name;
}
module.exports = { connect, entry };
