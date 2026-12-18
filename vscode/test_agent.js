const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const net = require("node:net");
const { inspect, find } = require("./analysis");
const { connect, entry } = require("./bridge");

const scan = {
  blocks: [
    {
      start: 0,
      duration: 1,
      center: 0.5,
      sites: [["seq.py", 2]],
      labels: [],
      waves: {},
    },
    {
      start: 1,
      duration: 3,
      count: 2,
      first: 0,
      sites: [],
      labels: ["LIN 4"],
      waves: {
        Gx: [
          [0, 0],
          [1, 2],
          [2, 2],
          [3, 0],
        ],
      },
    },
  ],
  issues: [{ block: 1, message: "timing" }],
  adc: [2, 3],
  points: [
    [0, 0, 0],
    [1, 0, 0],
  ],
};
test("event queries report source lines and block indices", () => {
  const query = (event) => find(scan, { event, start: 0, limit: 10 }).matches;
  assert.equal(query("RF")[0].source[0].line, 3);
  assert.equal(query("issue")[0].block, 1);
  assert.deepEqual(query("ADC"), query("Gx"));
});
test("waveform summary includes points outside the current page", () => {
  const data = inspect(scan, 1, 1);
  assert.deepEqual(data.trajectory, [[1, 0, 0]]);
  assert.equal(data.waves.Gx.area_mT_ms_m, 4);
  assert.equal(data.waves.Gx.peak_slew_T_m_s, 2);
  assert.throws(() => inspect(scan, 2, 0), /out of range/);
});
test("local adapter authenticates requests and removes the session on disconnect", async (t) => {
  const dir = fs.mkdtempSync(
    path.join(require("node:os").tmpdir(), "mr1-test-"),
  );
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const session = path.join(dir, "session.json");
  const bridge = await connect(dir, (action) => action);
  function call(token, port) {
    return new Promise((resolve, reject) => {
      const client = net.connect(port, "127.0.0.1", () =>
        client.write(JSON.stringify({ token, action: "state" }) + "\n"),
      );
      let data = "";
      client
        .on("data", (chunk) => (data += chunk))
        .on("end", () => resolve(data))
        .on("error", reject);
    });
  }
  try {
    const { port, token } = JSON.parse(fs.readFileSync(session));
    assert.equal(await call("incorrect", port), "");
    assert.equal(JSON.parse(await call(token, port)).result, "state");
    assert.throws(() => entry(__filename, [dir]));
    assert.throws(() => entry(path.join(__dirname, "player.py"), [dir]));
    assert.equal(entry("agent.py", [dir]), bridge.script);
    if (process.platform !== "win32") {
      const root = path.join(dir, "root");
      const alias = path.join(dir, "alias");
      fs.mkdirSync(root);
      fs.symlinkSync(root, alias);
      fs.writeFileSync(path.join(root, "demo.py"), "");
      assert.equal(entry("demo.py", [alias]), path.join(alias, "demo.py"));
      fs.symlinkSync(bridge.script, path.join(root, "outside.py"));
      assert.throws(() => entry("outside.py", [alias]));
    }
  } finally {
    bridge.dispose();
  }
  assert.equal(fs.existsSync(session), false);
});

test("Codex configuration preserves Windows interpreter and script paths", () => {
  const python = String.raw`C:\Users\MR Lab\.venv\Scripts\python.exe`;
  const agent = String.raw`C:\Users\MR Lab\agent.py`;
  const { codex } = require("./bridge").instructions(python, [agent]);
  const [, command, args] = codex.split("\n");
  assert.equal(JSON.parse(command.slice("command = ".length)), python);
  assert.deepEqual(JSON.parse(args.slice("args = ".length)), [agent]);
});
