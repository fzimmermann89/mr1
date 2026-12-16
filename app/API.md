# Studio API and MCP

Use the [running studio](README.md#start) on the same machine. Set `MR1_STUDIO_PASSWORD` in the client environment to the studio password and `MR1_STUDIO_PORT` to the server port (default `8000`, demo `8080`). Keep credentials out of prompts and source control.

**Inspection and simulation execute Python with the server user's permissions.** Only give trusted clients access. Creating and reading a draft never execute it.

## Python

From the repository root, use the standard-library [client](studio.py).

```python
import base64
from pathlib import Path
from app.studio import Studio

studio = Studio()
source = """from mr1.library import radial_flash
from params import angle
seq = radial_flash(flip_angle=angle, n_spokes=32, n_readout=64, n_dummy_excitations=0)
"""
draft = studio.draft(source, name='demo.py', files={'params.py': 'angle = 9\n'})
print(draft['url'])  # Open in a new browser tab to edit.
scan = studio.inspect(draft['draft'])
print(scan['duration'], len(scan['blocks']), scan['issues'])
if not scan['issues'] and scan['adc'] and scan['source']:
    result = studio.simulate(draft['draft'], size=64)
    Path('reconstruction.png').write_bytes(base64.b64decode(result['image']))
```

For Pulseq text use `studio.draft(text, name="scan.seq")`. For a built-in sequence use `studio.draft(studio.library()["radial_flash"]["code"])`.

The draft ID refers to the submitted snapshot. The editor opens a separate copy that survives reloads in that tab through session storage. Edits there do not change the API snapshot. Use Run or Simulate in the editor for those edits, or submit a new snapshot from your client. Download the files to keep them. Server snapshots expire after an hour or a restart. The server evicts older snapshots above 32 drafts or 64 MiB total source text.

## MCP over stdio

Configure your client to launch the following server with the password and port supplied through its environment. Use the absolute path to this checkout. `uv` installs the MCP SDK separately from the simulator.

```json
{
  "mcpServers": {
    "mr1": {
      "command": "uv",
      "args": ["run", "/absolute/path/to/mr1/app/studio_mcp.py"]
    }
  }
}
```

1. Call `library()` to list examples or `library(name="radial_flash")` for source.
2. Call `create_draft(text, name="scan.py", files={})` with optional sibling files. Return the editor URL to the user.
3. Pass the returned `draft` ID to `inspect_sequence(draft, first_block=0, count=4)` for timing, ADC counts, issues and up to 50 blocks. Block indices start at zero.
4. Call `simulate_and_reconstruct(draft, size=64)` for the device, matrix, readout counts and inline PNGs of the reconstruction, phantom and log signal.

## HTTP

Send JSON to the loopback server. Set `Origin` to the exact server origin, e.g. `http://127.0.0.1:8080`, and `Content-Type: application/json` on POST. Sign in with an empty POST to `/login` using HTTP Basic credentials for username `mr1`. Retain the session cookie and send the returned `token` as `X-MR1-Token` on subsequent POSTs. POST `/logout` revokes the session.

| Endpoint | JSON input | Output |
| --- | --- | --- |
| GET `/library` | None | Example names mapped to title and code |
| POST `/api/drafts` | `{"entry":"scan.py","files":{"scan.py":"…"}}` | `draft`, editor `url`, `expires_in` in seconds |
| POST `/api/read` | `{"draft":"…"}` | Original entry and files |
| POST `/api/inspect` | Draft ID object or entry and files | Duration and timing in ms, blocks, waves, ADC times, trajectory, issues, notes, Pulseq source and log |
| POST `/api/simulate` | Same as inspect, optional `size` | Base64 PNG strings `image`, `phantom`, `kspace`, plus `shape`, `readouts`, `device` and `log` |
| POST `/cancel` | `{"job":"client-chosen-id"}` | Empty JSON object |

Pass an optional unique string `job` in the inspection or simulation request to allow cancellation from another connection. Simulation runs a fresh inspection and uses its Pulseq export. It requires a valid single 2D acquisition with ADC samples. The phantom grid accepts 32, 64 (default), 96 or 128. The trajectory determines reconstruction dimensions. Each worker stage has a 180-second timeout. At most two jobs run concurrently. Requests accept up to 64 flat Python or Pulseq files and 32 MiB of JSON. Input and worker errors return HTTP 400 with an `error` message. An expired session returns 401.
