# Studio API and MCP

Start the studio [locally](README.md#start) or [over HTTPS](README.md#network-access). Set `MR1_STUDIO_PASSWORD`. Python and MCP use `MR1_STUDIO_URL` or localhost on `MR1_STUDIO_PORT` (default 8000).

**Inspection and simulation execute Python with the server user's permissions.** Drafts open without running code.

## Python

Run from the repository root.

```python
import base64
from pathlib import Path
from app.studio import Studio

studio = Studio()  # or Studio(url='https://studio.example:8443')
draft = studio.draft(studio.library()['radial_flash']['code'])
print(draft['url'])
scan = studio.inspect(draft['draft'])
if not scan['issues'] and scan['adc'] and scan['source']:
    res = studio.simulate(draft['draft'], size=64)
    Path('recon.png').write_bytes(base64.b64decode(res['image']))
```

## MCP (stdio)

Run `uv run /path/to/mr1/app/studio_mcp.py`. Call `library`, `create_draft`, `inspect_sequence` or `simulate_and_reconstruct`.

## HTTP

POST with the server’s `Origin` and `Content-Type: application/json`. Authenticate at `/login` with HTTP Basic (`mr1` and password). Keep the cookie and send `token` as `X-MR1-Token`.

- GET `/library` lists examples.
- POST `/api/drafts` with `entry` and `files`.
- POST `/api/read`, `/api/inspect` or `/api/simulate` with `draft`. Simulation accepts `size` 32, 64, 96 or 128.
- POST `/cancel` with `job` to stop a run. POST `/logout` to sign out.
