# MR1 App API and MCP

Start the app [locally](README.md#start) or [over HTTPS](README.md#network-access). Set `MR1_APP_PASSWORD`. Python and MCP use `MR1_APP_URL` or localhost on `MR1_APP_PORT` (default 8000).

**Inspection and simulation execute Python with the server user's permissions.** Drafts open without running code.

## Python

Run from the repository root.

```python
import base64
from pathlib import Path
from app.server import App

app = App()  # or App(url='https://app.example:8443')
draft = app.draft(app.library()['radial_flash']['code'])
print(draft['url'])
scan = app.inspect(draft['draft'])
if not scan['issues'] and scan['adc'] and scan['source']:
    res = app.simulate(draft['draft'], size=64)
    Path('recon.png').write_bytes(base64.b64decode(res['image']))
```

## MCP (stdio)

Run `uv run --no-project --with 'mcp>=1.12,<2' app/server.py --mcp`. Call `library`, `create_draft`, `inspect_sequence` or `simulate_and_reconstruct`.

## HTTP

POST with the server’s `Origin` and `Content-Type: application/json`. Authenticate at `/login` with HTTP Basic (`mr1` and password). Keep the cookie and send `token` as `X-MR1-Token`.

- GET `/library` lists examples.
- POST `/api/drafts` with `entry` and `files`.
- POST `/api/read`, `/api/inspect` or `/api/simulate` with `draft`. Simulation accepts `size` 32, 64, 96 or 128.
- POST `/cancel` with `job` to stop a run. POST `/logout` to sign out.
