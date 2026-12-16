"""MR1 App HTTP server, Python client and optional MCP adapter.

The browser and MCP use the same authenticated API. Only disposable workers
execute sequence code. They inherit the server user's permissions.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import secrets
import signal
import ssl
import subprocess
import sys
import tempfile
from http import HTTPStatus
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from urllib.parse import urlsplit

if __package__:
    from .auth import Sessions
    from .catalog import examples
    from .language import language
else:
    from auth import Sessions
    from catalog import examples
    from language import language

ROOT = Path(__file__).resolve().parent
LIMIT = 32 * 1024 * 1024
TOKEN = secrets.token_urlsafe(32)
JOBS: dict[str, Event] = {}
LOCK = Lock()
DRAFT_LIFETIME = 3600
MAX_DRAFT_BYTES = 64 * 1024 * 1024
_drafts: dict[str, tuple[float, int, dict]] = {}


def workspace(request: dict) -> dict:
    """Validate a flat project before displaying it or passing it to a worker."""
    files, entry = request['files'], request['entry']
    if not isinstance(files, dict) or entry not in files or len(files) > 64:
        raise ValueError('Choose an entry from up to 64 files.')
    for name, text in files.items():
        if '/' in name or '\\' in name or '\0' in name or not name.endswith(('.py', '.seq')):
            raise ValueError('Use flat .py or .seq filenames.')
        if not isinstance(text, str):
            raise ValueError('Expected text for each file.')
    return {'entry': entry, 'files': files}


def create_draft(request: dict) -> str:
    """Keep immutable source snapshots only, evicting oldest drafts when full."""
    project = workspace(request)
    size = sum(len(text.encode()) for text in project['files'].values())
    key = secrets.token_urlsafe(24)
    with LOCK:
        used = sum(item[1] for item in _drafts.values())
        while _drafts and (len(_drafts) >= 32 or used + size > MAX_DRAFT_BYTES):
            used -= _drafts.pop(next(iter(_drafts)))[1]
        _drafts[key] = monotonic() + DRAFT_LIFETIME, size, project
    return key


def read_draft(key: str) -> dict:
    """Resolve a draft without executing it."""
    with LOCK:
        if key not in _drafts or _drafts[key][0] <= monotonic():
            _drafts.pop(key, None)
            raise ValueError('Unknown or expired draft. Create a new draft.')
        return _drafts[key][2]


def run(request: dict, cancel: Event | None = None) -> dict:
    """Stage flat files, run the chosen entry in a clean process and collect diagnostics."""
    project = workspace(request)
    files, entry = project['files'], project['entry']
    size = request.get('size', 0)
    if size not in (0, 32, 64, 96, 128) or (size and not entry.endswith('.seq')):
        raise ValueError('Invalid simulation input.')
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        work = root / 'workspace'
        work.mkdir()
        for name, content in files.items():
            (work / name).write_text(content, encoding='utf-8')
        output = root / 'result.json'
        with tempfile.TemporaryFile() as logs:
            with subprocess.Popen(
                [sys.executable, '-u', str(ROOT / 'worker.py'), entry, str(size), str(output)],
                cwd=work,
                start_new_session=True,
                stdout=logs,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env={**os.environ, 'MPLBACKEND': 'Agg', 'OMP_NUM_THREADS': '4'},
            ) as process:
                deadline = monotonic() + 180
                reason = ''
                while process.poll() is None:
                    if cancel and cancel.is_set():
                        reason = 'Cancelled.'
                    elif monotonic() > deadline:
                        reason = 'Timed out after 180 seconds.'
                    if reason:
                        if os.name == 'posix':
                            with contextlib.suppress(ProcessLookupError):
                                os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                        break
                    try:
                        process.wait(timeout=0.15)
                    except subprocess.TimeoutExpired:
                        continue
            logs.seek(max(0, logs.tell() - 16000))
            log = logs.read().decode(errors='replace')
        if reason:
            raise ValueError(f'{log}\n{reason}')
        if process.returncode or not output.exists():
            raise ValueError(log or f'Worker exited with status {process.returncode}')
        return {**json.loads(output.read_text(encoding='utf-8')), 'log': log}


def process(path: str, request: dict, origin: str) -> dict:
    """Dispatch authenticated requests. Hold a job slot through inspection and reconstruction."""
    if not isinstance(request, dict):
        raise ValueError('Expected a JSON object.')
    if path == '/language':
        return language(request)
    if path == '/api/drafts':
        key = create_draft(request)
        return {'draft': key, 'url': f'{origin}/#draft={key}', 'expires_in': DRAFT_LIFETIME}
    if path == '/api/read':
        return read_draft(request['draft'])
    job = request.get('job') or secrets.token_urlsafe(16)
    with LOCK:
        if path == '/cancel':
            if job in JOBS:
                JOBS[job].set()
            return {}
        if job in JOBS or len(JOBS) >= 2:
            raise ValueError('Worker busy. Retry when a run finishes.')
        JOBS[job] = cancel = Event()
    try:
        # The editor can reuse the Pulseq export it just inspected. A draft
        # needs inspection first so Python executes exactly once per request.
        size = request.get('size', 64)
        if path == '/api/simulate' and size not in (32, 64, 96, 128):
            raise ValueError('Expected grid size 32, 64, 96 or 128.')
        if path == '/api/simulate' and 'source' in request:
            source, log = request['source'], ''
        else:
            project = read_draft(request['draft']) if 'draft' in request else workspace(request)
            scan = run(project, cancel)
            if path == '/api/inspect':
                return scan
            if scan['issues'] or not scan['source'] or not scan['adc']:
                raise ValueError('Cannot simulate. Inspect timing, Pulseq export and ADC samples first.')
            source, log = scan['source'], scan['log']
        if cancel.is_set():
            raise ValueError('Cancelled.')
        result = run({'entry': 'scan.seq', 'files': {'scan.seq': source}, 'size': size}, cancel)
        result['log'] = log + result['log']
        return result
    finally:
        with LOCK:
            del JOBS[job]


class Handler(BaseHTTPRequestHandler):
    """Serve built assets and require the configured origin for JSON requests."""

    timeout = 30

    def origin(self) -> str | None:
        """Only accept the configured host, without trusting forwarding headers."""
        return self.server.origins.get(self.headers.get('Host', '').lower())

    def respond(self, body: bytes, mime: str, status: int = 200, cookie: str = '') -> None:
        """Prevent embedding, cross-site reads and stale code."""
        self.send_response(status)
        if cookie:
            self.send_header('Set-Cookie', cookie)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.end_headers()
        self.wfile.write(body)

    def authorize(self) -> bool:
        """Require a session established through the login endpoint."""
        if self.server.sessions.read(self.headers.get('Cookie', '')):
            return True
        if self.command == 'GET' and self.path == '/':
            self.respond((ROOT / 'login.html').read_bytes(), 'text/html; charset=utf-8')
        else:
            self.respond(b'{}', 'application/json', HTTPStatus.UNAUTHORIZED)
        return False

    def do_GET(self) -> None:
        """Serve the editor and its bundled starter files."""
        if not self.origin():
            self.send_error(403)
            return
        if self.path == '/geist-latin-wght-normal.woff2':
            self.respond((ROOT / 'dist' / self.path[1:]).read_bytes(), 'font/woff2')
            return
        if not self.authorize():
            return
        if self.path == '/':
            html = (ROOT / 'index.html').read_bytes().replace(b'{{TOKEN}}', TOKEN.encode())
            self.respond(html, 'text/html; charset=utf-8')
            return
        if self.path == '/session':
            self.respond(b'{}', 'application/json')
            return
        if self.path == '/library':
            self.respond(json.dumps(examples()).encode(), 'application/json')
            return
        assets = {
            '/app.js': 'text/javascript',
            '/app.css': 'text/css',
            '/worker.js': 'text/javascript',
            '/geist-mono-latin-wght-normal.woff2': 'font/woff2',
            '/codicon.ttf': 'font/ttf',
        }
        if self.path not in assets:
            self.send_error(404)
            return
        path = ROOT / 'dist' / self.path[1:]
        self.respond(path.read_bytes(), assets[self.path])

    def do_POST(self) -> None:
        """Require a browser Origin and a non-simple request. Never enable CORS."""
        origin = self.origin()
        if not origin or self.headers.get('Origin') != origin or self.headers.get_content_type() != 'application/json':
            self.send_error(403)
            return
        sessions = self.server.sessions
        if self.path == '/login':
            status = sessions.check(self.headers.get('Authorization', ''))
            cookie = sessions.update(sessions.read(self.headers.get('Cookie', '')), login=True) if status == 200 else ''
            self.respond(
                json.dumps({'token': TOKEN} if status == 200 else {}).encode(), 'application/json', status, cookie
            )
            return
        if not self.authorize():
            return
        if not secrets.compare_digest(self.headers.get('X-MR1-Token', '').encode(), TOKEN.encode()):
            self.send_error(403)
            return
        if self.path == '/logout':
            cookie = sessions.update(sessions.read(self.headers.get('Cookie', '')), login=False)
            self.respond(b'{}', 'application/json', 200, cookie)
            return
        if self.path not in (
            '/cancel',
            '/language',
            '/api/drafts',
            '/api/read',
            '/api/inspect',
            '/api/simulate',
        ):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= LIMIT:
                raise ValueError('Request must fit in 32 MiB.')
            request = json.loads(self.rfile.read(length))
            result = process(self.path, request, origin)
        except (ValueError, KeyError, TypeError, OSError, subprocess.TimeoutExpired) as exc:
            self.respond(json.dumps({'error': str(exc)}).encode(), 'application/json', HTTPStatus.BAD_REQUEST)
            return
        self.respond(json.dumps(result).encode(), 'application/json')


class App:
    """Connect to a local app or a trusted HTTPS server."""

    def __init__(self, password: str | None = None, port: int | None = None, *, url: str | None = None):
        """Use an explicit endpoint or read the MR1_APP settings from the environment."""
        if url is None and port is None:
            url = os.environ.get('MR1_APP_URL') or None
        if url is None:
            port = port or int(os.environ.get('MR1_APP_PORT', '8000'))
            url = f'http://127.0.0.1:{port}'
        target = urlsplit(url)
        if (
            not target.hostname
            or target.username is not None
            or target.path.strip('/')
            or target.query
            or target.fragment
        ):
            raise ValueError('Expected an app origin such as https://app.example:8443.')
        if target.scheme != 'https' and not (target.scheme == 'http' and target.hostname in ('localhost', '127.0.0.1')):
            raise ValueError('Remote apps require HTTPS.')
        self.connection = HTTPSConnection if target.scheme == 'https' else HTTPConnection
        self.host = target.hostname
        self.port = target.port or self.connection.default_port
        self.password = password or os.environ['MR1_APP_PASSWORD']
        self._login_lock = Lock()
        self.headers = {
            'Origin': f'{target.scheme}://{self.host}'
            + (f':{self.port}' if self.port != self.connection.default_port else ''),
            'Content-Type': 'application/json',
        }

    def _request(self, path: str, payload: dict | None = None) -> dict:
        """Retry only a rejected session, before the server has started a job."""
        headers = self.headers
        for attempt in range(2):
            if attempt or 'Cookie' not in headers:
                # A concurrent request may already have refreshed these credentials.
                with self._login_lock:
                    if headers is self.headers:
                        self._login()
                    headers = self.headers
            conn = self.connection(self.host, self.port, timeout=390)
            try:
                conn.request(
                    'GET' if payload is None else 'POST',
                    path,
                    None if payload is None else json.dumps(payload).encode(),
                    headers,
                )
                response = conn.getresponse()
                if response.status == 401:
                    continue
                if response.status not in (200, 400):
                    raise ValueError(f'App returned HTTP {response.status}.')
                result = json.load(response)
                if response.status == 400:
                    raise ValueError(result['error'])
                return result
            finally:
                conn.close()
        raise ValueError('Session expired.')

    def _login(self) -> None:
        """Exchange the password for a session cookie and a request token."""
        auth = base64.b64encode(f'mr1:{self.password}'.encode()).decode()
        conn = self.connection(self.host, self.port, timeout=10)
        try:
            headers = {'Origin': self.headers['Origin'], 'Content-Type': 'application/json'}
            conn.request('POST', '/login', headers={**headers, 'Authorization': 'Basic ' + auth})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f'App sign-in failed (HTTP {response.status}).')
            self.headers = {
                **headers,
                'Cookie': response.getheader('Set-Cookie').split(';')[0],
                'X-MR1-Token': json.load(response)['token'],
            }
        finally:
            conn.close()

    def library(self) -> dict:
        """Return the example catalog, including source text."""
        return self._request('/library')

    def draft(self, text: str, name: str = 'scan.py', files: dict[str, str] | None = None) -> dict[str, object]:
        """Create an in-memory snapshot with optional sibling files, without running it."""
        return self._request('/api/drafts', {'files': {**(files or {}), name: text}, 'entry': name})

    def inspect(self, draft: str) -> dict:
        """Run trusted source and return timing, events, ADC trajectory and Pulseq export."""
        return self._request('/api/inspect', {'draft': draft})

    def simulate(self, draft: str, size: int = 64) -> dict:
        """Run trusted source, simulate with MR1 and return base64 PNGs including MR2 reconstruction."""
        return self._request('/api/simulate', {'draft': draft, 'size': size})


def serve_mcp() -> None:
    """Expose the Python client over stdio, keeping the SDK optional for HTTP users."""
    from mcp.server.fastmcp import FastMCP, Image

    app = App()
    mcp = FastMCP('MR1 App')

    @mcp.tool()
    def library(name: str = '') -> dict[str, object]:
        """List MR1 examples, or get the full source of a named example without running it."""
        catalog = app.library()
        if name:
            if name not in catalog:
                raise ValueError('Unknown example. Call library() to see available names.')
            return catalog[name]
        return {key: item['title'] for key, item in catalog.items()}

    mcp.add_tool(app.draft, name='create_draft')

    # Keep waveform arrays out of tool responses. Python and HTTP expose the full scan.
    @mcp.tool()
    def inspect_sequence(draft: str, first_block: int = 0, count: int = 0) -> dict[str, object]:
        """Execute a trusted draft with the user's permissions. Report timing and issues, optionally up to 50 blocks."""
        if first_block < 0 or not 0 <= count <= 50:
            raise ValueError('Choose a nonnegative block index and 0 to 50 blocks.')
        scan = app.inspect(draft)
        return {
            'duration_ms': scan['duration'],
            'timing_ms': scan['timing'],
            'block_count': len(scan['blocks']),
            'adc_samples': len(scan['adc']),
            'blocks': scan['blocks'][first_block : first_block + count],
            'issues': scan['issues'][:50],
            'issue_count': len(scan['issues']),
            'notes': scan['notes'],
            'log': scan['log'],
        }

    @mcp.tool()
    def simulate_and_reconstruct(draft: str, size: int = 64) -> list:
        """Run trusted code, simulate with MR1 and reconstruct with MR2. Grid 32, 64, 96 or 128."""
        result = app.simulate(draft, size)
        images = [Image(data=base64.b64decode(result.pop(key)), format='png') for key in ('image', 'phantom', 'kspace')]
        return [json.dumps(result), 'Reconstruction', images[0], 'Phantom', images[1], 'Log signal', images[2]]

    mcp.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mcp', action='store_true', help='Connect to the running app as an MCP stdio server')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1', help='Local interface IP or DNS name')
    parser.add_argument('--cert', help='TLS certificate chain in PEM format')
    parser.add_argument('--key', help='TLS private key in PEM format')
    args = parser.parse_args()
    if args.mcp:
        serve_mcp()
        sys.exit(0)
    host = args.host.lower()
    local = host in ('127.0.0.1', 'localhost')
    if not host or host == '0.0.0.0':
        parser.error('Choose the specific IP or DNS name used by clients.')
    if bool(args.cert) != bool(args.key) or (not local and not args.cert):
        parser.error('Network access requires --cert and --key.')
    if not (ROOT / 'dist/app.js').exists():
        parser.error('Build the UI with npm ci && npm run build in app/ first.')
    password = os.environ.pop('MR1_APP_PASSWORD', '')
    if not password:
        password = secrets.token_urlsafe(18)
        sys.stderr.write(f'Password: {password}\n')
    if not local and len(password) < 16:
        parser.error('For network access use a random password of at least 16 characters or leave it unset.')
    server = ThreadingHTTPServer((host, args.port), Handler)
    if args.cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.cert, args.key)
        server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    scheme = 'https' if args.cert else 'http'
    port = server.server_port
    suffix = '' if port == (443 if args.cert else 80) else f':{port}'
    names = ('127.0.0.1', 'localhost') if local else (host,)
    server.origins = {name + suffix: f'{scheme}://{name}{suffix}' for name in names}
    server.sessions = Sessions(password, port, secure=bool(args.cert))
    del password
    sys.stderr.write(f'Open {scheme}://{host}{suffix}/ • Username: mr1 • Only run trusted Python files.\n')
    server.serve_forever()
