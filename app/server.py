"""Single-user Pulseq workbench. Trusted scripts run with your full permissions."""

import argparse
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from time import monotonic

import drafts
from auth import Sessions
from catalog import examples
from language import language

ROOT = Path(__file__).resolve().parent
LIMIT = 32 * 1024 * 1024
TOKEN = secrets.token_urlsafe(32)
JOBS: dict[str, Event] = {}
LOCK = Lock()


def run(request: dict, cancel: Event | None = None) -> dict:
    """Stage flat files, run the chosen entry in a clean process and collect diagnostics."""
    project = drafts.workspace(request)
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
        return {**json.loads(output.read_text()), 'log': log}


def process(path: str, request: dict, origin: str) -> dict:
    """Share authentication, job limits and cancellation across UI and API requests."""
    if not isinstance(request, dict):
        raise ValueError('Expected a JSON object.')
    if path == '/language':
        return language(request)
    if path == '/api/drafts':
        key = drafts.create(request)
        return {'draft': key, 'url': f'{origin}/#draft={key}', 'expires_in': drafts.LIFETIME}
    if path == '/api/read':
        return drafts.read(request['draft'])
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
        if path == '/run':
            return run(request, cancel)
        project = drafts.read(request['draft']) if 'draft' in request else drafts.workspace(request)
        if path == '/api/inspect':
            return run(project, cancel)
        size = request.get('size', 64)
        if size not in (32, 64, 96, 128):
            raise ValueError('Expected grid size 32, 64, 96 or 128.')
        scan = run(project, cancel)
        if scan['issues'] or not scan['source'] or not scan['adc']:
            raise ValueError('Cannot simulate. Inspect timing, Pulseq export and ADC samples first.')
        if cancel.is_set():
            raise ValueError('Cancelled.')
        result = run({'entry': 'scan.seq', 'files': {'scan.seq': scan['source']}, 'size': size}, cancel)
        result['log'] = scan['log'] + result['log']
        return result
    finally:
        with LOCK:
            del JOBS[job]


class Handler(BaseHTTPRequestHandler):
    """Serve only built assets and accept same-origin JSON from the local UI."""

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
        if sessions.read(self.headers.get('Cookie', '')):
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
        if not origin or self.headers.get('Origin') != origin or self.headers.get('Content-Type') != 'application/json':
            self.send_error(403)
            return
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
            '/run',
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1', help='Local interface IP or DNS name')
    parser.add_argument('--cert', help='TLS certificate chain in PEM format')
    parser.add_argument('--key', help='TLS private key in PEM format')
    args = parser.parse_args()
    host = args.host.lower()
    local = host in ('127.0.0.1', 'localhost')
    if not host or host == '0.0.0.0':
        parser.error('Choose the specific IP or DNS name used by clients.')
    if bool(args.cert) != bool(args.key) or (not local and not args.cert):
        parser.error('Network access requires --cert and --key.')
    if not (ROOT / 'dist/app.js').exists():
        parser.error('Build the UI with npm ci && npm run build in app/ first.')
    password = os.environ.pop('MR1_STUDIO_PASSWORD', '')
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
    sessions = Sessions(password, port, secure=bool(args.cert))
    del password
    sys.stderr.write(f'Open {scheme}://{host}{suffix}/ • Username: mr1 • Only run trusted Python files.\n')
    server.serve_forever()
