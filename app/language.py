"""Local Pyright LSP session for the single-user workspace and Ruff formatting."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
PACKAGE = (ROOT.parent / 'src/mr1').resolve()
LOCK = Lock()
METHODS = {'completion', 'hover', 'definition', 'signatureHelp', 'diagnostics'}


def format_python(text: str) -> str:
    """Use the project's Ruff configuration without ever executing the buffer."""
    result = subprocess.run(
        [sys.executable, '-m', 'ruff', 'format', '--stdin-filename', 'workspace.py', '-'],
        input=text,
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=10,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr)
    return result.stdout


class Pyright:
    """Mirror editor buffers into an isolated folder and translate LSP file URIs."""

    def __init__(self) -> None:
        """Start a single language server with an isolated mirror of the editor files."""
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.files: dict[str, str] = {}
        self.version = 0
        self.responses: Queue[dict] = Queue()
        self.process = subprocess.Popen(
            ['node', str(ROOT / 'node_modules/pyright/langserver.index.js'), '--stdio'],
            cwd=self.root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        atexit.register(self.close)
        Thread(target=self.read, daemon=True).start()
        self.call(
            'initialize',
            {
                'processId': os.getpid(),
                'rootUri': self.root.as_uri(),
                'capabilities': {
                    'textDocument': {
                        'hover': {'contentFormat': ['markdown', 'plaintext']},
                        'diagnostic': {'dynamicRegistration': True},
                    }
                },
            },
        )
        self.notify('initialized', {})
        self.notify(
            'workspace/didChangeConfiguration',
            {
                'settings': {
                    'python': {
                        'pythonPath': sys.executable,
                        'analysis': {
                            'extraPaths': [str(ROOT.parent / 'src')],
                            'typeCheckingMode': 'basic',
                            'diagnosticMode': 'openFilesOnly',
                            'autoImportCompletions': False,
                        },
                    }
                }
            },
        )

    def close(self) -> None:
        """Release the subprocess and staged sources on server shutdown."""
        self.process.terminate()
        self.process.wait()
        if self.process.stdin:
            self.process.stdin.close()
        if self.process.stdout:
            self.process.stdout.close()
        self.directory.cleanup()

    def read(self) -> None:
        """Queue replies and acknowledge diagnostic registration and refresh requests."""
        stream = self.process.stdout
        assert stream is not None
        while line := stream.readline():
            if not line.startswith(b'Content-Length:'):
                continue
            size = int(line.split(b':')[1])
            while stream.readline().strip():
                pass
            message = json.loads(stream.read(size))
            if 'id' not in message:
                continue
            if 'method' not in message:
                self.responses.put(message)
            elif message['method'] in (
                'client/registerCapability',
                'client/unregisterCapability',
                'workspace/diagnostic/refresh',
            ):
                # Editor requests already pull a fresh report after every change.
                self.send(id=message['id'], result=None)

    def notify(self, method: str, params: dict, **extra: int) -> None:
        """Publish a notification or issue a numbered request."""
        self.send(method=method, params=params, **extra)

    def send(self, **message: object) -> None:
        """Write each JSON-RPC frame in one call, including replies from the reader."""
        payload = json.dumps({'jsonrpc': '2.0', **message}).encode()
        stream = self.process.stdin
        assert stream is not None
        stream.write(f'Content-Length: {len(payload)}\r\n\r\n'.encode() + payload)
        stream.flush()

    def call(self, method: str, params: dict) -> dict | list | None:
        """Only one client request is in flight at a time."""
        self.version += 1
        self.notify(method, params, id=self.version)
        try:
            while (reply := self.responses.get(timeout=15))['id'] != self.version:
                continue
        except Empty as exc:
            raise ValueError('Pyright did not respond.') from exc
        if 'error' in reply:
            raise ValueError(reply['error']['message'])
        return reply.get('result')

    def sync(self, files: dict[str, str]) -> None:
        """Publish changed Python buffers, including sibling modules used by imports."""
        for name in self.files.keys() - files.keys():
            path = self.root / name
            self.notify('textDocument/didClose', {'textDocument': {'uri': path.as_uri()}})
            path.unlink(missing_ok=True)
        for name, text in files.items():
            if self.files.get(name) == text:
                continue
            (self.root / name).write_text(text, encoding='utf-8')
            self.version += 1
            doc = {'uri': (self.root / name).as_uri(), 'version': self.version}
            if name in self.files:
                self.notify('textDocument/didChange', {'textDocument': doc, 'contentChanges': [{'text': text}]})
            else:
                self.notify('textDocument/didOpen', {'textDocument': {**doc, 'languageId': 'python', 'text': text}})
        # Pyright caches directory listings across requests.
        if self.files and files.keys() != self.files.keys():
            self.call('workspace/executeCommand', {'command': 'pyright.restartserver', 'arguments': []})
        self.files = files.copy()


_session: Pyright | None = None


def is_package_source(path: Path) -> bool:
    """Only serve resolved Python files inside the MR1 checkout."""
    return path.is_relative_to(PACKAGE) and path.suffix in ('.py', '.pyi') and path.is_file()


def language(request: dict) -> dict:
    """Expose a small set of editor operations, never arbitrary LSP commands."""
    global _session
    files, entry, method = request['files'], request['entry'], request['method']
    source = None
    if isinstance(entry, str) and entry.startswith('mr1/') and method in ('definition', 'hover'):
        source = (PACKAGE.parent / entry).resolve()
        if not is_package_source(source):
            raise ValueError('Expected an MR1 Python source file.')
    if (
        not isinstance(files, dict)
        or (source is None and entry not in files)
        or any(Path(n).name != n or not n.endswith('.py') or not isinstance(text, str) for n, text in files.items())
    ):
        raise ValueError('Expected flat Python files.')
    if method == 'format':
        return {'result': format_python(files[entry])}
    if method not in METHODS:
        raise ValueError('Unknown editor action.')
    with LOCK:
        if _session is None or _session.process.poll() is not None:
            _session = Pyright()
        session = _session
        session.sync(files)
        uri = (source or session.root / entry).as_uri()
        document = {'uri': uri}
        if method == 'diagnostics':
            report = session.call('textDocument/diagnostic', {'textDocument': document})
            return {'result': (report or {}).get('items', [])}
        result = session.call('textDocument/' + method, {'textDocument': document, 'position': request['position']})
        if method == 'definition':
            locations = []
            for location in result or []:
                path = Path(unquote(urlparse(location['uri']).path)).resolve()
                if is_package_source(path):
                    locations.append(
                        {
                            'name': path.relative_to(PACKAGE.parent).as_posix(),
                            'range': location['range'],
                            'source': path.read_text(encoding='utf-8'),
                        }
                    )
                elif path.parent == session.root and path.name in files:
                    locations.append({'name': path.name, 'range': location['range']})
            result = locations
        return {'result': result}
