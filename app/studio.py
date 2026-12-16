"""Small standard-library client for a running local MR1 studio."""

import base64
import json
import os
from http.client import HTTPConnection


class Studio:
    """Connect only to loopback. Credentials default to the server environment variables."""

    def __init__(self, password: str | None = None, port: int | None = None):
        self.port = port or int(os.environ.get('MR1_STUDIO_PORT', '8000'))
        self.password = password or os.environ['MR1_STUDIO_PASSWORD']
        self.headers = {'Origin': f'http://127.0.0.1:{self.port}', 'Content-Type': 'application/json'}

    def _request(self, path: str, payload: dict | None = None) -> dict:
        if 'Cookie' not in self.headers:
            self._login()
        for attempt in range(2):
            conn = HTTPConnection('127.0.0.1', self.port, timeout=390)
            try:
                conn.request(
                    'GET' if payload is None else 'POST',
                    path,
                    None if payload is None else json.dumps(payload).encode(),
                    self.headers,
                )
                response = conn.getresponse()
                if response.status == 401 and not attempt:
                    self._login()
                    continue
                if response.status not in (200, 400):
                    raise ValueError(f'Studio returned HTTP {response.status}.')
                result = json.load(response)
                if response.status == 400:
                    raise ValueError(result['error'])
                return result
            finally:
                conn.close()
        raise ValueError('Session expired.')

    def _login(self) -> None:
        auth = base64.b64encode(f'mr1:{self.password}'.encode()).decode()
        conn = HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            conn.request('POST', '/login', headers={**self.headers, 'Authorization': 'Basic ' + auth})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f'Studio sign-in failed (HTTP {response.status}).')
            self.headers['Cookie'] = response.getheader('Set-Cookie').split(';')[0]
            self.headers['X-MR1-Token'] = json.load(response)['token']
        finally:
            conn.close()

    def library(self) -> dict:
        """Return the example catalog, including source text."""
        return self._request('/library')

    def draft(self, text: str, name: str = 'scan.py', files: dict[str, str] | None = None) -> dict:
        """Create an in-memory snapshot with optional sibling files, without running it."""
        return self._request('/api/drafts', {'files': {**(files or {}), name: text}, 'entry': name})

    def inspect(self, draft: str) -> dict:
        """Run trusted source and return timing, events, ADC trajectory and Pulseq export."""
        return self._request('/api/inspect', {'draft': draft})

    def simulate(self, draft: str, size: int = 64) -> dict:
        """Run trusted source, simulate with MR1 and return base64 PNGs including MR2 reconstruction."""
        return self._request('/api/simulate', {'draft': draft, 'size': size})
