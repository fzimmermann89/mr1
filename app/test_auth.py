"""Tests for local studio authentication."""

import base64
import io
import unittest
from unittest.mock import Mock, patch

import server
from auth import LIFETIME, Sessions


class SessionsTest(unittest.TestCase):
    """Check password verification and browser session lifecycle."""

    def setUp(self) -> None:
        """Create an independent account for each test."""
        self.sessions = Sessions('test password', 8000)
        self.auth = 'Basic ' + base64.b64encode(b'mr1:test password').decode()

    def test_password(self) -> None:
        """Only correct credentials with the Basic scheme are accepted."""
        for value in ('', 'Basic !', 'Bearer ' + self.auth[6:], 'Basic Ä'):
            self.assertEqual(self.sessions.check(value), 401)
        self.assertEqual(self.sessions.check(self.auth), 200)

    def test_limit(self) -> None:
        """A burst of incorrect passwords blocks attempts for one minute."""
        with patch('auth.monotonic', return_value=0):
            for _ in range(10):
                self.assertEqual(self.sessions.check('Basic wrong'), 401)
            self.assertEqual(self.sessions.check(self.auth), 429)
        with patch('auth.monotonic', return_value=61):
            self.assertEqual(self.sessions.check(self.auth), 200)

    def test_session(self) -> None:
        """Rotate and revoke individual sessions without affecting others."""
        first = self.sessions.update('', login=True)
        other = self.sessions.update('', login=True)
        self.assertIn('HttpOnly; SameSite=Strict', first)
        token = self.sessions.read(first)
        self.assertTrue(token)
        second = self.sessions.update(token, login=True)
        self.assertFalse(self.sessions.read(first))
        self.assertTrue(self.sessions.read(second))
        cleared = self.sessions.update(self.sessions.read(second), login=False)
        self.assertIn('Max-Age=0', cleared)
        self.assertFalse(self.sessions.read(second))
        self.assertTrue(self.sessions.read(other))

    def test_tls_cookie(self) -> None:
        """Only send network sessions over HTTPS."""
        self.assertIn('; Secure', Sessions('password', 8443, secure=True).update('', login=True))

    def test_expiry(self) -> None:
        """The server also enforces expiration if the browser replays the cookie."""
        with patch('auth.monotonic', return_value=0):
            cookie = self.sessions.update('', login=True)
        with patch('auth.monotonic', return_value=LIFETIME):
            self.assertFalse(self.sessions.read(cookie))

    def test_routes(self) -> None:
        """Exercise actual HTTP routing without opening a listening socket."""

        def request(route: str, headers: str = '', origin: str = 'http://localhost:8000') -> bytes:
            stream = Mock()
            method = (
                'POST'
                if route.startswith('/api/') or route in ('/run', '/cancel', '/language', '/login', '/logout')
                else 'GET'
            )
            raw = (
                f'{method} {route} HTTP/1.1\r\nHost: localhost:8000\r\nOrigin: {origin}\r\n'
                f'Content-Type: application/json\r\n{headers}\r\n'
            )
            stream.makefile.return_value = io.BytesIO(raw.encode())
            with (
                patch.object(server, 'sessions', self.sessions, create=True),
                patch.object(server.Handler, 'log_message'),
            ):
                server.Handler(stream, ('127.0.0.1', 12345), Mock(origins={'localhost:8000': 'http://localhost:8000'}))
            return b''.join(call.args[0] for call in stream.sendall.call_args_list)

        self.assertNotIn(server.TOKEN.encode(), request('/'))
        for route in (
            '/app.js',
            '/library',
            '/session',
            '/run',
            '/cancel',
            '/language',
            '/api/drafts',
            '/api/read',
            '/api/inspect',
            '/api/simulate',
        ):
            self.assertTrue(request(route).startswith(b'HTTP/1.0 401'), route)
        basic = f'Authorization: {self.auth}\r\n'
        self.assertTrue(request('/session', basic).startswith(b'HTTP/1.0 401'))
        self.assertIn(b'403 Forbidden', request('/login', basic, 'https://other.example'))
        response = request('/login', basic)
        self.assertIn(server.TOKEN.encode(), response)
        cookie = response.split(b'Set-Cookie: ')[1].split(b';')[0].decode()
        headers = f'Cookie: {cookie}\r\n'
        self.assertIn(server.TOKEN.encode(), request('/', headers))
        self.assertTrue(request('/run', headers).startswith(b'HTTP/1.0 403'))
        self.assertTrue(request('/logout', headers + f'X-MR1-Token: {server.TOKEN}\r\n').startswith(b'HTTP/1.0 200'))
        self.assertTrue(request('/session', headers).startswith(b'HTTP/1.0 401'))
