"""Login and expiring sessions for the local app."""

import base64
import secrets
from collections import deque
from http.cookies import CookieError, SimpleCookie
from threading import Lock
from time import monotonic

LIFETIME = 8 * 60 * 60


class Sessions:
    """One local account with separate, revocable browser sessions."""

    def __init__(self, password: str, port: int, *, secure: bool = False) -> None:
        """Use a separate cookie per port so local app instances can coexist."""
        self.secure = secure
        self.credentials = base64.b64encode(f'mr1:{password}'.encode())
        self.cookie = f'mr1_session_{port}'
        self.active: dict[str, float] = {}
        self.failures: deque[float] = deque()
        self.lock = Lock()

    def check(self, authorization: str) -> int:
        """Check Basic credentials and throttle repeated failures."""
        scheme, _, value = authorization.partition(' ')
        with self.lock:
            now = monotonic()
            while self.failures and self.failures[0] <= now - 60:
                self.failures.popleft()
            if len(self.failures) >= 10:
                return 429
            if scheme.lower() == 'basic' and secrets.compare_digest(value.encode(), self.credentials):
                return 200
            self.failures.append(now)
            return 401

    def read(self, header: str) -> str:
        """Return a live session ID or the empty string."""
        cookies = SimpleCookie()
        try:
            cookies.load(header)
        except CookieError:
            return ''
        if self.cookie not in cookies:
            return ''
        key = cookies[self.cookie].value
        with self.lock:
            return key if self.active.get(key, 0) > monotonic() else ''

    def update(self, previous: str, *, login: bool) -> str:
        """Rotate on login and invalidate on logout, including server-side state."""
        with self.lock:
            self.active.pop(previous, None)
            now = monotonic()
            self.active = {key: end for key, end in self.active.items() if end > now}
            key = ''
            if login:
                key = secrets.token_urlsafe(32)
                self.active[key] = now + LIFETIME
        cookie = f'{self.cookie}={key}; Path=/; HttpOnly; SameSite=Strict; Max-Age={LIFETIME if login else 0}'
        return cookie + '; Secure' if self.secure else cookie
