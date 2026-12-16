"""Bounded in-memory snapshots shared by the authenticated editor and API."""

import secrets
from threading import Lock
from time import monotonic

LIFETIME = 3600
MAX_BYTES = 64 * 1024 * 1024
_lock = Lock()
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


def create(request: dict) -> str:
    """Keep immutable source snapshots only, evicting oldest drafts when full."""
    project = workspace(request)
    size = sum(len(text.encode()) for text in project['files'].values())
    key = secrets.token_urlsafe(24)
    with _lock:
        used = sum(item[1] for item in _drafts.values())
        while _drafts and (len(_drafts) >= 32 or used + size > MAX_BYTES):
            used -= _drafts.pop(next(iter(_drafts)))[1]
        _drafts[key] = monotonic() + LIFETIME, size, project
    return key


def read(key: str) -> dict:
    """Resolve a draft without executing it."""
    with _lock:
        if key not in _drafts or _drafts[key][0] <= monotonic():
            _drafts.pop(key, None)
            raise ValueError('Unknown or expired draft. Create a new draft.')
        return _drafts[key][2]
