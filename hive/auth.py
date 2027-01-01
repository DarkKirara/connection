"""The shared secret, and the signatures made with it.

The secret itself is never sent. Each request carries an HMAC over its
contents, a timestamp and a one-time value, and the hub signs its replies the
same way, so a worker only takes jobs from a hub that knows the secret.
Messages are signed, not encrypted: others on the network could read them.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from pathlib import Path

MIN_SECRET_LENGTH = 32
MAX_CLOCK_DIFFERENCE = 300  # seconds


class AuthError(Exception):
    """The request is not signed with the shared secret."""


class ClockError(Exception):
    """The signature is right, but the request is too old, too new or repeated."""


def data_dir() -> Path:
    return Path(os.environ.get("HIVE_HOME") or Path.home() / ".hive")


def check_secret(text: str) -> bytes:
    text = text.strip()
    if len(text) < MIN_SECRET_LENGTH:
        raise ValueError(f"The shared secret must be at least {MIN_SECRET_LENGTH} characters.")
    return text.encode()


def load_secret() -> bytes:
    if text := os.environ.get("HIVE_SECRET"):
        return check_secret(text)
    path = data_dir() / "secret"
    if not path.exists():
        raise ValueError(
            f"No shared secret found at {path}. Run 'python -m hive secret' on one "
            "computer, then 'python -m hive secret --paste' on the others."
        )
    return check_secret(path.read_text(encoding="utf-8"))


def save_secret(text: str | None = None) -> Path:
    """Save the given secret, or a new random one. Never replaces an existing one."""
    text = check_secret(text or secrets.token_urlsafe(32)).decode()
    path = data_dir() / "secret"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(text + "\n")
    return path


def _sign(secret: bytes, *parts: str, body: bytes) -> str:
    message = "\n".join([*parts, hashlib.sha256(body).hexdigest()])
    return hmac.new(secret, message.encode(), hashlib.sha256).hexdigest()


def sign_request(secret: bytes, method: str, path: str, body: bytes) -> dict[str, str]:
    stamp, nonce = str(int(time.time())), secrets.token_hex(16)
    return {
        "X-Hive-Time": stamp,
        "X-Hive-Nonce": nonce,
        "X-Hive-Signature": _sign(secret, "request", method, path, stamp, nonce, body=body),
    }


def sign_response(secret: bytes, nonce: str, status: int, body: bytes) -> str:
    return _sign(secret, "response", nonce, str(status), body=body)


def same(expected: str, given: str) -> bool:
    return hmac.compare_digest(expected.encode(), given.encode("utf-8", "replace"))


class RequestChecker:
    """Checks signatures, and refuses a request that it has already seen."""

    def __init__(self, secret: bytes):
        self._secret = secret
        self._seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def check(self, method: str, path: str, headers, body: bytes) -> None:
        stamp = headers.get("X-Hive-Time", "")
        nonce = headers.get("X-Hive-Nonce", "")
        expected = _sign(self._secret, "request", method, path, stamp, nonce, body=body)
        if not same(expected, headers.get("X-Hive-Signature", "")):
            raise AuthError("The shared secret does not match.")
        now = time.time()
        if abs(now - int(stamp)) > MAX_CLOCK_DIFFERENCE:
            raise ClockError("The clocks of the two computers differ by over 5 minutes.")
        with self._lock:
            # A nonce must outlive every timestamp that would still be accepted.
            self._seen = {n: t for n, t in self._seen.items() if t > now}
            if nonce in self._seen:
                raise ClockError("This request was already used.")
            self._seen[nonce] = now + 2 * MAX_CLOCK_DIFFERENCE + 1
