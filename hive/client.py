"""Talks to the hub, and believes only replies signed with the shared secret."""

from __future__ import annotations

import http.client
import json
from urllib.parse import urlsplit

from .auth import same, sign_request, sign_response


class HubError(Exception):
    """The hub refused the request, or its reply can't be trusted."""


class HubUnreachable(HubError):
    pass


class HubClient:
    def __init__(self, url: str, secret: bytes):
        parts = urlsplit(url if "//" in url else f"http://{url}")
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError(f"'{url}' is not a hub address such as http://127.0.0.1:8765")
        self._address = (parts.hostname, parts.port or 8765)
        self._secret = secret

    def call(self, path: str, **data) -> dict:
        body = json.dumps(data).encode()
        headers = sign_request(self._secret, "POST", path, body)
        connection = http.client.HTTPConnection(*self._address, timeout=10)
        try:
            connection.request("POST", path, body, headers)
            response = connection.getresponse()
            reply = response.read()
        except (OSError, http.client.HTTPException) as error:
            raise HubUnreachable(f"Can't reach the hub: {error}") from error
        finally:
            connection.close()
        if response.status == 401:
            raise HubError("The hub uses a different shared secret.")
        expected = sign_response(self._secret, headers["X-Hive-Nonce"], response.status, reply)
        if not same(expected, response.headers.get("X-Hive-Signature", "")):
            raise HubError(f"Ignored an unsigned reply from the hub address ({response.status}).")
        result = json.loads(reply)
        if response.status != 200:
            raise HubError(result["error"])
        return result
