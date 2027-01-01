"""The hub's web server. Every request must be signed and come from a private network."""

from __future__ import annotations

import base64
import ipaddress
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .auth import AuthError, ClockError, RequestChecker, sign_response
from .scheduler import Refused, Scheduler, Worker

MAX_BODY = 24 * 1024 * 1024  # fits worker.MAX_FILES once it is encoded as text
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
PRIVATE = [
    ipaddress.ip_network(net)
    for net in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "169.254.0.0/16",
        "100.64.0.0/10",  # what Tailscale uses
    )
]


def is_private(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(ip in net for net in PRIVATE)


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise Refused(400, message)


def _size(value: Any) -> int:
    _need(type(value) is int and value >= 0, "Memory sizes must be whole numbers of MiB.")
    return value


def _memory(value: Any) -> dict:
    _need(isinstance(value, dict), "Memory must have a total and a free size.")
    return {key: _size(value.get(key)) for key in ("total", "free")}


def _worker(data: dict[str, Any]) -> Worker:
    name: Any = data.get("name")
    instance: Any = data.get("instance")
    _need(isinstance(name, str) and bool(NAME.fullmatch(name)),
          "A worker name may hold up to 64 letters, digits, dots, dashes and underscores.")
    _need(isinstance(instance, str), "The worker did not say which instance it is.")
    gpus: Any = data.get("gpus")
    offers: Any = data.get("offers")
    _need(isinstance(gpus, list) and all(isinstance(gpu, dict) for gpu in gpus),
          "gpus must be a list.")
    _need(
        isinstance(offers, dict)
        and all(
            isinstance(limits, dict) and all(isinstance(v, list) for v in limits.values())
            for limits in offers.values()
        ),
        "offers must map each job type to its limits.",
    )
    cards = [{"name": str(gpu.get("name"))[:100], **_memory(gpu)} for gpu in gpus]
    return Worker(name, instance, cards, _memory(data.get("ram")), offers, 0)


def _files(value: Any) -> list[tuple[str, bytes]]:
    _need(isinstance(value, list) and all(isinstance(file, dict) for file in value),
          "files must be a list.")
    files = []
    for file in value:
        kind, data = file.get("kind"), file.get("data")
        _need(isinstance(kind, str) and bool(re.fullmatch("[a-z0-9]{1,5}", kind)),
              "A file kind is up to 5 small letters or digits, such as png.")
        _need(isinstance(data, str), "A file needs data.")
        files.append((kind, base64.b64decode(data, validate=True)))
    return files


def handle(scheduler: Scheduler, path: str, data: dict) -> object:
    if path == "/poll":
        return {"job": scheduler.poll(_worker(data), data.get("running"))}
    if path == "/finish":
        error = data.get("error")
        _need(error is None or isinstance(error, str), "error must be text.")
        accepted = scheduler.finish(
            str(data.get("name")), str(data.get("id")), data.get("result"), error,
            _files(data.get("files", [])),
        )
        return {"accepted": accepted}
    if path == "/submit":
        kind: Any = data.get("type")
        params: Any = data.get("params", {})
        _need(isinstance(kind, str) and bool(NAME.fullmatch(kind)), "Name a job type.")
        _need(isinstance(params, dict), "params must be an object.")
        return scheduler.submit(
            kind, params, _size(data.get("vram", 0)), _size(data.get("ram", 0))
        )
    if path == "/job":
        return scheduler.job(str(data.get("id")))
    if path == "/file":
        content = scheduler.file(str(data.get("id")), str(data.get("name")))
        return {"data": base64.b64encode(content).decode()}
    if path == "/cancel":
        return scheduler.cancel(str(data.get("id")))
    if path == "/status":
        return scheduler.status()
    raise Refused(404, "There is nothing at this address.")


class HubServer(ThreadingHTTPServer):
    daemon_threads = True
    # Elsewhere this lets the hub restart at once. On Windows it would let two share a port.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, address: tuple[str, int], secret: bytes, scheduler: Scheduler):
        if address[0] != "0.0.0.0" and not is_private(address[0]):
            raise ValueError(f"{address[0]} is not an address on a private network.")
        self.secret = secret
        self.scheduler = scheduler
        self.checker = RequestChecker(secret)
        super().__init__(address, _Handler)

    def verify_request(self, request, client_address) -> bool:
        return is_private(client_address[0])


class _Handler(BaseHTTPRequestHandler):
    server: HubServer
    timeout = 15

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._reply(411, {"error": "Content-Length is missing."}, signed=False)
        if not 0 <= length <= MAX_BODY:
            return self._reply(413, {"error": "The message is too large."}, signed=False)
        body = self.rfile.read(length)
        try:
            self.server.checker.check("POST", self.path, self.headers, body)
        except AuthError as error:
            return self._reply(401, {"error": str(error)}, signed=False)
        except ClockError as error:
            return self._reply(403, {"error": str(error)})
        try:
            data = json.loads(body)
            _need(isinstance(data, dict), "The message must be a JSON object.")
            self._reply(200, handle(self.server.scheduler, self.path, data))
        except Refused as error:
            self._reply(error.status, {"error": str(error)})
        except ValueError:
            self._reply(400, {"error": "The message is not valid JSON."})

    def _reply(self, status: int, data: object, signed: bool = True) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if signed:
            nonce = self.headers.get("X-Hive-Nonce", "")
            self.send_header("X-Hive-Signature",
                             sign_response(self.server.secret, nonce, status, body))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        pass  # workers report every few seconds
