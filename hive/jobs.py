"""The only things a worker will do. The hub can name a job here, never send code.

To add a job type, write a function that takes the job's parameters and returns
something JSON can hold, then add it to offered_jobs().
"""

from __future__ import annotations

import http.client
import json
import platform
from collections.abc import Callable

OLLAMA = ("127.0.0.1", 11434)


class JobError(Exception):
    """The job could not be done, for a reason worth showing to the person."""


def _text(params: dict, name: str, default: str | None = None) -> str:
    value = params.get(name, default)
    if not isinstance(value, str) or (default is None and not value):
        raise JobError(f"This job needs a text parameter named '{name}'.")
    return value


def _ollama(method: str, path: str, body: dict | None = None, timeout: float = 5) -> dict:
    connection = http.client.HTTPConnection(*OLLAMA, timeout=timeout)
    try:
        connection.request(method, path, json.dumps(body) if body is not None else None)
        response = connection.getresponse()
        reply = json.loads(response.read())
    finally:
        connection.close()
    if response.status != 200:
        raise JobError(f"Ollama said: {reply.get('error', response.status)}")
    return reply


def ping(params: dict) -> dict:
    return {"message": _text(params, "message", "hello"), "computer": platform.node()}


def ollama_generate(params: dict) -> dict:
    """Ask a model in this computer's own Ollama. Unloads it after, to free the memory."""
    body = {
        "model": _text(params, "model"),
        "prompt": _text(params, "prompt"),
        "stream": False,
        "keep_alive": 0,
    }
    return {"response": _ollama("POST", "/api/generate", body, timeout=3600)["response"]}


def _ollama_models() -> list[str]:
    try:
        names = [model["name"] for model in _ollama("GET", "/api/tags")["models"]]
    except (OSError, http.client.HTTPException, ValueError, LookupError, JobError):
        return []  # Ollama is not installed or not running
    # Ollama treats "name" and "name:latest" as the same model.
    return names + [n.removesuffix(":latest") for n in names if n.endswith(":latest")]


HANDLERS: dict[str, Callable[[dict], object]] = {
    "ping": ping,
    "ollama-generate": ollama_generate,
}


def offered_jobs() -> dict[str, dict[str, list[str]]]:
    """What this computer can do now, with the allowed values of limited parameters."""
    offered: dict[str, dict[str, list[str]]] = {"ping": {}}
    if models := _ollama_models():
        offered["ollama-generate"] = {"model": models}
    return offered
