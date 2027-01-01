"""Runs on each computer: reports its memory to the hub and does the jobs it is given."""

from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from collections.abc import Callable

from .client import HubClient, HubError
from .jobs import HANDLERS, JobError, Output, offered_jobs
from .machine import read_machine

POLL_SECONDS = 3
OFFERS_SECONDS = 30
MAX_RESULT = 1024 * 1024
MAX_FILES = 16 * 1024 * 1024  # all files of one job together


class WorkerLoop:
    def __init__(
        self,
        name: str,
        client: HubClient,
        machine: Callable[[], dict] = read_machine,
        offers: Callable[[], dict] = offered_jobs,
        handlers: dict[str, Callable[[dict], object]] = HANDLERS,
        log: Callable[[str], None] = lambda text: None,
    ):
        self.name = name
        self._client = client
        self._machine = machine
        self._read_offers = offers
        self._handlers = handlers
        self._log = log
        self._instance = uuid.uuid4().hex
        self._offers: dict = {}
        self._offers_read = float("-inf")
        self._job: str | None = None
        self._outcome: dict | None = None  # set by the job's thread when it ends
        self._problem: str | None = None

    def step(self) -> None:
        """Deliver a finished job if there is one, then report in and maybe start another."""
        if self._job and self._outcome:
            reply = self._client.call("/finish", name=self.name, id=self._job, **self._outcome)
            # Cleared only once the hub has it, so an outage doesn't lose the result.
            kept = "" if reply["accepted"] else " (the hub no longer needed it)"
            self._log(f"Job {self._job} {'failed' if self._outcome['error'] else 'done'}{kept}")
            self._job = self._outcome = None
        if time.monotonic() - self._offers_read > OFFERS_SECONDS:
            self._offers, self._offers_read = self._read_offers(), time.monotonic()
        job = self._client.call(
            "/poll",
            name=self.name,
            instance=self._instance,
            running=self._job,
            offers=self._offers,
            **self._machine(),
        )["job"]
        if job and not self._job:
            self._job = job["id"]
            self._log(f"Job {job['id']} started ({job['type']})")
            threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def _run(self, job: dict) -> None:
        handler = self._handlers.get(job["type"])
        outcome: dict = {"result": None, "error": None, "files": []}
        try:
            if not handler:
                raise JobError(f"This computer has no job type '{job['type']}'.")
            made = handler(job["params"])
            result, files = (made.result, made.files) if isinstance(made, Output) else (made, [])
            if len(json.dumps(result)) > MAX_RESULT:
                raise JobError("The result is over 1 MB, which is too large to send.")
            if sum(len(content) for _, content in files) > MAX_FILES:
                raise JobError("The files are over 16 MB, which is too large to send.")
            outcome["result"] = result
            outcome["files"] = [
                {"kind": kind, "data": base64.b64encode(content).decode()}
                for kind, content in files
            ]
        except JobError as problem:
            outcome["error"] = str(problem)
        except Exception as problem:  # a broken job must not stop the worker
            outcome["error"] = f"{type(problem).__name__}: {problem}"
        self._outcome = outcome

    def run(self, stop: threading.Event, every: float = POLL_SECONDS) -> None:
        while not stop.is_set():
            try:
                self.step()
                if self._problem is not None:
                    self._log("Connected to the hub again.")
                self._problem = None
            except HubError as error:
                if str(error) != self._problem:  # say it once, not every few seconds
                    self._log(f"{str(error).rstrip('.')}. Trying again.")
                self._problem = str(error)
            stop.wait(every)
