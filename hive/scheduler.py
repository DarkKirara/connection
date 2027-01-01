"""Decides which computer gets which job. Knows nothing about the network.

Each computer runs one job at a time. Its free memory is then what it last
reported, with no need to guess how much a running job will still take.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

OFFLINE_AFTER = 20  # seconds without a word from a worker
MAX_ATTEMPTS = 3
KEEP_FINISHED = 200
QUEUED, ASSIGNED, RUNNING = "queued", "assigned", "running"
DONE, FAILED, CANCELLED = "done", "failed", "cancelled"


class Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class Job:
    type: str
    params: dict
    vram: int = 0  # MiB needed on one GPU
    ram: int = 0  # MiB
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: str = QUEUED
    worker: str | None = None
    attempts: int = 0
    result: object = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    files: list[str] = field(default_factory=list)  # their names in the hub's results folder

    @property
    def active(self) -> bool:
        return self.state in (ASSIGNED, RUNNING)


@dataclass
class Worker:
    name: str
    instance: str  # changes each time the worker starts
    gpus: list[dict]
    ram: dict
    offers: dict
    last_seen: float

    def vram(self, key: str) -> int:
        """The largest single GPU, as a job cannot be spread over two."""
        return max((gpu[key] for gpu in self.gpus), default=0)

    def can_do(self, job: Job) -> bool:
        limits = self.offers.get(job.type)
        return limits is not None and all(
            job.params.get(name) in allowed for name, allowed in limits.items()
        )

    def fits(self, job: Job, key: str) -> bool:
        return self.vram(key) >= job.vram and self.ram[key] >= job.ram


class Scheduler:
    def __init__(self, folder: Path, clock=time.monotonic):
        self._clock = clock
        self._started = clock()
        self._state_file = folder / "jobs.json"
        self._results = folder / "results"
        self._results.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.workers: dict[str, Worker] = {}
        self.jobs: dict[str, Job] = {}
        if self._state_file.exists():
            saved = json.loads(self._state_file.read_text(encoding="utf-8"))
            self.jobs = {item["id"]: Job(**item) for item in saved}

    # What people ask for

    def submit(self, type: str, params: dict, vram: int = 0, ram: int = 0) -> dict:
        with self._lock:
            job = Job(type, params, vram, ram)
            self.jobs[job.id] = job
            self._update()
            self._save()
            return self._describe(job)

    def job(self, job_id: str) -> dict:
        with self._lock:
            self._update()
            return self._describe(self._find(job_id))

    def file(self, job_id: str, name: str) -> bytes:
        with self._lock:
            if name not in self._find(job_id).files:
                raise Refused(404, f"Job '{job_id}' has no file '{name}'.")
            return (self._results / name).read_bytes()

    def cancel(self, job_id: str) -> dict:
        with self._lock:
            job = self._find(job_id)
            if job.state != QUEUED:
                raise Refused(409, f"Only a waiting job can be cancelled. This one is {job.state}.")
            job.state = CANCELLED
            self._save()
            return self._describe(job)

    def status(self) -> dict:
        with self._lock:
            self._update()
            active = {job.worker: job.id for job in self.jobs.values() if job.active}
            workers = [
                {
                    "name": worker.name,
                    "online": self._online(worker),
                    "seconds_since_seen": round(self._clock() - worker.last_seen),
                    "gpus": worker.gpus,
                    "ram": worker.ram,
                    "offers": sorted(worker.offers),
                    "job": active.get(worker.name),
                }
                for worker in sorted(self.workers.values(), key=lambda w: w.name)
            ]
            jobs = [self._describe(job) for job in self.jobs.values()]
            for job in jobs:
                del job["params"], job["result"]  # can be long; ask for one job to see them
            return {"workers": workers, "jobs": jobs}

    # What workers say

    def poll(self, worker: Worker, running: str | None) -> dict | None:
        """A worker reports in. Returns a job for it to start, if there is one."""
        with self._lock:
            known = self.workers.get(worker.name)
            if known and known.instance != worker.instance and self._online(known):
                raise Refused(409, f"A worker named '{worker.name}' is already online.")
            self._update()  # first, so that a worker back from a crash counts as lost
            worker.last_seen = self._clock()
            self.workers[worker.name] = worker

            for job in self.jobs.values():
                if job.id == running and job.state == QUEUED and job.worker == worker.name:
                    job.state = RUNNING  # it was only out of reach, and is still on it
                    self._save()
                elif job.worker == worker.name and job.active:
                    if job.id == running and job.state == ASSIGNED:
                        job.state = RUNNING
                        self._save()
                    elif job.id != running and job.state == RUNNING:
                        self._lost(job)
            self._update()
            if running:
                return None
            # Offered again at each poll until the worker says that it runs it, so a
            # reply that gets lost on the way does no harm.
            for job in self.jobs.values():
                if job.worker == worker.name and job.state == ASSIGNED:
                    return {"id": job.id, "type": job.type, "params": job.params}
            return None

    def finish(
        self,
        worker: str,
        job_id: str,
        result: object,
        error: str | None,
        files: Sequence[tuple[str, bytes]] = (),
    ) -> bool:
        """Record an outcome. False if the job has since gone to another worker."""
        with self._lock:
            job = self.jobs.get(job_id)
            if not job or job.worker != worker or not (job.active or job.state == QUEUED):
                return False
            # Named here, not by the worker, so that a name can't point somewhere else.
            for number, (kind, content) in enumerate(files, 1):
                name = f"{job.id}-{number}.{kind}"
                (self._results / name).write_bytes(content)
                job.files.append(name)
            job.state = FAILED if error else DONE
            job.result, job.error = result, error
            self._forget_old()
            self._save()
            return True

    # Inner workings. All of these expect the lock to be held.

    def _find(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise Refused(404, f"There is no job '{job_id}'.")
        return self.jobs[job_id]

    def _online(self, worker: Worker) -> bool:
        return self._clock() - worker.last_seen <= OFFLINE_AFTER

    def _lost(self, job: Job) -> None:
        if job.attempts >= MAX_ATTEMPTS:
            job.state = FAILED
            job.error = f"The computer running it dropped out {MAX_ATTEMPTS} times."
        else:
            job.state = QUEUED  # job.worker stays, so that worker can pick it up again
        self._save()

    def _update(self) -> None:
        """Take jobs back from workers that went silent, then hand out waiting ones."""
        for job in self.jobs.values():
            if job.active:
                worker = self.workers.get(job.worker or "")
                seen = worker.last_seen if worker else self._started
                if self._clock() - seen > OFFLINE_AFTER:
                    self._lost(job)

        busy = {job.worker for job in self.jobs.values() if job.active}
        idle = [w for w in self.workers.values() if self._online(w) and w.name not in busy]
        for job in self.jobs.values():  # oldest first
            if job.state != QUEUED:
                continue
            fitting = [w for w in idle if w.can_do(job) and w.fits(job, "free")]
            if not fitting:
                continue
            # The tightest fit, which keeps the big cards free for the big jobs.
            best = min(fitting, key=lambda w: (w.vram("free"), w.ram["free"], w.name))
            job.state, job.worker = ASSIGNED, best.name
            job.attempts += 1
            idle.remove(best)
            self._save()

    def _why_waiting(self, job: Job) -> str:
        online = [w for w in self.workers.values() if self._online(w)]
        if not online:
            return "no computer is online"
        able = [w for w in online if w.can_do(job)]
        if not able:
            return "no online computer offers this job type with these settings"
        big_enough = [w for w in able if w.fits(job, "total")]
        if not big_enough:
            return "no online computer that offers it has that much memory"
        busy = {j.worker for j in self.jobs.values() if j.active}
        if all(w.name in busy for w in big_enough):
            return "every computer it fits on is busy"
        return "the computers it fits on have too little free memory right now"

    def _describe(self, job: Job) -> dict:
        waiting = self._why_waiting(job) if job.state == QUEUED else None
        return {**asdict(job), "waiting": waiting}

    def _forget_old(self) -> None:
        over = [j.id for j in self.jobs.values() if not j.active and j.state != QUEUED]
        for job_id in over[:-KEEP_FINISHED]:
            for name in self.jobs.pop(job_id).files:
                (self._results / name).unlink(missing_ok=True)

    def _save(self) -> None:
        temporary = self._state_file.with_suffix(".tmp")
        text = json.dumps([asdict(job) for job in self.jobs.values()])
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temporary, self._state_file)
