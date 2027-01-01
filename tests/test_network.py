"""A real hub on this computer's own address, with simulated computers joined to it."""

import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from hive.auth import sign_request
from hive.cli import format_status, show_job
from hive.client import HubClient, HubError
from hive.hub import HubServer, is_private
from hive.jobs import JobError, Output
from hive.scheduler import Scheduler
from hive.worker import MAX_FILES, MAX_RESULT, WorkerLoop

SECRET = b"s" * 32
GB = 1024


def machine(vram, ram):
    return {
        "gpus": [{"name": f"Simulated {vram} GB", "total": vram * GB, "free": vram * GB}],
        "ram": {"total": ram * GB, "free": ram * GB},
    }


def fail(params):
    raise JobError("no luck")


def crash(params):
    return 1 / 0


class NetworkTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.server = HubServer(("127.0.0.1", 0), SECRET, Scheduler(self.folder / "hub"))
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]
        self.client = self.connect()

    def connect(self, secret=SECRET):
        return HubClient(f"http://127.0.0.1:{self.port}", secret)

    def join(self, name, vram, ram, **handlers):
        handlers = {"where": lambda params: name, **handlers}
        loop = WorkerLoop(name, self.connect(), lambda: machine(vram, ram),
                          lambda: {kind: {} for kind in handlers}, handlers)
        loop.step()
        stop = threading.Event()
        thread = threading.Thread(target=loop.run, args=(stop, 0.02), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(stop.set)

    def finished(self, job):
        deadline = time.monotonic() + 10
        while job["state"] not in ("done", "failed"):
            self.assertLess(time.monotonic(), deadline, job)
            time.sleep(0.02)
            job = self.client.call("/job", id=job["id"])
        return job

    def submit(self, kind="where", vram=0, ram=0):
        return self.client.call("/submit", type=kind, params={}, vram=vram * GB, ram=ram * GB)

    def test_four_computers_share_the_work(self):
        gate = threading.Event()
        self.addCleanup(gate.set)

        def hold(name):
            return lambda params: gate.wait(10) and name

        for name, vram, ram in (("a", 12, 32), ("b", 12, 32), ("c", 32, 64), ("d", 8, 16)):
            self.join(name, vram, ram, hold=hold(name))
        jobs = [self.submit("hold", vram=v) for v in (24, 10, 10, 6)]
        status = self.client.call("/status")
        self.assertTrue(all(worker["online"] and worker["job"] for worker in status["workers"]))
        self.assertIn("busy with", format_status(status))
        gate.set()
        ran_on = [self.finished(job)["result"] for job in jobs]
        self.assertEqual([ran_on[0], sorted(ran_on[1:3]), ran_on[3]], ["c", ["a", "b"], "d"])

    def test_failures_are_reported_and_the_worker_carries_on(self):
        self.join("a", 12, 32, fail=fail, crash=crash, odd=lambda params: object(),
                  big=lambda params: "x" * (MAX_RESULT + 1))
        for kind, message in (("fail", "no luck"), ("crash", "ZeroDivisionError"),
                              ("odd", "TypeError"), ("big", "too large")):
            job = self.finished(self.submit(kind))
            self.assertEqual(job["state"], "failed")
            self.assertIn(message, job["error"])
        self.assertEqual(self.finished(self.submit())["result"], "a")

    def test_files_come_back_from_the_computer_that_made_them(self):
        picture = bytes(range(256)) * (MAX_FILES // 256)  # the largest that is allowed
        self.join("a", 12, 32, draw=lambda params: Output({"seed": 1}, [("png", picture)]),
                  huge=lambda params: Output(None, [("png", picture + b"!")]))
        job = self.finished(self.submit("draw"))
        self.assertEqual((job["state"], job["result"]), ("done", {"seed": 1}))
        with mock.patch("builtins.print"):
            show_job(self.client, job, str(self.folder / "mine"))
        self.assertEqual((self.folder / "mine" / f"{job['id']}-1.png").read_bytes(), picture)
        self.assertIn("too large", self.finished(self.submit("huge"))["error"])
        with self.assertRaisesRegex(HubError, "no file"):
            self.client.call("/file", id=job["id"], name="../jobs.json")

    def test_wrong_secret_is_refused(self):
        with self.assertRaisesRegex(HubError, "different shared secret"):
            self.connect(b"x" * 32).call("/status")

    def raw(self, path, body, headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(connection.close)
        connection.request("POST", path, body, headers)
        return connection.getresponse().status

    def test_requests_cannot_be_repeated_changed_or_kept(self):
        body = b"{}"
        headers = sign_request(SECRET, "POST", "/status", body)
        self.assertEqual(self.raw("/status", body, {}), 401)
        self.assertEqual(self.raw("/status", b'{"a": 1}', headers), 401)
        self.assertEqual(self.raw("/submit", body, headers), 401)
        self.assertEqual(self.raw("/status", body, headers), 200)
        self.assertEqual(self.raw("/status", body, headers), 403)
        with mock.patch("hive.auth.time.time", return_value=time.time() - 3600):
            old = sign_request(SECRET, "POST", "/status", body)
        self.assertEqual(self.raw("/status", body, old), 403)

    def test_bad_messages_get_an_answer(self):
        for path, data in (
            ("/poll", {"name": "../x", "instance": "1"}),
            ("/poll", {"name": "x", "instance": "1", "gpus": [1], "offers": {}}),
            ("/submit", {"type": "where", "vram": -1}),
            ("/submit", {"type": "where", "params": []}),
            ("/job", {"id": "missing"}),
            ("/nowhere", {}),
            ("/finish", {"files": [{"kind": "../x", "data": ""}]}),
            ("/finish", {"files": [{"kind": "png", "data": "not base64!"}]}),
        ):
            with self.subTest(path=path, data=data):
                body = json.dumps(data).encode()
                headers = sign_request(SECRET, "POST", path, body)
                self.assertIn(self.raw(path, body, headers), (400, 404))

    def test_worker_ignores_a_hub_that_does_not_know_the_secret(self):
        with mock.patch("hive.hub.sign_response", return_value="forged"):
            with self.assertRaisesRegex(HubError, "unsigned"):
                self.client.call("/status")

    def test_only_private_networks(self):
        for address in ("127.0.0.1", "192.168.1.5", "10.0.0.1", "172.16.0.1", "100.64.0.1"):
            self.assertTrue(is_private(address), address)
        for address in ("8.8.8.8", "172.32.0.1", "203.0.113.1", "nonsense"):
            self.assertFalse(is_private(address), address)
        with self.assertRaises(ValueError):
            HubServer(("203.0.113.1", 0), SECRET, self.server.scheduler)
        with mock.patch("hive.hub.is_private", return_value=False):
            with self.assertRaises(HubError):
                self.client.call("/status")
