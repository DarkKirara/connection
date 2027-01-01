import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hive.scheduler import MAX_ATTEMPTS, OFFLINE_AFTER, Refused, Scheduler, Worker

GB = 1024


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def computer(name, vram, ram, instance="1", free=None, offers=None):
    gpus = [{"name": "GPU", "total": vram * GB, "free": (vram if free is None else free) * GB}]
    memory = {"total": ram * GB, "free": ram * GB}
    return Worker(name, instance, gpus, memory, offers or {"ping": {}}, 0)


SMALL, BIG = ("small", 12, 32), ("big", 32, 64)


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.hub = Scheduler(self.folder, self.clock)

    def submit(self, vram=0, ram=0, **params):
        return self.hub.submit("ping", params, vram * GB, ram * GB)

    def poll(self, spec, running=None, **options):
        return self.hub.poll(computer(*spec, **options), running)

    def test_small_job_leaves_the_big_card_free(self):
        self.poll(BIG)
        self.poll(SMALL)
        self.assertEqual(self.submit(vram=8)["worker"], "small")
        self.assertEqual(self.submit(vram=20)["worker"], "big")

    def test_ram_need_counts(self):
        self.poll(SMALL)
        self.poll(BIG)
        self.assertEqual(self.submit(ram=48)["worker"], "big")

    def test_uses_free_memory_not_total(self):
        self.poll(SMALL, free=2)
        self.poll(BIG)
        self.assertEqual(self.submit(vram=8)["worker"], "big")

    def test_memory_of_two_gpus_is_not_added_up(self):
        worker = computer(*SMALL)
        worker.gpus *= 2
        self.hub.poll(worker, None)
        self.assertEqual(self.submit(vram=20)["state"], "queued")

    def test_one_job_at_a_time(self):
        self.poll(SMALL)
        first, second = self.submit(), self.submit()
        self.assertEqual(second["waiting"], "every computer it fits on is busy")
        self.hub.finish("small", first["id"], "ok", None)
        self.assertEqual(self.poll(SMALL)["id"], second["id"])

    def test_says_why_a_job_waits(self):
        self.assertIn("no computer is online", self.submit(vram=20)["waiting"])
        self.poll(SMALL, free=1, offers={"ping": {}, "ask": {"model": ["a"]}})
        self.assertIn("that much memory", self.submit(vram=20)["waiting"])
        self.assertIn("free memory right now", self.submit(vram=8)["waiting"])
        self.assertIn("offers this job type", self.hub.submit("other", {})["waiting"])
        self.assertIn("with these settings", self.hub.submit("ask", {"model": "b"})["waiting"])

    def test_waiting_job_goes_to_a_computer_that_joins_later(self):
        self.poll(SMALL)
        job = self.submit(vram=20)
        self.assertEqual(self.poll(BIG)["id"], job["id"])

    def test_job_is_offered_again_until_the_worker_has_it(self):
        self.poll(SMALL)
        job = self.submit()
        self.assertEqual(self.poll(SMALL)["id"], job["id"])
        self.assertEqual(self.poll(SMALL)["id"], job["id"])
        self.assertIsNone(self.poll(SMALL, running=job["id"]))
        self.assertEqual(self.hub.job(job["id"])["state"], "running")

    def test_job_moves_when_its_computer_goes_offline(self):
        self.poll(SMALL)
        job = self.submit()
        self.poll(SMALL, running=job["id"])
        self.clock.now += OFFLINE_AFTER + 1
        self.assertEqual(self.poll(BIG)["id"], job["id"])
        online = {w["name"]: w["online"] for w in self.hub.status()["workers"]}
        self.assertEqual(online, {"small": False, "big": True})
        # The first computer comes back with an answer that is no longer wanted.
        self.assertFalse(self.hub.finish("small", job["id"], "late", None))
        self.assertTrue(self.hub.finish("big", job["id"], "ok", None))
        self.assertEqual(self.hub.job(job["id"])["result"], "ok")

    def test_computer_back_after_a_short_outage_keeps_its_job(self):
        self.poll(SMALL)
        job = self.submit()
        self.poll(SMALL, running=job["id"])
        self.clock.now += OFFLINE_AFTER + 1
        self.assertEqual(self.hub.job(job["id"])["state"], "queued")
        self.poll(SMALL, running=job["id"])
        found = self.hub.job(job["id"])
        self.assertEqual((found["state"], found["attempts"]), ("running", 1))

    def test_job_that_keeps_crashing_its_computer_is_given_up(self):
        job = self.submit()
        for attempt in range(MAX_ATTEMPTS):
            # Crashes before it can even report that it started.
            self.assertEqual(self.poll(SMALL, instance=str(attempt))["id"], job["id"])
            self.clock.now += OFFLINE_AFTER + 1
        self.assertIsNone(self.poll(SMALL, instance="last"))
        self.assertEqual(self.hub.job(job["id"])["state"], "failed")

    def test_two_online_workers_cannot_share_a_name(self):
        self.poll(SMALL, instance="1")
        with self.assertRaises(Refused):
            self.poll(SMALL, instance="2")

    def test_cancel_only_while_waiting(self):
        job = self.submit()
        self.assertEqual(self.hub.cancel(job["id"])["state"], "cancelled")
        self.assertIsNone(self.poll(SMALL))
        with self.assertRaises(Refused):
            self.hub.cancel(self.submit()["id"])

    def test_jobs_survive_a_hub_restart(self):
        self.poll(SMALL)
        running, waiting = self.submit(), self.submit()
        self.poll(SMALL, running=running["id"])
        self.hub = Scheduler(self.folder, self.clock)
        self.poll(SMALL, running=running["id"])
        self.assertEqual(self.hub.job(running["id"])["state"], "running")
        self.assertEqual(self.hub.job(waiting["id"])["state"], "queued")

    def test_files_are_dropped_with_their_old_job(self):
        self.poll(SMALL)
        with mock.patch("hive.scheduler.KEEP_FINISHED", 1):
            first = self.submit()
            self.hub.finish("small", first["id"], None, None, [("png", b"1")])
            second = self.submit()
            self.hub.finish("small", second["id"], None, None, [("png", b"2")])
        kept = [path.name for path in (self.folder / "results").iterdir()]
        self.assertEqual(kept, [f"{second['id']}-1.png"])
