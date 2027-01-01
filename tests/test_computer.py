import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from hive import jobs
from hive.auth import load_secret, save_secret
from hive.cli import parse_size
from hive.machine import parse_nvidia_smi, read_gpus, read_ram


class MachineTest(unittest.TestCase):
    def test_reads_nvidia_smi(self):
        text = "NVIDIA GeForce RTX 5090, 32607, 31000\nOdd, name, 12282, 900\nOld, [N/A], [N/A]\n"
        self.assertEqual(parse_nvidia_smi(text), [
            {"name": "NVIDIA GeForce RTX 5090", "total": 32607, "free": 31000},
            {"name": "Odd, name", "total": 12282, "free": 900},
        ])

    def test_no_nvidia_card(self):
        with mock.patch("hive.machine.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(read_gpus(), [])

    def test_reads_this_computers_memory(self):
        ram = read_ram()
        self.assertGreater(ram["total"], 256)
        self.assertTrue(0 < ram["free"] <= ram["total"])


class SettingsTest(unittest.TestCase):
    def test_secret_is_kept_and_never_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.dict(os.environ, {"HIVE_HOME": folder, "HIVE_SECRET": ""}):
                with self.assertRaises(ValueError):
                    load_secret()
                with self.assertRaises(ValueError):
                    save_secret("short")
                path = save_secret()
                self.assertEqual(load_secret().decode(), Path(path).read_text().strip())
                with self.assertRaises(FileExistsError):
                    save_secret()

    def test_sizes(self):
        self.assertEqual([parse_size(s) for s in ("8GB", "8", "1.5g", "512MB")],
                         [8192, 8192, 1536, 512])


class FakeOllama(BaseHTTPRequestHandler):
    def _send(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"models": [{"name": "tiny:latest"}, {"name": "big:70b"}]})

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if asked["model"] != "tiny":
            return self._send(404, {"error": "model not found"})
        self._send(200, {"response": f"{asked['prompt']}!", "done": not asked["stream"]})

    def log_message(self, *args):
        pass


class JobsTest(unittest.TestCase):
    def test_ollama(self):
        server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with mock.patch.object(jobs, "OLLAMA", server.server_address):
            self.assertEqual(jobs.offered_jobs()["ollama-generate"],
                             {"model": ["tiny:latest", "big:70b", "tiny"]})
            self.assertEqual(jobs.ollama_generate({"model": "tiny", "prompt": "hi"}),
                             {"response": "hi!"})
            with self.assertRaisesRegex(jobs.JobError, "not found"):
                jobs.ollama_generate({"model": "other", "prompt": "hi"})

    def test_without_ollama_only_ping_is_offered(self):
        with mock.patch.object(jobs, "_ollama", side_effect=ConnectionRefusedError):
            self.assertEqual(jobs.offered_jobs(), {"ping": {}})

    def test_every_offered_job_has_a_handler(self):
        with mock.patch.object(jobs, "_ollama_models", return_value=["m"]):
            self.assertEqual(set(jobs.offered_jobs()), set(jobs.HANDLERS))
