import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from hive import jobs
from hive.auth import load_secret, save_secret
from hive.cli import parse_size
from hive.machine import parse_nvidia_smi, read_gpus, read_ram
from hive.scheduler import Job, Worker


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


class FakeComfyUI(FakeOllama):
    """Answers like ComfyUI, and needs two looks at the history before a picture is ready."""

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/models/checkpoints":
            self._send(200, ["sdxl.safetensors", "broken.safetensors"])
        elif url.path.startswith("/models/"):
            self._send(200, self.server.folders.get(url.path.split("/")[2], []))
        elif url.path == "/history/job-1":
            self.server.looks += 1
            if self.server.looks < 2:
                return self._send(200, {})
            if self.server.workflow["4"]["inputs"].get("ckpt_name") == "broken.safetensors":
                messages = [["execution_start", {}],
                            ["execution_error", {"exception_message": "out of memory"}]]
                status = {"status_str": "error", "completed": False, "messages": messages}
                return self._send(200, {"job-1": {"outputs": {}, "status": status}})
            image = {"filename": "hive 1.png", "subfolder": "", "type": "output"}
            status = {"status_str": "success", "completed": True, "messages": []}
            self._send(200, {"job-1": {"outputs": {"9": {"images": [image]}}, "status": status}})
        elif url.path == "/view" and parse_qs(url.query)["filename"] == ["hive 1.png"]:
            self._send(200, "picture")
        else:
            self._send(404, {})

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/free":
            self.server.freed = asked
            return self._send(200, None)
        self.server.workflow, self.server.looks = asked["prompt"], 0
        if asked["prompt"]["6"]["inputs"].get("text") == "refuse":
            return self._send(400, {"error": {"message": "bad workflow"}, "node_errors": {}})
        self._send(200, {"prompt_id": "job-1", "number": 1})


class FakeLlama(FakeOllama):
    owner = "llamacpp"
    key = ""

    def _allowed(self):
        if self.key and self.headers["Authorization"] != f"Bearer {self.key}":
            self._send(401, {"error": {"code": 401, "message": "Invalid API Key"}})
            return False
        return True

    def do_GET(self):
        if self._allowed():
            self._send(200, {"object": "list", "data": [{"id": "qwen.gguf", "owned_by": self.owner}]})

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self._allowed():
            return
        question = asked["messages"][0]["content"]
        if question == "too long":
            return self._send(400, {"error": {"code": 400, "message": "exceeds the context"}})
        message = {"role": "assistant", "content": f"{question}!", "reasoning_content": "hmm"}
        self._send(200, {"choices": [{"message": message, "finish_reason": "stop"}]})


class JobsTest(unittest.TestCase):
    def setUp(self):
        # Never touch apps that really run on the computer doing the tests.
        for name, value in (("OLLAMA", ("127.0.0.1", 1)), ("LLAMA", ("127.0.0.1", 1)),
                            ("LLAMA_KEY", ""), ("COMFYUI_PORTS", [])):
            patch = mock.patch.object(jobs, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def serve(self, app):
        server = HTTPServer(("127.0.0.1", 0), app)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def comfyui(self):
        server = self.serve(FakeComfyUI)
        server.folders = {}
        jobs.COMFYUI_PORTS = [1, server.server_port]  # nothing answers at the first
        return server

    def test_llama_answers_with_the_model_it_has_loaded(self):
        jobs.LLAMA = self.serve(FakeLlama).server_address
        offers = jobs.offered_jobs()
        worker = Worker("a", "1", [], {"total": 0, "free": 0}, offers, 0)
        for params, fits in (({}, True), ({"model": "qwen.gguf"}, True), ({"model": "x"}, False)):
            self.assertEqual(worker.can_do(Job("llama-chat", params)), fits, params)
        self.assertEqual(jobs.llama_chat({"prompt": "hi"}), {"response": "hi!", "ended": "stop"})
        with self.assertRaisesRegex(jobs.JobError, "exceeds the context"):
            jobs.llama_chat({"prompt": "too long"})

    def test_llama_with_a_key(self):
        jobs.LLAMA = self.serve(FakeLlama).server_address
        with mock.patch.object(FakeLlama, "key", "k"):
            with self.assertRaisesRegex(jobs.JobError, "Invalid API Key"):
                jobs.llama_chat({"prompt": "hi"})
            jobs.LLAMA_KEY = "k"
            self.assertIn("llama-chat", jobs.offered_jobs())
            self.assertEqual(jobs.llama_chat({"prompt": "hi"})["response"], "hi!")

    def test_another_app_on_the_same_port_is_not_taken_for_llama(self):
        jobs.LLAMA = self.serve(FakeLlama).server_address
        with mock.patch.object(FakeLlama, "owner", "someone"):
            self.assertEqual(jobs.offered_jobs(), {"ping": {}})

    def test_comfyui_makes_a_picture(self):
        server = self.comfyui()
        self.assertEqual(jobs.offered_jobs()["comfyui-image"],
                         {"model": [None, "sdxl.safetensors", "broken.safetensors"]})
        with mock.patch("hive.jobs.time.sleep"):
            made = jobs.comfyui_image({"model": "sdxl.safetensors", "prompt": "a cat",
                                       "width": "770", "seed": "5"})
        self.assertEqual(made.result, {"model": "sdxl.safetensors", "seed": 5})
        self.assertEqual(made.files, [("png", b'"picture"')])
        self.assertEqual(server.workflow["6"]["inputs"]["text"], "a cat")
        self.assertEqual(server.workflow["5"]["inputs"]["width"], 768)
        self.assertEqual(server.freed, {"unload_models": True, "free_memory": True})
        self.assert_links_work(server.workflow)

    def assert_links_work(self, workflow):
        for node in workflow.values():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], workflow)

    def test_comfyui_uses_wan_when_all_its_files_are_there(self):
        server = self.comfyui()
        server.folders = {**jobs.WAN_FILES, "vae": []}
        self.assertNotIn("wan2.2", jobs.offered_jobs()["comfyui-image"]["model"])
        server.folders = jobs.WAN_FILES
        self.assertEqual(jobs.offered_jobs()["comfyui-image"]["model"][:2], [None, "wan2.2"])
        with mock.patch("hive.jobs.time.sleep"):
            made = jobs.comfyui_image({"prompt": "a cat", "seed": "5"})
            with self.assertRaisesRegex(jobs.JobError, "can't use avoid or steps"):
                jobs.comfyui_image({"prompt": "a cat", "avoid": "dogs", "steps": "9"})
        self.assertEqual(made.result, {"model": "wan2.2", "seed": 5})
        self.assertEqual(server.workflow["4"]["inputs"]["text"], "a cat")
        self.assertEqual(server.workflow["12"]["inputs"]["noise_seed"], 5)
        self.assert_links_work(server.workflow)

    def test_comfyui_prefers_flux_but_can_still_be_told_to_use_wan(self):
        server = self.comfyui()
        server.folders = {folder: jobs.WAN_FILES.get(folder, []) + jobs.FLUX_FILES.get(folder, [])
                          for folder in {*jobs.WAN_FILES, *jobs.FLUX_FILES}}
        self.assertEqual(jobs.offered_jobs()["comfyui-image"]["model"][:3],
                         [None, "flux.2-dev", "wan2.2"])
        with mock.patch("hive.jobs.time.sleep"):
            made = jobs.comfyui_image({"prompt": "a cat", "seed": "5", "width": "770"})
            self.assertEqual(made.result, {"model": "flux.2-dev", "seed": 5})
            self.assertEqual(server.workflow["4"]["inputs"]["text"], "a cat")
            self.assertEqual(server.workflow["7"]["inputs"]["noise_seed"], 5)
            self.assertEqual(server.workflow["9"]["inputs"],
                             {"steps": 50, "width": 768, "height": 1024})
            jobs.comfyui_image({"prompt": "a cat", "guidance": "2.5"})
            self.assertEqual(server.workflow["5"]["inputs"]["guidance"], 2.5)
            for wrong in ("much", "nan", "99"):
                with self.assertRaisesRegex(jobs.JobError, "guidance"):
                    jobs.comfyui_image({"prompt": "a cat", "guidance": wrong})
            self.assert_links_work(server.workflow)
            made = jobs.comfyui_image({"prompt": "a cat", "model": "wan2.2"})
            self.assertEqual(made.result["model"], "wan2.2")

    def test_comfyui_problems_are_explained(self):
        server = self.comfyui()
        good = {"model": "sdxl.safetensors", "prompt": "a cat"}
        with mock.patch("hive.jobs.time.sleep"):
            for change, message in (
                ({"model": "broken.safetensors"}, "out of memory"),
                ({"prompt": "refuse"}, "bad workflow"),
                ({"steps": "many"}, "steps"),
                ({"width": "99999"}, "width"),
            ):
                with self.subTest(change), self.assertRaisesRegex(jobs.JobError, message):
                    jobs.comfyui_image(good | change)
        self.assertTrue(server.freed)
        jobs.COMFYUI_PORTS = []
        with self.assertRaisesRegex(jobs.JobError, "not running"):
            jobs.comfyui_image(good)

    def test_ollama(self):
        server = self.serve(FakeOllama)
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
        with (mock.patch.object(jobs, "_ollama_models", return_value=["m"]),
              mock.patch.object(jobs, "_llama_models", return_value=["m"]),
              mock.patch.object(jobs, "_comfyui_models", return_value=["m"])):
            self.assertEqual(set(jobs.offered_jobs()), set(jobs.HANDLERS))
