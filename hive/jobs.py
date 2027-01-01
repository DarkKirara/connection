"""The only things a worker will do. The hub can name a job here, never send code.

To add a job type, write a function that takes the job's parameters and returns
something JSON can hold, then add it to HANDLERS and offered_jobs(). Return Output
instead if the job makes files.
"""

from __future__ import annotations

import http.client
import json
import os
import platform
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlencode

OLLAMA = ("127.0.0.1", 11434)
LLAMA = ("127.0.0.1", int(os.environ.get("HIVE_LLAMA_PORT", "8080")))
LLAMA_KEY = os.environ.get("HIVE_LLAMA_KEY", "").strip()  # only ever sent to this computer
# ComfyUI's usual port, then the one its older desktop app used.
COMFYUI_PORTS = [int(p) for p in os.environ.get("HIVE_COMFYUI_PORT", "8188,8000").split(",")]
# What ComfyUI's own Wan 2.2 14B text-to-video template installs, by model folder.
WAN = "wan2.2"
WAN_FILES = {
    "diffusion_models": [
        "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
        "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
    ],
    "loras": [
        "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
        "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
    ],
    "text_encoders": ["umt5_xxl_fp8_e4m3fn_scaled.safetensors"],
    "vae": ["wan_2.1_vae.safetensors"],
}
# The FLUX.2 dev files, by model folder.
FLUX = "flux.2-dev"
FLUX_FILES = {
    "diffusion_models": ["flux2_dev_fp8mixed.safetensors"],
    "text_encoders": ["mistral_3_small_flux2_fp8.safetensors"],
    "vae": ["flux2-vae.safetensors"],
}
JOB_TIMEOUT = 3600  # seconds


class JobError(Exception):
    """The job could not be done, for a reason worth showing to the person."""


@dataclass
class Output:
    result: object
    files: list[tuple[str, bytes]]  # the kind, such as "png", and the contents


def _text(params: dict, name: str, default: str | None = None) -> str:
    value = params.get(name, default)
    if not isinstance(value, str) or (default is None and not value):
        raise JobError(f"This job needs a text parameter named '{name}'.")
    return value


def _whole(params: dict, name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(params.get(name, default))
    except (TypeError, ValueError):
        value = low - 1
    if not low <= value <= high:
        raise JobError(f"'{name}' must be a whole number from {low} to {high}.")
    return value


def _number(params: dict, name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(params.get(name, default))
    except (TypeError, ValueError):
        value = low - 1
    if not low <= value <= high:
        raise JobError(f"'{name}' must be a number from {low} to {high}.")
    return value


def _local(
    address: tuple[str, int],
    method: str,
    path: str,
    body: dict | None,
    timeout: float,
    key: str = "",
) -> tuple[int, bytes]:
    """Ask an app on this computer."""
    connection = http.client.HTTPConnection(*address, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        connection.request(
            method, path, json.dumps(body) if body is not None else None, headers
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _ollama(method: str, path: str, body: dict | None = None, timeout: float = 5) -> dict:
    status, content = _local(OLLAMA, method, path, body, timeout)
    reply = json.loads(content)
    if status != 200:
        raise JobError(f"Ollama said: {reply.get('error', status)}")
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
    return {"response": _ollama("POST", "/api/generate", body, timeout=JOB_TIMEOUT)["response"]}


def _ollama_models() -> list[str]:
    try:
        names = [model["name"] for model in _ollama("GET", "/api/tags")["models"]]
    except (OSError, http.client.HTTPException, ValueError, LookupError, JobError):
        return []  # Ollama is not installed or not running
    # Ollama treats "name" and "name:latest" as the same model.
    return names + [n.removesuffix(":latest") for n in names if n.endswith(":latest")]


def _llama(method: str, path: str, body: dict | None = None, timeout: float = 5) -> dict:
    status, content = _local(LLAMA, method, path, body, timeout, LLAMA_KEY)
    try:
        reply = json.loads(content)
    except ValueError:
        raise JobError(f"llama.cpp gave an answer that makes no sense ({status}).") from None
    if status != 200:
        error = reply.get("error") if isinstance(reply, dict) else None
        reason = error.get("message") if isinstance(error, dict) else f"error {status}"
        raise JobError(f"llama.cpp said: {reason}")
    return reply


def llama_chat(params: dict) -> dict:
    """Ask the model that llama.cpp's server already has loaded here, and leave it loaded."""
    body: dict = {"messages": [{"role": "user", "content": _text(params, "prompt")}]}
    if "model" in params:
        body["model"] = _text(params, "model")
    choice = _llama("POST", "/v1/chat/completions", body, timeout=JOB_TIMEOUT)["choices"][0]
    return {"response": choice["message"]["content"], "ended": choice["finish_reason"]}


def _llama_models() -> list[str]:
    try:
        models = _llama("GET", "/v1/models")["data"]
        # Other apps use this port and address too, but don't say that they are llama.cpp.
        return [model["id"] for model in models if model["owned_by"] == "llamacpp"]
    except (OSError, http.client.HTTPException, LookupError, TypeError, JobError):
        return []


def _comfyui(method: str, path: str, body: dict | None = None) -> bytes:
    status, content = _local(_comfyui_address(), method, path, body, timeout=30)
    if status != 200:
        try:
            reason = json.loads(content)["error"]["message"]
        except (ValueError, LookupError, TypeError):
            reason = f"error {status}"
        raise JobError(f"ComfyUI said: {reason}")
    return content


def _comfyui_address() -> tuple[str, int]:
    for port in COMFYUI_PORTS:
        if _comfyui_files(port, "checkpoints") is not None:
            return ("127.0.0.1", port)
    raise JobError("ComfyUI is not running on this computer.")


def _comfyui_files(port: int, folder: str) -> list[str] | None:
    """A model folder's files, or None if what answers at this port is not ComfyUI."""
    try:
        status, content = _local(("127.0.0.1", port), "GET", f"/models/{folder}", None, 5)
        names = json.loads(content) if status == 200 else None
    except (OSError, http.client.HTTPException, ValueError):
        return None
    is_list = isinstance(names, list) and all(isinstance(name, str) for name in names)
    return names if is_list else None


def _comfyui_models() -> list[str]:
    """The image models, best first. Those made of several files are offered as one."""
    for port in COMFYUI_PORTS:
        if (names := _comfyui_files(port, "checkpoints")) is not None:
            folders = {folder for files, _ in COMFYUI_SETS.values() for folder in files}
            there = {folder: set(_comfyui_files(port, folder) or []) for folder in folders}
            whole = [
                name for name, (files, _) in COMFYUI_SETS.items()
                if all(set(needed) <= there[folder] for folder, needed in files.items())
            ]
            return whole + names
    return []


def comfyui_image(params: dict) -> Output:
    """Make one picture in this computer's own ComfyUI, then free the memory."""
    if "model" in params:
        model = _text(params, "model")
    elif models := _comfyui_models():
        model = models[0]
    else:
        raise JobError("ComfyUI is not running on this computer, or has no image model.")
    seed = _whole(params, "seed", random.getrandbits(32), 0, 2**64 - 1)
    if model in COMFYUI_SETS:
        steps = COMFYUI_SETS[model][1](params, seed)
    else:
        steps = _checkpoint_steps(params, model, seed)
    workflow = {key: {"class_type": kind, "inputs": values} for key, (kind, values) in steps.items()}
    try:
        job_id = json.loads(_comfyui("POST", "/prompt", {"prompt": workflow}))["prompt_id"]
        outputs = _comfyui_wait(job_id)
        pictures = [image for output in outputs.values() for image in output.get("images", [])]
        if not pictures:
            raise JobError("ComfyUI finished without making a picture.")
        files = []
        for picture in pictures:
            where = {key: picture[key] for key in ("filename", "subfolder", "type")}
            files.append(("png", _comfyui("GET", f"/view?{urlencode(where)}")))
        return Output({"model": model, "seed": seed}, files)
    finally:
        try:
            _comfyui("POST", "/free", {"unload_models": True, "free_memory": True})
        except (OSError, http.client.HTTPException, JobError):
            pass  # the picture matters more than the tidying up


# The workflows. ["4", 1] is output 1 of step 4.


def _checkpoint_steps(params: dict, model: str, seed: int) -> dict[str, tuple[str, dict]]:
    """ComfyUI's standard text-to-image workflow, for a model that is a single file."""
    return {
        "4": ("CheckpointLoaderSimple", {"ckpt_name": model}),
        "5": ("EmptyLatentImage", {
            "width": _whole(params, "width", 1024, 64, 4096) // 8 * 8,
            "height": _whole(params, "height", 1024, 64, 4096) // 8 * 8,
            "batch_size": 1,
        }),
        "6": ("CLIPTextEncode", {"clip": ["4", 1], "text": _text(params, "prompt")}),
        "7": ("CLIPTextEncode", {"clip": ["4", 1], "text": _text(params, "avoid", "")}),
        "3": ("KSampler", {
            "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0],
            "latent_image": ["5", 0], "seed": seed,
            "steps": _whole(params, "steps", 20, 1, 150),
            "cfg": _whole(params, "cfg", 7, 1, 30),
            "sampler_name": "euler", "scheduler": "normal", "denoise": 1,
        }),
        "8": ("VAEDecode", {"samples": ["3", 0], "vae": ["4", 2]}),
        "9": ("SaveImage", {"images": ["8", 0], "filename_prefix": "hive"}),
    }


def _refuse(params: dict, model: str, *names: str) -> None:
    if unused := sorted(set(names) & params.keys()):
        raise JobError(f"{model} can't use {' or '.join(unused)}.")


def _flux_steps(params: dict, seed: int) -> dict[str, tuple[str, dict]]:
    """Its makers' own settings: 50 steps, guidance 4, and steps spaced by picture size."""
    _refuse(params, FLUX, "avoid", "cfg")
    size = {
        "width": _whole(params, "width", 1536, 64, 2048) // 16 * 16,
        "height": _whole(params, "height", 1024, 64, 2048) // 16 * 16,
    }
    return {
        "1": ("CLIPLoader", {
            "clip_name": FLUX_FILES["text_encoders"][0], "type": "flux2", "device": "default",
        }),
        "2": ("VAELoader", {"vae_name": FLUX_FILES["vae"][0]}),
        "3": ("UNETLoader", {
            "unet_name": FLUX_FILES["diffusion_models"][0], "weight_dtype": "default",
        }),
        "4": ("CLIPTextEncode", {"clip": ["1", 0], "text": _text(params, "prompt")}),
        "5": ("FluxGuidance", {"conditioning": ["4", 0], "guidance": _number(params, "guidance", 4, 1, 10)}),
        "6": ("BasicGuider", {"model": ["3", 0], "conditioning": ["5", 0]}),
        "7": ("RandomNoise", {"noise_seed": seed}),
        "8": ("KSamplerSelect", {"sampler_name": "euler"}),
        "9": ("Flux2Scheduler", {"steps": _whole(params, "steps", 50, 1, 100), **size}),
        "10": ("EmptyFlux2LatentImage", {**size, "batch_size": 1}),
        "11": ("SamplerCustomAdvanced", {
            "noise": ["7", 0], "guider": ["6", 0], "sampler": ["8", 0],
            "sigmas": ["9", 0], "latent_image": ["10", 0],
        }),
        "12": ("VAEDecode", {"samples": ["11", 0], "vae": ["2", 0]}),
        "13": ("SaveImage", {"images": ["12", 0], "filename_prefix": "hive"}),
    }


def _wan_steps(params: dict, seed: int) -> dict[str, tuple[str, dict]]:
    """One frame of Wan 2.2 14B video. One model lays the picture out, a second adds detail."""
    _refuse(params, WAN, "avoid", "steps", "cfg")
    high, low = WAN_FILES["diffusion_models"]
    high_speed, low_speed = WAN_FILES["loras"]
    sampling = {
        "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
        "positive": ["4", 0], "negative": ["5", 0],
    }
    return {
        "1": ("CLIPLoader", {
            "clip_name": WAN_FILES["text_encoders"][0], "type": "wan", "device": "default",
        }),
        "2": ("VAELoader", {"vae_name": WAN_FILES["vae"][0]}),
        "3": ("EmptyHunyuanLatentVideo", {
            "width": _whole(params, "width", 1024, 64, 2048) // 16 * 16,
            "height": _whole(params, "height", 1024, 64, 2048) // 16 * 16,
            "length": 1, "batch_size": 1,
        }),
        "4": ("CLIPTextEncode", {"clip": ["1", 0], "text": _text(params, "prompt")}),
        "5": ("CLIPTextEncode", {"clip": ["1", 0], "text": ""}),
        "6": ("UNETLoader", {"unet_name": high, "weight_dtype": "default"}),
        "7": ("UNETLoader", {"unet_name": low, "weight_dtype": "default"}),
        "8": ("LoraLoaderModelOnly", {
            "model": ["6", 0], "lora_name": high_speed, "strength_model": 1.0,
        }),
        "9": ("LoraLoaderModelOnly", {
            "model": ["7", 0], "lora_name": low_speed, "strength_model": 1.0,
        }),
        "10": ("ModelSamplingSD3", {"model": ["8", 0], "shift": 5.0}),
        "11": ("ModelSamplingSD3", {"model": ["9", 0], "shift": 5.0}),
        "12": ("KSamplerAdvanced", {
            **sampling, "model": ["10", 0], "latent_image": ["3", 0],
            "add_noise": "enable", "noise_seed": seed,
            "start_at_step": 0, "end_at_step": 4, "return_with_leftover_noise": "enable",
        }),
        "13": ("KSamplerAdvanced", {
            **sampling, "model": ["11", 0], "latent_image": ["12", 0],
            "add_noise": "disable", "noise_seed": 0,
            "start_at_step": 4, "end_at_step": 10000, "return_with_leftover_noise": "disable",
        }),
        "14": ("VAEDecode", {"samples": ["13", 0], "vae": ["2", 0]}),
        "15": ("SaveImage", {"images": ["14", 0], "filename_prefix": "hive"}),
    }


# Models made of several files: what they need, and how to use them. Best first.
COMFYUI_SETS: dict[str, tuple[dict[str, list[str]], Callable[[dict, int], dict]]] = {
    FLUX: (FLUX_FILES, _flux_steps),
    WAN: (WAN_FILES, _wan_steps),
}


def _comfyui_wait(job_id: str, every: float = 1) -> dict:
    deadline = time.monotonic() + JOB_TIMEOUT
    while time.monotonic() < deadline:
        # A workflow appears in the history once it has ended, well or badly.
        entry = json.loads(_comfyui("GET", f"/history/{job_id}")).get(job_id)
        if entry:
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                details = [data for kind, data in status.get("messages", [])
                           if kind == "execution_error"]
                reason = details[0].get("exception_message") if details else "it was stopped"
                raise JobError(f"ComfyUI could not make the picture: {reason}")
            return entry["outputs"]
        time.sleep(every)
    raise JobError("ComfyUI took over an hour.")


HANDLERS: dict[str, Callable[[dict], object]] = {
    "ping": ping,
    "ollama-generate": ollama_generate,
    "llama-chat": llama_chat,
    "comfyui-image": comfyui_image,
}


def offered_jobs() -> dict[str, dict[str, list]]:
    """What this computer can do now, with the allowed values of limited parameters."""
    offered: dict[str, dict[str, list]] = {"ping": {}}
    if models := _ollama_models():
        offered["ollama-generate"] = {"model": models}
    if models := _llama_models():
        offered["llama-chat"] = {"model": [None, *models]}  # None: a job need not name one
    if models := _comfyui_models():
        offered["comfyui-image"] = {"model": [None, *models]}
    return offered
