# connection

Links your computers so you can send a job to all of them at once and have it run on
whichever one has room. One computer runs the **hub**. Every computer, including that one,
runs a **worker** that reports its graphics card, free video memory and free RAM. The hub
gives each job to the computer it fits most tightly, which keeps the largest card free for
the largest jobs.

It does not merge the computers into one: a job runs on a single computer, so it must fit in
that computer's memory.

## Setup

You need Python 3.10 or newer on each computer, and nothing else. It works on Windows and
Linux. Download this repository on each one and open a terminal in its folder. On Linux, type
`python3` where this says `python`.

1. **On the hub computer**, create the shared secret. It prints where it saved the file.

       python -m hive secret

2. **On each other computer**, enter the same secret. Copy the text across privately, for
   example on a USB stick.

       python -m hive secret --paste

3. **On the hub computer**, find its home network address (`ipconfig` on Windows, `ip addr`
   on Linux; it often starts with `192.168.`) and start the hub with it. If Windows asks,
   allow access on private networks only.

       python -m hive hub --host HUB-ADDRESS

4. **On every computer**, including the hub, start a worker in its own terminal:

       python -m hive worker --hub http://HUB-ADDRESS:8765

To add another computer later, repeat steps 2 and 4 on it. Nothing changes on the hub.

## Use

Add `--hub http://HUB-ADDRESS:8765` to each of these, or set `HIVE_HUB` to that address once.

    python -m hive status
    python -m hive submit ping --wait
    python -m hive submit llama-chat --wait --param prompt="Hello"
    python -m hive submit ollama-generate --vram 20GB --wait --param model=MODEL --param prompt="Hello"
    python -m hive submit comfyui-image --save pictures --param prompt="A lighthouse at dusk"
    python -m hive job JOB-ID
    python -m hive cancel JOB-ID

`--vram` and `--ram` say what the job needs. The hub trusts these numbers. A job that fits
nowhere waits, and `status` says why.

| Job type | What it does |
| --- | --- |
| `ping` | Answers with the computer's name. Good for a first test. |
| `llama-chat` | Asks the model already loaded in that computer's llama.cpp server (`llama-server`), and leaves it loaded. Leave out `--vram`, because the model already has its memory. Set `HIVE_LLAMA_PORT` before starting the worker if the server isn't on port 8080. If the server needs an API key, set `HIVE_LLAMA_KEY` to it on that computer. The key is never sent to the hub. |
| `ollama-generate` | Asks a model in that computer's own [Ollama](https://ollama.com). It goes only to computers that have the model, and the model is unloaded afterwards. |
| `comfyui-image` | Makes a picture in that computer's own [ComfyUI](https://www.comfy.org/download) and sends it back. It goes only to computers where ComfyUI is open and has the model. |

### Pictures

On each computer that should make pictures, install ComfyUI and keep it open. The worker notices
within 30 seconds. It can use any of these:

- **FLUX.2 dev**, called `flux.2-dev`. It needs `flux2_dev_fp8mixed.safetensors` in ComfyUI's
  `models/diffusion_models` folder, `mistral_3_small_flux2_fp8.safetensors` in `text_encoders` and
  `flux2-vae.safetensors` in `vae`. Its licence is for non-commercial use.
- **Wan 2.2 14B**, if ComfyUI's own "Wan 2.2 14B Text to Video" template works there, including
  its fast mode. The hub uses those same files to make a single frame, and calls it `wan2.2`.
- **Any image model that is one file**, such as SDXL, in ComfyUI's `models/checkpoints` folder.
  Its name is the file name.

It picks the first of these that it finds. Use `--param model=` to choose. These can be set too:

| Setting | Works with | Unless you set it |
| --- | --- | --- |
| `width`, `height` | all | 1536 by 1024 for FLUX.2, otherwise 1024 by 1024 (use 512 for Stable Diffusion 1.5) |
| `seed` | all | random |
| `steps` | all but Wan 2.2 | 50 for FLUX.2, otherwise 20 |
| `guidance` | FLUX.2 | 4; lower follows the description less strictly |
| `cfg`, `avoid` (what should not be in the picture) | single-file models | 7, nothing |

`--save` puts the picture in a folder on the computer you ask from. Add `--vram` only if more than
one computer has ComfyUI. Models that you left loaded in ComfyUI count as used memory, so a job
that asks for a lot would wait for you to unload them. Video isn't supported yet.

If the worker doesn't find ComfyUI, set `HIVE_COMFYUI_PORT` to the port in ComfyUI's address.

Workers do only the job types written in `hive/jobs.py`. The hub can't send them commands or
code. To add a type, write a function there.

## Good to know

- Each computer does one job at a time.
- If a computer drops out, its job moves to another after 20 seconds, up to 3 tries. A job can
  therefore run twice, so job types should be safe to repeat.
- A running job can't be stopped from the hub. Close that computer's worker instead.
- The hub keeps its job list, including prompts, results and pictures, in the `.hive` folder in
  your home folder. It drops the oldest once 200 jobs have finished.
- **Keep it at home.** Only this computer can connect until you pass `--host`, and the hub turns
  away addresses outside private networks. Requests are signed with the secret, which is never
  sent, but they are not encrypted, so others on your network could read prompts and results.
  Don't forward the port on your router. To link computers in different places, use a private
  network such as [Tailscale](https://tailscale.com) and its addresses.

## Why not an existing tool?

- **[NVIDIA PAIR](https://docs.nvidia.com/local-ai/nvpair)** sends AI model requests to several
  computers, on Windows too. If that is all you want, use it instead of this.
- **[GPUStack](https://github.com/gpustack/gpustack)** serves AI models, but its workers need Linux.
- **[Ray](https://docs.ray.io/en/latest/cluster/getting-started.html)** and
  **[Nomad](https://developer.hashicorp.com/nomad/plugins/devices/nvidia)** run any kind of job,
  but Ray supports linked computers only on Linux, and so does Nomad's NVIDIA plugin.

## Tests

    python -m unittest
