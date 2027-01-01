"""Send jobs to whichever of your computers has room for them."""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import platform
import re
import sys
import threading
import time
from pathlib import Path

from .auth import data_dir, load_secret, save_secret
from .client import HubClient, HubError
from .hub import HubServer
from .scheduler import CANCELLED, DONE, FAILED, Scheduler
from .worker import WorkerLoop

PORT = 8765


def parse_size(text: str) -> int:
    """'8GB', '8g' or '512MB' as MiB. A bare number means GB."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(g|gb|m|mb)?", text.strip().lower())
    if not match:
        raise argparse.ArgumentTypeError(f"'{text}' is not a size such as 8GB or 512MB")
    number = float(match[1])
    return round(number if (match[2] or "g").startswith("m") else number * 1024)


def parse_param(text: str) -> tuple[str, str]:
    name, equals, value = text.partition("=")
    if not name or not equals:
        raise argparse.ArgumentTypeError(f"'{text}' should look like name=value")
    return name, value


def gb(mib: int) -> str:
    return f"{mib / 1024:.1f}"


def format_status(status: dict) -> str:
    lines = ["COMPUTERS"]
    for worker in status["workers"]:
        if worker["online"]:
            state = f"busy with {worker['job']}" if worker["job"] else "ready"
        else:
            state = f"OFFLINE, last seen {worker['seconds_since_seen']}s ago"
        lines.append(f"  {worker['name']}: {state}")
        for gpu in worker["gpus"]:
            lines.append(f"      {gpu['name']}: {gb(gpu['free'])} of {gb(gpu['total'])} GB free")
        if not worker["gpus"]:
            lines.append("      no NVIDIA GPU found")
        ram = worker["ram"]
        lines.append(f"      RAM: {gb(ram['free'])} of {gb(ram['total'])} GB free")
        lines.append(f"      can do: {', '.join(worker['offers'])}")
    if not status["workers"]:
        lines.append("  none yet")
    lines.append("JOBS")
    for job in status["jobs"][-20:]:
        note = job["waiting"] or job["error"] or (job["worker"] and f"on {job['worker']}") or ""
        lines.append(f"  {job['id']}  {job['type']}  {job['state']}  {note}")
    if not status["jobs"]:
        lines.append("  none yet")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hive", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    remote = argparse.ArgumentParser(add_help=False)
    remote.add_argument(
        "--hub",
        default=os.environ.get("HIVE_HUB", f"http://127.0.0.1:{PORT}"),
        help="the hub's address (default: HIVE_HUB, or this computer)",
    )

    secret = commands.add_parser("secret", help="create the shared secret, or paste it in")
    secret.add_argument("--paste", action="store_true", help="enter the other computer's secret")

    hub = commands.add_parser("hub", help="run the hub (on one computer)")
    hub.add_argument(
        "--host",
        default="127.0.0.1",
        help="this computer's home network address; by default only this computer can connect",
    )
    hub.add_argument("--port", type=int, default=PORT)

    worker = commands.add_parser("worker", parents=[remote], help="run on each computer")
    worker.add_argument("--name", default=platform.node(), help="default: the computer's name")

    commands.add_parser("status", parents=[remote], help="show the computers and the jobs")

    submit = commands.add_parser("submit", parents=[remote], help="send a job")
    submit.add_argument("type", help="ping, llama-chat, ollama-generate or comfyui-image")
    submit.add_argument("--param", type=parse_param, action="append", default=[],
                        metavar="NAME=VALUE")
    submit.add_argument("--vram", type=parse_size, default=0, help="video memory needed, e.g. 20GB")
    submit.add_argument("--ram", type=parse_size, default=0, help="memory needed, e.g. 8GB")
    submit.add_argument("--wait", action="store_true", help="wait for the result")
    submit.add_argument("--save", metavar="FOLDER", help="wait, then save the job's files there")

    job = commands.add_parser("job", parents=[remote], help="show one job and its result")
    job.add_argument("id")
    job.add_argument("--save", metavar="FOLDER", help="save the job's files there")
    cancel = commands.add_parser("cancel", parents=[remote], help="drop a waiting job")
    cancel.add_argument("id")
    return parser


def run_secret(args) -> None:
    try:
        path = save_secret(getpass.getpass("Shared secret: ") if args.paste else None)
    except FileExistsError as error:
        raise ValueError(f"There is already a secret at {error.filename}.") from None
    print(f"Saved in {path}")
    if not args.paste:
        print("Copy the text in that file to your other computers. Keep it private.")


def run_hub(args) -> None:
    scheduler = Scheduler(data_dir())
    with HubServer((args.host, args.port), load_secret(), scheduler) as server:
        print(f"The hub is running on {args.host}:{args.port}. Press Ctrl+C to stop.")
        if args.host.startswith("127."):
            print("Only this computer can connect. Use --host to let your others in.")
        # A short poll keeps Ctrl+C working on Windows.
        server.serve_forever(poll_interval=0.5)


def run_worker(args) -> None:
    loop = WorkerLoop(args.name, HubClient(args.hub, load_secret()),
                      log=lambda text: print(text, flush=True))
    print(f"Worker '{args.name}' is running. Press Ctrl+C to stop.")
    loop.run(threading.Event())


def show_job(client: HubClient, job: dict, save: str | None = None) -> int:
    print(json.dumps(job, indent=2, ensure_ascii=False))
    for name in job["files"] if save else []:
        path = Path(save or "") / Path(name).name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(client.call("/file", id=job["id"], name=name)["data"]))
        print(f"Saved {path}")
    return 1 if job["state"] in (FAILED, CANCELLED) else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # older Windows consoles lack some characters
    try:
        if args.command == "secret":
            run_secret(args)
        elif args.command == "hub":
            run_hub(args)
        elif args.command == "worker":
            run_worker(args)
        else:
            client = HubClient(args.hub, load_secret())
            if args.command == "status":
                print(format_status(client.call("/status")))
            elif args.command == "submit":
                job = client.call("/submit", type=args.type, params=dict(args.param),
                                  vram=args.vram, ram=args.ram)
                print(f"Job {job['id']}: {job['waiting'] or 'sent to ' + job['worker']}")
                wait = args.wait or args.save
                while wait and job["state"] not in (DONE, FAILED, CANCELLED):
                    time.sleep(1)
                    job = client.call("/job", id=job["id"])
                if wait:
                    return show_job(client, job, args.save)
            elif args.command == "job":
                show_job(client, client.call("/job", id=args.id), args.save)
            else:
                show_job(client, client.call("/cancel", id=args.id))
    except KeyboardInterrupt:
        print()
    except (HubError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
