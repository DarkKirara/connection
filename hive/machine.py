"""Reads this computer's GPUs and memory. All sizes are in MiB."""

from __future__ import annotations

import ctypes
import subprocess
import sys


def parse_nvidia_smi(text: str) -> list[dict]:
    gpus = []
    for line in text.strip().splitlines():
        parts = [part.strip() for part in line.rsplit(",", 2)]
        try:
            gpus.append({"name": parts[0], "total": int(parts[1]), "free": int(parts[2])})
        except (IndexError, ValueError):
            continue  # e.g. "[N/A]" for a card that does not report its memory
    return gpus


def read_gpus() -> list[dict]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(done.stdout)


class _MemoryStatus(ctypes.Structure):
    """Windows' MEMORYSTATUSEX."""

    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("total_page", ctypes.c_uint64),
        ("free_page", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64),
        ("free_virtual", ctypes.c_uint64),
        ("free_extended", ctypes.c_uint64),
    ]


def read_ram() -> dict:
    if sys.platform == "win32":
        status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {"total": 0, "free": 0}
        return {"total": status.total >> 20, "free": status.free >> 20}
    try:
        with open("/proc/meminfo", encoding="ascii") as file:
            kib = {line.split(":")[0]: int(line.split()[1]) for line in file}
        return {"total": kib["MemTotal"] >> 10, "free": kib["MemAvailable"] >> 10}
    except (OSError, KeyError):
        return {"total": 0, "free": 0}  # macOS is not supported yet


def read_machine() -> dict:
    return {"gpus": read_gpus(), "ram": read_ram()}
