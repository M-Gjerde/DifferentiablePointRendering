"""Wait for free GPU memory and supervise training's background mesh exports."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from threading import Event
from typing import BinaryIO

from config import OptimizationConfig
from terminal_output import print_status


_VRAM_POLL_SECONDS = 2.0
_RETRY_SECONDS = 5.0
_GPU_ALLOCATION_ERROR = re.compile(
    rb"(?:hip|cuda)Malloc\w*(?:\(\))? failed|error code\s*=\s*(?:HIP|CUDA):2\b|"
    rb"hipErrorOutOfMemory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|"
    rb"(?:HIP|CUDA|GPU)[^\r\n]{0,80}out of memory|out of memory \(VRAM\)|"
    rb"HSA_STATUS_ERROR_OUT_OF_RESOURCES[^\r\n]{0,320}Available Free mem\s*:\s*0 MB",
    re.IGNORECASE,
)


def _amd_free_bytes(sys_root: Path) -> int | None:
    # SYCL can be the only GPU client in a CPU PyTorch build. Match the trainer's
    # largest KFD allocation to its render node, even on a host with an iGPU.
    kfd = sys_root / "class/kfd/kfd"
    allocations = (kfd / "proc" / str(os.getpid())).glob("vram_*")
    used, gpu_id = max(((int(p.read_text()), p.name.removeprefix("vram_")) for p in allocations),
                       default=(0, ""))
    if not used:
        return None
    for node in (kfd / "topology/nodes").iterdir():
        if (node / "gpu_id").read_text().strip() != gpu_id:
            continue
        for line in (node / "properties").read_text().splitlines():
            key, _, value = line.partition(" ")
            if key == "drm_render_minor":
                device = sys_root / "class/drm" / f"renderD{int(value)}" / "device"
                total = int((device / "mem_info_vram_total").read_text())
                return max(0, total - int((device / "mem_info_vram_used").read_text()))
    return None


def free_vram_gib() -> float | None:
    try:
        free = _amd_free_bytes(Path("/sys"))
        if free is not None:
            return free / 2**30
    except (OSError, ValueError):
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.mem_get_info()[0] / 2**30
    except (ImportError, OSError, RuntimeError):
        pass
    return None


def _run_attempt(command: list[str], cwd: Path, log: BinaryIO) -> int | None:
    """Return the exit code, or None for GPU allocation failure, after reaping the child."""
    # A private extraction directory must still resolve the launcher's pale build.
    env = os.environ.copy()
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep))
    # Native async errors can appear without a newline or process exit. Tail the
    # regular file independently so a full pipe cannot stall the child.
    with open(log.name, "rb") as reader:
        reader.seek(0, os.SEEK_END)
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
            tail = b""
            try:
                while True:
                    code = child.poll()
                    chunk = reader.read(65536)
                    if chunk:
                        data = tail + chunk
                        if _GPU_ALLOCATION_ERROR.search(data):
                            return None
                        tail = data[-512:]
                    elif code is not None:
                        return code
                    else:
                        time.sleep(0.2)
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()


def run_mesh_subprocess(
        config: OptimizationConfig, command: list[str], cwd: Path, log_path: Path,
        log_prefix: str, cancel_wait: Event,
) -> bool:
    """Wait and retry in the mesh worker. Superseding a wait leaves a healthy render alone."""
    minimum = config.mesh_min_free_vram_gib
    wait_left = config.mesh_vram_wait_seconds
    attempts = 1 + config.mesh_oom_retries
    with log_path.open("wb", buffering=0) as log:
        def report(message: str) -> None:
            line = f"{log_prefix} {message}"
            log.write((line + "\n").encode())
            print_status(line, flush=True)

        for attempt in range(1, attempts + 1):
            waiting = False
            while minimum > 0 and not cancel_wait.is_set():
                free = free_vram_gib()
                if free is None:
                    report("Free VRAM is unavailable. Monitoring the extractor for allocation errors.")
                    break
                if free >= minimum:
                    if waiting:
                        report(f"Mesh extraction can start with {free:.2f} GiB free.")
                    break
                if wait_left <= 0:
                    report(f"Mesh extraction timed out waiting for {minimum:g} GiB free VRAM. "
                           f"Only {free:.2f} GiB available. See {log_path}")
                    return False
                if not waiting:
                    report(f"Deferring mesh extraction until {minimum:g} GiB VRAM is free "
                           f"({free:.2f} GiB available).")
                    waiting = True
                start = time.monotonic()
                cancel_wait.wait(min(_VRAM_POLL_SECONDS, wait_left))
                wait_left -= time.monotonic() - start

            if cancel_wait.is_set():
                report("Cancelled deferred mesh extraction.")
                return False
            log.write(f"[mesh] Starting attempt {attempt}/{attempts}\n".encode())
            code = _run_attempt(command, cwd, log)
            if code == 0:
                return True
            if code is not None:
                report(f"Mesh extraction failed with exit code {code}. See {log_path}")
                return False
            if attempt == attempts:
                report(f"Mesh extraction failed on GPU allocation attempt {attempt}/{attempts}. See {log_path}")
                return False
            delay = min(60.0, _RETRY_SECONDS * attempt)
            report(f"GPU allocation failed during mesh extraction. Rechecking VRAM in {delay:g} seconds.")
            cancel_wait.wait(delay)
    return False
