#!/usr/bin/env python3
"""
Strict OOM Guardrails & Chunked Streaming Infrastructure for Project 4
======================================================================
Enforces non-negotiable memory ceilings on a 14.8 GiB host with low swap:
  - Combined RAM ceiling across ALL Project 4 jobs: 4.0 GiB
  - Per-process hard virtual address-space cap:     2.00 GiB (prlimit --as=2147483648)
  - /proc/meminfo MemAvailable pre-flight floor:    >= 2.50 GiB (Python), >= 3.00 GiB (C++)
  - Exclusive simulation lock:                      flock -w 1800 /tmp/he2e_p4_sim.lock
    (auto-detects outer/reentrant lock via /proc/self/fd inode match and env flag)
  - Bounded threading / glibc arenas:
    OMP_NUM_THREADS=6, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, MALLOC_ARENA_MAX=2
  - Live peak-RSS (ru_maxrss + /proc/self/status VmHWM/VmRSS) telemetry
  - Chunked disk streaming helpers for large sweeps

NEVER silently degrades grid resolution, time steps, root tolerances, or physics.
Raises OOMGuardError immediately if a budget or host-memory check fails.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import gc
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

COMBINED_RAM_LIMIT_BYTES = 4 * 1024**3          # 4.00 GiB
PER_PROCESS_AS_LIMIT_BYTES = 2 * 1024**3        # 2.00 GiB = 2147483648
MIN_MEM_AVAILABLE_PY_KB = int(2.5 * 1024**2)    # 2,621,440 kB (2.50 GiB)
MIN_MEM_AVAILABLE_CPP_KB = int(3.0 * 1024**2)   # 3,145,728 kB (3.00 GiB)
MIN_POST_ALLOC_HEADROOM_BYTES = 512 * 1024**2   # 512 MiB host headroom beyond estimate

LOCK_FILE = "/tmp/he2e_p4_sim.lock"
LOCK_TIMEOUT_SEC = 1800
LOCK_ENV_FLAG = "HE2E_P4_LOCK_HELD"

DEFAULT_THREAD_ENV: Dict[str, str] = {
    "OMP_NUM_THREADS": "6",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
}

_IN_PROCESS_LOCK_DEPTH = 0
_IN_PROCESS_LOCK_FD: Optional[int] = None

T = TypeVar("T")
R = TypeVar("R")


class OOMGuardError(RuntimeError):
    """Raised whenever an analytical RAM estimate or /proc/meminfo guard fails."""


def read_meminfo_kb() -> Dict[str, int]:
    """Read key memory statistics (in kB) from /proc/meminfo."""
    wanted = {"MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree"}
    out: Dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            key = line.split(":", 1)[0]
            if key in wanted:
                parts = line.split()
                if len(parts) >= 2:
                    out[key] = int(parts[1])
    if "MemAvailable" not in out:
        raise OOMGuardError("Could not read MemAvailable from /proc/meminfo")
    return out


def read_proc_self_status_kb() -> Dict[str, int]:
    """Read live VmRSS, VmHWM, and VmSize (in kB) from /proc/self/status."""
    wanted = {"VmRSS", "VmHWM", "VmSize", "VmData"}
    out: Dict[str, int] = {}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                key = line.split(":", 1)[0]
                if key in wanted:
                    parts = line.split()
                    if len(parts) >= 2:
                        out[key] = int(parts[1])
    except OSError:
        pass
    return out


def check_mem_available(kind: str = "python", min_kb: Optional[int] = None) -> int:
    """Verify /proc/meminfo MemAvailable meets the strict floor for Python or C++ jobs."""
    if min_kb is None:
        if kind == "cpp":
            req_kb = MIN_MEM_AVAILABLE_CPP_KB
        elif kind == "python":
            req_kb = MIN_MEM_AVAILABLE_PY_KB
        else:
            raise ValueError(f"Unknown job kind {kind!r}; expected 'python' or 'cpp'")
    else:
        req_kb = int(min_kb)

    info = read_meminfo_kb()
    avail_kb = info["MemAvailable"]
    if avail_kb < req_kb:
        raise OOMGuardError(
            f"Anti-OOM abort ({kind}): MemAvailable={avail_kb / 1024:.1f} MiB "
            f"< required {req_kb / 1024:.1f} MiB (SwapFree={info.get('SwapFree', 0) / 1024:.1f} MiB)"
        )
    return avail_kb


def estimate_array_bytes(
    shapes_and_dtypes: Sequence[Tuple[Sequence[int], Any]],
    safety_factor: float = 2.0,
    overhead_bytes: int = 128 * 1024**2,
) -> int:
    """Analytical pre-allocation RAM estimate for NumPy/SciPy array workloads."""
    if safety_factor < 1.0:
        raise ValueError(f"safety_factor must be >= 1.0, got {safety_factor}")
    raw = 0
    for shape, dt in shapes_and_dtypes:
        itemsize = int(np.dtype(dt).itemsize)
        n_elem = 1
        for dim in shape:
            if dim < 0:
                raise ValueError(f"Negative dimension in shape {shape}")
            n_elem *= int(dim)
        raw += n_elem * itemsize
    return int(math.ceil(raw * safety_factor)) + int(overhead_bytes)


def estimate_tdse_1d1d_bytes(nx: int, n_threads: int = 6, extended: bool = False) -> int:
    """Analytical RAM model for tdse2e_1d1d C++ solver (psi, psi_T, vee, 1D arrays, OpenMP pool)."""
    if nx <= 0:
        raise ValueError(f"Nx must be positive, got {nx}")
    n2 = int(nx) * int(nx)
    psi_bytes = 2 * n2 * 16          # psi_ + psi_T_ (complex<double>)
    vee_bytes = n2 * 8               # vee_ (double)
    vec1d_bytes = 6 * int(nx) * 8    # x_, vn_, dvn_dx_, vim_, zero_pot_, etc.
    omp_scratch = max(1, int(n_threads)) * 6 * int(nx) * 16
    schmidt = (3 * 48 * int(nx) * 16) if extended else (3 * 48 * int(nx) * 16)
    core = psi_bytes + vee_bytes + vec1d_bytes + omp_scratch + schmidt
    runtime_overhead = 96 * 1024**2  # binary + glibc + libgomp virtual/RSS baseline
    return int(math.ceil(core * 1.25)) + runtime_overhead


def check_ram_budget(
    estimated_bytes: int,
    max_process_bytes: int = PER_PROCESS_AS_LIMIT_BYTES,
    kind: str = "python",
    label: str = "job",
    min_mem_available_kb: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate analytical RAM estimate against per-process, combined, and live MemAvailable limits."""
    est = int(estimated_bytes)
    if est < 0:
        raise ValueError(f"estimated_bytes must be >= 0, got {est}")
    if est > max_process_bytes:
        raise OOMGuardError(
            f"[{label}] Analytical RAM estimate {est / 1024**2:.1f} MiB exceeds "
            f"per-process cap {max_process_bytes / 1024**2:.1f} MiB. "
            "Refusing to run or silently degrade physics."
        )
    if est > COMBINED_RAM_LIMIT_BYTES:
        raise OOMGuardError(
            f"[{label}] Analytical RAM estimate {est / 1024**2:.1f} MiB exceeds "
            f"combined Project 4 ceiling {COMBINED_RAM_LIMIT_BYTES / 1024**2:.1f} MiB."
        )
    avail_kb = check_mem_available(kind=kind, min_kb=min_mem_available_kb)
    avail_bytes = avail_kb * 1024
    if avail_bytes - est < MIN_POST_ALLOC_HEADROOM_BYTES:
        raise OOMGuardError(
            f"[{label}] Insufficient headroom: MemAvailable={avail_bytes / 1024**2:.1f} MiB, "
            f"estimate={est / 1024**2:.1f} MiB, required headroom={MIN_POST_ALLOC_HEADROOM_BYTES / 1024**2:.1f} MiB."
        )
    return {
        "label": label,
        "kind": kind,
        "estimated_bytes": est,
        "estimated_mib": est / (1024.0**2),
        "max_process_bytes": int(max_process_bytes),
        "combined_limit_bytes": COMBINED_RAM_LIMIT_BYTES,
        "mem_available_before_kb": avail_kb,
        "mem_available_before_mib": avail_kb / 1024.0,
    }


def already_holds_lock(lock_path: str = LOCK_FILE) -> bool:
    """Detect if this process or an outer `flock` wrapper already holds LOCK_FILE."""
    if _IN_PROCESS_LOCK_DEPTH > 0:
        return True
    if os.environ.get(LOCK_ENV_FLAG) == "1":
        return True
    if not os.path.exists(lock_path):
        return False
    try:
        target_st = os.stat(lock_path)
        for fd_name in os.listdir("/proc/self/fd"):
            try:
                st = os.stat(f"/proc/self/fd/{fd_name}")
                if st.st_dev == target_st.st_dev and st.st_ino == target_st.st_ino:
                    return True
            except OSError:
                continue
    except OSError:
        pass
    return False


def guarded_env(
    base_env: Optional[Dict[str, str]] = None,
    lock_held: bool = False,
    extra: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Construct environment enforcing bounded OpenMP/BLAS threads and glibc arenas."""
    env = dict(os.environ if base_env is None else base_env)
    for k, v in DEFAULT_THREAD_ENV.items():
        env[k] = v
    if lock_held:
        env[LOCK_ENV_FLAG] = "1"
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def apply_thread_env_in_process() -> None:
    """Set strict thread/arena env defaults in the current process."""
    for k, v in DEFAULT_THREAD_ENV.items():
        os.environ[k] = v


def get_rss_report() -> Dict[str, Any]:
    """Return live RSS, VmHWM (true post-exec peak RSS), and ru_maxrss telemetry (JSON-serializable)."""
    self_max_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    child_max_kb = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    status_kb = read_proc_self_status_kb()
    meminfo = read_meminfo_kb()
    vmhwm_kb = int(status_kb.get("VmHWM", 0))
    # On Linux, VmHWM is exact post-exec get_mm_hiwater_rss(mm), immune to parent-shell exec ru_maxrss inheritance.
    self_true_peak_kb = vmhwm_kb if vmhwm_kb > 0 else self_max_kb
    self_mib = self_true_peak_kb / 1024.0
    child_mib = child_max_kb / 1024.0
    combined_mib = self_mib + child_mib
    within = (
        self_mib < (PER_PROCESS_AS_LIMIT_BYTES / 1024.0**2)
        and child_mib < (PER_PROCESS_AS_LIMIT_BYTES / 1024.0**2)
        and combined_mib <= (COMBINED_RAM_LIMIT_BYTES / 1024.0**2)
    )
    return {
        "self_ru_maxrss_kb": self_max_kb,
        "self_ru_maxrss_mib": self_max_kb / 1024.0,
        "self_peak_rss_mib": self_mib,
        "children_ru_maxrss_kb": child_max_kb,
        "children_peak_rss_mib": child_mib,
        "combined_peak_rss_mib": combined_mib,
        "live_vmrss_kb": status_kb.get("VmRSS", 0),
        "live_vmhwm_kb": vmhwm_kb,
        "live_vmsize_kb": status_kb.get("VmSize", 0),
        "mem_available_kb": meminfo["MemAvailable"],
        "mem_available_mib": meminfo["MemAvailable"] / 1024.0,
        "per_process_as_limit_bytes": PER_PROCESS_AS_LIMIT_BYTES,
        "combined_ram_limit_bytes": COMBINED_RAM_LIMIT_BYTES,
        "lock_file": LOCK_FILE,
        "within_limits": within,
    }


def _acquire_exclusive_fd(lock_path: str, timeout_sec: float) -> int:
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o664)
    deadline = time.monotonic() + float(timeout_sec)
    sleep_s = 0.02
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                os.close(fd)
                raise
            if time.monotonic() >= deadline:
                os.close(fd)
                raise OOMGuardError(
                    f"Timed out after {timeout_sec:.0f}s waiting for exclusive lock {lock_path}"
                ) from exc
            time.sleep(sleep_s)
            sleep_s = min(0.25, sleep_s * 1.5)


class OOMGuard:
    """
    Context manager wrapping any heavy Python calculation or multi-step sweep.

    Enforces:
      1. Analytical pre-allocation RAM check (<= 2.00 GiB/process, <= 4.00 GiB combined)
      2. /proc/meminfo MemAvailable check (>= 2.50 GiB Python, >= 3.00 GiB C++)
      3. Exclusive flock on /tmp/he2e_p4_sim.lock (reentrant & outer-flock aware)
      4. Strict OMP/BLAS/MALLOC thread environment variables
      5. Live peak-RSS (ru_maxrss) reporting in `.report`
    """

    def __init__(
        self,
        label: str,
        estimated_bytes: int,
        kind: str = "python",
        max_process_bytes: int = PER_PROCESS_AS_LIMIT_BYTES,
        require_lock: bool = True,
        lock_path: str = LOCK_FILE,
        lock_timeout_sec: float = LOCK_TIMEOUT_SEC,
        min_mem_available_kb: Optional[int] = None,
    ) -> None:
        self.label = label
        self.estimated_bytes = int(estimated_bytes)
        self.kind = kind
        self.max_process_bytes = int(max_process_bytes)
        self.require_lock = require_lock
        self.lock_path = lock_path
        self.lock_timeout_sec = float(lock_timeout_sec)
        self.min_mem_available_kb = min_mem_available_kb

        self._owned_lock = False
        self._prev_lock_env: Optional[str] = None
        self._t0 = 0.0
        self.report: Dict[str, Any] = {}

    def __enter__(self) -> "OOMGuard":
        global _IN_PROCESS_LOCK_DEPTH, _IN_PROCESS_LOCK_FD
        apply_thread_env_in_process()
        preflight = check_ram_budget(
            estimated_bytes=self.estimated_bytes,
            max_process_bytes=self.max_process_bytes,
            kind=self.kind,
            label=self.label,
            min_mem_available_kb=self.min_mem_available_kb,
        )

        outer_held = already_holds_lock(self.lock_path)
        if self.require_lock and not outer_held:
            _IN_PROCESS_LOCK_FD = _acquire_exclusive_fd(self.lock_path, self.lock_timeout_sec)
            _IN_PROCESS_LOCK_DEPTH = 1
            self._owned_lock = True
            self._prev_lock_env = os.environ.get(LOCK_ENV_FLAG)
            os.environ[LOCK_ENV_FLAG] = "1"
        elif self.require_lock and _IN_PROCESS_LOCK_DEPTH > 0:
            _IN_PROCESS_LOCK_DEPTH += 1

        self._t0 = time.perf_counter()
        self.report = {
            "preflight": preflight,
            "lock_acquired_by_guard": self._owned_lock,
            "outer_lock_detected": outer_held,
            "thread_env": dict(DEFAULT_THREAD_ENV),
        }
        return self

    def snapshot_rss(self) -> Dict[str, Any]:
        """Take a live RSS & MemAvailable snapshot during execution."""
        snap = get_rss_report()
        self.report["latest_rss"] = snap
        return snap

    def __exit__(self, exc_type, exc, tb) -> None:
        global _IN_PROCESS_LOCK_DEPTH, _IN_PROCESS_LOCK_FD
        elapsed = time.perf_counter() - self._t0
        rss = get_rss_report()
        self.report["wall_time_sec"] = elapsed
        self.report["rss"] = rss
        self.report["succeeded"] = exc_type is None

        if self._owned_lock:
            _IN_PROCESS_LOCK_DEPTH = max(0, _IN_PROCESS_LOCK_DEPTH - 1)
            if _IN_PROCESS_LOCK_DEPTH == 0 and _IN_PROCESS_LOCK_FD is not None:
                try:
                    fcntl.flock(_IN_PROCESS_LOCK_FD, fcntl.LOCK_UN)
                finally:
                    os.close(_IN_PROCESS_LOCK_FD)
                    _IN_PROCESS_LOCK_FD = None
            if self._prev_lock_env is None:
                os.environ.pop(LOCK_ENV_FLAG, None)
            else:
                os.environ[LOCK_ENV_FLAG] = self._prev_lock_env
        elif self.require_lock and _IN_PROCESS_LOCK_DEPTH > 0:
            _IN_PROCESS_LOCK_DEPTH -= 1


def run_guarded_command(
    cmd: Sequence[str],
    label: str,
    estimated_bytes: int,
    kind: str = "cpp",
    cwd: Optional[Path] = None,
    as_limit_bytes: int = PER_PROCESS_AS_LIMIT_BYTES,
    timeout_sec: Optional[float] = None,
    check: bool = True,
    env_extra: Optional[Dict[str, str]] = None,
    lock_path: str = LOCK_FILE,
    min_mem_available_kb: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute a C++ or Python subprocess inside:
      flock -w 1800 /tmp/he2e_p4_sim.lock prlimit --as=2147483648 <cmd>
    with strict analytical pre-allocation & /proc/meminfo checks and ru_maxrss reporting.
    """
    preflight = check_ram_budget(
        estimated_bytes=estimated_bytes,
        max_process_bytes=as_limit_bytes,
        kind=kind,
        label=label,
        min_mem_available_kb=min_mem_available_kb,
    )

    outer_locked = already_holds_lock(lock_path)
    if outer_locked:
        prefix = ["prlimit", f"--as={int(as_limit_bytes)}"]
    else:
        prefix = [
            "flock",
            "-w",
            str(LOCK_TIMEOUT_SEC),
            lock_path,
            "prlimit",
            f"--as={int(as_limit_bytes)}",
        ]

    full_cmd = prefix + [str(c) for c in cmd]
    # Mark lock as held inside child environment so nested calls in child never self-deadlock.
    env = guarded_env(lock_held=True, extra=env_extra)
    run_cwd = str(PROJECT_ROOT if cwd is None else cwd)

    t0 = time.perf_counter()
    proc = subprocess.run(
        full_cmd,
        cwd=run_cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    elapsed = time.perf_counter() - t0
    rss = get_rss_report()

    result: Dict[str, Any] = {
        "label": label,
        "command": full_cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "wall_time_sec": elapsed,
        "outer_lock_detected": outer_locked,
        "preflight": preflight,
        "rss": rss,
    }
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"[{label}] guarded command failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(full_cmd)}\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout[:2000]}"
        )
    return result


def run_guarded_python(
    args: Sequence[str],
    label: str,
    estimated_bytes: int,
    cwd: Optional[Path] = None,
    as_limit_bytes: int = PER_PROCESS_AS_LIMIT_BYTES,
    timeout_sec: Optional[float] = None,
    check: bool = True,
    env_extra: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run a Python script/module inside flock + prlimit --as=2.00GiB."""
    return run_guarded_command(
        cmd=[sys.executable, *[str(a) for a in args]],
        label=label,
        estimated_bytes=estimated_bytes,
        kind="python",
        cwd=cwd,
        as_limit_bytes=as_limit_bytes,
        timeout_sec=timeout_sec,
        check=check,
        env_extra=env_extra,
    )


class ChunkedJSONLWriter:
    """Streaming JSONL disk writer so large sweeps never accumulate unbounded dicts in RAM."""

    def __init__(self, path: Path | str, flush_every: int = 16) -> None:
        self.path = Path(path)
        self.flush_every = max(1, int(flush_every))
        self._fh = None
        self.count = 0

    def __enter__(self) -> "ChunkedJSONLWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")
        return self

    def write(self, record: Dict[str, Any]) -> None:
        assert self._fh is not None
        self._fh.write(json.dumps(record) + "\n")
        self.count += 1
        if self.count % self.flush_every == 0:
            self._fh.flush()

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None


def iter_chunks(items: Sequence[T], chunk_size: int) -> Iterator[Sequence[T]]:
    """Yield slices of size <= chunk_size."""
    cs = max(1, int(chunk_size))
    for i in range(0, len(items), cs):
        yield items[i : i + cs]


def chunked_sweep_to_jsonl(
    items: Sequence[T],
    worker_fn: Callable[[T], Dict[str, Any]],
    out_jsonl_path: Path | str,
    chunk_size: int = 32,
    label: str = "chunked_sweep",
    check_mem_each_chunk: bool = True,
) -> Dict[str, Any]:
    """Execute worker_fn over items in bounded chunks, streaming each record to JSONL."""
    t0 = time.perf_counter()
    n_written = 0
    with ChunkedJSONLWriter(out_jsonl_path, flush_every=min(chunk_size, 32)) as writer:
        for chunk in iter_chunks(items, chunk_size):
            if check_mem_each_chunk:
                check_mem_available(kind="python")
            for item in chunk:
                rec = worker_fn(item)
                writer.write(rec)
                n_written += 1
            gc.collect()
    return {
        "label": label,
        "out_jsonl_path": str(out_jsonl_path),
        "records_written": n_written,
        "chunk_size": int(chunk_size),
        "wall_time_sec": time.perf_counter() - t0,
        "rss": get_rss_report(),
    }


def _run_self_test() -> Dict[str, Any]:
    """Verify every OOM guardrail: meminfo, estimator, budget rejection, flock, prlimit, RSS."""
    checks: Dict[str, Any] = {}

    # 1. MemAvailable check
    avail_kb = check_mem_available("python")
    checks["mem_available_mib"] = avail_kb / 1024.0

    # 2. Analytical estimator + rejection of oversized budget (> 2.00 GiB)
    est_small = estimate_array_bytes([((1000, 1000), np.complex128)], safety_factor=2.0)
    est_tdse = estimate_tdse_1d1d_bytes(nx=641, n_threads=6)
    checks["est_1000x1000_c128_mib"] = est_small / (1024.0**2)
    checks["est_tdse_nx641_mib"] = est_tdse / (1024.0**2)

    rejected_oversize = False
    try:
        check_ram_budget(estimated_bytes=3 * 1024**3, label="oversize_test")
    except OOMGuardError:
        rejected_oversize = True
    assert rejected_oversize, "Failed to reject > 2.00 GiB analytical RAM estimate!"
    checks["oversize_budget_rejected"] = rejected_oversize

    # 3. Context manager + nested flock reentrancy (must not deadlock!)
    with OOMGuard(label="self_test_outer", estimated_bytes=est_small) as outer_g:
        assert already_holds_lock(LOCK_FILE), "Outer OOMGuard did not register flock!"
        # Spawn a guarded Python subprocess WHILE holding the outer lock (tests no self-deadlock!)
        sub_ok = run_guarded_python(
            ["-c", "import os, resource; print(os.environ['OMP_NUM_THREADS'], os.environ['OPENBLAS_NUM_THREADS'], resource.getrlimit(resource.RLIMIT_AS)[0])"],
            label="self_test_prlimit_verify",
            estimated_bytes=160 * 1024**2,
        )
        parts = sub_ok["stdout"].strip().split()
        assert parts[0] == "6" and parts[1] == "1", f"Thread env mismatch: {parts}"
        assert int(parts[2]) == PER_PROCESS_AS_LIMIT_BYTES, f"RLIMIT_AS mismatch: {parts[2]}"
        checks["nested_flock_no_deadlock"] = True
        checks["prlimit_as_enforced_bytes"] = int(parts[2])

        # 4. Verify prlimit ACTUALLY blocks a >2.00 GiB allocation inside child process
        sub_oom = run_guarded_python(
            ["-c", "import numpy as np; a = np.empty(300_000_000, dtype=np.float64)"],
            label="self_test_prlimit_block",
            estimated_bytes=160 * 1024**2,
            check=False,
        )
        assert sub_oom["returncode"] != 0, "prlimit failed to block 2.4 GB allocation!"
        checks["prlimit_blocks_2p4gb_alloc"] = True

    checks["outer_guard_report"] = outer_g.report
    checks["rss_final"] = get_rss_report()
    assert checks["rss_final"]["within_limits"]
    checks["passed"] = True
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Project 4 OOM guardrails self-test & diagnostics.")
    parser.add_argument("--self-test", action="store_true", help="Run full OOM guard self-tests.")
    parser.add_argument("--status", action="store_true", help="Print current meminfo & RSS JSON.")
    args = parser.parse_args()

    if args.self_test:
        res = _run_self_test()
        print(json.dumps(res, indent=2))
        return 0
    if args.status:
        print(json.dumps({"meminfo_kb": read_meminfo_kb(), "rss": get_rss_report()}, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
