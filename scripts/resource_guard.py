#!/usr/bin/env python3
"""Resource-aware scheduler, systemd user cgroup v2 guard, and continuous telemetry monitor.

Implements the mandatory workstation resource policy:
- Always maintain >= 10.0 GiB Linux MemAvailable (never rely on swap).
- Reserve 10.0 GiB system + 2.0 GiB safety margin when computing computational memory budget.
- Operational MemAvailable thresholds:
    > 15 GiB  : NORMAL
    12-15 GiB : CAUTION (avoid launching heavy memory jobs)
    10-12 GiB : PRESSURE (suspend new job launches)
    < 10 GiB  : CRITICAL (protective action on our benchmark scope only; never touch InnoSeq)
- Adaptive worker allocation:
    <= 100 MB maps (<=256^3) : 4 workers (up to 8 if budget >= 24 GiB)
    > 100 MB maps (320^3-384^3): 2 workers (escalate to 4 only if empirically validated)
    Low-memory CPU tasks     : up to 24 threads
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


RESERVE_GIB = 10.0
SAFETY_MARGIN_GIB = 2.0


def read_meminfo_gib() -> Dict[str, float]:
    vals: Dict[str, int] = {}
    with open("/proc/meminfo", "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(":")] = int(parts[1])
    to_gib = lambda kb: round(kb / (1024.0 * 1024.0), 3)
    mem_total = to_gib(vals.get("MemTotal", 0))
    mem_avail = to_gib(vals.get("MemAvailable", 0))
    swap_total = to_gib(vals.get("SwapTotal", 0))
    swap_free = to_gib(vals.get("SwapFree", 0))
    return {
        "mem_total_gib": mem_total,
        "mem_available_gib": mem_avail,
        "mem_used_gib": round(mem_total - mem_avail, 3),
        "swap_total_gib": swap_total,
        "swap_used_gib": round(swap_total - swap_free, 3),
    }


def classify_mem_state(mem_avail_gib: float) -> str:
    if mem_avail_gib > 15.0:
        return "NORMAL"
    if mem_avail_gib >= 12.0:
        return "CAUTION"
    if mem_avail_gib >= 10.0:
        return "PRESSURE"
    return "CRITICAL"


def compute_memory_budget() -> Dict[str, Any]:
    mi = read_meminfo_gib()
    avail = mi["mem_available_gib"]
    budget = round(max(0.0, avail - RESERVE_GIB - SAFETY_MARGIN_GIB), 3)
    state = classify_mem_state(avail)
    return {
        **mi,
        "reserve_gib": RESERVE_GIB,
        "safety_margin_gib": SAFETY_MARGIN_GIB,
        "compute_budget_gib": budget,
        "state": state,
        "safe_for_heavy_launch": state == "NORMAL" and budget >= 12.0,
    }


def recommend_dock_workers(map_size_mb: float, budget_gib: float) -> int:
    """Conservative adaptive Phenix dock_in_map worker count from measured memory model."""
    if map_size_mb <= 100.0:
        # <= 256^3 maps: ~2-3 GiB per worker
        if budget_gib >= 24.0:
            return 8
        if budget_gib >= 12.0:
            return 4
        return 2
    # > 100 MB (320^3-384^3) maps: measured 17.6 GiB peak for 1 worker; investigate 2 workers first
    if budget_gib >= 22.0:
        return 2
    return 1


def recommend_low_mem_threads() -> int:
    return min(24, max(4, (os.cpu_count() or 8) - 8))


def query_gpu_telemetry() -> Tuple[Optional[float], Optional[float]]:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [x.strip() for x in res.stdout.splitlines()[0].split(",")]
            return float(parts[0]), float(parts[1])
    except Exception:
        pass
    return None, None


def query_cpu_pct(interval: float = 0.2) -> float:
    def _read():
        with open("/proc/stat", "r") as f:
            vals = [int(x) for x in f.readline().split()[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return idle, sum(vals)

    i1, t1 = _read()
    time.sleep(interval)
    i2, t2 = _read()
    dt = max(1, t2 - t1)
    return round(100.0 * (1.0 - (i2 - i1) / dt), 1)


def systemd_user_cgroup_available() -> bool:
    if not shutil.which("systemd-run"):
        return False
    res = subprocess.run(
        ["systemd-run", "--user", "--scope", "-p", "MemoryHigh=1G", "-p", "MemoryMax=2G", "true"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return res.returncode == 0


def run_guarded_command(
    cmd: List[str],
    telemetry_tsv: Path,
    log_path: Path,
    cwd: Path,
    memory_high_gib: Optional[int] = None,
    memory_max_gib: Optional[int] = None,
    unit_name: Optional[str] = None,
    poll_interval_s: float = 10.0,
) -> Dict[str, Any]:
    """Run a command inside a systemd user cgroup v2 scope with continuous telemetry logging."""
    budget = compute_memory_budget()
    if not budget["safe_for_heavy_launch"] and memory_max_gib is None:
        return {
            "status": "DEFERRED_MEMORY_PRESSURE",
            "budget": budget,
        }

    if memory_max_gib is None:
        memory_max_gib = max(8, int(budget["compute_budget_gib"]))
    if memory_high_gib is None:
        memory_high_gib = max(6, int(memory_max_gib * 0.90))

    use_cgroup = systemd_user_cgroup_available()
    unit = unit_name or f"mica-bench-{os.getpid()}-{int(time.time())}"
    if use_cgroup:
        full_cmd = [
            "systemd-run",
            "--user",
            "--scope",
            "--unit",
            unit,
            "-p",
            f"MemoryHigh={memory_high_gib}G",
            "-p",
            f"MemoryMax={memory_max_gib}G",
            "-p",
            "MemorySwapMax=0",
            "/usr/bin/time",
            "-v",
        ] + cmd
    else:
        full_cmd = ["/usr/bin/time", "-v"] + cmd

    telemetry_tsv.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    stop_evt = threading.Event()
    peak_mem_used_delta = 0.0
    min_mem_avail = budget["mem_available_gib"]
    peak_vram_mb = 0.0
    baseline_used = budget["mem_used_gib"]

    def _monitor() -> None:
        nonlocal peak_mem_used_delta, min_mem_avail, peak_vram_mb
        with telemetry_tsv.open("w", newline="") as tf:
            w = csv.writer(tf, delimiter="\t")
            w.writerow([
                "timestamp_utc",
                "mem_available_gib",
                "mem_used_gib",
                "swap_used_gib",
                "cpu_pct",
                "gpu_pct",
                "vram_mb",
                "mem_state",
            ])
            while not stop_evt.is_set():
                mi = read_meminfo_gib()
                cpu_pct = query_cpu_pct(0.2)
                gpu_pct, vram_mb = query_gpu_telemetry()
                state = classify_mem_state(mi["mem_available_gib"])
                min_mem_avail = min(min_mem_avail, mi["mem_available_gib"])
                peak_mem_used_delta = max(peak_mem_used_delta, round(mi["mem_used_gib"] - baseline_used, 3))
                if vram_mb is not None:
                    peak_vram_mb = max(peak_vram_mb, vram_mb)
                w.writerow([
                    datetime.now(timezone.utc).isoformat(),
                    mi["mem_available_gib"],
                    mi["mem_used_gib"],
                    mi["swap_used_gib"],
                    cpu_pct,
                    gpu_pct,
                    vram_mb,
                    state,
                ])
                tf.flush()
                stop_evt.wait(poll_interval_s)

    t0 = time.monotonic()
    mon = threading.Thread(target=_monitor, daemon=True)
    mon.start()
    with log_path.open("w") as lf:
        proc = subprocess.run(full_cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT, check=False)
    stop_evt.set()
    mon.join(timeout=5)
    wall_s = round(time.monotonic() - t0, 3)

    return {
        "exit_code": proc.returncode,
        "wall_seconds": wall_s,
        "cgroup_enforced": use_cgroup,
        "unit_name": unit if use_cgroup else None,
        "memory_high_gib": memory_high_gib,
        "memory_max_gib": memory_max_gib,
        "min_host_mem_available_gib": min_mem_avail,
        "est_peak_delta_gib": peak_mem_used_delta,
        "peak_gpu_vram_mb": peak_vram_mb if peak_vram_mb > 0 else None,
        "telemetry_tsv": str(telemetry_tsv),
        "log_path": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check workstation memory budget or run a cgroup-guarded command.")
    parser.add_argument("--check", action="store_true", help="Print current memory budget & worker recommendations")
    parser.add_argument("--map-mb", type=float, default=216.0, help="Map size in MB for worker recommendation")
    args = parser.parse_args()
    if args.check:
        b = compute_memory_budget()
        b["cgroup_v2_available"] = systemd_user_cgroup_available()
        b["recommended_dock_workers"] = recommend_dock_workers(args.map_mb, b["compute_budget_gib"])
        b["recommended_low_mem_threads"] = recommend_low_mem_threads()
        print(json.dumps(b, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
