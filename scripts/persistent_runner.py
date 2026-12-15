#!/usr/bin/env python3
"""Standalone persistent benchmark runner with OS flock, GPU guard, and SQLite stage checkpoints.

Designed to run inside a detached tmux session (`mica_benchmark`) completely decoupled from VS Code / IDE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from paths import get_project_root, load_config
from resource_guard import compute_memory_budget
from run_benchmark import build_adapter
from stage_ledger import LockAcquisitionError, StageLedger, exclusive_file_lock


STATE_DIR = PIPELINE_ROOT / "state"
GLOBAL_LOCK = STATE_DIR / "mica_benchmark.lock"
LEDGER_DB = STATE_DIR / "benchmark_ledger.sqlite"
LEDGER_JSON = STATE_DIR / "benchmark_ledger.json"


DESKTOP_GPU_ALLOWLIST = {
    "/usr/share/rustdesk/rustdesk",
    "/usr/lib/xorg/Xorg",
    "/usr/bin/Xorg",
    "/usr/bin/gnome-shell",
    "/usr/bin/cinnamon",
}
DESKTOP_MAX_VRAM_MIB = 512.0


def query_gpu_free_mib() -> Optional[float]:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.splitlines()[0].strip())
    except Exception:
        pass
    return None


def active_gpu_compute_processes() -> List[Dict[str, str]]:
    """Return blocking GPU compute processes, allowing verified lightweight desktop processes."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return []
        procs = []
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                name = parts[1]
                try:
                    vram_mib = float(parts[2].replace("MiB", "").strip())
                except ValueError:
                    vram_mib = 999999.0
                if name in DESKTOP_GPU_ALLOWLIST and vram_mib <= DESKTOP_MAX_VRAM_MIB:
                    continue
                procs.append({"pid": parts[0], "name": name, "vram": parts[2]})
        return procs
    except Exception:
        return []


def fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def run_persistent_queue(
    env_cfg: Dict[str, Any],
    cohort_cfg: Dict[str, Any],
    methods: List[str],
    target_filter: Optional[List[str]] = None,
    retry_terminal: bool = False,
    wait_gpu_seconds: int = 0,
    lock_path: Path = GLOBAL_LOCK,
    db_path: Path = LEDGER_DB,
) -> int:
    targets = cohort_cfg["targets"]
    if target_filter:
        wanted = {t.upper() for t in target_filter}
        targets = [t for t in targets if t["pdb_id"].upper() in wanted]

    ledger = StageLedger(db_path)

    with exclusive_file_lock(lock_path, metadata={"cohort": cohort_cfg["cohort"], "methods": methods}):
        print(f"[RUNNER] Acquired global lock {lock_path} (cohort={cohort_cfg['cohort']})", flush=True)
        for m in methods:
            adapter = build_adapter(m, env_cfg, cohort_cfg)
            method_gpu = bool(env_cfg["methods"][adapter.name].get("gpu_intensive", True))
            for t in targets:
                pdb = t["pdb_id"]
                exp_lock = STATE_DIR / "locks" / f"{cohort_cfg['cohort']}_{pdb}_{m}.lock"
                in_fp = fingerprint({"map": t["map_path"], "fasta": t["canonical_fasta"], "res": t["resolution"]})
                cfg_fp = fingerprint({"method": m, "variant": adapter.variant, "dock_workers": env_cfg["methods"][adapter.name].get("dock_workers")})

                skip, reason = ledger.should_skip(
                    cohort_cfg["cohort"], pdb, adapter.name, adapter.variant, "mica_inference", in_fp, cfg_fp, retry_terminal=retry_terminal
                )
                if skip:
                    print(f"[SKIP] {pdb} | {m} | {reason}", flush=True)
                    continue

                mem_budget = compute_memory_budget()
                if mem_budget["state"] in ("PRESSURE", "CRITICAL"):
                    print(
                        f"[MEM_GUARD] Deferring {pdb} {m}: MemAvailable={mem_budget['mem_available_gib']} GiB "
                        f"({mem_budget['state']})",
                        flush=True,
                    )
                    return 4

                if method_gpu:
                    min_vram_mib = float(env_cfg["methods"][adapter.name].get("min_gpu_free_mib", 4000.0))
                    waited = 0
                    while True:
                        gpu_procs = active_gpu_compute_processes()
                        gpu_free = query_gpu_free_mib()
                        vram_ok = (gpu_free is None) or (gpu_free >= min_vram_mib)
                        if not gpu_procs and vram_ok:
                            break
                        if waited >= wait_gpu_seconds:
                            print(
                                f"[GPU_BUSY] Deferring {pdb} {m}: active={gpu_procs}, free_mib={gpu_free}, need_mib={min_vram_mib}",
                                flush=True,
                            )
                            return 2
                        time.sleep(10)
                        waited += 10

                with exclusive_file_lock(exp_lock, metadata={"pdb": pdb, "method": m}):
                    attempt_id = ledger.start_stage(
                        cohort_cfg["cohort"],
                        pdb,
                        adapter.name,
                        adapter.variant,
                        "mica_inference",
                        input_fingerprint=in_fp,
                        config_fingerprint=cfg_fp,
                    )
                    print(f"[EXEC] {pdb} | {m} | attempt={attempt_id}", flush=True)
                    rec = adapter.run(t, dry_run=False, resume=True)
                    status = rec.get("status", "FAILED_EXECUTION")
                    if status.startswith("FAILED_INVALID_OUTPUT"):
                        ledger_status = "FAILED_INVALID_OUTPUT"
                    elif status == "SUCCESS":
                        ledger_status = "SUCCESS"
                    elif status == "BLOCKED":
                        ledger_status = "BLOCKED"
                    else:
                        ledger_status = "FAILED"

                    out_paths = [rec["output_structure_path"]] if rec.get("output_structure_path") else []
                    ledger.finish_stage(
                        cohort_cfg["cohort"],
                        pdb,
                        adapter.name,
                        adapter.variant,
                        "mica_inference",
                        attempt_id=attempt_id,
                        status=ledger_status,
                        exit_code=rec.get("exit_code"),
                        wall_seconds=rec.get("wall_seconds"),
                        peak_cpu_rss_gib=rec.get("peak_cpu_rss_gib"),
                        peak_gpu_vram_mb=rec.get("peak_gpu_vram_mb"),
                        output_paths=out_paths,
                        output_sha256=rec.get("output_structure_sha256"),
                        validation=rec.get("output_validation"),
                        failure_reason=rec.get("failure_reason") or (status if status != "SUCCESS" else None),
                    )
                    ledger.export_json_atomic(LEDGER_JSON)
                    print(f"[DONE] {pdb} | {m} | status={ledger_status} wall={rec.get('wall_seconds')}s", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Persistent single-writer benchmark runner.")
    parser.add_argument("--env-config", default=str(get_project_root() / "config" / "environments.json"))
    parser.add_argument("--cohort-config", default=str(get_project_root() / "config" / "main_2026.json"))
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--targets", nargs="*")
    parser.add_argument("--retry-terminal", action="store_true")
    parser.add_argument("--wait-gpu-seconds", type=int, default=0)
    args = parser.parse_args()

    env_cfg = load_config(args.env_config)
    cohort_cfg = load_config(args.cohort_config)
    try:
        return run_persistent_queue(
            env_cfg=env_cfg,
            cohort_cfg=cohort_cfg,
            methods=args.methods,
            target_filter=args.targets,
            retry_terminal=args.retry_terminal,
            wait_gpu_seconds=args.wait_gpu_seconds,
        )
    except LockAcquisitionError as exc:
        print(f"[LOCK_REJECTED] {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
