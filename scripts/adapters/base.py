#!/usr/bin/env python3
"""Base adapter with monitored execution, SHA256 provenance, and structure validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def sha256_file(path: Path) -> Optional[str]:
    if not path or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo_dir: Path) -> Optional[str]:
    if not repo_dir or not (repo_dir / ".git").exists():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else None
    except Exception:
        return None


def validate_structure_file(path: Path) -> Dict[str, Any]:
    """Validate an output PDB or mmCIF file by parsing actual ATOM records.

    Never trusts exit code 0 alone. Counts chains, residues, C-alpha atoms, and total ATOM records.
    """
    info: Dict[str, Any] = {
        "exists": False,
        "size_bytes": 0,
        "format": None,
        "n_atoms": 0,
        "n_ca": 0,
        "n_chains": 0,
        "chains": [],
        "valid": False,
        "reason": None,
    }
    if not path or not path.is_file():
        info["reason"] = "file_missing"
        return info

    size = path.stat().st_size
    info["exists"] = True
    info["size_bytes"] = size
    if size == 0:
        info["reason"] = "empty_file"
        return info

    suffix = path.suffix.lower()
    chains_ca: Dict[str, set] = {}
    n_atoms = 0
    n_ca = 0

    try:
        if suffix in (".pdb", ".ent"):
            info["format"] = "pdb"
            with path.open("r", errors="replace") as f:
                for line in f:
                    if line.startswith("ATOM  "):
                        n_atoms += 1
                        atom_name = line[12:16].strip()
                        chain_id = line[21].strip() or "_"
                        res_seq = line[22:27].strip()
                        if atom_name == "CA":
                            n_ca += 1
                            chains_ca.setdefault(chain_id, set()).add(res_seq)
        elif suffix in (".cif", ".mmcif"):
            info["format"] = "mmcif"
            # Minimal, dependency-free _atom_site parser
            col_names: List[str] = []
            in_atom_loop = False
            with path.open("r", errors="replace") as f:
                for raw in f:
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line == "loop_":
                        col_names = []
                        in_atom_loop = False
                        continue
                    if line.startswith("_atom_site."):
                        col_names.append(line)
                        in_atom_loop = True
                        continue
                    if in_atom_loop:
                        if line.startswith("_") or line.startswith("data_") or line.startswith("save_"):
                            in_atom_loop = False
                            continue
                        parts = line.split()
                        if len(parts) < len(col_names):
                            continue
                        try:
                            idx_group = col_names.index("_atom_site.group_PDB")
                            if parts[idx_group] != "ATOM":
                                continue
                        except ValueError:
                            pass
                        n_atoms += 1
                        atom_name = ""
                        for col in ("_atom_site.label_atom_id", "_atom_site.auth_atom_id"):
                            if col in col_names:
                                atom_name = parts[col_names.index(col)].strip('"').strip("'")
                                break
                        chain_id = "_"
                        for col in ("_atom_site.auth_asym_id", "_atom_site.label_asym_id"):
                            if col in col_names:
                                chain_id = parts[col_names.index(col)]
                                break
                        res_seq = ""
                        for col in ("_atom_site.auth_seq_id", "_atom_site.label_seq_id"):
                            if col in col_names:
                                res_seq = parts[col_names.index(col)]
                                break
                        if atom_name == "CA":
                            n_ca += 1
                            chains_ca.setdefault(chain_id, set()).add(res_seq)
        else:
            info["reason"] = f"unsupported_format:{suffix}"
            return info
    except Exception as exc:
        info["reason"] = f"parse_error:{exc}"
        return info

    info["n_atoms"] = n_atoms
    info["n_ca"] = n_ca
    info["chains"] = sorted(chains_ca.keys())
    info["n_chains"] = len(chains_ca)
    if n_ca > 0:
        info["valid"] = True
        info["reason"] = "ok"
    else:
        info["valid"] = False
        info["reason"] = "zero_ca_atoms"
    return info


class _GpuVramSampler:
    """Best-effort NVML/nvidia-smi VRAM sampler. Gracefully marks unavailable on NVML mismatch."""

    def __init__(self, interval_s: float = 2.0):
        self.interval_s = interval_s
        self.peak_mb: Optional[float] = None
        self.nvml_status: str = "unchecked"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _poll_once(self) -> Optional[float]:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode != 0:
                self.nvml_status = f"unavailable:{res.stderr.strip() or res.stdout.strip()}"[:160]
                return None
            vals = [float(x.strip()) for x in res.stdout.splitlines() if x.strip()]
            if vals:
                self.nvml_status = "ok"
                return max(vals)
        except Exception as exc:
            self.nvml_status = f"unavailable:{exc}"[:160]
        return None

    def _loop(self) -> None:
        first = self._poll_once()
        if first is None:
            return
        self.peak_mb = first
        while not self._stop.wait(self.interval_s):
            val = self._poll_once()
            if val is not None:
                self.peak_mb = max(self.peak_mb or 0.0, val)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Tuple[Optional[float], str]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.peak_mb, self.nvml_status


def parse_gnu_time_rss_kb(log_text: str) -> Optional[int]:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", log_text)
    return int(m.group(1)) if m else None


def classify_failure(exit_code: int, log_text: str, validation: Dict[str, Any]) -> Tuple[str, List[str]]:
    warnings: List[str] = []
    if "Can't initialize NVML" in log_text:
        warnings.append("torch_nvml_init_warning")
    if exit_code != 0:
        if "OutOfMemoryError" in log_text or "CUDA out of memory" in log_text:
            return "FAILED_OOM", warnings
        if "Killed" in log_text or exit_code == 137:
            return "FAILED_KILLED_OOM", warnings
        return "FAILED_EXECUTION", warnings
    if not validation.get("valid"):
        return f"FAILED_INVALID_OUTPUT:{validation.get('reason')}", warnings
    return "SUCCESS", warnings


def run_monitored_command(
    cmd: List[str],
    log_path: Path,
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    use_shell: bool = False,
) -> Dict[str, Any]:
    """Execute a command wrapped with /usr/bin/time -v and log stdout/stderr."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    run_env = os.environ.copy()
    if env:
        run_env.update(env)

    start_iso = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    sampler = _GpuVramSampler(interval_s=2.0)
    sampler.start()

    if use_shell:
        cmd_str = " ".join(cmd)
        full_cmd: Any = f"/usr/bin/time -v bash -lc {shlex.quote(cmd_str)}"
    else:
        full_cmd = ["/usr/bin/time", "-v"] + cmd

    with log_path.open("w") as logf:
        proc = subprocess.run(
            full_cmd,
            cwd=str(cwd),
            env=run_env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            shell=use_shell,
            check=False,
        )

    wall_s = round(time.monotonic() - t0, 3)
    end_iso = datetime.now(timezone.utc).isoformat()
    peak_vram_mb, nvml_status = sampler.stop()

    log_text = log_path.read_text(errors="replace")
    max_rss_kb = parse_gnu_time_rss_kb(log_text)

    return {
        "command": " ".join(shlex.quote(x) for x in cmd),
        "cwd": str(cwd),
        "start_time_utc": start_iso,
        "end_time_utc": end_iso,
        "wall_seconds": wall_s,
        "exit_code": proc.returncode,
        "peak_cpu_rss_kb": max_rss_kb,
        "peak_cpu_rss_gib": round(max_rss_kb / (1024 * 1024), 3) if max_rss_kb is not None else None,
        "peak_gpu_vram_mb": peak_vram_mb,
        "gpu_vram_monitor_status": nvml_status,
        "log_path": str(log_path),
    }


class BaseMethodAdapter:
    name: str = "BASE"
    variant: str = "default"

    def __init__(self, env_cfg: Dict[str, Any], cohort_cfg: Dict[str, Any]):
        self.env_cfg = env_cfg
        self.cohort_cfg = cohort_cfg
        self.project_root = Path(env_cfg["project_root"])
        self.method_cfg = env_cfg["methods"][self.name]

    def output_dir(self, target: Dict[str, Any]) -> Path:
        cohort = self.cohort_cfg["cohort"]
        tag = f"{cohort}_{target['pdb_id']}_{target['emdb_num']}"
        if self.variant != "default":
            tag = f"{tag}_{self.variant}"
        return Path(self.cohort_cfg["predictions_root"]) / self.name / tag

    def record_path(self, target: Dict[str, Any]) -> Path:
        return self.output_dir(target) / "run_record.json"

    def log_path(self, target: Dict[str, Any]) -> Path:
        cohort = self.cohort_cfg["cohort"]
        suffix = f"_{self.variant}" if self.variant != "default" else ""
        return (
            Path(self.cohort_cfg["logs_root"])
            / f"{self.name}{suffix}_{target['pdb_id']}_{target['emdb_num']}.log"
        )

    def load_record(self, target: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        rp = self.record_path(target)
        if rp.is_file():
            try:
                return json.loads(rp.read_text())
            except Exception:
                return None
        return None

    def save_record(self, target: Dict[str, Any], record: Dict[str, Any]) -> None:
        rp = self.record_path(target)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(record, indent=2) + "\n")

    def expected_output_structure(self, target: Dict[str, Any]) -> Optional[Path]:
        raise NotImplementedError

    def check_inputs(self, target: Dict[str, Any]) -> Tuple[bool, str]:
        if not Path(target["map_path"]).is_file():
            return False, f"missing_map:{target['map_path']}"
        if not Path(target["canonical_fasta"]).is_file():
            return False, f"missing_fasta:{target['canonical_fasta']}"
        return True, "ok"

    def build_command(self, target: Dict[str, Any]) -> Tuple[List[str], Path, Dict[str, str]]:
        raise NotImplementedError

    def checkpoint_info(self) -> str:
        return str(self.method_cfg.get("bundle_path") or self.method_cfg.get("checkpoint_dir") or self.method_cfg.get("weights_dir") or self.method_cfg.get("model_path") or "default")

    def run(self, target: Dict[str, Any], dry_run: bool = False, resume: bool = True) -> Dict[str, Any]:
        out_dir = self.output_dir(target)
        existing = self.load_record(target)
        if resume and existing and existing.get("status") == "SUCCESS":
            out_struct = Path(existing["output_structure_path"]) if existing.get("output_structure_path") else None
            if out_struct and validate_structure_file(out_struct).get("valid"):
                existing["resumed_skip"] = True
                return existing

        ok_in, in_reason = self.check_inputs(target)
        repo_dir = Path(self.method_cfg["repo"])
        base_record: Dict[str, Any] = {
            "cohort": self.cohort_cfg["cohort"],
            "pdb_id": target["pdb_id"],
            "emdb_id": target["emdb_id"],
            "method": self.name,
            "variant": self.variant,
            "conda_env": self.method_cfg["env"],
            "repo_path": str(repo_dir),
            "repo_commit": git_head(repo_dir),
            "checkpoint": self.checkpoint_info(),
            "input_checksums": {
                "map_sha256": sha256_file(Path(target["map_path"])),
                "canonical_fasta_sha256": sha256_file(Path(target["canonical_fasta"])),
                "grouped_fasta_sha256": sha256_file(Path(target["grouped_fasta"])),
            },
            "output_dir": str(out_dir),
        }

        if not ok_in:
            base_record["status"] = "BLOCKED"
            base_record["failure_reason"] = in_reason
            if not dry_run:
                self.save_record(target, base_record)
            return base_record

        cmd, cwd, env = self.build_command(target)
        if dry_run:
            base_record["status"] = "DRY_RUN"
            base_record["command"] = " ".join(shlex.quote(x) for x in cmd)
            base_record["cwd"] = str(cwd)
            base_record["env_overrides"] = env
            return base_record

        out_dir.mkdir(parents=True, exist_ok=True)
        exec_info = run_monitored_command(cmd=cmd, log_path=self.log_path(target), cwd=cwd, env=env)
        log_text = Path(exec_info["log_path"]).read_text(errors="replace")
        out_struct = self.expected_output_structure(target)
        validation = validate_structure_file(out_struct) if out_struct else {"valid": False, "reason": "no_output_found"}
        status, warnings = classify_failure(exec_info["exit_code"], log_text, validation)

        record = {
            **base_record,
            **exec_info,
            "status": status,
            "warnings": warnings,
            "output_structure_path": str(out_struct) if out_struct else None,
            "output_structure_sha256": sha256_file(out_struct) if out_struct and out_struct.is_file() else None,
            "output_validation": validation,
        }
        self.save_record(target, record)
        return record
