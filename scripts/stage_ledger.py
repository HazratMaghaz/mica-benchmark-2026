#!/usr/bin/env python3
"""Durable SQLite + atomic JSON stage-level execution ledger with OS file-lock protection."""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

STAGES = (
    "input_acquisition",
    "input_qc",
    "af3_ingestion",
    "merizo_segmentation",
    "domain_docking",
    "mica_inference",
    "all_atom_reconstruction",
    "phenix_refinement",
    "structural_evaluation",
)

TERMINAL_FAILURE_STATUSES = {"FAILED_TERMINAL", "FAILED_INVALID_OUTPUT"}


class LockAcquisitionError(RuntimeError):
    """Raised when an exclusive OS flock is already held by another active process."""


@contextmanager
def exclusive_file_lock(lock_path: Path, metadata: Optional[Dict[str, Any]] = None) -> Iterator[Path]:
    """Acquire a non-blocking exclusive OS flock; fail immediately if already held."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o664)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            try:
                holder = lock_path.read_text(errors="replace").strip()
            except Exception:
                holder = "unknown"
            os.close(fd)
            raise LockAcquisitionError(f"Lock already held on {lock_path} ({holder})") from exc

        os.ftruncate(fd, 0)
        info = {"pid": os.getpid(), "acquired_utc": datetime.now(timezone.utc).isoformat()}
        if metadata:
            info.update(metadata)
        os.write(fd, (json.dumps(info) + "\n").encode("utf-8"))
        os.fsync(fd)
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            os.close(fd)
        except Exception:
            pass


class StageLedger:
    """SQLite-backed durable stage checkpoint ledger with atomic JSON export."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stage_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cohort TEXT NOT NULL,
                    pdb_id TEXT NOT NULL,
                    method TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    attempt_id INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    input_fingerprint TEXT,
                    config_fingerprint TEXT,
                    software_commit TEXT,
                    checkpoint_id TEXT,
                    output_paths_json TEXT,
                    output_sha256 TEXT,
                    started_at_utc TEXT NOT NULL,
                    finished_at_utc TEXT,
                    wall_seconds REAL,
                    peak_cpu_rss_gib REAL,
                    peak_gpu_vram_mb REAL,
                    exit_code INTEGER,
                    validation_json TEXT,
                    failure_reason TEXT,
                    attempt_dir TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_stage_lookup
                ON stage_attempts (cohort, pdb_id, method, variant, stage, attempt_id);
                """
            )

    def next_attempt_id(self, cohort: str, pdb_id: str, method: str, variant: str, stage: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT MAX(attempt_id) AS max_a FROM stage_attempts
                WHERE cohort=? AND pdb_id=? AND method=? AND variant=? AND stage=?
                """,
                (cohort, pdb_id, method, variant, stage),
            ).fetchone()
            return (row["max_a"] or 0) + 1

    def latest_attempt(
        self, cohort: str, pdb_id: str, method: str, variant: str, stage: str
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM stage_attempts
                WHERE cohort=? AND pdb_id=? AND method=? AND variant=? AND stage=?
                ORDER BY attempt_id DESC LIMIT 1
                """,
                (cohort, pdb_id, method, variant, stage),
            ).fetchone()
            return dict(row) if row else None

    def all_attempts(
        self, cohort: str, pdb_id: str, method: str, variant: str, stage: str
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM stage_attempts
                WHERE cohort=? AND pdb_id=? AND method=? AND variant=? AND stage=?
                ORDER BY attempt_id ASC
                """,
                (cohort, pdb_id, method, variant, stage),
            ).fetchall()
            return [dict(r) for r in rows]

    def start_stage(
        self,
        cohort: str,
        pdb_id: str,
        method: str,
        variant: str,
        stage: str,
        input_fingerprint: str,
        config_fingerprint: str,
        software_commit: Optional[str] = None,
        checkpoint_id: Optional[str] = None,
        attempt_dir: Optional[str] = None,
    ) -> int:
        attempt_id = self.next_attempt_id(cohort, pdb_id, method, variant, stage)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO stage_attempts (
                    cohort, pdb_id, method, variant, stage, attempt_id, status,
                    input_fingerprint, config_fingerprint, software_commit, checkpoint_id,
                    started_at_utc, attempt_dir
                ) VALUES (?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?, ?, ?)
                """,
                (
                    cohort,
                    pdb_id,
                    method,
                    variant,
                    stage,
                    attempt_id,
                    input_fingerprint,
                    config_fingerprint,
                    software_commit,
                    checkpoint_id,
                    now,
                    attempt_dir,
                ),
            )
        return attempt_id

    def finish_stage(
        self,
        cohort: str,
        pdb_id: str,
        method: str,
        variant: str,
        stage: str,
        attempt_id: int,
        status: str,
        exit_code: Optional[int] = None,
        wall_seconds: Optional[float] = None,
        peak_cpu_rss_gib: Optional[float] = None,
        peak_gpu_vram_mb: Optional[float] = None,
        output_paths: Optional[List[str]] = None,
        output_sha256: Optional[str] = None,
        validation: Optional[Dict[str, Any]] = None,
        failure_reason: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE stage_attempts
                SET status=?, finished_at_utc=?, wall_seconds=?, peak_cpu_rss_gib=?,
                    peak_gpu_vram_mb=?, exit_code=?, output_paths_json=?, output_sha256=?,
                    validation_json=?, failure_reason=?
                WHERE cohort=? AND pdb_id=? AND method=? AND variant=? AND stage=? AND attempt_id=?
                """,
                (
                    status,
                    now,
                    wall_seconds,
                    peak_cpu_rss_gib,
                    peak_gpu_vram_mb,
                    exit_code,
                    json.dumps(output_paths or []),
                    output_sha256,
                    json.dumps(validation or {}),
                    failure_reason,
                    cohort,
                    pdb_id,
                    method,
                    variant,
                    stage,
                    attempt_id,
                ),
            )

    def should_skip(
        self,
        cohort: str,
        pdb_id: str,
        method: str,
        variant: str,
        stage: str,
        input_fingerprint: str,
        config_fingerprint: str,
        retry_terminal: bool = False,
    ) -> tuple[bool, str]:
        latest = self.latest_attempt(cohort, pdb_id, method, variant, stage)
        if not latest:
            return False, "no_prior_attempt"
        status = latest["status"]
        same_fp = (
            latest.get("input_fingerprint") == input_fingerprint
            and latest.get("config_fingerprint") == config_fingerprint
        )
        if status == "SUCCESS" and same_fp:
            # Verify recorded output files still exist on disk
            paths = json.loads(latest.get("output_paths_json") or "[]")
            if all(Path(p).exists() for p in paths):
                return True, f"valid_completed_attempt_{latest['attempt_id']}"
            return False, f"output_missing_from_attempt_{latest['attempt_id']}"
        if status in TERMINAL_FAILURE_STATUSES and same_fp and not retry_terminal:
            return True, f"terminal_scientific_failure_preserved_attempt_{latest['attempt_id']}"
        return False, f"incomplete_or_retryable_status_{status}"

    def export_json_atomic(self, out_path: Path) -> None:
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM stage_attempts ORDER BY id ASC").fetchall()]
        tmp = out_path.with_suffix(".json.tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"exported_utc": datetime.now(timezone.utc).isoformat(), "attempts": rows}, indent=2) + "\n")
        os.replace(tmp, out_path)
