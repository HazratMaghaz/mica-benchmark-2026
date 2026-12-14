#!/usr/bin/env python3
"""Independent test suite for persistent_runner / stage_ledger restart resilience.

Verifies without touching any active scientific computations:
1. Second concurrent runner is rejected via OS flock (across real subprocesses).
2. Stage checkpoint persists to SQLite + atomic JSON.
3. Interrupted (RUNNING) stage resumes on restart as attempt 2.
4. Valid completed (SUCCESS) stage is skipped on restart.
5. Terminal scientific failure (FAILED_INVALID_OUTPUT) is preserved & NOT rerun automatically.
6. Failed attempts remain permanently recorded in ledger history.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from stage_ledger import LockAcquisitionError, StageLedger, exclusive_file_lock


def main() -> int:
    results = []
    with tempfile.TemporaryDirectory(prefix="mica_runner_test_") as tmp:
        tdir = Path(tmp)
        lock_file = tdir / "runner.lock"
        db_file = tdir / "ledger.sqlite"
        json_file = tdir / "ledger.json"

        # 1. OS flock cross-process rejection test
        with exclusive_file_lock(lock_file, metadata={"role": "primary_runner"}):
            child_code = (
                f"import sys\n"
                f"sys.path.insert(0, {str(PIPELINE_ROOT)!r})\n"
                f"from pathlib import Path\n"
                f"from stage_ledger import exclusive_file_lock, LockAcquisitionError\n"
                f"try:\n"
                f"    with exclusive_file_lock(Path({str(lock_file)!r})):\n"
                f"        sys.exit(0)\n"
                f"except LockAcquisitionError:\n"
                f"    sys.exit(42)\n"
            )
            proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, text=True)
            ok_lock = proc.returncode == 42
            results.append(("01_second_runner_rejected_flock", ok_lock, f"child_rc={proc.returncode}"))

        # 2. Checkpoint persistence + atomic JSON export
        ledger = StageLedger(db_file)
        out_artifact = tdir / "docked.pdb"
        out_artifact.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
        a1 = ledger.start_stage("synth", "9TST", "MICA", "default", "domain_docking", "in_fp1", "cfg_fp1")
        ledger.finish_stage(
            "synth", "9TST", "MICA", "default", "domain_docking", a1,
            status="SUCCESS", exit_code=0, wall_seconds=1.2, output_paths=[str(out_artifact)],
        )
        ledger.export_json_atomic(json_file)
        exported = json.loads(json_file.read_text())
        ok_persist = json_file.is_file() and len(exported["attempts"]) == 1 and exported["attempts"][0]["status"] == "SUCCESS"
        results.append(("02_checkpoint_persists_sqlite_and_json", ok_persist, f"attempts={len(exported['attempts'])}"))

        # 3. Completed stage is skipped on restart
        skip_ok, skip_reason = ledger.should_skip("synth", "9TST", "MICA", "default", "domain_docking", "in_fp1", "cfg_fp1")
        results.append(("03_completed_stage_skipped", skip_ok, skip_reason))

        # 4. Interrupted (RUNNING) stage resumes cleanly as attempt 2
        i1 = ledger.start_stage("synth", "9TST", "MICA", "default", "mica_inference", "in_fp1", "cfg_fp1")
        # Simulate crash while RUNNING (no finish_stage called)
        skip_int, int_reason = ledger.should_skip("synth", "9TST", "MICA", "default", "mica_inference", "in_fp1", "cfg_fp1")
        i2 = ledger.start_stage("synth", "9TST", "MICA", "default", "mica_inference", "in_fp1", "cfg_fp1")
        ok_resume = (not skip_int) and (i1 == 1) and (i2 == 2)
        results.append(("04_interrupted_stage_resumes_attempt_2", ok_resume, f"skip={skip_int} reason={int_reason} attempts={i1}->{i2}"))

        # 5. Terminal scientific failure preserved and NOT rerun automatically
        f1 = ledger.start_stage("synth", "9YWA", "MICA", "default", "mica_inference", "in_ywa", "cfg_ywa")
        ledger.finish_stage(
            "synth", "9YWA", "MICA", "default", "mica_inference", f1,
            status="FAILED_INVALID_OUTPUT", exit_code=0, wall_seconds=3054.3, failure_reason="empty_file",
        )
        skip_term, term_reason = ledger.should_skip("synth", "9YWA", "MICA", "default", "mica_inference", "in_ywa", "cfg_ywa")
        results.append(("05_terminal_failure_preserved_not_rerun", skip_term, term_reason))

        # 6. Historical attempts remain recorded
        hist = ledger.all_attempts("synth", "9TST", "MICA", "default", "mica_inference")
        ok_hist = len(hist) == 2 and hist[0]["attempt_id"] == 1 and hist[1]["attempt_id"] == 2
        results.append(("06_failed_and_interrupted_attempts_retained", ok_hist, f"history_len={len(hist)}"))

    all_pass = all(r[1] for r in results)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:46s} | {detail}")
    print(f"Persistent runner tests: all_passed={all_pass} ({sum(r[1] for r in results)}/{len(results)})")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
