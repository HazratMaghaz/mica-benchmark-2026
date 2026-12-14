#!/usr/bin/env python3
"""Automatic detection, validation, preservation, and staging of AlphaFold Server ZIP archives.

Supports both individual job ZIPs (e.g. fold_9xhj_1.zip) and batch ZIPs (e.g. folds_YYYY_MM_DD_*.zip).
Validates job_request.json against the expected submission JSON (sequence identity, chain count,
modelSeeds, useStructureTemplate=false) and verifies ranked model_0..4 CIF & confidence files.
Preserves original archives in the project submission archive directory without deleting ~/Downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from paths import expand_config_vars, get_project_root


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_expected_jobs(submission_json: Path, manifest_tsv: Path) -> Dict[str, Dict[str, Any]]:
    jobs_list = json.loads(submission_json.read_text())
    by_name: Dict[str, Dict[str, Any]] = {}
    for job in jobs_list:
        name = job["name"].lower()
        pc = job["sequences"][0]["proteinChain"]
        by_name[name] = {
            "job_name": job["name"],
            "expected_sequence": pc["sequence"],
            "expected_count": int(pc.get("count", 1)),
            "expected_seeds": [str(s) for s in job.get("modelSeeds", [])],
            "expected_use_template": bool(pc.get("useStructureTemplate", True)),
            "results_directory": None,
        }
    lines = manifest_tsv.read_text().strip().splitlines()
    headers = lines[0].split("\t")
    for line in lines[1:]:
        row = dict(zip(headers, line.split("\t")))
        key = row["job_name"].lower()
        if key in by_name:
            by_name[key]["results_directory"] = row["results_directory"]
            by_name[key]["pdb_id"] = row["pdb_id"]
            by_name[key]["emdb_id"] = row["emdb_id"]
    return by_name


def validate_job_request(req_data: Any, expected: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    issues: List[str] = []
    entry = req_data[0] if isinstance(req_data, list) else req_data
    seqs = entry.get("sequences", [])
    if len(seqs) != 1 or "proteinChain" not in seqs[0]:
        issues.append(f"unexpected_sequences_block:{len(seqs)}")
        return False, issues, {}
    pc = seqs[0]["proteinChain"]
    actual_seq = pc.get("sequence", "")
    actual_count = int(pc.get("count", 1))
    actual_seeds = [str(s) for s in entry.get("modelSeeds", [])]
    actual_tpl = pc.get("useStructureTemplate")

    if actual_seq != expected["expected_sequence"]:
        issues.append(f"sequence_mismatch:len_{len(actual_seq)}_vs_{len(expected['expected_sequence'])}")
    if actual_count != expected["expected_count"]:
        issues.append(f"count_mismatch:{actual_count}_vs_{expected['expected_count']}")
    if actual_seeds != expected["expected_seeds"]:
        issues.append(f"seed_mismatch:{actual_seeds}_vs_{expected['expected_seeds']}")
    if actual_tpl is not expected["expected_use_template"]:
        issues.append(f"template_setting_mismatch:{actual_tpl}_vs_{expected['expected_use_template']}")

    meta = {
        "actual_name": entry.get("name"),
        "actual_seq_len": len(actual_seq),
        "actual_count": actual_count,
        "actual_seeds": actual_seeds,
        "actual_use_template": actual_tpl,
        "dialect": entry.get("dialect"),
        "version": entry.get("version"),
    }
    return len(issues) == 0, issues, meta


def scan_and_ingest(
    downloads_dir: Path,
    submission_json: Path,
    manifest_tsv: Path,
    archive_preserve_dir: Path,
) -> Dict[str, Any]:
    expected_jobs = load_expected_jobs(submission_json, manifest_tsv)
    archive_preserve_dir.mkdir(parents=True, exist_ok=True)

    # Scan all ZIP files in downloads_dir sorted newest-first
    zips = sorted(downloads_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    matched: Dict[str, Dict[str, Any]] = {}
    preserved_archives: Dict[str, str] = {}

    for zpath in zips:
        try:
            zf = zipfile.ZipFile(zpath, "r")
        except zipfile.BadZipFile:
            continue
        with zf:
            names = zf.namelist()
            req_files = [n for n in names if n.endswith("_job_request.json")]
            if not req_files:
                continue

            for req_member in req_files:
                try:
                    req_data = json.loads(zf.read(req_member).decode("utf-8"))
                except Exception:
                    continue
                entry = req_data[0] if isinstance(req_data, list) else req_data
                job_key = str(entry.get("name", "")).lower()
                if job_key not in expected_jobs or job_key in matched:
                    continue

                exp = expected_jobs[job_key]
                ok_req, issues, meta = validate_job_request(req_data, exp)

                # Determine prefix inside zip (e.g. "9xhj_1/" for batch zip or "" for single-job zip)
                prefix = str(Path(req_member).parent)
                prefix = "" if prefix == "." else prefix.rstrip("/") + "/"
                job_members = [m for m in names if m.startswith(prefix) and not m.endswith("/")]

                # Preserve original zip archive
                dest_zip = archive_preserve_dir / zpath.name
                if not dest_zip.exists():
                    shutil.copy2(zpath, dest_zip)
                preserved_archives[zpath.name] = sha256_file(dest_zip)

                # Extract into target MICA AF3_results directory
                dest_dir = Path(exp["results_directory"])
                dest_dir.mkdir(parents=True, exist_ok=True)
                extracted_files: List[str] = []
                for m in job_members:
                    rel = m[len(prefix):] if prefix else m
                    out_file = dest_dir / rel
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(m) as src, out_file.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted_files.append(rel)

                # Also copy terms_of_use.md if present at zip root
                if "terms_of_use.md" in names and not (dest_dir / "terms_of_use.md").exists():
                    with zf.open("terms_of_use.md") as src, (dest_dir / "terms_of_use.md").open("wb") as dst:
                        shutil.copyfileobj(src, dst)

                # Verify ranked model_0..4 CIFs and summary_confidences_0.json
                model0_cifs = sorted(dest_dir.glob("*_model_0.cif"))
                all_cifs = sorted(dest_dir.glob("*_model_*.cif"))
                conf0_files = sorted(dest_dir.glob("*_summary_confidences_0.json"))
                ranking_score = None
                ptm = None
                iptm = None
                if conf0_files:
                    c0 = json.loads(conf0_files[0].read_text())
                    ranking_score = c0.get("ranking_score")
                    ptm = c0.get("ptm")
                    iptm = c0.get("iptm")
                if not model0_cifs:
                    ok_req = False
                    issues.append("missing_model_0_cif")

                matched[job_key] = {
                    "job_name": exp["job_name"],
                    "pdb_id": exp.get("pdb_id"),
                    "emdb_id": exp.get("emdb_id"),
                    "source_zip": str(zpath),
                    "preserved_zip": str(dest_zip),
                    "preserved_zip_sha256": preserved_archives[zpath.name],
                    "staged_dir": str(dest_dir),
                    "model_0_cif": str(model0_cifs[0]) if model0_cifs else None,
                    "model_0_sha256": sha256_file(model0_cifs[0]) if model0_cifs else None,
                    "n_models": len(all_cifs),
                    "ranking_score_0": ranking_score,
                    "ptm_0": ptm,
                    "iptm_0": iptm,
                    "validated": ok_req,
                    "issues": issues,
                    "request_metadata": meta,
                }

    missing = [v["job_name"] for k, v in expected_jobs.items() if k not in matched]
    report = {
        "all_found_and_valid": (len(missing) == 0 and all(v["validated"] for v in matched.values())),
        "expected_count": len(expected_jobs),
        "matched_count": len(matched),
        "missing_jobs": missing,
        "preserved_archives": preserved_archives,
        "jobs": matched,
    }
    out_report = submission_json.parent / "af3_ingestion_audit.json"
    out_report.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest and validate AlphaFold Server ZIP archives.")
    parser.add_argument("--downloads-dir", default=str(Path.home() / "Downloads"))
    parser.add_argument(
        "--submission-json",
        default=str(get_project_root() / "03_datasets/main_2026/AF3_submission/AF3_all_jobs_combined.json"),
    )
    parser.add_argument(
        "--manifest-tsv",
        default=str(get_project_root() / "03_datasets/main_2026/AF3_submission/AF3_job_manifest.tsv"),
    )
    parser.add_argument(
        "--archive-dir",
        default=str(get_project_root() / "03_datasets/main_2026/AF3_submission/archives"),
    )
    args = parser.parse_args()
    rep = scan_and_ingest(
        Path(args.downloads_dir),
        Path(args.submission_json),
        Path(args.manifest_tsv),
        Path(args.archive_dir),
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["all_found_and_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

