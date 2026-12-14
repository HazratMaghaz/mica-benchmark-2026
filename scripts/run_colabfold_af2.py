#!/usr/bin/env python3
"""ColabFold AF2 monomer runner, validator, and EModelX(+AF2; ColabFold) template stager.

Enforces:
- Templates disabled (no --templates flag).
- Consistent settings: --model-type alphafold2_ptm --num-recycle 3 --num-models 5 --random-seed 2026.
- Deduplicated monomer execution (one prediction per unique sequence, staged to all matching chain groups).
- External MSA boundary: refuses mmseqs2_uniref_env unless --approve-external-msa is explicitly passed.
- Validates generated rank_001 PDB structure (exact C-alpha count == sequence length) before staging ranked_0.pdb.
"""

from __future__ import annotations

import argparse
import os
import time
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from adapters.base import sha256_file, validate_structure_file
from paths import get_conda_root, get_project_root

COLABFOLD_BIN = str(get_conda_root() / "envs/colabfold/bin/colabfold_batch")


def run_single_monomer(
    fasta_path: Path,
    out_dir: Path,
    msa_mode: str = "mmseqs2_uniref_env",
    num_models: int = 5,
    num_recycle: int = 3,
    seed: int = 2026,
    msa_only: bool = False,
    from_a3m: bool = False,
    msa_timeout_s: int = 600,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if msa_only:
        existing_a3m = sorted(out_dir.glob("*.a3m"))
        if not existing_a3m:
            cmd = [
                COLABFOLD_BIN,
                "--msa-only",
                "--msa-mode",
                msa_mode,
                str(fasta_path),
                str(out_dir),
            ]
            log_file = out_dir / "colabfold_msa_only.log"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
            with log_file.open("w") as lf:
                try:
                    proc = subprocess.run(
                        cmd, stdout=lf, stderr=subprocess.STDOUT, check=False, env=env, timeout=msa_timeout_s
                    )
                except subprocess.TimeoutExpired:
                    return {
                        "status": "DEFERRED_MSA_TIMEOUT",
                        "timeout_s": msa_timeout_s,
                        "log": str(log_file),
                    }
            if proc.returncode != 0:
                return {"status": "FAILED_MSA_EXECUTION", "exit_code": proc.returncode, "log": str(log_file)}
            existing_a3m = sorted(out_dir.glob("*.a3m"))
            time.sleep(5)
        if not existing_a3m:
            return {"status": "FAILED_MISSING_A3M", "out_dir": str(out_dir)}
        return {"status": "MSA_CACHED", "a3m_path": str(existing_a3m[0]), "msa_mode": msa_mode}

    existing_r1 = sorted(out_dir.glob("*_unrelaxed_rank_001_*.pdb"))
    if not existing_r1:
        input_path = fasta_path
        if from_a3m:
            existing_a3m = sorted(out_dir.glob("*.a3m"))
            if not existing_a3m:
                return {"status": "FAILED_MISSING_A3M", "out_dir": str(out_dir)}
            input_path = existing_a3m[0]
        cmd = [
            COLABFOLD_BIN,
            "--model-type",
            "alphafold2_ptm",
            "--num-recycle",
            str(num_recycle),
            "--num-models",
            str(num_models),
            "--random-seed",
            str(seed),
        ]
        if not from_a3m:
            cmd.extend(["--msa-mode", msa_mode])
        cmd.extend([str(input_path), str(out_dir)])
        log_file = out_dir / "colabfold_batch.log"
        with log_file.open("w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=False)
        if proc.returncode != 0:
            return {"status": "FAILED_EXECUTION", "exit_code": proc.returncode, "log": str(log_file)}
        existing_r1 = sorted(out_dir.glob("*_unrelaxed_rank_001_*.pdb"))

    if not existing_r1:
        return {"status": "FAILED_MISSING_RANK001", "out_dir": str(out_dir)}

    best_pdb = existing_r1[0]
    val = validate_structure_file(best_pdb)
    score_files = sorted(out_dir.glob("*_scores_rank_001_*.json"))
    plddt_mean = None
    ptm = None
    if score_files:
        sdata = json.loads(score_files[0].read_text())
        if "plddt" in sdata and sdata["plddt"]:
            plddt_mean = round(sum(sdata["plddt"]) / len(sdata["plddt"]), 2)
        ptm = sdata.get("ptm")

    return {
        "status": "SUCCESS" if val.get("valid") else "FAILED_INVALID_PDB",
        "rank001_pdb": str(best_pdb),
        "rank001_sha256": sha256_file(best_pdb),
        "validation": val,
        "mean_plddt": plddt_mean,
        "ptm": ptm,
        "msa_mode": msa_mode,
        "seed": seed,
        "templates_enabled": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and stage ColabFold AF2 monomer predictions for EModelX.")
    parser.add_argument(
        "--manifest-tsv",
        default=str(get_project_root() / "03_datasets/main_2026/AF2_colabfold/AF2_unique_monomer_manifest.tsv"),
    )
    parser.add_argument(
        "--predictions-root",
        default=str(get_project_root() / "03_datasets/main_2026/AF2_colabfold/predictions"),
    )
    parser.add_argument(
        "--templates-root",
        default=str(get_project_root() / "03_datasets/main_2026/AF2_colabfold/templates"),
    )
    parser.add_argument("--msa-mode", default="mmseqs2_uniref_env", choices=["mmseqs2_uniref_env", "single_sequence"])
    parser.add_argument("--approve-external-msa", action="store_true", help="Required for mmseqs2_uniref_env")
    parser.add_argument("--cohorts", nargs="*", help="Filter by cohort (e.g. engineering_2026)")
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--num-recycle", type=int, default=3)
    parser.add_argument("--msa-only", action="store_true", help="Only query/cache .a3m MSA without GPU inference")
    parser.add_argument("--from-a3m", action="store_true", help="Run local GPU inference from cached .a3m without external MSA")
    args = parser.parse_args()

    if args.msa_mode != "single_sequence" and not args.from_a3m and not args.approve_external_msa:
        print(
            "[BLOCKED] Refusing to submit sequences to external MSA server without --approve-external-msa.",
            file=sys.stderr,
        )
        return 2

    rows = list(csv.DictReader(Path(args.manifest_tsv).open(), delimiter="\t"))
    preds_root = Path(args.predictions_root)
    tpl_root = Path(args.templates_root)
    audit: List[Dict[str, Any]] = []

    for row in rows:
        usages = json.loads(row["usages_json"])
        if args.cohorts and not any(u["cohort"] in args.cohorts for u in usages):
            continue
        uid = row["unique_af2_id"]
        fasta_path = Path(args.manifest_tsv).parent / "unique_fastas" / f"{uid}.fasta"
        if not fasta_path.is_file():
            fasta_path.parent.mkdir(parents=True, exist_ok=True)
            fasta_path.write_text(f">{uid}\n{row['sequence'].strip()}\n")
        out_dir = preds_root / uid
        print(f"[AF2] {uid} (len={row['length']}, usages={len(usages)}, mode={args.msa_mode})...", flush=True)
        res = run_single_monomer(
            fasta_path=fasta_path,
            out_dir=out_dir,
            msa_mode=args.msa_mode,
            num_models=args.num_models,
            num_recycle=args.num_recycle,
            msa_only=args.msa_only,
            from_a3m=args.from_a3m,
        )
        res["unique_af2_id"] = uid
        res["expected_length"] = int(row["length"])
        res["exact_length_match"] = (res.get("validation") or {}).get("n_ca") == int(row["length"])
        audit.append(res)

        if res["status"] == "SUCCESS" and res["exact_length_match"]:
            for u in usages:
                dst = tpl_root / u["pdb_id"] / u["fasta_name"] / "ranked_0.pdb"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(res["rank001_pdb"], dst)

    out_json = preds_root / f"af2_run_audit_{args.msa_mode}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Saved AF2 audit to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
