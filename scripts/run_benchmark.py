#!/usr/bin/env python3
"""Configuration-driven, restartable CLI orchestrator for the MICA Cryo-EM Benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from adapters.base import BaseMethodAdapter
from adapters.cryoatom2 import CryoAtom2Adapter
from adapters.emodelx import EModelXAdapter
from adapters.emprot import EMProtAdapter
from adapters.mica import MICAAdapter, MICAPowerFitAdapter
from adapters.model_angelo import ModelAngeloAdapter
from evaluation.evaluator import evaluate_prediction, validate_self_controls
from paths import get_project_root, load_config


def build_adapter(method_spec: str, env_cfg: Dict[str, Any], cohort_cfg: Dict[str, Any]) -> BaseMethodAdapter:
    if method_spec == "ModelAngelo":
        return ModelAngeloAdapter(env_cfg, cohort_cfg)
    if method_spec == "CryoAtom2":
        return CryoAtom2Adapter(env_cfg, cohort_cfg)
    if method_spec == "EMProt":
        return EMProtAdapter(env_cfg, cohort_cfg)
    if method_spec == "MICA":
        return MICAAdapter(env_cfg, cohort_cfg)
    if method_spec == "MICA_PowerFit":
        return MICAPowerFitAdapter(env_cfg, cohort_cfg)
    if method_spec == "EModelX_temp_free":
        return EModelXAdapter(env_cfg, cohort_cfg, variant="temp_free")
    if method_spec == "EModelX_afdb":
        return EModelXAdapter(env_cfg, cohort_cfg, variant="afdb")
    if method_spec == "EModelX_af2_colabfold":
        return EModelXAdapter(env_cfg, cohort_cfg, variant="af2_colabfold")
    if method_spec == "EModelX_shared_AF3":
        return EModelXAdapter(env_cfg, cohort_cfg, variant="shared_AF3")
    raise ValueError(f"Unknown method spec: {method_spec}")


def write_summary_tsv(rows: List[Dict[str, Any]], out_tsv: Path) -> None:
    if not rows:
        return
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_tsv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="MICA Cryo-EM Benchmark Orchestrator")
    parser.add_argument(
        "--env-config",
        default=str(get_project_root() / "config" / "environments.json"),
        help="Path to environments.json",
    )
    parser.add_argument(
        "--cohort-config",
        default=str(get_project_root() / "config" / "main_2026.json"),
        help="Path to cohort config JSON",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["ModelAngelo", "CryoAtom2", "EMProt"],
        help="Methods to run (ModelAngelo CryoAtom2 EMProt MICA EModelX_temp_free EModelX_afdb EModelX_shared_AF3)",
    )
    parser.add_argument("--targets", nargs="*", help="Subset of PDB IDs (e.g. 9XHJ 9YWA)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--no-resume", action="store_true", help="Re-run even if valid SUCCESS record exists")
    parser.add_argument("--status", action="store_true", help="Print status report of recorded runs")
    parser.add_argument("--self-controls", action="store_true", help="Run reference self-control validation")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate completed predictions")
    args = parser.parse_args()

    env_cfg = load_config(args.env_config)
    cohort_cfg = load_config(args.cohort_config)

    targets = cohort_cfg["targets"]
    if args.targets:
        wanted = {t.upper() for t in args.targets}
        targets = [t for t in targets if t["pdb_id"].upper() in wanted]
        if not targets:
            print(f"No matching targets for {args.targets}", file=sys.stderr)
            return 1

    if args.self_controls:
        rep = validate_self_controls(env_cfg, cohort_cfg)
        print(json.dumps(rep, indent=2))
        return 0 if rep["all_passed"] else 1

    if args.status:
        print(f"=== STATUS REPORT ({cohort_cfg['cohort']}) ===")
        for m in args.methods:
            adapter = build_adapter(m, env_cfg, cohort_cfg)
            for t in targets:
                rec = adapter.load_record(t)
                status = rec.get("status") if rec else "PENDING"
                wall = rec.get("wall_seconds") if rec else None
                rss = rec.get("peak_cpu_rss_gib") if rec else None
                ca = (rec.get("output_validation") or {}).get("n_ca") if rec else None
                print(f"{t['pdb_id']:6s} | {m:18s} | {status:24s} | wall={wall}s | rss={rss}GiB | CA={ca}")
        return 0

    if args.evaluate:
        eval_rows: List[Dict[str, Any]] = []
        eval_root = Path(cohort_cfg["evaluation_root"]) / cohort_cfg["cohort"]
        for m in args.methods:
            adapter = build_adapter(m, env_cfg, cohort_cfg)
            for t in targets:
                rec = adapter.load_record(t)
                if not rec or rec.get("status") != "SUCCESS" or not rec.get("output_structure_path"):
                    print(f"[SKIP EVAL] {t['pdb_id']} {m}: status={rec.get('status') if rec else 'PENDING'}")
                    continue
                pred_path = Path(rec["output_structure_path"])
                eval_dir = eval_root / m / f"{t['pdb_id']}_{t['emdb_num']}"
                res = evaluate_prediction(
                    env_cfg=env_cfg,
                    target=t,
                    method=adapter.name,
                    variant=adapter.variant,
                    pred_path=pred_path,
                    eval_dir=eval_dir,
                    run_map_cc=True,
                )
                s = res.get("summary", {})
                eval_status = res.get("eval_status", "UNKNOWN")
                eval_errors = ";".join(res.get("eval_errors") or [])
                row = {
                    "pdb_id": t["pdb_id"],
                    "emdb_id": t["emdb_id"],
                    "resolution": t["resolution"],
                    "oligomer_type": t["oligomer_type"],
                    "method": m,
                    "eval_status": eval_status,
                    "eval_errors": eval_errors,
                    "wall_seconds": rec.get("wall_seconds"),
                    "peak_cpu_rss_gib": rec.get("peak_cpu_rss_gib"),
                    **s,
                }
                eval_rows.append(row)
                print(
                    f"[EVAL] {t['pdb_id']} {m:16s} | TM_native={s.get('tm_score_native_ref_norm')} "
                    f"| TM_frag={s.get('diag_frag_tm_score_ref_norm')} "
                    f"| CA_prec={s.get('ca_match_precision_pct')}% "
                    f"| CA_qual={s.get('ca_quality_score')} "
                    f"| RefRec={s.get('unique_ref_recall_pct')}% "
                    f"| 1to1={s.get('one_to_one_matched_residues')} "
                    f"| SeqMatch={s.get('phenix_seq_match_pct')}% "
                    f"| CC_mask={s.get('cc_mask')}"
                )
        summary_tsv = eval_root / "engineering_summary.tsv"
        write_summary_tsv(eval_rows, summary_tsv)
        print(f"Saved evaluation summary to {summary_tsv}")
        has_eval_fail = any(r.get("eval_status") != "SUCCESS" for r in eval_rows)
        return 1 if has_eval_fail else 0

    # Sequential execution (one GPU-intensive method at a time!)
    run_rows: List[Dict[str, Any]] = []
    for m in args.methods:
        adapter = build_adapter(m, env_cfg, cohort_cfg)
        for t in targets:
            print(f"[RUN] {t['pdb_id']} ({t['emdb_id']}) | {m} | dry_run={args.dry_run}", flush=True)
            rec = adapter.run(t, dry_run=args.dry_run, resume=not args.no_resume)
            print(
                f"  -> status={rec.get('status')} wall={rec.get('wall_seconds')}s "
                f"rss={rec.get('peak_cpu_rss_gib')}GiB "
                f"CA={(rec.get('output_validation') or {}).get('n_ca')}",
                flush=True,
            )
            if args.dry_run:
                print(f"     cmd: {rec.get('command')}", flush=True)
            run_rows.append(rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
