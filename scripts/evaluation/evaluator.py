#!/usr/bin/env python3
"""Standardized evaluation using US-align and Phenix (chain_comparison + map_model_cc)."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from adapters.base import sha256_file, validate_structure_file


def _extract_ca_coords(path: Path) -> np.ndarray:
    """Extract standard polymeric ATOM C-alpha XYZ coordinates from PDB or mmCIF."""
    coords: List[List[float]] = []
    suffix = path.suffix.lower()
    if suffix in (".pdb", ".ent"):
        with path.open("r", errors="replace") as f:
            for line in f:
                if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                    alt = line[16].strip()
                    if alt not in ("", "A", "1"):
                        continue
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    elif suffix in (".cif", ".mmcif"):
        col_names: List[str] = []
        in_loop = False
        seen_chain_res: set = set()
        with path.open("r", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line == "loop_":
                    col_names = []
                    in_loop = False
                    continue
                if line.startswith("_atom_site."):
                    col_names.append(line)
                    in_loop = True
                    continue
                if in_loop:
                    if line.startswith("_") or line.startswith("data_") or line.startswith("save_"):
                        in_loop = False
                        continue
                    parts = line.split()
                    if len(parts) < len(col_names):
                        continue
                    if "_atom_site.group_PDB" in col_names and parts[col_names.index("_atom_site.group_PDB")] != "ATOM":
                        continue
                    if "_atom_site.pdbx_PDB_model_num" in col_names and parts[col_names.index("_atom_site.pdbx_PDB_model_num")] not in ("1", "?", "."):
                        continue
                    atom_name = ""
                    for col in ("_atom_site.label_atom_id", "_atom_site.auth_atom_id"):
                        if col in col_names:
                            atom_name = parts[col_names.index(col)].strip('"').strip("'")
                            break
                    if atom_name != "CA":
                        continue
                    chain_id = parts[col_names.index("_atom_site.auth_asym_id")] if "_atom_site.auth_asym_id" in col_names else "_"
                    seq_id = parts[col_names.index("_atom_site.auth_seq_id")] if "_atom_site.auth_seq_id" in col_names else ""
                    ins = parts[col_names.index("_atom_site.pdbx_PDB_ins_code")] if "_atom_site.pdbx_PDB_ins_code" in col_names else ""
                    key = (chain_id, seq_id, ins)
                    if key in seen_chain_res:
                        continue
                    seen_chain_res.add(key)
                    coords.append([
                        float(parts[col_names.index("_atom_site.Cartn_x")]),
                        float(parts[col_names.index("_atom_site.Cartn_y")]),
                        float(parts[col_names.index("_atom_site.Cartn_z")]),
                    ])
    return np.array(coords, dtype=np.float64) if coords else np.zeros((0, 3), dtype=np.float64)


def compute_exact_ca_geometry(pred_path: Path, ref_path: Path, cutoff: float = 3.0) -> Dict[str, Any]:
    """Compute exact coordinate-based unique reference recall, predicted precision, and 1-to-1 bipartite matches."""
    pred_ca = _extract_ca_coords(pred_path)
    ref_ca = _extract_ca_coords(ref_path)
    if len(pred_ca) == 0 or len(ref_ca) == 0:
        return {
            "unique_ref_covered_3A": 0,
            "unique_ref_recall_3A_pct": 0.0,
            "pred_near_ref_3A": 0,
            "pred_ca_precision_3A_pct": 0.0,
            "bipartite_1to1_matched_3A": 0,
        }
    d_ref, _ = cKDTree(pred_ca).query(ref_ca, k=1)
    d_pred, _ = cKDTree(ref_ca).query(pred_ca, k=1)
    n_ref_cov = int(np.sum(d_ref <= cutoff))
    n_pred_near = int(np.sum(d_pred <= cutoff))

    # Exact minimum-weight bipartite 1-to-1 matching within cutoff (penalize pairs > cutoff heavily)
    dist_mat = np.linalg.norm(pred_ca[:, None, :] - ref_ca[None, :, :], axis=-1)
    cost = np.where(dist_mat <= cutoff, dist_mat, 1e6)
    ri, ci = linear_sum_assignment(cost)
    n_bip = int(np.sum(dist_mat[ri, ci] <= cutoff))

    return {
        "unique_ref_covered_3A": n_ref_cov,
        "unique_ref_recall_3A_pct": round(100.0 * n_ref_cov / len(ref_ca), 3),
        "pred_near_ref_3A": n_pred_near,
        "pred_ca_precision_3A_pct": round(100.0 * n_pred_near / len(pred_ca), 3),
        "bipartite_1to1_matched_3A": n_bip,
    }


def _parse_usalign(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "len_pred": None,
        "len_ref": None,
        "aligned_length": None,
        "rmsd": None,
        "seq_id": None,
        "tm_score_pred_norm": None,
        "tm_score_ref_norm": None,
    }
    m1 = re.search(r"Length of Structure_1:\s*(\d+)\s*residues", text)
    m2 = re.search(r"Length of Structure_2:\s*(\d+)\s*residues", text)
    if m1:
        out["len_pred"] = int(m1.group(1))
    if m2:
        out["len_ref"] = int(m2.group(1))

    m_aln = re.search(
        r"Aligned length=\s*(\d+),\s*RMSD=\s*([0-9.]+),\s*Seq_ID=n_identical/n_aligned=\s*([0-9.]+)",
        text,
    )
    if m_aln:
        out["aligned_length"] = int(m_aln.group(1))
        out["rmsd"] = float(m_aln.group(2))
        out["seq_id"] = float(m_aln.group(3))

    m_tm1 = re.search(r"TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_1", text)
    m_tm2 = re.search(r"TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_2", text)
    if m_tm1:
        out["tm_score_pred_norm"] = float(m_tm1.group(1))
    if m_tm2:
        out["tm_score_ref_norm"] = float(m_tm2.group(1))
    return out


def run_usalign(
    usalign_bin: str,
    pred_path: Path,
    ref_path: Path,
    out_txt: Path,
    mm: int = 1,
    ter: int = 1,
    split: Optional[int] = None,
) -> Dict[str, Any]:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    cmd = [usalign_bin, str(pred_path), str(ref_path), "-mm", str(mm), "-ter", str(ter), "-mol", "prot"]
    if split is not None:
        cmd.extend(["-split", str(split)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out_txt.write_text(res.stdout + ("\n" + res.stderr if res.stderr else ""))
    parsed = _parse_usalign(res.stdout)
    parsed["exit_code"] = res.returncode
    parsed["command"] = " ".join(shlex.quote(x) for x in cmd)
    parsed["log_path"] = str(out_txt)
    return parsed


def _parse_chain_comparison(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "pred_residues": None,
        "ref_residues": None,
        "n_forward": None,
        "n_reverse": None,
        "n_near_other": None,
        "n_near_total": None,
        "n_far": None,
        "rmsd_near": None,
        "seq_match_pct": None,
        "pct_found": None,
    }
    m_hdr = re.search(r"\((\d+)\s*residues\)\s*in the model\s+\S+\s*\((\d+)\s*residues\)", text)
    if m_hdr:
        out["pred_residues"] = int(m_hdr.group(1))
        out["ref_residues"] = int(m_hdr.group(2))

    m_fwd = re.search(r"Residues matching in forward direction:\s*(\d+)", text)
    m_rev = re.search(r"Residues matching in reverse direction:\s*(\d+)", text)
    m_oth = re.search(r"Residues near but not matching one-to-one:\s*(\d+)", text)
    m_far = re.search(r"Residues far from target:\s*(\d+)", text)
    if m_fwd:
        out["n_forward"] = int(m_fwd.group(1))
    if m_rev:
        out["n_reverse"] = int(m_rev.group(1))
    if m_oth:
        out["n_near_other"] = int(m_oth.group(1))
    if m_far:
        out["n_far"] = int(m_far.group(1))

    m_all = re.search(
        r"All residues near target:\s*(\d+)\s+RMSD:\s*([0-9.]+|None)\s+Seq match \(%\):\s*([0-9.]+|None)\s+% Found:\s*([0-9.]+|None)",
        text,
    )
    if m_all:
        out["n_near_total"] = int(m_all.group(1))
        out["rmsd_near"] = None if m_all.group(2) == "None" else float(m_all.group(2))
        out["seq_match_pct"] = None if m_all.group(3) == "None" else float(m_all.group(3))
        out["pct_found"] = None if m_all.group(4) == "None" else float(m_all.group(4))
    elif out["pred_residues"] is not None and out["n_far"] is not None and out["n_far"] == out["pred_residues"]:
        # Zero residues matched within max_dist (e.g. translated outside map frame)
        out["n_forward"] = 0
        out["n_reverse"] = 0
        out["n_near_other"] = 0
        out["n_near_total"] = 0
        out["pct_found"] = 0.0
        out["seq_match_pct"] = 0.0
    return out


def run_phenix_chain_comparison(
    phenix_env_sh: str,
    pred_path: Path,
    ref_path: Path,
    out_log: Path,
    max_dist: float = 3.0,
) -> Dict[str, Any]:
    out_log.parent.mkdir(parents=True, exist_ok=True)
    # Phenix DataManager deduplicates identical file paths (affects self-control checks)
    actual_pred = pred_path
    tmp_copy: Optional[Path] = None
    if pred_path.resolve() == ref_path.resolve():
        tmp_copy = out_log.parent / f"_self_copy{pred_path.suffix}"
        tmp_copy.write_bytes(pred_path.read_bytes())
        actual_pred = tmp_copy
    cmd_str = (
        f"source {shlex.quote(phenix_env_sh)} >/dev/null 2>&1 && "
        f"phenix.chain_comparison {shlex.quote(str(ref_path))} {shlex.quote(str(actual_pred))} "
        f"max_dist={max_dist} unique_part_of_target_only=False "
        f"test_unique_part_of_target_only=False unique_query_only=False use_crystal_symmetry=False"
    )
    try:
        res = subprocess.run(["bash", "-lc", cmd_str], capture_output=True, text=True, check=False)
    finally:
        if tmp_copy and tmp_copy.exists():
            tmp_copy.unlink()
    full_out = res.stdout + ("\n" + res.stderr if res.stderr else "")
    out_log.write_text(full_out)
    parsed = _parse_chain_comparison(full_out)
    parsed["exit_code"] = res.returncode
    parsed["max_dist"] = max_dist
    parsed["log_path"] = str(out_log)

    # Derived metrics (strictly separated; no ambiguous combined columns):
    # - ca_match_precision_pct: % of predicted residues within max_dist (3.0 A) of reference
    # - unique_ref_recall_pct: Phenix "% Found" (% of reference residues matched)
    # - pred_to_ref_length_ratio: n_pred / n_ref
    # - ca_quality_score: ca_match_precision_pct * pred_to_ref_length_ratio (Cryo2Struct/MICA definition)
    # - one_to_one_matched_residues: n_forward + n_reverse
    n_near = parsed.get("n_near_total")
    n_pred = parsed.get("pred_residues")
    n_ref = parsed.get("ref_residues")
    n_fwd = parsed.get("n_forward") or 0
    n_rev = parsed.get("n_reverse") or 0
    parsed["one_to_one_matched_residues"] = (n_fwd + n_rev) if (parsed.get("n_forward") is not None) else None
    parsed["unique_ref_recall_pct"] = parsed.get("pct_found")
    if n_near is not None and n_pred and n_ref:
        prec = round(100.0 * n_near / n_pred, 3)
        ratio = round(n_pred / n_ref, 4)
        parsed["ca_match_precision_pct"] = prec
        parsed["pred_to_ref_length_ratio"] = ratio
        parsed["ca_quality_score"] = round(prec * ratio, 3)
    else:
        parsed["ca_match_precision_pct"] = None
        parsed["pred_to_ref_length_ratio"] = round(n_pred / n_ref, 4) if (n_pred is not None and n_ref) else None
        parsed["ca_quality_score"] = None
    return parsed


def run_phenix_map_model_cc(
    phenix_env_sh: str,
    model_path: Path,
    map_path: Path,
    resolution: float,
    out_log: Path,
) -> Dict[str, Any]:
    out_log.parent.mkdir(parents=True, exist_ok=True)
    cmd_str = (
        f"source {shlex.quote(phenix_env_sh)} >/dev/null 2>&1 && "
        f"phenix.map_model_cc --force {shlex.quote(str(model_path))} {shlex.quote(str(map_path))} "
        f"resolution={resolution}"
    )
    res = subprocess.run(["bash", "-lc", cmd_str], capture_output=True, text=True, check=False)
    full_out = res.stdout + ("\n" + res.stderr if res.stderr else "")
    if "not in the scattering table" in full_out:
        cmd_fallback = f"{cmd_str} scattering_table=n_gaussian"
        res = subprocess.run(["bash", "-lc", cmd_fallback], capture_output=True, text=True, check=False)
        full_out = res.stdout + ("\n" + res.stderr if res.stderr else "")
    out_log.write_text(full_out)

    out: Dict[str, Any] = {
        "exit_code": res.returncode,
        "cc_mask": None,
        "cc_box": None,
        "cc_volume": None,
        "cc_peaks": None,
        "log_path": str(out_log),
    }
    for key in ("CC_mask", "CC_box", "CC_volume", "CC_peaks"):
        m = re.search(rf"{key}\s*:\s*([-0-9.]+)", full_out)
        if m:
            out[key.lower()] = float(m.group(1))
    return out


def evaluate_prediction(
    env_cfg: Dict[str, Any],
    target: Dict[str, Any],
    method: str,
    pred_path: Path,
    eval_dir: Path,
    variant: str = "default",
    run_map_cc: bool = True,
) -> Dict[str, Any]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    ref_path = Path(target["reference_cif"])
    map_path = Path(target["map_path"])
    usalign_bin = env_cfg["usalign_bin"]
    phenix_env_sh = env_cfg["phenix_env_sh"]

    pred_inv = validate_structure_file(pred_path)
    ref_inv = validate_structure_file(ref_path)

    result: Dict[str, Any] = {
        "pdb_id": target["pdb_id"],
        "emdb_id": target["emdb_id"],
        "resolution": target["resolution"],
        "oligomer_type": target.get("oligomer_type"),
        "method": method,
        "variant": variant,
        "pred_path": str(pred_path),
        "pred_sha256": sha256_file(pred_path),
        "ref_path": str(ref_path),
        "ref_sha256": sha256_file(ref_path),
        "pred_inventory": pred_inv,
        "ref_inventory": ref_inv,
    }

    if not pred_inv["valid"]:
        result["eval_status"] = "SKIPPED_INVALID_PREDICTION"
        (eval_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    # 1. Primary native multi-chain US-align (-mm 1 -ter 1)
    us_native = run_usalign(
        usalign_bin, pred_path, ref_path, eval_dir / "usalign_native.txt", mm=1, ter=1
    )
    # 2. Secondary fragmented-chain diagnostic US-align (-mm 0 -ter 1 -split 0)
    us_frag = run_usalign(
        usalign_bin, pred_path, ref_path, eval_dir / "usalign_fragment_diagnostic.txt", mm=0, ter=1, split=0
    )
    # 3. Map-frame Phenix chain_comparison (max_dist=3.0)
    phenix_cc = run_phenix_chain_comparison(
        phenix_env_sh, pred_path, ref_path, eval_dir / "phenix_chain_comparison_3A.log", max_dist=3.0
    )
    # 4. Exact coordinate-based unique reference recall & 1-to-1 bipartite matching (3.0 A)
    exact_geom = compute_exact_ca_geometry(pred_path, ref_path, cutoff=3.0)

    # 5. Map-model correlation
    map_cc: Optional[Dict[str, Any]] = None
    if run_map_cc and map_path.is_file():
        map_cc = run_phenix_map_model_cc(
            phenix_env_sh, pred_path, map_path, float(target["resolution"]), eval_dir / "phenix_map_model_cc.log"
        )

    n_ref_ca = ref_inv["n_ca"]
    n_pred_ca = pred_inv["n_ca"]

    result["usalign_native"] = us_native
    result["usalign_fragment_diagnostic"] = us_frag
    result["phenix_chain_comparison_3A"] = phenix_cc
    result["exact_ca_geometry_3A"] = exact_geom
    result["phenix_map_model_cc"] = map_cc
    result["summary"] = {
        "tm_score_native_ref_norm": us_native["tm_score_ref_norm"],
        "aligned_ca_length_native": us_native["aligned_length"],
        "aligned_seq_id_native": us_native["seq_id"],
        "usalign_rmsd_native": us_native["rmsd"],
        "diag_frag_tm_score_ref_norm": us_frag["tm_score_ref_norm"],
        "diag_frag_aligned_len": us_frag["aligned_length"],
        "phenix_max_dist_angstrom": 3.0,
        "ca_match_precision_pct": phenix_cc["ca_match_precision_pct"],
        "ca_quality_score": phenix_cc["ca_quality_score"],
        "phenix_pct_found": phenix_cc["pct_found"],
        "unique_ref_recall_pct": exact_geom["unique_ref_recall_3A_pct"],
        "pred_to_ref_length_ratio": phenix_cc["pred_to_ref_length_ratio"],
        "one_to_one_matched_residues": phenix_cc["one_to_one_matched_residues"],
        "bipartite_1to1_matched_3A": exact_geom["bipartite_1to1_matched_3A"],
        "phenix_n_near_3A": phenix_cc["n_near_total"],
        "phenix_seq_match_pct": phenix_cc["seq_match_pct"],
        "phenix_rmsd_3A": phenix_cc["rmsd_near"],
        "cc_mask": map_cc["cc_mask"] if map_cc else None,
        "cc_box": map_cc["cc_box"] if map_cc else None,
        "n_ref_chains": ref_inv["n_chains"],
        "n_ref_ca": n_ref_ca,
        "n_pred_chains": pred_inv["n_chains"],
        "n_pred_ca": n_pred_ca,
    }
    eval_errors: List[str] = []
    if us_native.get("exit_code") != 0 or result["summary"]["tm_score_native_ref_norm"] is None:
        eval_errors.append(f"usalign_native_failed_rc_{us_native.get('exit_code')}")
    if phenix_cc.get("exit_code") != 0 or result["summary"]["ca_quality_score"] is None:
        eval_errors.append(f"phenix_chain_comparison_failed_rc_{phenix_cc.get('exit_code')}")
    if run_map_cc and map_path.is_file():
        if not map_cc or map_cc.get("exit_code") != 0 or result["summary"]["cc_mask"] is None:
            eval_errors.append(f"phenix_map_model_cc_failed_rc_{map_cc.get('exit_code') if map_cc else 'missing'}")
    result["eval_errors"] = eval_errors
    result["eval_status"] = "SUCCESS" if not eval_errors else "FAILED_EVALUATION"
    (eval_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def validate_self_controls(env_cfg: Dict[str, Any], cohort_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run reference-vs-reference self-controls on all cohort targets."""
    eval_root = Path(cohort_cfg["evaluation_root"]) / cohort_cfg["cohort"] / "_self_controls"
    results = {}
    all_ok = True
    for target in cohort_cfg["targets"]:
        pdb = target["pdb_id"]
        ref = Path(target["reference_cif"])
        res = evaluate_prediction(
            env_cfg=env_cfg,
            target=target,
            method="REFERENCE_SELF_CONTROL",
            pred_path=ref,
            eval_dir=eval_root / pdb,
            run_map_cc=True,
        )
        s = res.get("summary", {})
        ok = (
            s.get("tm_score_native_ref_norm") is not None
            and s["tm_score_native_ref_norm"] >= 0.9999
            and s.get("unique_ref_recall_pct") is not None
            and s["unique_ref_recall_pct"] >= 99.9
            and s.get("phenix_seq_match_pct") is not None
            and s["phenix_seq_match_pct"] >= 99.9
        )
        res["self_control_pass"] = ok
        all_ok = all_ok and ok
        results[pdb] = {
            "pass": ok,
            "tm_score": s.get("tm_score_native_ref_norm"),
            "ca_match_precision_pct": s.get("ca_match_precision_pct"),
            "ca_quality_score": s.get("ca_quality_score"),
            "unique_ref_recall_pct": s.get("unique_ref_recall_pct"),
            "phenix_seq_match_pct": s.get("phenix_seq_match_pct"),
            "cc_mask": s.get("cc_mask"),
            "n_ref_ca": s.get("n_ref_ca"),
            "n_ref_chains": s.get("n_ref_chains"),
        }
    report = {"cohort": cohort_cfg["cohort"], "all_passed": all_ok, "targets": results}
    eval_root.mkdir(parents=True, exist_ok=True)
    (eval_root / "self_control_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
