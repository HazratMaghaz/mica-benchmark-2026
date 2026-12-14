#!/usr/bin/env python3
"""Self-contained synthetic unit tests for scripts/evaluation/evaluator.py.

Verifies exact C-alpha geometry, perturbation sensitivity, output parsers, and
exit-code/numerical-metric validation gates without requiring external
engineering_2026 files or licensed Phenix/US-align binaries.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluation.evaluator import (  # noqa: E402
    _parse_chain_comparison,
    _parse_usalign,
    compute_exact_ca_geometry,
    evaluate_prediction,
)
from paths import load_config  # noqa: E402


def write_synthetic_pdb(path: Path, shift: float = 0.0, drop_last: int = 0) -> None:
    lines = []
    atom_id = 1
    res_names = ["ALA", "GLY", "SER", "VAL", "LEU", "ILE", "PRO", "THR", "ASP", "GLU"]
    total = len(res_names) - drop_last
    for idx in range(total):
        x = idx * 3.8 + shift
        y = (idx % 2) * 1.5
        z = 0.0
        lines.append(
            f"ATOM  {atom_id:5d}  CA  {res_names[idx]:>3s} A{idx + 1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        )
        atom_id += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


class TestEvaluatorSynthetic(unittest.TestCase):
    def test_config_loads_portably(self) -> None:
        cfg = load_config(REPO_ROOT / "config/main_2026.json")
        self.assertEqual(len(cfg["targets"]), 30)

    def test_exact_ca_geometry_self_and_shifted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref.pdb"
            pred_ok = Path(td) / "pred_ok.pdb"
            pred_far = Path(td) / "pred_far.pdb"
            write_synthetic_pdb(ref, shift=0.0)
            write_synthetic_pdb(pred_ok, shift=0.5, drop_last=2)
            write_synthetic_pdb(pred_far, shift=100.0)

            g_self = compute_exact_ca_geometry(ref, ref, cutoff=3.0)
            self.assertEqual(g_self["unique_ref_recall_3A_pct"], 100.0)
            self.assertEqual(g_self["bipartite_1to1_matched_3A"], 10)

            g_partial = compute_exact_ca_geometry(pred_ok, ref, cutoff=3.0)
            self.assertEqual(g_partial["unique_ref_recall_3A_pct"], 80.0)
            self.assertEqual(g_partial["bipartite_1to1_matched_3A"], 8)

            g_far = compute_exact_ca_geometry(pred_far, ref, cutoff=3.0)
            self.assertEqual(g_far["unique_ref_recall_3A_pct"], 0.0)

    def test_parsers_and_validation_gate_rejects_failures(self) -> None:
        us_out = (
            "Aligned length= 10, RMSD=   0.25, Seq_ID=n_identical/n_aligned= 1.000\n"
            "TM-score= 0.99123 (normalized by length of Structure_1: L=10, d0=0.50)\n"
            "TM-score= 0.99456 (normalized by length of Structure_2: L=10, d0=0.50)\n"
        )
        parsed_us = _parse_usalign(us_out)
        self.assertAlmostEqual(parsed_us["tm_score_ref_norm"], 0.99456, places=5)
        self.assertEqual(parsed_us["aligned_length"], 10)

        ch_out = (
            "Model residues: 10  Target residues: 10\n"
            "All residues near target: 10  RMSD: 0.20  Seq match (%): 100.00  % Found: 100.00\n"
        )
        parsed_ch = _parse_chain_comparison(ch_out)
        self.assertEqual(parsed_ch["seq_match_pct"], 100.0)

        # Mocked evaluator failure gate: nonzero map_model_cc exit code MUST NOT return SUCCESS
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ref = td_p / "ref.pdb"
            pred = td_p / "pred.pdb"
            mp = td_p / "fake.map"
            write_synthetic_pdb(ref)
            write_synthetic_pdb(pred)
            mp.write_bytes(b"MAP")
            env_cfg = {"usalign_bin": "/bin/true", "phenix_env_sh": "/bin/true"}
            target = {"pdb_id": "23BT", "emdb_id": "EMD-68840", "resolution": 2.42, "reference_cif": str(ref), "map_path": str(mp)}

            with mock.patch("evaluation.evaluator.run_usalign", return_value={"exit_code": 0, "tm_score_ref_norm": 0.99, "aligned_length": 10, "seq_id": 1.0, "rmsd": 0.2}),                  mock.patch("evaluation.evaluator.run_phenix_chain_comparison", return_value={"exit_code": 0, "ca_match_precision_pct": 100.0, "ca_quality_score": 100.0, "pct_found": 100.0, "pred_to_ref_length_ratio": 1.0, "one_to_one_matched_residues": 10, "n_near_total": 10, "seq_match_pct": 100.0, "rmsd_near": 0.2}),                  mock.patch("evaluation.evaluator.run_phenix_map_model_cc", return_value={"exit_code": 1, "cc_mask": None, "cc_box": None}):
                res = evaluate_prediction(env_cfg, target, "MICA_PowerFit", pred, td_p / "eval_out", run_map_cc=True)
                self.assertEqual(res["eval_status"], "FAILED_EVALUATION")
                self.assertTrue(any("map_model_cc" in e for e in res.get("eval_errors", [])))


if __name__ == "__main__":
    unittest.main()
