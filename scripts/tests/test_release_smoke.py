#!/usr/bin/env python3
"""Release smoke, dry-run, validation-gate, and exact statistical reproduction tests."""

from __future__ import annotations

import csv
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _make_exec(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _stage_isolated_23bt_workspace(td: Path) -> Path:
    """Stage isolated synthetic inputs, stubs, and configs for non-BLOCKED 5-method dry-run."""
    # Copy configs into temp workspace
    (td / "config").mkdir(parents=True, exist_ok=True)
    for cname in ("environments.json", "main_2026.json"):
        (td / "config" / cname).write_text((REPO_ROOT / "config" / cname).read_text())
    (td / "environments").mkdir(parents=True, exist_ok=True)
    (td / "environments/phenix_2.2.1_MICA_v3.eff").write_text("# stub eff\n")

    # Stage target 23BT inputs + reference + AF2 template + AF3 result
    tdir = td / "03_datasets/main_2026/23BT"
    (tdir / "inputs").mkdir(parents=True, exist_ok=True)
    (tdir / "reference").mkdir(parents=True, exist_ok=True)
    (tdir / "inputs/emd_68840.map").write_bytes(b"MAP_STUB")
    (tdir / "inputs/canonical_chains.fasta").write_text(">23bt_A\nACDEFGHIK\n")
    (tdir / "inputs/23bt_grouped.fasta").write_text(">23BT_1|Chains A|Protein\nACDEFGHIK\n")
    (tdir / "reference/23bt.cif").write_text("data_23bt\n")

    mica_grouped = td / "02_repositories/MICA/input/68840/23bt.fasta"
    mica_grouped.parent.mkdir(parents=True, exist_ok=True)
    mica_grouped.write_text(">23BT_1|Chains A|Protein\nACDEFGHIK\n")

    af2_tpl = td / "03_datasets/main_2026/AF2_colabfold/templates/23BT/23BT_1/ranked_0.pdb"
    af2_tpl.parent.mkdir(parents=True, exist_ok=True)
    af2_tpl.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n")

    af3_cif = td / "02_repositories/MICA/input/68840/AF3_results/23bt_1/fold_23bt_1_model_0.cif"
    af3_cif.parent.mkdir(parents=True, exist_ok=True)
    af3_cif.write_text("data_af3\n")
    (td / "02_repositories/MICA/trained_models").mkdir(parents=True, exist_ok=True)
    (td / "02_repositories/MICA/trained_models/MICA_best_model.pth").write_bytes(b"STUB")
    _make_exec(td / "02_repositories/MICA/modules/pulchra304/src/pulchra")
    _make_exec(td / "02_repositories/EModelX/modules/pulchra304/src/pulchra")
    (td / "02_repositories/CryoAtom/CryoAtom2/checkpoint").mkdir(parents=True, exist_ok=True)
    (td / "02_repositories/EMProt/emprot/weights").mkdir(parents=True, exist_ok=True)
    (td / "03_datasets/model_weights/ModelAngelo/hub/checkpoints/model_angelo_v1.0/nucleotides").mkdir(parents=True, exist_ok=True)

    # Stub conda & phenix binaries
    conda = td / "conda"
    for rel in (
        "envs/model_angelo/bin/model_angelo",
        "envs/model_angelo/bin/python",
        "envs/CryoAtom2/bin/cryoatom",
        "envs/CryoAtom2/bin/python",
        "envs/emprot/bin/emprot",
        "envs/emprot/bin/python",
        "envs/mica-gpu/bin/python",
        "envs/EModelX/bin/python",
    ):
        _make_exec(conda / rel)
    phenix_env = td / "phenix/phenix-2.2.1-6174/phenix_env.sh"
    phenix_env.parent.mkdir(parents=True, exist_ok=True)
    phenix_env.write_text("# stub phenix_env\n")
    return td


class TestReleaseSmoke(unittest.TestCase):
    def test_01_all_five_methods_dry_run_non_blocked(self) -> None:
        methods = ["ModelAngelo", "CryoAtom2", "EMProt", "EModelX_af2_colabfold", "MICA_PowerFit"]
        with tempfile.TemporaryDirectory() as td_str:
            td = _stage_isolated_23bt_workspace(Path(td_str))
            env = {
                **os.environ,
                "MICA_BENCHMARK_ROOT": str(td),
                "CONDA_ROOT": str(td / "conda"),
                "PHENIX_ROOT": str(td / "phenix"),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "run_benchmark.py"),
                    "--env-config",
                    str(td / "config/environments.json"),
                    "--cohort-config",
                    str(td / "config/main_2026.json"),
                    "--methods",
                    *methods,
                    "--targets",
                    "23BT",
                    "--dry-run",
                ],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertNotIn("status=BLOCKED", res.stdout, msg=res.stdout)
            self.assertNotIn("cmd: None", res.stdout, msg=res.stdout)
            self.assertEqual(res.stdout.count("status=DRY_RUN"), 5, msg=res.stdout)
            for m in methods:
                self.assertIn(f"| {m} | dry_run=True", res.stdout)
            self.assertIn("--batch-size 32", res.stdout)

    def test_02_powerfit_batch_policy_and_validation_gates(self) -> None:
        from adapters.mica import MICAPowerFitAdapter, resolve_powerfit_batch_size
        import paths

        # Verify batch size 32 default and 4 for large maps 9LW1, 27VE, 10WC
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("POWERFIT_BATCH_SIZE", None)
            self.assertEqual(resolve_powerfit_batch_size("23BT"), 32)
            for large_pdb in ("9LW1", "27VE", "10WC"):
                self.assertEqual(resolve_powerfit_batch_size(large_pdb), 4)

        # Mocked failure tests: (a) OOM retry to batch_size=1; (b) incomplete docked domains; (c) failed refinement
        with tempfile.TemporaryDirectory() as td_str:
            td = _stage_isolated_23bt_workspace(Path(td_str))
            with mock.patch.dict(
                os.environ,
                {"MICA_BENCHMARK_ROOT": str(td), "CONDA_ROOT": str(td / "conda"), "PHENIX_ROOT": str(td / "phenix")},
            ):
                env_cfg = paths.load_config(td / "config/environments.json")
                cohort_cfg = paths.load_config(td / "config/main_2026.json")
                target = next(t for t in cohort_cfg["targets"] if t["pdb_id"] == "23BT")
                adapter = MICAPowerFitAdapter(env_cfg, cohort_cfg)

                # Create 2 expected Merizo domains in input/68840/AF3_domains
                dom_dir = td / "02_repositories/MICA/input/68840/AF3_domains"
                dom_dir.mkdir(parents=True, exist_ok=True)
                for idx in (1, 2):
                    (dom_dir / f"chain_A_domain_0{idx}.pdb").write_text(
                        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
                    )

                # Case A: Docking hits GPU memory error at batch 32 -> retries once at batch 1 -> succeeds
                # but only 1/2 docked domains produced -> MUST fail with incomplete_docked_domains
                call_batches = []
                def fake_run_cmd(cmd, log_path, cwd=None, env=None, use_shell=False):
                    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                    if isinstance(cmd, list) and "--batch-size" in cmd:
                        bs = int(cmd[cmd.index("--batch-size") + 1])
                        call_batches.append(bs)
                        if bs > 1:
                            Path(log_path).write_text("RuntimeError: batch_size=32 exceeds GPU memory upper bound 11\n")
                            return {"exit_code": 1, "wall_seconds": 1.0, "peak_cpu_rss_gib": 0.5, "log_path": str(log_path)}
                        Path(log_path).write_text("PowerFit completed\n")
                        pf_dir = td / "02_repositories/MICA/input_powerfit/68840"
                        (pf_dir / "AF3_docked_models").mkdir(parents=True, exist_ok=True)
                        (pf_dir / "AF3_docked_models/chain_A_domain_01_docked.pdb").write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n")
                        (pf_dir / "68840_af3_docked.pdb").write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n")
                        return {"exit_code": 0, "wall_seconds": 2.0, "peak_cpu_rss_gib": 0.6, "log_path": str(log_path)}
                    Path(log_path).write_text("ok\n")
                    return {"exit_code": 0, "wall_seconds": 1.0, "peak_cpu_rss_gib": 0.5, "log_path": str(log_path)}

                with mock.patch("adapters.mica.run_monitored_command", side_effect=fake_run_cmd):
                    rec = adapter.run(target, dry_run=False, resume=False)
                self.assertEqual(call_batches, [32, 1])
                self.assertTrue(rec["effective_powerfit_settings"]["oom_retry_used"])
                self.assertEqual(rec["status"], "FAILED")
                self.assertIn("incomplete_docked_domains", rec["failure_reason"])

                # Case B: All 2/2 valid docked models in AF3_docked_models/, inference produces raw PDB,
                # but Phenix refinement fails -> MUST NOT accept unrefined PDB as SUCCESS
                pf_dir = td / "02_repositories/MICA/input_powerfit/68840"
                (pf_dir / "AF3_docked_models/chain_A_domain_02_docked.pdb").write_text(
                    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
                )
                out_dir = adapter.output_dir(target)
                (out_dir / "refinement").mkdir(parents=True, exist_ok=True)
                # Plant a STALE refined file to verify adapter purges stale outputs before Stage 4!
                (out_dir / "refinement/stale_real_space_refined_000.pdb").write_text(
                    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
                )

                def fake_run_fail_ref(cmd, log_path, cwd=None, env=None, use_shell=False):
                    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                    if use_shell and "phenix.real_space_refine" in cmd[0]:
                        Path(log_path).write_text("Phenix refinement failed\n")
                        return {"exit_code": 1, "wall_seconds": 1.0, "peak_cpu_rss_gib": 1.0, "log_path": str(log_path)}
                    if isinstance(cmd, list) and "run.py" in cmd:
                        (out_dir / "68840_23bt_MICA_all_atom_model.pdb").write_text(
                            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
                        )
                    Path(log_path).write_text("ok\n")
                    return {"exit_code": 0, "wall_seconds": 1.0, "peak_cpu_rss_gib": 0.5, "log_path": str(log_path)}

                with mock.patch("adapters.mica.run_monitored_command", side_effect=fake_run_fail_ref):
                    rec_b = adapter.run(target, dry_run=False, resume=False)
                self.assertEqual(rec_b["status"], "FAILED_REFINEMENT")
                self.assertIsNone(rec_b["refined_pdb"])

    def test_03_exact_statistical_and_figure_reproduction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = {**os.environ, "MICA_BENCHMARK_ROOT": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "analyze_results.py"),
                    "--input",
                    str(REPO_ROOT / "results/R28_MASTER_150_EVALUATION.tsv"),
                    "--cohort-config",
                    str(REPO_ROOT / "config/main_2026.json"),
                    "--output-dir",
                    td,
                ],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            # Exact bit-for-bit reproduction of archived R28 descriptive CIs and R30 paired CIs/dz/p
            for rel in (
                "tables/R28_PER_METHOD_DESCRIPTIVE_STATS.tsv",
                "tables/R30_PAIRED_COMPARISONS_VERIFIED.tsv",
                "tables/R28_STRATIFIED_SUMMARY.tsv",
            ):
                repro_txt = (Path(td) / rel).read_text()
                arch_txt = (REPO_ROOT / "results" / rel).read_text()
                self.assertEqual(repro_txt, arch_txt, msg=f"Exact reproduction mismatch in {rel}")

            # Verify all 4 figures generated (PNG + PDF)
            for fname in (
                "fig1_method_distributions.png",
                "fig2_resolution_and_size_trends.png",
                "fig3_oligomer_stratification.png",
                "fig4_runtime_and_memory.png",
            ):
                fp = Path(td) / "figures" / fname
                self.assertTrue(fp.is_file() and fp.stat().st_size > 10_000, msg=f"Missing/empty figure: {fp}")

    def test_04_af2_cli_help_and_template_staging_workflow(self) -> None:
        # 1. Verify actual AF2 CLI --help works cleanly (imports get_conda_root & get_project_root)
        env = {**os.environ, "MICA_BENCHMARK_ROOT": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
        help_res = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "run_colabfold_af2.py"), "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(help_res.returncode, 0, msg=help_res.stderr)
        self.assertIn("--manifest-tsv", help_res.stdout)

        # 2. Test real AF2 manifest -> unique_fastas/<uid>.fasta -> templates/<pdb>/<fasta_name>/ranked_0.pdb
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            af2_dir = td / "03_datasets/main_2026/AF2_colabfold"
            af2_dir.mkdir(parents=True, exist_ok=True)
            manifest = af2_dir / "AF2_unique_monomer_manifest.tsv"
            manifest.write_text(
                "unique_af2_id\tseq_hash\tlength\tn_usages\tusages_json\tsequence\n"
                "AF2U_TEST_01\tabc123\t4\t1\t[{\"cohort\": \"main_2026\", \"pdb_id\": \"23BT\", \"fasta_name\": \"23BT_1\"}]\tACDE\n"
            )
            pred_dir = af2_dir / "predictions/AF2U_TEST_01"
            pred_dir.mkdir(parents=True, exist_ok=True)
            (pred_dir / "AF2U_TEST_01_unrelaxed_rank_001_alphafold2_ptm_model_1_seed_2026.pdb").write_text(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
                "ATOM      2  CA  CYS A   2       3.800   0.000   0.000  1.00 20.00           C\n"
                "ATOM      3  CA  ASP A   3       7.600   0.000   0.000  1.00 20.00           C\n"
                "ATOM      4  CA  GLU A   4      11.400   0.000   0.000  1.00 20.00           C\nEND\n"
            )
            tpl_root = af2_dir / "templates"
            run_res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "run_colabfold_af2.py"),
                    "--manifest-tsv",
                    str(manifest),
                    "--predictions-root",
                    str(af2_dir / "predictions"),
                    "--templates-root",
                    str(tpl_root),
                    "--msa-mode",
                    "single_sequence",
                    "--cohorts",
                    "main_2026",
                ],
                env={**os.environ, "MICA_BENCHMARK_ROOT": str(td), "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr)
            self.assertTrue((af2_dir / "unique_fastas/AF2U_TEST_01.fasta").is_file())
            self.assertTrue((tpl_root / "23BT/23BT_1/ranked_0.pdb").is_file())

    def test_05_eval_failure_propagates_to_summary_and_cli_exit(self) -> None:
        import run_benchmark
        with tempfile.TemporaryDirectory() as td_str:
            td = _stage_isolated_23bt_workspace(Path(td_str))
            pred_pdb = td / "06_predictions/ModelAngelo/main_2026_23BT_68840/model.pdb"
            pred_pdb.parent.mkdir(parents=True, exist_ok=True)
            pred_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n")
            (pred_pdb.parent / "run_record.json").write_text(
                json.dumps({"status": "SUCCESS", "output_structure_path": str(pred_pdb), "wall_seconds": 10.0, "peak_cpu_rss_gib": 1.0})
            )
            fake_eval = {
                "eval_status": "FAILED_EVALUATION",
                "eval_errors": ["phenix_map_model_cc_failed_rc_1"],
                "summary": {"tm_score_native_ref_norm": 0.99, "cc_mask": None},
            }
            argv = [
                "run_benchmark.py",
                "--env-config",
                str(td / "config/environments.json"),
                "--cohort-config",
                str(td / "config/main_2026.json"),
                "--methods",
                "ModelAngelo",
                "--targets",
                "23BT",
                "--evaluate",
            ]
            with mock.patch.dict(os.environ, {"MICA_BENCHMARK_ROOT": str(td), "CONDA_ROOT": str(td / "conda"), "PHENIX_ROOT": str(td / "phenix")}),                  mock.patch.object(sys, "argv", argv),                  mock.patch.object(run_benchmark, "evaluate_prediction", return_value=fake_eval):
                rc = run_benchmark.main()
            self.assertEqual(rc, 1)
            sum_tsv = td / "07_evaluation/main_2026/engineering_summary.tsv"
            self.assertTrue(sum_tsv.is_file())
            with sum_tsv.open() as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual(rows[0]["eval_status"], "FAILED_EVALUATION")
            self.assertIn("phenix_map_model_cc_failed_rc_1", rows[0]["eval_errors"])


if __name__ == "__main__":
    unittest.main()
