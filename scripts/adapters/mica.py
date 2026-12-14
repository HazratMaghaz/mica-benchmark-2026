#!/usr/bin/env python3
"""MICA method adapter: full native workflow (AF3 processing, 8-worker docking, BS=1 inference, foreground Phenix refinement)."""

from __future__ import annotations

import glob
import os
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    BaseMethodAdapter,
    classify_failure,
    git_head,
    run_monitored_command,
    sha256_file,
    validate_structure_file,
)


class MICAAdapter(BaseMethodAdapter):
    name = "MICA"
    variant = "default"

    def check_inputs(self, target: Dict[str, Any]) -> Tuple[bool, str]:
        ok, reason = super().check_inputs(target)
        if not ok:
            return ok, reason
        af3_dir = Path(target["af3_results_dir"])
        cifs = sorted(glob.glob(str(af3_dir / "*" / "*_model_0.cif")))
        expected_jobs = target.get("af3_jobs", [])
        if len(cifs) < len(expected_jobs) or len(cifs) == 0:
            return (
                False,
                f"missing_af3_results:found_{len(cifs)}_of_{len(expected_jobs)}_in_{af3_dir}",
            )
        return True, "ok"

    def expected_output_structure(self, target: Dict[str, Any]) -> Optional[Path]:
        out_dir = self.output_dir(target)
        refined = sorted((out_dir / "refinement").glob("*_real_space_refined_000.pdb"))
        if refined:
            return refined[0]
        raw = sorted(out_dir.glob("*_MICA_all_atom_model.pdb"))
        return raw[0] if raw else None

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
        mica_input_dir = Path(target["mica_input_dir"])
        # Resource-aware adaptive docking worker allocation (preserves >=10 GiB MemAvailable & quick=False):
        from resource_guard import compute_memory_budget, recommend_dock_workers
        budget = compute_memory_budget()
        map_size_mb = Path(target["map_path"]).stat().st_size / (1024 * 1024) if Path(target["map_path"]).is_file() else 0
        dock_workers = int(os.environ["MICA_DOCK_NPROC"]) if os.environ.get("MICA_DOCK_NPROC") else recommend_dock_workers(map_size_mb, budget["compute_budget_gib"])
        env = {
            "PATH": f"{Path(self.method_cfg['python']).parent}:/usr/local/bin:/usr/bin:/bin",
            "MICA_DOCK_NPROC": str(dock_workers),
        }
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            if os.environ.get(k):
                env[k] = os.environ[k]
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
            "dock_workers": self.method_cfg.get("dock_workers", 8),
            "input_checksums": {
                "map_sha256": sha256_file(Path(target["map_path"])),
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

        docked_pdb = mica_input_dir / f"{target['emdb_num']}_af3_docked.pdb"
        dock_cmd = [
            self.method_cfg["python"],
            "-u",
            "utils/dock_in_map.py",
            "-m",
            target["map_path"],
            "-c",
            str(target["contour"]),
            "-r",
            str(target["resolution"]),
            "-f",
            target["grouped_fasta"],
            "-a",
            target["af3_results_dir"],
            "-x",
            self.env_cfg["phenix_env_sh"],
        ]
        infer_cmd = [
            self.method_cfg["python"],
            "-u",
            "run.py",
            "--protocol",
            "AF3_struct",
            "-m",
            target["map_path"],
            "-f",
            target["grouped_fasta"],
            "-a",
            target["af3_results_dir"],
            "--run_pulchra",
            "-p",
            self.method_cfg["pulchra_path"],
            "-r",
            str(target["resolution"]),
            "--model_path",
            self.method_cfg["model_path"],
            "--device",
            "cuda",
            "--mul_proc_num",
            str(self.method_cfg.get("mul_proc_num", 4)),
            "-o",
            str(out_dir),
        ]

        if dry_run:
            base_record["status"] = "DRY_RUN"
            base_record["command"] = " && ".join([
                " ".join(shlex.quote(x) for x in dock_cmd),
                " ".join(shlex.quote(x) for x in infer_cmd),
                "phenix.real_space_refine (foreground v3.eff)",
            ])
            return base_record

        out_dir.mkdir(parents=True, exist_ok=True)
        logs_root = Path(self.cohort_cfg["logs_root"])
        stages: Dict[str, Any] = {}

        # Stage 1: AF3 domain processing (if AF3_domains not yet populated)
        domains_dir = mica_input_dir / "AF3_domains"
        if not list(domains_dir.glob("*_domain_*.pdb")):
            proc_cmd = [
                self.method_cfg["python"],
                "-u",
                "utils/process_AF3_results.py",
                "-f",
                target["grouped_fasta"],
                "-a",
                target["af3_results_dir"],
                "-d",
                "cuda",
            ]
            stages["af3_processing"] = run_monitored_command(
                proc_cmd,
                logs_root / f"MICA_{target['pdb_id']}_{target['emdb_num']}_af3_proc.log",
                cwd=repo_dir,
                env=env,
            )

        # Stage 2: Phenix domain docking (8 workers, quick=False)
        if not docked_pdb.is_file() or docked_pdb.stat().st_size == 0:
            stages["domain_docking"] = run_monitored_command(
                dock_cmd,
                logs_root / f"MICA_{target['pdb_id']}_{target['emdb_num']}_docking.log",
                cwd=repo_dir,
                env=env,
            )

        # Stage 3: MICA inference + PULCHRA (batch size 1 patched)
        # Clean transient grids/ cache so MICA's create_normalized_map_grids always returns a valid map offset
        import shutil
        for stale_dir in (mica_input_dir / "grids", out_dir / "results"):
            if stale_dir.exists():
                shutil.rmtree(stale_dir, ignore_errors=True)
        stages["inference"] = run_monitored_command(
            infer_cmd,
            logs_root / f"MICA_{target['pdb_id']}_{target['emdb_num']}_inference.log",
            cwd=repo_dir,
            env=env,
        )

        raw_pdbs = sorted(out_dir.glob("*_MICA_all_atom_model.pdb"))
        raw_pdb = raw_pdbs[0] if raw_pdbs else None
        raw_val = validate_structure_file(raw_pdb) if raw_pdb else {"valid": False, "reason": "no_raw_all_atom_pdb"}

        # Stage 4: Foreground Phenix real-space refinement (phenix_2.2.1_MICA_v3.eff)
        refined_pdb: Optional[Path] = None
        if raw_val.get("valid") and raw_pdb is not None:
            ref_dir = out_dir / "refinement"
            ref_dir.mkdir(parents=True, exist_ok=True)
            phenix_cmd = [
                f"source {shlex.quote(self.env_cfg['phenix_env_sh'])} >/dev/null 2>&1 && "
                f"phenix.real_space_refine {shlex.quote(str(raw_pdb))} "
                f"{shlex.quote(target['map_path'])} "
                f"{shlex.quote(self.env_cfg['phenix_mica_eff'])} "
                f"resolution={target['resolution']}"
            ]
            stages["refinement"] = run_monitored_command(
                phenix_cmd,
                logs_root / f"MICA_{target['pdb_id']}_{target['emdb_num']}_refinement.log",
                cwd=ref_dir,
                env=env,
                use_shell=True,
            )
            ref_pdbs = sorted(ref_dir.glob("*_real_space_refined_000.pdb"))
            if ref_pdbs:
                refined_pdb = ref_pdbs[0]

        final_struct = refined_pdb if (refined_pdb and validate_structure_file(refined_pdb).get("valid")) else raw_pdb
        final_val = validate_structure_file(final_struct) if final_struct else {"valid": False, "reason": "no_output_found"}
        total_wall = round(sum(s.get("wall_seconds", 0.0) for s in stages.values()), 3)
        peak_rss_gib = max((s.get("peak_cpu_rss_gib") or 0.0 for s in stages.values()), default=None)
        infer_log = Path(stages["inference"]["log_path"]).read_text(errors="replace")
        status, warnings = classify_failure(stages["inference"]["exit_code"], infer_log, final_val)
        if refined_pdb is None and raw_val.get("valid"):
            warnings.append("refinement_missing_using_unrefined_pulchra_pdb")

        record = {
            **base_record,
            "stages": stages,
            "wall_seconds": total_wall,
            "peak_cpu_rss_gib": peak_rss_gib,
            "status": status,
            "warnings": warnings,
            "raw_all_atom_pdb": str(raw_pdb) if raw_pdb else None,
            "refined_pdb": str(refined_pdb) if refined_pdb else None,
            "output_structure_path": str(final_struct) if final_struct else None,
            "output_structure_sha256": sha256_file(final_struct) if final_struct and final_struct.is_file() else None,
            "output_validation": final_val,
        }
        self.save_record(target, record)
        return record



LARGE_MAP_BATCH_SIZE_4_TARGETS = frozenset({"9LW1", "27VE", "10WC"})
_GPU_OOM_MARKERS = (
    "out of memory",
    "exceeds",
    "upper bound",
    "cudaerrormemoryallocation",
    "outofmemoryerror",
)


def resolve_powerfit_batch_size(pdb_id: str) -> int:
    """Preserve batch_size=32 for standard targets and batch_size=4 for 9LW1, 27VE, and 10WC."""
    override = os.environ.get("POWERFIT_BATCH_SIZE")
    if override:
        return int(override)
    return 4 if pdb_id.upper() in LARGE_MAP_BATCH_SIZE_4_TARGETS else 32


def _is_gpu_memory_error(log_text: str) -> bool:
    low = log_text.lower()
    return any(tok in low for tok in _GPU_OOM_MARKERS)


class MICAPowerFitAdapter(MICAAdapter):
    """MICA with Professor Cheng-approved PowerFit GPU docking; all other MICA stages unchanged."""

    name = "MICA"
    variant = "powerfit"

    def run(self, target: Dict[str, Any], dry_run: bool = False, resume: bool = True) -> Dict[str, Any]:
        # Stage an isolated PowerFit directory under input_powerfit/<emdb_num>/
        # so basename == <emdb_num> (produces <emdb_num>_af3_docked.pdb) and original Phenix
        # input/<emdb_num>/ is NEVER modified. Symlinks AF3_results, AF3_domains, AF3_structures.
        mica_input_dir = Path(target["mica_input_dir"])
        pf_stage_dir = mica_input_dir.parent.parent / "input_powerfit" / str(target["emdb_num"])
        pf_af3_results = pf_stage_dir / "AF3_results"
        pf_af3_domains = pf_stage_dir / "AF3_domains"
        pf_af3_structures = pf_stage_dir / "AF3_structures"
        if not dry_run:
            pf_stage_dir.mkdir(parents=True, exist_ok=True)
            if not pf_af3_results.exists():
                os.symlink(target["af3_results_dir"], pf_af3_results)
            orig_domains = mica_input_dir / "AF3_domains"
            if orig_domains.is_dir() and not pf_af3_domains.exists():
                os.symlink(orig_domains, pf_af3_domains)
            orig_structs = mica_input_dir / "AF3_structures"
            if orig_structs.is_dir() and not pf_af3_structures.exists():
                os.symlink(orig_structs, pf_af3_structures)
            for p in mica_input_dir.glob("*.fasta"):
                dst = pf_stage_dir / p.name
                if not dst.exists():
                    os.symlink(p, dst)

        pf_target = dict(target)
        pf_target["mica_input_dir"] = str(pf_stage_dir)
        pf_target["af3_results_dir"] = str(pf_af3_results)

        out_dir = self.output_dir(pf_target)
        existing = self.load_record(pf_target)
        if resume and existing and existing.get("status") == "SUCCESS":
            out_struct = Path(existing["output_structure_path"]) if existing.get("output_structure_path") else None
            if out_struct and validate_structure_file(out_struct).get("valid"):
                existing["resumed_skip"] = True
                return existing

        ok_in, in_reason = self.check_inputs(target)
        repo_dir = Path(self.method_cfg["repo"])
        env = {
            "PATH": f"{Path(self.method_cfg['python']).parent}:/usr/local/bin:/usr/bin:/bin",
        }
        base_record: Dict[str, Any] = {
            "cohort": self.cohort_cfg["cohort"],
            "pdb_id": target["pdb_id"],
            "emdb_id": target["emdb_id"],
            "method": self.name,
            "variant": self.variant,
            "conda_env": self.method_cfg["env"],
            "repo_path": str(repo_dir),
            "git_commit": git_head(repo_dir),
            "input_hashes": {
                "map_sha256": sha256_file(Path(target["map_path"])),
                "grouped_fasta_sha256": sha256_file(Path(target["grouped_fasta"])),
            },
            "output_dir": str(out_dir),
        }
        if not ok_in:
            base_record["status"] = "BLOCKED"
            base_record["failure_reason"] = in_reason
            if not dry_run:
                self.save_record(pf_target, base_record)
            return base_record

        docked_pdb = pf_stage_dir / f"{target['emdb_num']}_af3_docked.pdb"
        pf_gpu_dev = os.environ.get("POWERFIT_GPU_DEVICE", "cuda:0")
        pf_initial_batch = resolve_powerfit_batch_size(target["pdb_id"])
        pf_effective_batch = pf_initial_batch
        pf_oom_retry_used = False
        pf_angle = os.environ.get("POWERFIT_ANGLE", "10.0")

        def _build_dock_cmd(batch_size: int) -> List[str]:
            return [
                self.method_cfg["python"],
                "-u",
                str(Path(__file__).resolve().parent.parent / "dock_in_map_powerfit.py"),
                "-m",
                target["map_path"],
                "-c",
                str(target["contour"]),
                "-r",
                str(target["resolution"]),
                "-f",
                target["grouped_fasta"],
                "-a",
                str(pf_af3_results),
                "--angle",
                str(pf_angle),
                "--gpu-device",
                pf_gpu_dev,
                "--batch-size",
                str(batch_size),
            ]

        dock_cmd = _build_dock_cmd(pf_initial_batch)
        infer_cmd = [
            self.method_cfg["python"],
            "-u",
            "run.py",
            "--protocol",
            "AF3_struct",
            "-m",
            target["map_path"],
            "-f",
            target["grouped_fasta"],
            "-a",
            str(pf_af3_results),
            "--run_pulchra",
            "-p",
            self.method_cfg["pulchra_path"],
            "-r",
            str(target["resolution"]),
            "--model_path",
            self.method_cfg["model_path"],
            "--device",
            "cuda",
            "--mul_proc_num",
            str(self.method_cfg.get("mul_proc_num", 4)),
            "-o",
            str(out_dir),
        ]

        if dry_run:
            base_record["status"] = "DRY_RUN"
            base_record["command"] = " && ".join([
                " ".join(shlex.quote(x) for x in dock_cmd),
                " ".join(shlex.quote(x) for x in infer_cmd),
                "phenix.real_space_refine (foreground v3.eff)",
            ])
            return base_record

        out_dir.mkdir(parents=True, exist_ok=True)
        logs_root = Path(self.cohort_cfg["logs_root"])
        stages: Dict[str, Any] = {}

        # Stage 1: Reuse existing Merizo domains (already generated 30/30!)
        if not list(pf_af3_domains.glob("*_domain_*.pdb")):
            proc_cmd = [
                self.method_cfg["python"],
                "-u",
                "utils/process_AF3_results.py",
                "-f",
                target["grouped_fasta"],
                "-a",
                str(pf_af3_results),
                "-d",
                "cuda",
            ]
            stages["af3_processing"] = run_monitored_command(
                proc_cmd,
                logs_root / f"MICA_PowerFit_{target['pdb_id']}_{target['emdb_num']}_af3_proc.log",
                cwd=repo_dir,
                env=env,
            )

        # Stage 2: PowerFit GPU domain docking with single batch_size=1 GPU OOM recovery retry
        dock_log = logs_root / f"MICA_PowerFit_{target['pdb_id']}_{target['emdb_num']}_docking.log"
        if not docked_pdb.is_file() or docked_pdb.stat().st_size == 0:
            stages["domain_docking"] = run_monitored_command(dock_cmd, dock_log, cwd=repo_dir, env=env)
            if stages["domain_docking"]["exit_code"] != 0 and pf_initial_batch > 1:
                dock_log_txt = Path(stages["domain_docking"]["log_path"]).read_text(errors="replace")
                if _is_gpu_memory_error(dock_log_txt):
                    pf_oom_retry_used = True
                    pf_effective_batch = 1
                    retry_log = logs_root / f"MICA_PowerFit_{target['pdb_id']}_{target['emdb_num']}_docking_bs1_retry.log"
                    stages["domain_docking_bs1_retry"] = run_monitored_command(
                        _build_dock_cmd(1), retry_log, cwd=repo_dir, env=env
                    )
                    stages["domain_docking"] = stages["domain_docking_bs1_retry"]

            if stages["domain_docking"]["exit_code"] != 0:
                record = {
                    **base_record,
                    "effective_powerfit_settings": {
                        "gpu_device": pf_gpu_dev,
                        "angle": pf_angle,
                        "initial_batch_size": pf_initial_batch,
                        "effective_batch_size": pf_effective_batch,
                        "oom_retry_used": pf_oom_retry_used,
                    },
                    "stages": stages,
                    "wall_seconds": stages["domain_docking"].get("wall_seconds", 0.0),
                    "peak_cpu_rss_gib": stages["domain_docking"].get("peak_cpu_rss_gib"),
                    "status": "FAILED",
                    "failure_reason": f"powerfit_docking_failed_rc_{stages['domain_docking']['exit_code']}",
                    "output_structure_path": None,
                }
                self.save_record(pf_target, record)
                return record

        effective_settings = {
            "gpu_device": pf_gpu_dev,
            "angle": pf_angle,
            "initial_batch_size": pf_initial_batch,
            "effective_batch_size": pf_effective_batch,
            "oom_retry_used": pf_oom_retry_used,
        }

        # Validation Gate 1: Require successful AF3 processing, nonzero expected Merizo domains,
        # and all expected valid docked outputs in upstream AF3_docked_models/ plus combined PDB
        if "af3_processing" in stages and stages["af3_processing"].get("exit_code") != 0:
            record = {
                **base_record,
                "effective_powerfit_settings": effective_settings,
                "stages": stages,
                "wall_seconds": round(sum(s.get("wall_seconds", 0.0) for s in stages.values()), 3),
                "peak_cpu_rss_gib": max((s.get("peak_cpu_rss_gib") or 0.0 for s in stages.values()), default=None),
                "status": "FAILED",
                "failure_reason": f"af3_processing_failed_rc_{stages['af3_processing'].get('exit_code')}",
                "output_structure_path": None,
            }
            self.save_record(pf_target, record)
            return record

        expected_domains = sorted(pf_af3_domains.glob("*_domain_*.pdb"))
        docked_models_dir = pf_stage_dir / "AF3_docked_models"
        docked_models = (
            [p for p in sorted(docked_models_dir.glob("*_docked.pdb")) if validate_structure_file(p).get("valid")]
            if docked_models_dir.is_dir()
            else []
        )
        combined_valid = validate_structure_file(docked_pdb).get("valid") if docked_pdb.is_file() else False
        if not expected_domains or not combined_valid or len(docked_models) < len(expected_domains):
            record = {
                **base_record,
                "effective_powerfit_settings": effective_settings,
                "stages": stages,
                "wall_seconds": round(sum(s.get("wall_seconds", 0.0) for s in stages.values()), 3),
                "peak_cpu_rss_gib": max((s.get("peak_cpu_rss_gib") or 0.0 for s in stages.values()), default=None),
                "status": "FAILED",
                "failure_reason": f"incomplete_docked_domains:found_{len(docked_models)}_of_{len(expected_domains)}_combined_valid_{combined_valid}",
                "output_structure_path": None,
            }
            self.save_record(pf_target, record)
            return record

        # Stage 3: MICA inference + PULCHRA (purge stale outputs first so stale files cannot be accepted)
        for stale_dir in (pf_stage_dir / "grids", out_dir / "results"):
            if stale_dir.exists():
                shutil.rmtree(stale_dir, ignore_errors=True)
        for stale_raw in out_dir.glob("*_MICA_all_atom_model.pdb"):
            stale_raw.unlink(missing_ok=True)
        stages["inference"] = run_monitored_command(
            infer_cmd,
            logs_root / f"MICA_PowerFit_{target['pdb_id']}_{target['emdb_num']}_inference.log",
            cwd=repo_dir,
            env=env,
        )

        raw_pdbs = sorted(out_dir.glob("*_MICA_all_atom_model.pdb"))
        raw_pdb = raw_pdbs[0] if raw_pdbs else None
        raw_val = validate_structure_file(raw_pdb) if raw_pdb else {"valid": False, "reason": "no_raw_all_atom_pdb"}

        # Stage 4: Genuine foreground Phenix real-space refinement (purge stale refined PDBs first!)
        refined_pdb: Optional[Path] = None
        ref_exit_code: Optional[int] = None
        if raw_val.get("valid") and raw_pdb is not None:
            ref_dir = out_dir / "refinement"
            ref_dir.mkdir(parents=True, exist_ok=True)
            for stale_ref in ref_dir.glob("*_real_space_refined_*.pdb"):
                stale_ref.unlink(missing_ok=True)
            phenix_cmd = [
                f"source {shlex.quote(self.env_cfg['phenix_env_sh'])} >/dev/null 2>&1 && "
                f"phenix.real_space_refine {shlex.quote(str(raw_pdb))} "
                f"{shlex.quote(target['map_path'])} "
                f"{shlex.quote(self.env_cfg['phenix_mica_eff'])} "
                f"resolution={target['resolution']}"
            ]
            stages["refinement"] = run_monitored_command(
                phenix_cmd,
                logs_root / f"MICA_PowerFit_{target['pdb_id']}_{target['emdb_num']}_refinement.log",
                cwd=ref_dir,
                env=env,
                use_shell=True,
            )
            ref_exit_code = stages["refinement"]["exit_code"]
            if ref_exit_code == 0:
                ref_pdbs = sorted(ref_dir.glob("*_real_space_refined_000.pdb"))
                if ref_pdbs:
                    refined_pdb = ref_pdbs[0]

        # Validation Gate 2: Primary MICA-PowerFit requires valid genuine Phenix refinement
        ref_val = validate_structure_file(refined_pdb) if refined_pdb else {"valid": False, "reason": "refinement_failed_or_missing"}
        total_wall = round(sum(s.get("wall_seconds", 0.0) for s in stages.values()), 3)
        peak_rss_gib = max((s.get("peak_cpu_rss_gib") or 0.0 for s in stages.values()), default=None)
        infer_log = Path(stages["inference"]["log_path"]).read_text(errors="replace")
        status, warnings = classify_failure(stages["inference"]["exit_code"], infer_log, ref_val)
        failure_reason = None
        if stages["inference"]["exit_code"] == 0 and raw_val.get("valid") and (ref_exit_code != 0 or not ref_val.get("valid")):
            status = "FAILED_REFINEMENT"
            failure_reason = f"phenix_refinement_failed_rc_{ref_exit_code}"
            warnings.append("genuine_phenix_refinement_required_for_primary_benchmark")

        record = {
            **base_record,
            "effective_powerfit_settings": effective_settings,
            "stages": stages,
            "wall_seconds": total_wall,
            "peak_cpu_rss_gib": peak_rss_gib,
            "status": status,
            "failure_reason": failure_reason,
            "warnings": warnings,
            "raw_all_atom_pdb": str(raw_pdb) if raw_pdb else None,
            "refined_pdb": str(refined_pdb) if (refined_pdb and ref_val.get("valid")) else None,
            "output_structure_path": str(refined_pdb) if (refined_pdb and ref_val.get("valid")) else None,
            "output_structure_sha256": sha256_file(refined_pdb) if (refined_pdb and ref_val.get("valid")) else None,
            "output_validation": ref_val,
        }
        self.save_record(pf_target, record)
        return record
