#!/usr/bin/env python3
"""EModelX method adapter supporting temp_free, native AFDB temp_flex, and shared-AF3 comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseMethodAdapter


class EModelXAdapter(BaseMethodAdapter):
    name = "EModelX"

    def __init__(self, env_cfg: Dict[str, Any], cohort_cfg: Dict[str, Any], variant: str = "temp_free"):
        super().__init__(env_cfg, cohort_cfg)
        self.variant = variant

    def check_inputs(self, target: Dict[str, Any]) -> Tuple[bool, str]:
        ok, reason = super().check_inputs(target)
        if not ok:
            return ok, reason
        if self.variant == "shared_AF3":
            tpl_dir = Path(target.get("emodelx_af3_template_dir", ""))
            if not tpl_dir.is_dir() or not list(tpl_dir.glob("*/ranked_0.pdb")):
                return False, f"missing_af3_templates_for_shared_AF3:{tpl_dir}"
        elif self.variant == "af2_colabfold":
            tpl_dir = Path(target.get("emodelx_af2_template_dir", ""))
            if not tpl_dir.is_dir() or not list(tpl_dir.glob("*/ranked_0.pdb")):
                return False, f"missing_af2_colabfold_templates:{tpl_dir}"
        return True, "ok"

    def build_command(self, target: Dict[str, Any]) -> Tuple[List[str], Path, Dict[str, str]]:
        out_dir = self.output_dir(target)
        repo_dir = Path(self.method_cfg["repo"])
        cmd = [
            self.method_cfg["python"],
            "-u",
            "run.py",
            f"--EM_map={target['map_path']}",
            f"--fasta={target['grouped_fasta']}",
            f"--output_dir={out_dir}",
            "--run_pulchra",
            f"--pulchra_path={self.method_cfg['pulchra_path']}",
            f"--mul_proc_num={self.method_cfg.get('mul_proc_num', 4)}",
        ]
        if self.variant == "temp_free":
            cmd.insert(3, "--protocol=temp_free")
        elif self.variant == "afdb":
            tpl_dir = out_dir / "afdb_templates"
            cmd.extend([
                "--protocol=temp_flex",
                f"--template_dir={tpl_dir}",
                "--download_afdb",
                "--afdb_allow_seq_id",
                "0.6",
            ])
        elif self.variant == "shared_AF3":
            cmd.extend([
                "--protocol=temp_flex",
                f"--template_dir={target['emodelx_af3_template_dir']}",
            ])
        elif self.variant == "af2_colabfold":
            cmd.extend([
                "--protocol=temp_flex",
                f"--template_dir={target['emodelx_af2_template_dir']}",
            ])
        else:
            raise ValueError(f"Unsupported EModelX variant: {self.variant}")

        env = {
            "PATH": f"{Path(self.method_cfg['python']).parent}:/usr/local/bin:/usr/bin:/bin",
        }
        return cmd, repo_dir, env

    def expected_output_structure(self, target: Dict[str, Any]) -> Optional[Path]:
        out_dir = self.output_dir(target)
        pdbs = sorted(out_dir.glob("*_all_atom_model.pdb"))
        return pdbs[0] if pdbs else None
