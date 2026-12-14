#!/usr/bin/env python3
"""EMProt method adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseMethodAdapter


class EMProtAdapter(BaseMethodAdapter):
    name = "EMProt"
    variant = "default"

    def build_command(self, target: Dict[str, Any]) -> Tuple[List[str], Path, Dict[str, str]]:
        out_dir = self.output_dir(target)
        cmd = [
            self.method_cfg["bin"],
            "build",
            "--map",
            target["map_path"],
            "--seq",
            target["canonical_fasta"],
            "--resolution",
            str(target["resolution"]),
            "--output",
            str(out_dir),
            "--device",
            "0",
            "--nt",
            str(self.method_cfg.get("threads", 4)),
            "--keep_temp_files",
        ]
        env = {
            "PATH": f"{Path(self.method_cfg['bin']).parent}:/usr/local/bin:/usr/bin:/bin",
        }
        return cmd, self.project_root, env

    def expected_output_structure(self, target: Dict[str, Any]) -> Optional[Path]:
        out_dir = self.output_dir(target)
        return out_dir / "output.cif"
