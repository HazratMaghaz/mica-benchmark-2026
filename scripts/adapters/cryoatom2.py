#!/usr/bin/env python3
"""CryoAtom2 method adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseMethodAdapter


class CryoAtom2Adapter(BaseMethodAdapter):
    name = "CryoAtom2"
    variant = "default"

    def build_command(self, target: Dict[str, Any]) -> Tuple[List[str], Path, Dict[str, str]]:
        out_dir = self.output_dir(target)
        cmd = [
            self.method_cfg["bin"],
            "build",
            "-v",
            target["map_path"],
            "-ps",
            target["canonical_fasta"],
            "-o",
            str(out_dir),
        ]
        env = {
            "TORCH_HOME": self.method_cfg["torch_home"],
            "PATH": f"{Path(self.method_cfg['bin']).parent}:/usr/local/bin:/usr/bin:/bin",
        }
        return cmd, self.project_root, env

    def expected_output_structure(self, target: Dict[str, Any]) -> Optional[Path]:
        out_dir = self.output_dir(target)
        primary = out_dir / f"{out_dir.name}.cif"
        if primary.is_file():
            return primary
        cifs = [p for p in sorted(out_dir.glob("*.cif")) if not p.name.endswith("_raw.cif")]
        return cifs[0] if cifs else primary
