#!/usr/bin/env python3
"""
MICA PowerFit GPU Docking Adapter (Approved by Prof. Jianlin Cheng, R26)

Subclasses MICA's PhenixDockingProcessor to preserve 100% identical:
- Domain ordering (AF3_domains/*.pdb)
- Initial map contour processing & original map coordinate frame
- Sequential density masking (subsequent_map_processing) to prevent duplicate placements
- Domain combination (combine_af3_docked_results), chain IDs, residue numbering, stoichiometry

Replaces ONLY the rigid-body docking step with official `powerfit-em` on CUDA GPU.
Never modifies original MICA repository code or Phenix docking outputs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from paths import get_conda_root, get_project_root

MICA_REPO = Path(os.environ.get("MICA_REPO", str(get_project_root() / "02_repositories" / "MICA")))
POWERFIT_BIN = os.environ.get("POWERFIT_BIN", str(get_conda_root() / "envs" / "powerfit-gpu" / "bin" / "powerfit"))
if (MICA_REPO / "utils").is_dir() and str(MICA_REPO / "utils") not in sys.path:
    sys.path.insert(0, str(MICA_REPO / "utils"))
try:
    from dock_in_map import PhenixDockingProcessor  # noqa: E402
except ImportError as exc:
    raise ImportError(
        f"Upstream MICA repository not found at {MICA_REPO}. Clone MICA (commit 726d1bb) "
        "into ${MICA_BENCHMARK_ROOT}/02_repositories/MICA or set MICA_REPO."
    ) from exc


class PowerFitDockingProcessor(PhenixDockingProcessor):
    """Drop-in GPU PowerFit docking processor preserving MICA masking & coordinate frames."""

    def __init__(
        self,
        AF3_results_path: str,
        log_directory: str | None = None,
        powerfit_bin: str = POWERFIT_BIN,
        angle: float = 10.0,
        gpu_flag: str = "-g",
        quiet: bool = True,
    ):
        self.powerfit_bin = powerfit_bin
        self.angle = angle
        self.gpu_flag = gpu_flag
        super().__init__(
            phenix_command="powerfit-gpu",
            AF3_results_path=AF3_results_path,
            log_directory=log_directory,
            quiet=quiet,
        )

    def test_phenix_environment(self) -> bool:
        """Verify PowerFit binary exists and is executable."""
        if not Path(self.powerfit_bin).is_file():
            self.logger.error(f"PowerFit binary not found: {self.powerfit_bin}")
            return False
        res = subprocess.run([self.powerfit_bin, "--help"], capture_output=True, text=True)
        if res.returncode != 0:
            self.logger.error(f"PowerFit --help failed: {res.stderr}")
            return False
        self.logger.info(f"PowerFit verified at {self.powerfit_bin}")
        return True

    def run_phenix_dock_in_map(
        self,
        density_map: str,
        atomic_model: str,
        resolution: float,
        save_file: str,
        fasta_file: str,
    ) -> bool:
        """Dock a single Merizo domain into the current (sequentially masked) map using PowerFit GPU."""
        model_name = os.path.basename(atomic_model)
        log_file = os.path.join(self.log_directory, f"powerfit_{model_name}_{self.timestamp}.log")
        Path(save_file).parent.mkdir(parents=True, exist_ok=True)

        # Isolate each domain's PowerFit scratch directory
        with tempfile.TemporaryDirectory(prefix="pf_dock_") as tmp_dir:
            cmd = [
                self.powerfit_bin,
                str(density_map),
                str(resolution),
                str(atomic_model),
                "-a",
                str(self.angle),
                "-d",
                tmp_dir,
                "-n",
                "1",
            ]
            if self.gpu_flag:
                cmd.extend(self.gpu_flag.split())

            self.logger.info(f"POWERFIT COMMAND for {model_name}: {' '.join(cmd)}")
            with open(log_file, "w") as lf:
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=False)

            fit_pdb = Path(tmp_dir) / "fit_1.pdb"
            if proc.returncode != 0 or not fit_pdb.is_file() or fit_pdb.stat().st_size == 0:
                self.logger.error(f"PowerFit failed for {model_name} (rc={proc.returncode}, log={log_file})")
                return False

            # Preserve original chain ID & residue numbering while taking PowerFit transformed coords
            shutil.copy2(fit_pdb, save_file)
            # Also preserve PowerFit solutions.out for provenance/diagnostics
            sol = Path(tmp_dir) / "solutions.out"
            if sol.is_file():
                shutil.copy2(sol, os.path.join(self.log_directory, f"powerfit_{model_name}_{self.timestamp}_solutions.out"))
            self.logger.info(f"PowerFit succeeded for {model_name} -> {save_file}")
            return True


def main() -> int:
    parser = argparse.ArgumentParser(description="MICA PowerFit GPU Docking Tool")
    parser.add_argument("-m", "--density_map", required=True)
    parser.add_argument("-c", "--contour_level", type=float, required=True)
    parser.add_argument("-r", "--resolution", type=float, required=True)
    parser.add_argument("-f", "--fasta_file", required=True)
    parser.add_argument("-a", "--AF3_results_path", required=True)
    parser.add_argument("-t", "--dock_type", default="domainwise")
    parser.add_argument("--angle", type=float, default=10.0)
    parser.add_argument("--gpu-device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--powerfit-bin", default=POWERFIT_BIN)
    args = parser.parse_args()

    log_dir = os.path.join(os.path.dirname(args.AF3_results_path), "docking_logs")
    processor = PowerFitDockingProcessor(
        AF3_results_path=args.AF3_results_path,
        log_directory=log_dir,
        powerfit_bin=args.powerfit_bin,
        angle=args.angle,
        gpu_flag=f"-g {args.gpu_device} --batch-size {args.batch_size}",
    )
    results = processor.process_docking(
        density_map=args.density_map,
        contour_level=args.contour_level,
        resolution=args.resolution,
        fasta_file=args.fasta_file,
        dock_type=args.dock_type,
    )
    if len(results.get("successful", [])) >= 1:
        processor.combine_af3_docked_results()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
