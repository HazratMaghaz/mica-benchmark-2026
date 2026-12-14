#!/usr/bin/env python3
"""Map extracted Zenodo Main-30 files into the benchmark directory layout.

Creates per-target directories under ${MICA_BENCHMARK_ROOT}/03_datasets/main_2026/<PDB>/
with:
  - inputs/emd_<num>.map
  - reference/<pdb>.cif
  - inputs/canonical_chains.fasta   (copied from sequences/<PDB>_canonical.fasta)
  - inputs/<pdb>_grouped.fasta      (entity-grouped FASTA required by EModelX and MICA)
Also stages permitted AF2/AF3 job manifests from manifests/ into 03_datasets/main_2026/.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import List, Tuple

from paths import get_project_root


def parse_fasta(path: Path) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    hdr, seq_parts = None, []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if hdr is not None:
                records.append((hdr, "".join(seq_parts)))
            hdr = line[1:].strip()
            seq_parts = []
        else:
            seq_parts.append(line)
    if hdr is not None:
        records.append((hdr, "".join(seq_parts)))
    return records


def build_grouped_fasta(pdb_id: str, canonical_fasta: Path, out_grouped: Path) -> None:
    """Group identical chain sequences into MICA/EModelX entity-grouped FASTA format."""
    groups: "OrderedDict[str, List[str]]" = OrderedDict()
    for hdr, seq in parse_fasta(canonical_fasta):
        chain_id = hdr.split("_")[-1] if "_" in hdr else hdr.split()[0]
        groups.setdefault(seq, []).append(chain_id)
    lines = []
    for idx, (seq, chains) in enumerate(groups.items(), start=1):
        lines.append(f">{pdb_id.upper()}_{idx}|Chains {', '.join(chains)}|Protein")
        lines.append(seq)
    out_grouped.parent.mkdir(parents=True, exist_ok=True)
    out_grouped.write_text("\n".join(lines) + "\n")


def stage_zenodo_layout(zenodo_dir: Path, project_root: Path, copy_maps: bool = True) -> int:
    manifest = zenodo_dir / "main_30_manifest.tsv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing Zenodo manifest: {manifest}")
    rows = list(csv.DictReader(manifest.open(), delimiter="\t"))
    for row in rows:
        pid = row["pdb_id"].upper()
        tdir = project_root / "03_datasets/main_2026" / pid
        canon_dst = tdir / "inputs/canonical_chains.fasta"
        grouped_dst = tdir / f"inputs/{pid.lower()}_grouped.fasta"
        pairs = [
            (zenodo_dir / row["fasta_file"], canon_dst),
            (zenodo_dir / row["reference_file"], tdir / "reference" / Path(row["reference_file"]).name),
        ]
        if copy_maps:
            pairs.append((zenodo_dir / row["map_file"], tdir / "inputs" / Path(row["map_file"]).name))
        for src, dst in pairs:
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(src, dst)
        if canon_dst.is_file():
            build_grouped_fasta(pid, canon_dst, grouped_dst)
            emdb_num = row["emdb_id"].replace("EMD-", "")
            mica_fasta_dst = project_root / "02_repositories/MICA/input" / emdb_num / f"{pid.lower()}.fasta"
            build_grouped_fasta(pid, canon_dst, mica_fasta_dst)

    # Copy permitted AF2/AF3 job manifests into dataset staging directories
    man_src = project_root / "manifests"
    if man_src.is_dir():
        af2_dir = project_root / "03_datasets/main_2026/AF2_colabfold"
        af3_dir = project_root / "03_datasets/main_2026/AF3_submission"
        af2_dir.mkdir(parents=True, exist_ok=True)
        af3_dir.mkdir(parents=True, exist_ok=True)
        for src_name, dst_dir in [
            ("AF2_unique_monomer_manifest.tsv", af2_dir),
            ("AF3_job_manifest.tsv", af3_dir),
            ("AF3_all_jobs_combined.json", af3_dir),
        ]:
            sp = man_src / src_name
            if sp.is_file() and not (dst_dir / src_name).exists():
                shutil.copy2(sp, dst_dir / src_name)

        # Generate unique_fastas/<uid>.fasta from AF2_unique_monomer_manifest.tsv
        af2_man = af2_dir / "AF2_unique_monomer_manifest.tsv"
        if af2_man.is_file():
            uf_dir = af2_dir / "unique_fastas"
            uf_dir.mkdir(parents=True, exist_ok=True)
            with af2_man.open() as f:
                for mrow in csv.DictReader(f, delimiter="\t"):
                    uid = mrow["unique_af2_id"]
                    seq = mrow["sequence"].strip()
                    uf_path = uf_dir / f"{uid}.fasta"
                    if not uf_path.exists():
                        uf_path.write_text(f">{uid}\n{seq}\n")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage Zenodo Main-30 files into benchmark layout.")
    parser.add_argument("--zenodo-dir", required=True, help="Path to extracted Zenodo dataset directory")
    parser.add_argument("--project-root", default=str(get_project_root()), help="Target MICA_BENCHMARK_ROOT")
    parser.add_argument("--skip-maps", action="store_true", help="Skip copying large .map files (for lightweight tests)")
    args = parser.parse_args()
    n = stage_zenodo_layout(Path(args.zenodo_dir), Path(args.project_root), copy_maps=not args.skip_maps)
    print(f"[STAGED] {n}/30 targets mapped (canonical_chains.fasta + grouped FASTA + AF2/AF3 manifests).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
