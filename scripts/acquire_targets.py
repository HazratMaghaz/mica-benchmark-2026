#!/usr/bin/env python3
"""Resumable, checksummed dataset acquisition & D-012 map/reference QC script.

Downloads:
- Cryo-EM primary map from PDBj mirror (https://data.pdbj.org/pub/emdb/structures/EMD-{num}/map/emd_{num}.map.gz)
- Reference mmCIF from RCSB (https://files.rcsb.org/download/{pdb}.cif.gz)
- Official RCSB & EMDB metadata JSONs
Builds canonical_chains.fasta, MICA grouped FASTA, and runs map-grid & contour QC.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import mrcfile
import numpy as np
from Bio.PDB import MMCIFParser


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_resumable(url: str, dest: Path, max_stalled_attempts: int = 10) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    part = dest.with_suffix(dest.suffix + ".part")
    stalled = 0
    last_err = ""
    while stalled < max_stalled_attempts:
        prev_size = part.stat().st_size if part.is_file() else 0
        cmd = [
            "curl",
            "--http1.1",
            "-L",
            "-f",
            "-C",
            "-",
            "--connect-timeout",
            "25",
            "--speed-time",
            "30",
            "--speed-limit",
            "1024",
            "-sS",
            "-o",
            str(part),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        cur_size = part.stat().st_size if part.is_file() else 0
        if res.returncode == 0 and cur_size > 0:
            part.rename(dest)
            return
        if cur_size > prev_size:
            stalled = 0  # Made real byte progress; keep resuming cleanly!
        else:
            stalled += 1
            import time
            time.sleep(min(15, 2 * stalled))
        last_err = res.stderr.strip() or f"rc={res.returncode}"
    raise RuntimeError(f"Download stalled ({max_stalled_attempts} zero-progress attempts) for {url}: {last_err}")


def fetch_json(url: str, dest: Path, retries: int = 5) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return json.loads(dest.read_text())
    # Reuse existing D-012 / cohort_selection caches when available
    cache_root = Path(os.environ.get("MICA_DISCOVERY_CACHE", str(Path(__file__).resolve().parent.parent / "03_datasets/training_metadata/candidate_discovery_2026")))
    if "ebi.ac.uk/emdb/api/entry/" in url:
        emdb_id = url.rstrip("/").split("/")[-1].upper()
        c = cache_root / "d012_audit_cache" / "emdb" / f"{emdb_id}.json"
        if c.is_file() and c.stat().st_size > 0:
            shutil.copy2(c, dest)
            return json.loads(dest.read_text())
    last_exc: Exception = RuntimeError("fetch_json failed")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MICA-Benchmark-Acquire/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dest.write_text(json.dumps(data, indent=2) + "\n")
            return data
        except Exception as exc:
            last_exc = exc
            import time
            time.sleep(2 * attempt)
    raise last_exc


def acquire_target(pdb_id: str, emdb_id: str, out_root: Path) -> Dict[str, Any]:
    pdb = pdb_id.upper()
    pdb_low = pdb.lower()
    emdb = emdb_id.upper()
    emdb_num = emdb.replace("EMD-", "")

    tdir = out_root / pdb
    raw_dir = tdir / "raw"
    in_dir = tdir / "inputs"
    ref_dir = tdir / "reference"
    qc_dir = tdir / "qc"
    for d in (raw_dir, in_dir, ref_dir, qc_dir):
        d.mkdir(parents=True, exist_ok=True)

    map_url = f"https://data.pdbj.org/pub/emdb/structures/EMD-{emdb_num}/map/emd_{emdb_num}.map.gz"
    cif_url = f"https://files.rcsb.org/download/{pdb}.cif.gz"
    map_gz = raw_dir / f"emd_{emdb_num}.map.gz"
    cif_gz = raw_dir / f"{pdb_low}.cif.gz"

    download_resumable(map_url, map_gz)
    download_resumable(cif_url, cif_gz)

    map_file = in_dir / f"emd_{emdb_num}.map"
    if not map_file.is_file():
        with gzip.open(map_gz, "rb") as src, map_file.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    cif_file = ref_dir / f"{pdb_low}.cif"
    if not cif_file.is_file():
        with gzip.open(cif_gz, "rb") as src, cif_file.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    pdb_meta = fetch_json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}", qc_dir / "pdb_metadata.json")
    emdb_meta = fetch_json(f"https://www.ebi.ac.uk/emdb/api/entry/{emdb}", qc_dir / "emdb_metadata.json")

    entity_ids = pdb_meta.get("rcsb_entry_container_identifiers", {}).get("polymer_entity_ids", [])
    entities = []
    for eid in entity_ids:
        e = fetch_json(
            f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/{eid}",
            qc_dir / f"entity_{eid}.json",
        )
        entities.append(e)

    # Write canonical_chains.fasta (per-chain) and grouped_entities.fasta (MICA/EModelX format)
    can_lines: List[str] = []
    grp_lines: List[str] = []
    total_res = 0
    total_chains = 0
    for e in entities:
        eid = e["rcsb_polymer_entity_container_identifiers"]["entity_id"]
        chains = e["rcsb_polymer_entity_container_identifiers"].get("auth_asym_ids") or []
        seq = e["entity_poly"]["pdbx_seq_one_letter_code_can"].replace("\n", "").strip()
        chain_hdr = f"Chain {chains[0]}" if len(chains) == 1 else f"Chains {', '.join(chains)}"
        grp_lines.append(f">{pdb}_{eid}|{chain_hdr}|Protein")
        grp_lines.append(seq)
        for ch in chains:
            can_lines.append(f">{pdb_low}_{ch}")
            can_lines.append(seq)
            total_res += len(seq)
            total_chains += 1

    can_fasta = in_dir / "canonical_chains.fasta"
    grp_fasta = in_dir / f"{pdb_low}_grouped.fasta"
    can_fasta.write_text("\n".join(can_lines) + "\n")
    grp_fasta.write_text("\n".join(grp_lines) + "\n")

    # Map & reference C-alpha QC (including D-012 map occupancy ratio)
    contour = float(emdb_meta["map"]["contour_list"]["contour"][0]["level"])
    resolution = float(
        emdb_meta["structure_determination_list"]["structure_determination"][0]["image_processing"][0][
            "final_reconstruction"
        ]["resolution"]["valueOf_"]
    )
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure(pdb, str(cif_file))
    ca_coords = np.array(
        [r["CA"].coord for m in struct for c in m for r in c if r.id[0] == " " and "CA" in r],
        dtype=np.float64,
    )

    with mrcfile.open(str(map_file), permissive=True) as mrc:
        data = mrc.data.astype(np.float32)
        voxel = np.array([mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z], dtype=np.float64)
        origin = np.array([mrc.header.origin.x, mrc.header.origin.y, mrc.header.origin.z], dtype=np.float64)
        nstart = np.array([mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart], dtype=np.float64)
        # Convert XYZ coordinates to grid indices (x, y, z) -> data[z, y, x]
        idx = np.round((ca_coords - origin) / voxel - nstart).astype(int)
        nz, ny, nx = data.shape
        inside = (
            (idx[:, 0] >= 0) & (idx[:, 0] < nx)
            & (idx[:, 1] >= 0) & (idx[:, 1] < ny)
            & (idx[:, 2] >= 0) & (idx[:, 2] < nz)
        )
        inside_frac = float(np.mean(inside))
        vals = data[idx[inside, 2], idx[inside, 1], idx[inside, 0]]
        above_contour_frac = float(np.mean(vals >= contour)) if len(vals) else 0.0
        above_mask = data >= contour
        n_above_voxels = int(np.sum(above_mask))
        # Estimate fraction of above-contour map voxels within 5 A of any reference CA
        # (fast bounding-box / distance check to detect unmodeled surrounding subunits per D-012)
        zz, yy, xx = np.where(above_mask)
        if len(xx) > 0:
            vox_xyz = np.stack(
                [(xx + nstart[0]) * voxel[0] + origin[0],
                 (yy + nstart[1]) * voxel[1] + origin[1],
                 (zz + nstart[2]) * voxel[2] + origin[2]],
                axis=1,
            )
            # Subsample if huge (>50k voxels) for fast exact-enough occupancy estimate
            if len(vox_xyz) > 50000:
                rng = np.random.default_rng(2026)
                vox_xyz = vox_xyz[rng.choice(len(vox_xyz), 50000, replace=False)]
            from scipy.spatial import cKDTree
            tree = cKDTree(ca_coords)
            dists, _ = tree.query(vox_xyz, k=1)
            map_explained_within_6A = float(np.mean(dists <= 6.0))
        else:
            map_explained_within_6A = 0.0

    qc = {
        "pdb_id": pdb,
        "emdb_id": emdb,
        "emdb_num": emdb_num,
        "resolution": resolution,
        "contour": contour,
        "chains": total_chains,
        "residues": total_res,
        "observed_ca_atom": int(len(ca_coords)),
        "map_shape_zyx": list(data.shape),
        "voxel_size_xyz": [round(float(x), 4) for x in voxel],
        "ca_inside_grid_fraction": round(inside_frac, 4),
        "ca_above_contour_fraction": round(above_contour_frac, 4),
        "n_voxels_above_contour": n_above_voxels,
        "map_density_explained_within_6A": round(map_explained_within_6A, 4),
        "map_path": str(map_file),
        "canonical_fasta": str(can_fasta),
        "grouped_fasta": str(grp_fasta),
        "reference_cif": str(cif_file),
        "checksums": {
            "map_sha256": sha256_file(map_file),
            "cif_sha256": sha256_file(cif_file),
            "canonical_fasta_sha256": sha256_file(can_fasta),
            "grouped_fasta_sha256": sha256_file(grp_fasta),
        },
    }
    (qc_dir / "map_qc.json").write_text(json.dumps(qc, indent=2) + "\n")
    return qc


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire and QC cryo-EM targets via PDBj + RCSB.")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--pairs", nargs="+", required=True, help="PDB:EMDB pairs, e.g. 9Y6N:EMD-72623")
    args = parser.parse_args()
    out_root = Path(args.out_root)
    results = []
    for pair in args.pairs:
        pdb, emdb = pair.split(":")
        print(f"[ACQUIRE] {pdb} / {emdb} ...", flush=True)
        qc = acquire_target(pdb, emdb, out_root)
        print(json.dumps(qc, indent=2), flush=True)
        results.append(qc)
    (out_root / "acquisition_qc_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

