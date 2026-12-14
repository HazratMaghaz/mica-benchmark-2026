# Independent 2026 Cryo-EM Protein Structure Modeling Benchmark

Reproducible benchmark comparing five cryo-EM atomic modeling pipelines across 30 newly released 2026 PDB/EMDB complexes (Main-30; 150 primary runs): **ModelAngelo**, **CryoAtom2**, **EMProt**, **EModelX(+AF2)**, and **MICA(+AF3/PowerFit)**.

### Methodological & Licensing Notes
- **MICA vs. MICA-PowerFit:** With Professor Jianlin Cheng's approval, `scripts/dock_in_map_powerfit.py` substitutes GPU-accelerated `powerfit-em 7.0.0` (`--batch-size 32` standard; `--batch-size 4` on `9LW1`, `27VE`, `10WC`; single `--batch-size 1` GPU OOM fallback) for CPU `phenix.dock_in_map` while preserving MICA's Merizo segmentation, sequential density masking, neural inference, PULCHRA reconstruction, and genuine `phenix.real_space_refine`. Original `MICA` remains available via `--methods MICA` (benchmarked on `23BT`).
- **AlphaFold3 outputs:** Excluded per AlphaFold Server Terms of Use; permitted job definitions are in `manifests/AF3_*`. Because AlphaFold Server inference is non-deterministic, regenerating AF3 predictions from FASTA will not reproduce bit-for-bit identical files.

## 1. Requirements and Installation
- Linux with NVIDIA GPU (CUDA 12.x + `nvcc`), Conda, licensed Phenix `2.2.1-6174`, and `US-align` (commit `23f14ff`).
- Install portable Conda environments from `environments/*.yml` (non-portable workstation `pip freeze` provenance snapshots are archived separately in `environments/frozen_records/`):
```bash
for env in mica-gpu model_angelo CryoAtom2 emprot EModelX colabfold; do
  conda env create -f "environments/${env}.yml"
done
# Isolated CUDA PowerFit env (pyvkfft compiles against local CUDA_HOME / nvcc)
conda create -n powerfit-gpu python=3.11 -y
export CUDA_HOME=/usr/local/cuda
conda run -n powerfit-gpu pip install -r environments/powerfit-gpu-install.txt
```
- Clone upstream repositories into `${MICA_BENCHMARK_ROOT}/02_repositories/` at the commits in `environments/*_commit.txt` (`MICA: 726d1bb`, `model-angelo: 994945b`, `CryoAtom: 0547e10`, `EMProt: 9489d52`, `EModelX: 53713cf`, `USalign: 23f14ff`), apply `environments/*.patch`, and verify weights with `environments/*_weights.sha256`.

## 2. Dataset and Prior Setup
The companion Zenodo dataset archive (30 maps, 30 reference mmCIFs, 30 FASTAs, 120 non-AF3 baseline structures) is assigned Zenodo DOI [10.5281/zenodo.25184639](https://doi.org/10.5281/zenodo.25184639) (record: https://zenodo.org/records/25184639). Once downloaded and extracted to `${ZENODO_DIR}`:
```bash
export MICA_BENCHMARK_ROOT="$(pwd)"
export CONDA_ROOT="$(conda info --base)"
export PHENIX_ROOT=/path/to/phenix
conda activate mica-gpu

python3 "${ZENODO_DIR}/retrieve_and_verify.py"
python3 scripts/prepare_dataset_layout.py --zenodo-dir "${ZENODO_DIR}"
```
This maps `<PDB>_canonical.fasta` → `inputs/canonical_chains.fasta`, generates `inputs/<pdb>_grouped.fasta`, and stages `manifests/AF2_unique_monomer_manifest.tsv` and `manifests/AF3_*`. To prepare upstream priors:
```bash
# AF2 monomer templates for EModelX(+AF2) (requires --approve-external-msa for MMseqs2 API)
python3 scripts/run_colabfold_af2.py --approve-external-msa --cohorts main_2026
# After submitting manifests/AF3_all_jobs_combined.json to AlphaFold Server and downloading zips:
python3 scripts/ingest_af3.py --downloads-dir ~/Downloads
```

## 3. Benchmark Execution
Inspect resolved commands (`--dry-run`) or run checkpointed guarded execution:
```bash
python3 scripts/run_benchmark.py --methods ModelAngelo CryoAtom2 EMProt EModelX_af2_colabfold MICA_PowerFit --targets 23BT --dry-run
python3 scripts/persistent_runner.py --methods MICA_PowerFit --targets 23BT
```

## 4. Evaluation and Statistical Analysis
Frozen evaluation (`scripts/evaluation/evaluator.py`) runs `USalign -mm 1 -ter 1 -mol prot`, diagnostic `-mm 0 -ter 1 -split 0 -mol prot`, `phenix.chain_comparison`, and `phenix.map_model_cc --force`. Exact statistical reproduction requires the pinned `mica-gpu` environment (`NumPy 1.26.4`, `SciPy 1.13.1`; newer SciPy versions can produce different Wilcoxon *p*-values):
```bash
python3 scripts/run_benchmark.py --methods MICA_PowerFit --targets 23BT --evaluate
python3 scripts/analyze_results.py --input results/R28_MASTER_150_EVALUATION.tsv --output-dir results/reproduced
python3 scripts/tests/test_release_smoke.py
python3 scripts/tests/test_evaluator_synthetic.py
python3 scripts/tests/test_persistent_runner.py
```

## 5. Output Locations
- `results/R28_MASTER_150_EVALUATION.tsv`, `results/tables/`, `results/figures/`: Frozen 150-row results, verified tables, and `fig1`–`fig4`.
- `06_predictions/`, `07_evaluation/`, `state/`, `logs/` (git-ignored): Runtime outputs and logs.

## 6. Citation and License
Prepared by Hazrat Maghaz for Professor Jianlin Cheng (University of Missouri, 2026). Code is **MIT Licensed** (`LICENSE`); upstream tools and datasets remain under their respective licenses (`THIRD_PARTY_LICENSES.md`).
