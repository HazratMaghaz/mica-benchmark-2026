# Step-by-Step Reproducibility Guide (Main-30 Cryo-EM Benchmark)

This guide separates CPU-only statistical reproduction, dataset preparation, evaluation of deposited models, and full modeling. The first three were tested locally as described below. Fresh installation of all GPU dependencies and full modeling on another workstation remain untested.

---

## 1. Clone Repository & Verify Manifest

```bash
git clone https://github.com/HazratMaghaz/mica-benchmark-2026.git
cd mica-benchmark-2026
sha256sum -c MANIFEST_SHA256.txt
```

---

## 2. CPU-Only Statistical & Figure Reproduction

Byte-for-byte reproduction of `results/tables/R28_PER_METHOD_DESCRIPTIVE_STATS.tsv`, `results/tables/R30_PAIRED_COMPARISONS_VERIFIED.tsv`, and `results/tables/R28_STRATIFIED_SUMMARY.tsv` requires **Python 3.11**, **NumPy 1.26.4**, **SciPy 1.13.1**, and **Matplotlib 3.11.2** (newer SciPy versions can change Wilcoxon signed-rank *p*-values):

```bash
python3.11 -m venv .venv_analysis
source .venv_analysis/bin/activate
pip install numpy==1.26.4 scipy==1.13.1 matplotlib==3.11.2

export MICA_BENCHMARK_ROOT="$(pwd)"
python scripts/analyze_results.py \
  --input results/R28_MASTER_150_EVALUATION.tsv \
  --cohort-config config/main_2026.json \
  --output-dir results/reproduced

# Compare reproduced tables against archived results
for t in R28_PER_METHOD_DESCRIPTIVE_STATS.tsv R30_PAIRED_COMPARISONS_VERIFIED.tsv R28_STRATIFIED_SUMMARY.tsv; do
  if cmp -s "results/reproduced/tables/$t" "results/tables/$t"; then
    echo "EXACT MATCH: $t"
  else
    echo "MISMATCH: $t" >&2
    break
  fi
done
```

---

## 3. Zenodo Dataset Download, Verification & Layout Staging

For dataset preparation, leave the analysis environment with `deactivate` if active. Save the repository root with `export MICA_BENCHMARK_ROOT="$(pwd)"` while in the clone. Download the 4-file deposit into a separate directory from Zenodo DOI [10.5281/zenodo.25184639](https://doi.org/10.5281/zenodo.25184639) (`https://zenodo.org/records/25184639`):

```bash
# Run these commands in the directory containing all four downloaded files.
# Verify bundle checksum, extract archive, and verify all 90 experimental input files
sha256sum -c ZENODO_BUNDLE_SHA256.txt
tar -xzf mica_benchmark_2026_main30.tar.gz
export ZENODO_DIR="$(pwd)/zenodo_mica_benchmark_2026"
# Adjust ZENODO_DIR if extraction uses a different directory name.
python3 "${ZENODO_DIR}/retrieve_and_verify.py"

# Stage maps, reference mmCIFs, canonical_chains.fasta, entity-grouped FASTAs, and AF2/AF3 manifests
cd "${MICA_BENCHMARK_ROOT}"
python scripts/prepare_dataset_layout.py --zenodo-dir "${ZENODO_DIR}"
```

---

## 4. Upstream Dependencies, Environments & Weight Verification

### 4.1 Conda Environments & CUDA PowerFit
The Conda definitions in `environments/*.yml` record the original Linux x86-64 environments, including pinned CUDA 12.8 PyTorch wheels. The original workstation had 16 GB GPU VRAM and approximately 64 GB RAM; these are test conditions, not guaranteed minimum requirements. Check driver/toolkit compatibility and available disk space. The `environments/frozen_records/` files are provenance snapshots, not portable installation inputs. The commands below have not been tested as a complete fresh GPU installation.
```bash
export MICA_BENCHMARK_ROOT="$(pwd)"
export CONDA_ROOT="$(conda info --base)"
# Official CUDA wheel index for the pinned +cu128 PyTorch packages.
export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128
for env in mica-gpu model_angelo CryoAtom2 emprot EModelX colabfold; do
  conda env create -f "environments/${env}.yml"
done

# Isolated CUDA PowerFit environment (pyvkfft builds against local CUDA_HOME / nvcc)
conda create -n powerfit-gpu python=3.11 -y
export CUDA_HOME=/usr/local/cuda-12.8  # adjust to your installed toolkit
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
conda run -n powerfit-gpu python -m pip install -r environments/powerfit-gpu-install.txt
conda run -n powerfit-gpu python -m pip install cupy-cuda12x==14.2.0 pyvkfft==2025.1.1
conda run -n powerfit-gpu powerfit --help
```

PowerFit was tested with powerfit-em 7.0.0, CuPy 14.2.0 and pyvkfft 2025.1.1. Record any version changes.

### 4.2 Pinned Upstream Repositories & Patches
Clone each repository into `${MICA_BENCHMARK_ROOT}/02_repositories/` at its exact pinned commit (`environments/*_commit.txt`), apply `environments/*.patch`, and install licensed Phenix `2.2.1-6174` under `${PHENIX_ROOT}`:
- `MICA`: `726d1bb` (apply `environments/mica_batch_size.patch` and `environments/mica_dock_nproc.patch`)
- `model-angelo`: `994945b`
- `CryoAtom`: `0547e10`
- `EMProt`: `9489d52`
- `EModelX`: `53713cf`
- `USalign`: `23f14ff`

The YAML files alone do not install every upstream executable, package or weight. Follow each upstream project's installation instructions at its pinned commit. For example, for MICA:

```bash
mkdir -p 02_repositories
git clone https://github.com/jianlin-cheng/MICA.git 02_repositories/MICA
git -C 02_repositories/MICA checkout --detach "$(cat environments/MICA_commit.txt)"
git -C 02_repositories/MICA apply "$MICA_BENCHMARK_ROOT/environments/mica_batch_size.patch"
git -C 02_repositories/MICA apply "$MICA_BENCHMARK_ROOT/environments/mica_dock_nproc.patch"
```

Install MICA's Merizo and compile its bundled PULCHRA. Build US-align and install the comparator entry points in their named Conda environments. Place model weights at the paths in `config/environments.json`, including the ModelAngelo v1.0 nucleotides bundle. Set `PHENIX_ROOT` to the parent directory containing `phenix-2.2.1-6174/phenix_env.sh`, not the Phenix executable itself. Adapt local paths if your installation differs; keep the scientific settings fixed.

Verify official model weights:
```bash
for wf in environments/CryoAtom2_weights.sha256 environments/EMProt_weights.sha256 environments/MICA_weights.sha256; do
  sed "s|\${MICA_BENCHMARK_ROOT}|${MICA_BENCHMARK_ROOT}|g" "$wf" | sha256sum -c -
done
(cd "${MICA_BENCHMARK_ROOT}/02_repositories/EModelX" && sha256sum -c "${MICA_BENCHMARK_ROOT}/environments/EModelX_weights.sha256")
```

---

## 5. Evaluating a Deposited Baseline Structure (`23BT` ModelAngelo)

Requires `US-align` (`23f14ff`) and licensed `Phenix 2.2.1-6174`:
```bash
export MICA_BENCHMARK_ROOT="$(pwd)"
export CONDA_ROOT="$(conda info --base)"
export PHENIX_ROOT=/path/to/phenix-parent
conda activate mica-gpu

PYTHONPATH=scripts python -c "
from pathlib import Path
from paths import load_config
from evaluation.evaluator import evaluate_prediction

env_cfg = load_config('config/environments.json')
cohort_cfg = load_config('config/main_2026.json')
target = next(t for t in cohort_cfg['targets'] if t['pdb_id'] == '23BT')
pred = Path('${ZENODO_DIR}/predictions/ModelAngelo/23BT_ModelAngelo.cif')
res = evaluate_prediction(env_cfg, target, 'ModelAngelo', pred, Path('07_evaluation/repro_23BT_ModelAngelo'), run_map_cc=True)
print(res['eval_status'], res['summary'])
raise SystemExit(0 if res['eval_status'] == 'SUCCESS' else 1)
"
```
Expected verified metrics for `23BT` ModelAngelo: `tm_score_native_ref_norm=0.99961`, `aligned_ca_length_native=1140`, `ca_match_precision_pct=100.0`, `ca_quality_score=100.0`, `phenix_seq_match_pct=100.0`, `cc_mask=0.7137`.

---

## 6. Five-Method Dry-Run & Execution on `23BT`

Activate the modeling environment. Prepare AF2 templates only if sending sequences to the external MMseqs2 service is acceptable. Submit the job definitions in `manifests/AF3_all_jobs_combined.json` to AlphaFold Server and download the result ZIPs to a dedicated directory. The original AF3 outputs and derived MICA structures are not included in the deposit, so regenerated AF3 predictions need not be identical.

```bash
conda activate mica-gpu
python scripts/run_colabfold_af2.py --approve-external-msa --cohorts main_2026
python scripts/ingest_af3.py --downloads-dir /absolute/path/to/af3_zips
```

Then inspect the real commands:
```bash
python scripts/run_benchmark.py \
  --methods ModelAngelo CryoAtom2 EMProt EModelX_af2_colabfold MICA_PowerFit \
  --targets 23BT --dry-run
```
Require five `DRY_RUN` results with nonempty commands and no `BLOCKED` status. A dry-run does not execute modeling. Start with one target:

```bash
python scripts/persistent_runner.py --methods MICA_PowerFit --targets 23BT
python scripts/run_benchmark.py --methods MICA_PowerFit --targets 23BT --status
python scripts/run_benchmark.py --methods MICA_PowerFit --targets 23BT --evaluate
```

MICA-PowerFit retains Merizo segmentation, sequential density masking, MICA inference, PULCHRA and Phenix real-space refinement. PowerFit uses a 10-degree rotation search, batch size 32 by default, batch size 4 on 9LW1, 27VE and 10WC, and a single batch-size-1 retry for recognized GPU memory errors. The original MICA pathway is available as `MICA` (evaluated on 23BT only in the original benchmark).

After confirming successful modeling and evaluation, omit `--targets` to run the complete cohort:

```bash
python scripts/persistent_runner.py --methods ModelAngelo CryoAtom2 EMProt EModelX_af2_colabfold MICA_PowerFit
python scripts/run_benchmark.py --methods ModelAngelo CryoAtom2 EMProt EModelX_af2_colabfold MICA_PowerFit --evaluate
```

Check all 150 unique expected target-method pairs in `07_evaluation/main_2026/engineering_summary.tsv`, including evaluation status and numerical metrics. Missing predictions may be skipped, so a zero exit code alone does not establish completeness. The quick-start statistics use the frozen master table, not newly generated predictions. Compile new results into the master table schema before analysing them separately; never overwrite archived values.

---

## 7. Automated Smoke & Unit Tests

```bash
python scripts/tests/test_release_smoke.py
python scripts/tests/test_evaluator_synthetic.py
python scripts/tests/test_persistent_runner.py
```

## 8. Validation scope (15 December 2026)

An isolated clone was tested with a fresh Python 3.11.18 CPU environment. All three archived statistical TSVs matched byte-for-byte and four figures were regenerated. The local dataset archive matched the published Zenodo MD5, all 90 experimental-input checks passed, and 30 targets were staged. All six upstream commit IDs and ten listed weight hashes matched. With existing upstream installations, weights and authorized 23BT AF2/AF3 priors, five real-input dry-runs passed and the deposited 23BT ModelAngelo prediction matched eight archived evaluation metrics. Full GPU modeling was not repeated in this initial validation. Fresh installation of the GPU stack on a different workstation is not established by these tests.

A subsequent local end-to-end test on 23BT (15 December 2026) used a fresh clone, existing pinned modeling dependencies and authorized raw AF3 inputs, with no cached modeling outputs. The initial run exposed a missing import in the persistent runner; the same one-line fix used for the successful local run was published in commit `dac3bbae160c3113dd7a101e34e0da6769801b86`. The local run reported all eight domains docked, genuine Phenix refinement, and successful structural evaluation. Six of eight structural metrics matched the archived run exactly; TM-score was 0.99886 versus 0.99912, and CC_mask was 0.81760 versus 0.83310. This is single-target numerical reproducibility, not bitwise identity or a fresh GPU installation test. The frozen 150-run results are unchanged.
