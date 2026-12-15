# MICA Cryo-EM Benchmark (2026)

An independent benchmark of MICA-PowerFit, ModelAngelo, CryoAtom2, EMProt and EModelX (+AF2) using 30 experimental cryo-EM targets. MICA-PowerFit replaces Phenix domain docking with GPU-accelerated PowerFit while retaining the remaining MICA workflow.

**Dataset:** [Zenodo](https://doi.org/10.5281/zenodo.25184639) | **Original method:** [MICA](https://github.com/jianlin-cheng/MICA)

<details>
<summary><h2>Quick start</h2></summary>

Reproduce the reported tables and figures from the 150 completed runs using Python 3.11. No GPU or dataset download is needed.

```bash
git clone https://github.com/HazratMaghaz/mica-benchmark-2026.git
cd mica-benchmark-2026
sha256sum -c MANIFEST_SHA256.txt
python3.11 -m venv .venv_analysis
source .venv_analysis/bin/activate
python -m pip install numpy==1.26.4 scipy==1.13.1 matplotlib==3.11.2
python scripts/analyze_results.py --input results/R28_MASTER_150_EVALUATION.tsv --cohort-config config/main_2026.json --output-dir results/reproduced
```

</details>

<details>
<summary><h2>Run the benchmark</h2></summary>

Follow [REPRODUCE.md](REPRODUCE.md) for installation, dataset preparation and AlphaFold inputs. Full modeling requires a compatible NVIDIA GPU, upstream model weights and licensed Phenix. After setup, start with one target (23BT):

```bash
conda activate mica-gpu
python scripts/persistent_runner.py --methods MICA_PowerFit --targets 23BT
python scripts/run_benchmark.py --methods MICA_PowerFit --targets 23BT --evaluate
```

The guide also explains how to evaluate deposited predictions and run all five methods.

</details>

## Results

Archived tables and figures are in [results/](results/). Local validation reproduced the statistical tables, evaluated a deposited structure, and completed a fresh 23BT MICA-PowerFit run after a runner import fix. The modeling test reused installed dependencies and authorized AF3 inputs. A fresh GPU installation on another workstation has not been tested. AF3 outputs and derived MICA structures are not redistributed.

## Citation and license

Hazrat Maghaz (2026). Please cite the [dataset](https://doi.org/10.5281/zenodo.25184639) and the [original MICA paper](https://doi.org/10.1038/s42004-025-01718-5). [MIT license](LICENSE) applies to the benchmark code; [upstream terms](THIRD_PARTY_LICENSES.md) apply to external components.
