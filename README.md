# MICA Cryo-EM Benchmark (2026)

This benchmark compares ModelAngelo, CryoAtom2, EMProt, EModelX (+AF2) and MICA (+AF3/PowerFit) on 30 experimental cryo-EM targets (150 runs). PowerFit replaces MICA's Phenix domain docking with Professor Jianlin Cheng's approval. The remaining MICA workflow is retained.

**Dataset:** [Zenodo 10.5281/zenodo.25184639](https://doi.org/10.5281/zenodo.25184639)

## Reproduce the reported results (CPU only)

```bash
git clone https://github.com/HazratMaghaz/mica-benchmark-2026.git
cd mica-benchmark-2026
sha256sum -c MANIFEST_SHA256.txt
python3.11 -m venv .venv_analysis
source .venv_analysis/bin/activate
python -m pip install numpy==1.26.4 scipy==1.13.1 matplotlib==3.11.2
python scripts/analyze_results.py --input results/R28_MASTER_150_EVALUATION.tsv --cohort-config config/main_2026.json --output-dir results/reproduced
```

The generated tables and figures are saved in `results/reproduced/`. No GPU, model weights or dataset download is required for this step.

## Run modeling or evaluate deposited structures

Follow [REPRODUCE.md](REPRODUCE.md) for dataset preparation, installation, evaluation and a single-target example before running all 30 targets. A compatible Linux/NVIDIA workstation, upstream tools and weights, licensed Phenix and AF3 access are required for the full benchmark.

## Validation and limitations

A fresh CPU environment reproduced all three archived statistical tables and regenerated all four figures. With existing modeling dependencies, all five methods passed real-input dry-runs and the deposited 23BT ModelAngelo prediction reproduced all eight checked metrics. A fresh full GPU installation and modeling rerun on another workstation have not been tested. Original AF3 outputs and AF3-derived MICA structures are excluded from the deposit; regenerated AF3 inputs may differ.

## Citation and license

Hazrat Maghaz, 2026. Cite the [dataset](https://doi.org/10.5281/zenodo.25184639), this repository and the [original MICA paper](https://doi.org/10.1038/s42004-025-01718-5). Benchmark code: [MIT](LICENSE). External components retain their [upstream terms](THIRD_PARTY_LICENSES.md).
