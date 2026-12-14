#!/usr/bin/env python3
"""Reproduce Main-30 benchmark statistics and all four publication figures.

Preserves the exact R28 bootstrap RNG sequence (NumPy default_rng(2026) over
config/main_2026.json target order) for descriptive CIs, the exact R30 paired
Wilcoxon signed-rank (zero_method='wilcox', method='auto', correction=False) and
Cohen's dz (ddof=1) calculations, and all four publication figure procedures
(fig1_method_distributions, fig2_resolution_and_size_trends,
fig3_oligomer_stratification, fig4_runtime_and_memory).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from paths import get_project_root, load_config

METHODS = [
    ("ModelAngelo", "ModelAngelo"),
    ("CryoAtom2", "CryoAtom2"),
    ("EMProt", "EMProt"),
    ("EModelX_af2_colabfold", "EModelX(+AF2)"),
    ("MICA_PowerFit", "MICA(+AF3/PowerFit)"),
]

CORE_METRICS = [
    ("tm_score_native_ref_norm", "TM-score (native, ref-norm)"),
    ("ca_match_precision_pct", "Cα Match Precision (%)"),
    ("ca_quality_score", "Cα Quality Score"),
    ("aligned_ca_length_native", "Aligned Cα Length"),
    ("aligned_seq_id_native", "Aligned Seq Identity"),
    ("phenix_seq_match_pct", "Sequence Match (%)"),
    ("unique_ref_recall_pct", "Unique Ref Recall (%)"),
    ("cc_mask", "Map-Model CC_mask"),
    ("wall_seconds", "Wall Time (s)"),
    ("peak_cpu_rss_gib", "Peak CPU RSS (GiB)"),
]


def flt(v: Any) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except Exception:
        return float("nan")


def bootstrap_ci(vals: np.ndarray, rng: np.random.Generator, stat_fn=np.mean, n_boot: int = 10000) -> Tuple[float, float]:
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = stat_fn(vals[idx], axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i] if math.isfinite(pvals[i]) else 1.0)
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        if not math.isfinite(p):
            adj[idx] = float("nan")
            continue
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def write_tsv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def compute_all_tables(master_tsv: Path, cfg_json: Path, out_dir: Path, seed: int = 2026) -> Dict[str, Any]:
    with master_tsv.open() as f:
        master_rows = list(csv.DictReader(f, delimiter="\t"))
    if len(master_rows) != 150:
        raise ValueError(f"Expected 150 rows in {master_tsv}, found {len(master_rows)}")

    cfg = load_config(cfg_json)
    expected_targets = [t["pdb_id"] for t in cfg["targets"]]
    by_method: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m, _ in METHODS}
    for r in master_rows:
        by_method[r["method"]][r["pdb_id"]] = r

    # 1. Per-method descriptive stats (exact R28 RNG sequence: seed=2026, config target order, 10 metrics)
    rng_desc = np.random.default_rng(seed)
    desc_rows: List[Dict[str, Any]] = []
    for m_key, m_disp in METHODS:
        for col, _ in CORE_METRICS:
            vals = np.array([flt(by_method[m_key][p][col]) for p in expected_targets], dtype=float)
            valid = vals[np.isfinite(vals)]
            ci_lo, ci_hi = bootstrap_ci(valid, rng_desc, np.mean)
            med_lo, med_hi = bootstrap_ci(valid, rng_desc, np.median)
            desc_rows.append({
                "method": m_key,
                "method_display": m_disp,
                "metric": col,
                "n": len(valid),
                "mean": round(float(np.mean(valid)), 4),
                "sd": round(float(np.std(valid, ddof=1)), 4),
                "ci95_mean_lo": round(ci_lo, 4),
                "ci95_mean_hi": round(ci_hi, 4),
                "median": round(float(np.median(valid)), 4),
                "iqr": round(float(np.percentile(valid, 75) - np.percentile(valid, 25)), 4),
                "ci95_med_lo": round(med_lo, 4),
                "ci95_med_hi": round(med_hi, 4),
                "min": round(float(np.min(valid)), 4),
                "max": round(float(np.max(valid)), 4),
            })
    write_tsv(out_dir / "tables/R28_PER_METHOD_DESCRIPTIVE_STATS.tsv", desc_rows)

    # 2. Paired comparisons (exact R30 RNG sequence: fresh default_rng(2026), sorted pdbs, 8 core metrics)
    rng_pair = np.random.default_rng(seed)
    pdbs_sorted = sorted(by_method["MICA_PowerFit"].keys())
    paired_rows: List[Dict[str, Any]] = []
    baselines = [m for m, _ in METHODS if m != "MICA_PowerFit"]
    for col, _ in CORE_METRICS[:8]:
        raw_ps, tmp = [], []
        for b in baselines:
            x = np.array([float(by_method["MICA_PowerFit"][p][col]) for p in pdbs_sorted])
            y = np.array([float(by_method[b][p][col]) for p in pdbs_sorted])
            d = x - y
            n_zero = int(np.sum(np.abs(d) <= 1e-12))
            ci_lo, ci_hi = bootstrap_ci(d, rng_pair, np.mean)
            if n_zero < len(d):
                w_stat, p_val = stats.wilcoxon(
                    d, zero_method="wilcox", alternative="two-sided", method="auto", correction=False
                )
                nz = np.abs(d[np.abs(d) > 1e-12])
                has_ties = len(np.unique(nz)) < len(nz)
                w_method = "exact" if (n_zero == 0 and not has_ties and len(d) <= 50) else "approx"
            else:
                w_stat, p_val, w_method = 0.0, 1.0, "degenerate_all_zero"
            sd_d = float(np.std(d, ddof=1))
            dz = float(np.mean(d) / sd_d) if sd_d > 0 else 0.0
            raw_ps.append(float(p_val))
            tmp.append({
                "metric": col,
                "method_a": "MICA_PowerFit",
                "method_b": b,
                "n_pairs": len(d),
                "n_zero_diffs_dropped": n_zero,
                "wilcoxon_method": w_method,
                "mean_diff": round(float(np.mean(d)), 6),
                "sd_diff": round(sd_d, 6),
                "median_diff": round(float(np.median(d)), 6),
                "ci95_diff_lo": round(ci_lo, 4),
                "ci95_diff_hi": round(ci_hi, 4),
                "cohens_dz": round(dz, 4),
                "wins_a": int(np.sum(d > 1e-9)),
                "ties": n_zero,
                "losses_a": int(np.sum(d < -1e-9)),
                "wilcoxon_stat": round(float(w_stat), 2),
                "wilcoxon_p_raw": f"{p_val:.4e}",
            })
        for row, pa in zip(tmp, holm_bonferroni(raw_ps)):
            row["wilcoxon_p_holm"] = f"{pa:.4e}"
            row["significant_0_05"] = "YES" if pa < 0.05 else "NO"
            paired_rows.append(row)
    write_tsv(out_dir / "tables/R30_PAIRED_COMPARISONS_VERIFIED.tsv", paired_rows)

    # 3. Stratified summaries (oligomer_type & resolution_tier)
    strat_rows: List[Dict[str, Any]] = []
    for strat_col in ("oligomer_type", "resolution_tier"):
        for g in sorted(set(r[strat_col] for r in master_rows)):
            for m_key, _ in METHODS:
                sub = [r for r in master_rows if r["method"] == m_key and r[strat_col] == g]
                tm = np.array([flt(r["tm_score_native_ref_norm"]) for r in sub])
                caq = np.array([flt(r["ca_quality_score"]) for r in sub])
                seq = np.array([flt(r["phenix_seq_match_pct"]) for r in sub])
                ccm = np.array([flt(r["cc_mask"]) for r in sub])
                strat_rows.append({
                    "stratum_type": strat_col,
                    "stratum": g,
                    "method": m_key,
                    "n": len(sub),
                    "tm_mean": round(float(np.mean(tm)), 4),
                    "tm_median": round(float(np.median(tm)), 4),
                    "ca_qual_mean": round(float(np.mean(caq)), 2),
                    "seq_match_mean": round(float(np.mean(seq)), 2),
                    "cc_mask_mean": round(float(np.mean(ccm)), 4),
                })
    write_tsv(out_dir / "tables/R28_STRATIFIED_SUMMARY.tsv", strat_rows)
    return {
        "master_rows": master_rows,
        "by_method": by_method,
        "expected_targets": expected_targets,
        "desc": desc_rows,
        "paired": paired_rows,
        "strat": strat_rows,
    }


def generate_all_figures(data: Dict[str, Any], out_dir: Path, seed: int = 2026) -> List[Path]:
    """Generate all four publication figures (300 DPI PNG + PDF)."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng_fig = np.random.default_rng(seed)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    palette = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#DD8452"]
    m_keys = [m for m, _ in METHODS]
    m_labels = [d for _, d in METHODS]
    by_method = data["by_method"]
    expected_targets = data["expected_targets"]
    master_rows = data["master_rows"]
    written: List[Path] = []

    # Fig 1: Six Core Structural Metrics
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (col, title) in zip(axes.flat, CORE_METRICS[:6]):
        series = [[flt(by_method[m][p][col]) for p in expected_targets] for m in m_keys]
        bp = ax.boxplot(series, patch_artist=True, widths=0.55, showfliers=False)
        for patch, color in zip(bp["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        for i, vals in enumerate(series, 1):
            xj = i + rng_fig.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(xj, vals, s=12, color="black", alpha=0.55, zorder=3)
        ax.set_title(title)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(m_labels, rotation=22, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("MICA 2026 Main-30 Benchmark (n=30 targets, 150 runs): Six Core Structural Metrics", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig1_method_distributions.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        written.append(p)
    plt.close(fig)

    # Fig 2: TM-score vs Resolution & Protein Size
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for (m_key, m_disp), colr in zip(METHODS, palette):
        res_v = [flt(by_method[m_key][p]["resolution"]) for p in expected_targets]
        size_v = [flt(by_method[m_key][p]["n_ref_ca"]) for p in expected_targets]
        tm_v = [flt(by_method[m_key][p]["tm_score_native_ref_norm"]) for p in expected_targets]
        ax1.scatter(res_v, tm_v, label=m_disp, color=colr, alpha=0.75, s=26)
        ax2.scatter(size_v, tm_v, label=m_disp, color=colr, alpha=0.75, s=26)
    ax1.set_xlabel("Map Resolution (Å)")
    ax1.set_ylabel("TM-score (native, ref-norm)")
    ax1.set_title("Accuracy vs Map Resolution")
    ax1.grid(alpha=0.3)
    ax2.set_xlabel("Reference Protein Size (Cα count)")
    ax2.set_ylabel("TM-score (native, ref-norm)")
    ax2.set_title("Accuracy vs Protein Size")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig2_resolution_and_size_trends.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        written.append(p)
    plt.close(fig)

    # Fig 3: Oligomer Stratification
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    oligs = ["monomer", "homomer", "heteromer"]
    x = np.arange(len(oligs))
    w = 0.15
    for idx, ((m_key, m_disp), colr) in enumerate(zip(METHODS, palette)):
        tm_means = [float(np.mean([flt(r["tm_score_native_ref_norm"]) for r in master_rows if r["method"] == m_key and r["oligomer_type"] == o])) for o in oligs]
        cc_means = [float(np.mean([flt(r["cc_mask"]) for r in master_rows if r["method"] == m_key and r["oligomer_type"] == o])) for o in oligs]
        ax1.bar(x + (idx - 2) * w, tm_means, width=w, label=m_disp, color=colr, alpha=0.85)
        ax2.bar(x + (idx - 2) * w, cc_means, width=w, label=m_disp, color=colr, alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels([o.capitalize() for o in oligs])
    ax1.set_ylabel("Mean TM-score")
    ax1.set_title("TM-score by Oligomer Composition")
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis="y", alpha=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([o.capitalize() for o in oligs])
    ax2.set_ylabel("Mean CC_mask")
    ax2.set_title("Map-Model CC_mask by Oligomer Composition")
    ax2.set_ylim(0, 1.0)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig3_oligomer_stratification.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        written.append(p)
    plt.close(fig)

    # Fig 4: Runtime & Peak CPU RSS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    rt_data = [[flt(by_method[m][p]["wall_seconds"]) for p in expected_targets] for m in m_keys]
    ram_data = [[flt(by_method[m][p]["peak_cpu_rss_gib"]) for p in expected_targets] for m in m_keys]
    bp1 = ax1.boxplot(rt_data, patch_artist=True, widths=0.55)
    bp2 = ax2.boxplot(ram_data, patch_artist=True, widths=0.55)
    for bpx in (bp1, bp2):
        for patch, color in zip(bpx["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
    ax1.set_yscale("log")
    ax1.set_ylabel("Wall Time (s, log scale)")
    ax1.set_title("Per-Target Runtime (Excl. AF2/AF3 Generation)")
    ax1.set_xticks(range(1, 6))
    ax1.set_xticklabels(m_labels, rotation=20, ha="right", fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    ax2.set_ylabel("Peak CPU RSS (GiB)")
    ax2.set_title("Per-Target Peak Host RAM")
    ax2.set_xticks(range(1, 6))
    ax2.set_xticklabels(m_labels, rotation=20, ha="right", fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"fig4_runtime_and_memory.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        written.append(p)
    plt.close(fig)
    return written


def main() -> int:
    root = get_project_root()
    parser = argparse.ArgumentParser(description="Reproduce Main-30 benchmark statistics and all 4 publication figures.")
    parser.add_argument("--input", default=str(root / "results/R28_MASTER_150_EVALUATION.tsv"))
    parser.add_argument("--cohort-config", default=str(root / "config/main_2026.json"))
    parser.add_argument("--output-dir", default=str(root / "results/reproduced"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    data = compute_all_tables(Path(args.input), Path(args.cohort_config), out_dir, seed=args.seed)
    if not args.no_figures:
        figs = generate_all_figures(data, out_dir, seed=args.seed)
        print(f"[FIGURES] Generated {len(figs)} figure files (fig1..fig4 PNG+PDF) in {out_dir / 'figures'}")

    print("Paired TM_native comparisons (MICA_PowerFit - Baseline):")
    for r in data["paired"]:
        if r["metric"] == "tm_score_native_ref_norm":
            print(
                f"  vs {r['method_b']:22s} diff={r['mean_diff']:+.4f} "
                f"CI=[{r['ci95_diff_lo']:+.4f}, {r['ci95_diff_hi']:+.4f}] "
                f"dz={r['cohens_dz']:+.4f} p_holm={r['wilcoxon_p_holm']} ({r['wilcoxon_method']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
