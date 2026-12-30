#!/usr/bin/env python3
"""Generate all publication-quality Figure 6 and SI plots for Experiment 05 (smFISH DATA).

Reads the unified N = 2..6 (250-epoch cosine LR, 10 seeds/model) outputs in `../results/`:
  - `model_comparison.csv` (selects median seed per N: N=4 -> seed 3, N=2 -> seed 7)
  - `n4_states/seed_{med4}/results.pkl`
  - `n2_states/seed_{med2}/results.pkl`

Usage:
    python generate_figures.py                         # CPU (~3s): writes 4 vector PDFs into this directory
    python generate_figures.py --diagnostics-dir DIR   # also writes the 7 median-seed N=4 diagnostic PNGs into DIR
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP05_DIR = HERE.parent
REPO_ROOT = EXP05_DIR.parent
RESULTS_DIR = EXP05_DIR / "results"
DATA_DIR = REPO_ROOT / "data" / "data_Li_Neuert_2019" / "STL1_04M_nuclear"

SPINE_GRAY = "#444444"
CRIMSON = "#DC143C"
TEAL = "#1B7F79"
BLUE = "#1f5fa8"
REP_COLORS = ["#1f77b4", "#2ca02c", "#9467bd"]


def kde_triangular_np(samples: np.ndarray, n_grid: int = 13, vmin: float = 0.0, vmax: float = 12.0):
    """Exact integer-grid triangular KDE (bw=1), matching stochastix.analysis.kde_triangular."""
    grid = np.linspace(vmin, vmax, n_grid)
    x = np.asarray(samples, dtype=np.float64)
    diff = np.abs(x[:, None] - grid[None, :])
    weights = np.maximum(0.0, 1.0 - diff)
    pdf = weights.sum(axis=0)
    total = pdf.sum()
    if total > 0:
        pdf = pdf / total
    return grid, pdf


def _style_axes(ax, lw: float = 0.9) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_edgecolor(SPINE_GRAY)
        ax.spines[side].set_linewidth(lw)
    ax.tick_params(which="both", color=SPINE_GRAY, width=lw, direction="out")


def load_replicate_data() -> dict[int, pd.DataFrame]:
    rep_files = [
        "Result_Exp2_rep1_RNA_TMR_nuclear.csv",
        "Result_Exp2_rep2_RNA_TMR_nuclear.csv",
        "Result_Exp2_rep3_RNA_TMR_nuclear.csv",
    ]
    out = {}
    for idx, fname in enumerate(rep_files, start=1):
        df = pd.read_csv(DATA_DIR / fname)
        df = df.loc[:, ~df.columns.str.contains("NaN", na=False)]
        df.columns = [int(c.replace("min", "")) for c in df.columns]
        out[idx] = df
    return out


def load_unified_results():
    df_comp = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    med_seed = {int(r["n_states"]): int(r["median_seed"]) for _, r in df_comp.iterrows()}
    with open(RESULTS_DIR / f"n4_states/seed_{med_seed[4]}/results.pkl", "rb") as f:
        res_4s = pickle.load(f)
    with open(RESULTS_DIR / f"n2_states/seed_{med_seed[2]}/results.pkl", "rb") as f:
        res_2s = pickle.load(f)
    return df_comp, med_seed, res_4s, res_2s


def _place_nonoverlapping_log_labels(final_vals: dict[str, float], min_log_gap: float = 0.115) -> dict[str, float]:
    """Compute cleanly separated log10 y-positions for right-side rate labels."""
    items = sorted(final_vals.items(), key=lambda kv: kv[1])
    ys = np.log10([v for _, v in items])
    # Greedy upward + downward relaxation to enforce minimum separation in log10 units
    for _ in range(40):
        for i in range(len(ys) - 1):
            gap = ys[i + 1] - ys[i]
            if gap < min_log_gap:
                shift = 0.5 * (min_log_gap - gap)
                ys[i] -= shift
                ys[i + 1] += shift
    return {k: float(10.0**y) for (k, _), y in zip(items, ys)}


def render_all_pdfs(df_comp: pd.DataFrame, res_4s: dict, res_2s: dict) -> None:
    rep_data = load_replicate_data()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.labelsize": 20,
            "axes.titlesize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 13,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # 1. Fig. 6b: KL divergence vs number of promoter states (median & IQR, 10 seeds)
    ns = df_comp["n_states"].to_numpy()
    kl_med = df_comp["kl_median"].to_numpy()
    yerr = np.vstack([kl_med - df_comp["kl_q25"].to_numpy(), df_comp["kl_q75"].to_numpy() - kl_med])
    idx_4 = int(np.where(ns == 4)[0][0])

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.errorbar(
        ns, kl_med, yerr=yerr, fmt="-o", color=BLUE, ecolor=BLUE,
        markersize=7.5, markeredgecolor="k", markeredgewidth=0.9,
        lw=2.2, elinewidth=1.6, capsize=4.0, zorder=3, label="Median & IQR (10 seeds)",
    )
    ax.scatter(
        [ns[idx_4]], [kl_med[idx_4]], marker="s", s=240,
        facecolors="none", edgecolors=CRIMSON, linewidths=2.2, zorder=5,
    )
    ax.set_xticks(ns)
    ax.set_xticklabels([str(int(n)) for n in ns])
    ax.set_xlim(1.6, 6.4)
    ax.set_ylim(0.0, 0.355)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel("Number of promoter states")
    ax.set_ylabel("KL Divergence")
    ax.grid(True, alpha=0.22)
    _style_axes(ax)
    leg = ax.legend(loc="upper right", frameon=True, edgecolor=SPINE_GRAY, framealpha=0.94, fontsize=12)
    leg.get_frame().set_linewidth(0.8)
    plt.tight_layout()
    fig.savefig(HERE / "fig_promoter_states_kl.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Training loss curve (median-seed 4-state, 250 epochs)
    history = res_4s["history"]
    iters = np.arange(len(history["kl_loss"]))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(iters, history["kl_loss"], c=CRIMSON, lw=2.0)
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("KL Divergence")
    ax.grid(True, alpha=0.22)
    _style_axes(ax)
    plt.tight_layout()
    fig.savefig(HERE / "fig_loss.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Fig. 6c: 4-state parameter convergence (median-seed, 250 epochs)
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    final_vals = {}
    line_colors = {}
    for rname, vals in history["rates"].items():
        (ln,) = ax.plot(iters, vals, lw=2.0, label=rname)
        final_vals[rname] = float(vals[-1])
        line_colors[rname] = ln.get_color()

    label_y = _place_nonoverlapping_log_labels(final_vals, min_log_gap=0.115)
    for rname, fval in final_vals.items():
        disp = "k_mdeg" if rname == "k_deg" else rname
        ly = label_y[rname]
        ax.plot([iters[-1] + 2, iters[-1] + 12], [fval, ly], color=line_colors[rname], lw=0.9, alpha=0.7, clip_on=False)
        ax.text(iters[-1] + 15, ly, disp, fontsize=14, color=line_colors[rname], va="center", ha="left", clip_on=False)

    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Rate (1/min)")
    ax.set_yscale("log")
    ax.set_xlim(-5, len(iters) + 2)
    ax.set_ylim(2.2e-2, 1.0)
    ax.grid(True, alpha=0.22)
    _style_axes(ax)
    plt.tight_layout()
    fig.savefig(HERE / "fig_params.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Fig. 6d: 6 time-point distributions (2-state vs 4-state median seeds)
    selected_times = [4, 6, 8, 10, 15, 20]
    fig, axes = plt.subplots(1, len(selected_times), figsize=(3.5 * len(selected_times), 4.2), sharey=True)
    fit_4s = res_4s["fitted_distributions"]
    fit_2s = res_2s["fitted_distributions"]

    for i, t in enumerate(selected_times):
        ax = axes[i]
        for r_idx in (1, 2, 3):
            rc = rep_data[r_idx][t].dropna().values
            grid, pdf = kde_triangular_np(rc)
            m = pdf > 1e-4
            ax.plot(
                grid[m], pdf[m], "o:", color=REP_COLORS[r_idx - 1],
                markersize=7.5, alpha=0.45, label=f"Replicate {r_idx}" if i == 0 else None,
            )

        all_c = np.concatenate([rep_data[r_idx][t].dropna().values for r_idx in (1, 2, 3)])
        grid, avg_pdf = kde_triangular_np(all_c)
        m = avg_pdf > 1e-4
        ax.plot(
            grid[m], avg_pdf[m], "^-", color="k",
            markersize=7.5, lw=1.1, alpha=0.82, label="Observed (avg)" if i == 0 else None,
        )

        _, pdf_2s = kde_triangular_np(fit_2s[float(t)])
        m2 = pdf_2s > 1e-4
        ax.plot(
            grid[m2], pdf_2s[m2], "D-", color=TEAL,
            markersize=6.5, markerfacecolor="none", markeredgewidth=1.4, lw=1.5, alpha=0.92,
            label="2-state fit" if i == 0 else None,
        )

        _, pdf_4s = kde_triangular_np(fit_4s[float(t)])
        m4 = pdf_4s > 1e-4
        ax.plot(
            grid[m4], pdf_4s[m4], "s--", color=CRIMSON,
            markersize=6.8, lw=1.4, alpha=0.95, label="4-state fit" if i == 0 else None,
        )

        ax.set_xlabel("RNA count")
        ax.set_title(f"t = {t} min")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 2.2)
        ax.set_xlim(-1, 13)
        ax.grid(True, alpha=0.28, axis="y")
        _style_axes(ax)

    axes[0].set_ylabel("Probability density")
    leg = axes[0].legend(loc="upper right", frameon=True, edgecolor=SPINE_GRAY, framealpha=0.94, fontsize=10)
    leg.get_frame().set_linewidth(0.75)
    plt.tight_layout()
    fig.savefig(HERE / "fig_distributions.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Generated publication PDFs in {HERE}")


def render_n4_diagnostics(res_4s: dict, out_dir: Path) -> None:
    """Regenerate the 7 standard per-run diagnostic PNGs for the median-seed 4-state model."""
    sys.path.insert(0, str(EXP05_DIR))
    import fit_nstate_promoter_KL_tri as fit_mod

    out_dir.mkdir(parents=True, exist_ok=True)
    history = res_4s["history"]
    fitted_distributions = res_4s["fitted_distributions"]
    init_distributions = res_4s["init_distributions"]
    target_data = res_4s["target_data"]
    tps = target_data["time_points"]
    fmc = res_4s["config"].get("filter_min_count", None)

    fit_mod.plot_training_traces(history, out_dir)
    fit_mod.plot_distributions(
        fitted_distributions, target_data, tps, out_dir,
        init_distributions=init_distributions, log_scale=True, filter_min_count=fmc, bw_multiplier=1.0,
    )
    fit_mod.plot_distributions(
        fitted_distributions, target_data, tps, out_dir,
        init_distributions=init_distributions, log_scale=False, filter_min_count=fmc, bw_multiplier=1.0,
    )
    fit_mod.plot_parameter_convergence(history, out_dir, log_scale=True)
    fit_mod.plot_parameter_convergence(history, out_dir, log_scale=False)
    fit_mod.plot_distributions_with_replicates(
        fitted_distributions, DATA_DIR, tps, out_dir, log_scale=True, bw_multiplier=1.0,
    )
    fit_mod.plot_distributions_with_replicates(
        fitted_distributions, DATA_DIR, tps, out_dir, log_scale=False, bw_multiplier=1.0,
    )
    print(f"Generated 7 median-seed N=4 diagnostic PNGs in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Exp 05 publication & SI figures.")
    parser.add_argument(
        "--diagnostics-dir",
        type=Path,
        default=None,
        help="Optional output directory for the 7 median-seed N=4 diagnostic PNGs.",
    )
    args = parser.parse_args()

    df_comp, med_seed, res_4s, res_2s = load_unified_results()
    print(f"Loaded unified Exp 05 results (median seeds: N=4 -> seed {med_seed[4]}, N=2 -> seed {med_seed[2]})")
    render_all_pdfs(df_comp, res_4s, res_2s)
    if args.diagnostics_dir is not None:
        render_n4_diagnostics(res_4s, args.diagnostics_dir)


if __name__ == "__main__":
    main()
