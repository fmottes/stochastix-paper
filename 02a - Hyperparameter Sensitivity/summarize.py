#!/usr/bin/env python3
"""Generate publication-quality summary plots and tables for exp 02a.

Reads:
  - results/grad_analysis.npz & results/grad_summary.csv
  - results/eval_fits.npz & results/fit_summary.csv & results/fit_summary_seeds.csv
  - results/fits/cfg_*.npz

Writes (to results/):
  - grad_sensitivity.{png,pdf}
  - grad_sensitivity_near.{png,pdf}
  - fit_sensitivity.{png,pdf}
  - fit_sensitivity_avg10.{png,pdf}
  - training_curves.{png,pdf}
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    DEFAULT_M,
    DEFAULT_N,
    DEFAULT_TAU,
    FITS_DIR,
    M_GRID,
    N_GRID,
    RESULTS_DIR,
    TAU_GRID,
    build_config_list,
)

C_BLUE = "#1f5fa8"
C_ORANGE = "#d95f02"
C_DARK = "#222222"
C_GRAY = "#666666"

M_TICK_LABELS = ["0", "64", "256", "512", "1k", "2k", "4.5k", "9.5k"]


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)


def _select_sweep(df: pd.DataFrame, sweep: str) -> pd.DataFrame:
    if sweep == "tau":
        sub = df[(df["N"] == DEFAULT_N) & (df["M"] == DEFAULT_M) & (df["tau"].isin(TAU_GRID))]
        return sub.sort_values("tau")
    if sweep == "N":
        sub = df[(df["M"] == DEFAULT_M) & (df["tau"] == DEFAULT_TAU) & (df["N"].isin(N_GRID))]
        return sub.sort_values("N")
    if sweep == "M_N512":
        sub = df[(df["N"] == DEFAULT_N) & (df["tau"] == DEFAULT_TAU) & (df["M"].isin(M_GRID))]
        return sub.sort_values("M")
    if sweep == "M_N32":
        sub = df[(df["N"] == 32) & (df["tau"] == DEFAULT_TAU) & (df["M"].isin(M_GRID))]
        return sub.sort_values("M")
    raise ValueError(f"Unknown sweep: {sweep}")


def _m_positions(m_vals: np.ndarray) -> np.ndarray:
    lookup = {m: i for i, m in enumerate(M_GRID)}
    return np.array([lookup[int(m)] for m in m_vals], dtype=float)


def _setup_col_axis(ax, sweep_type: str):
    if sweep_type == "tau":
        ax.set_xscale("log")
        ax.axvline(DEFAULT_TAU, color=C_GRAY, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks([0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10])
        ax.set_xticklabels(["0.01", "0.05", "0.1", "0.25", "0.5", "1", "2", "5", "10"], fontsize=8.0)
    elif sweep_type == "N":
        ax.set_xscale("log", base=2)
        ax.axvline(DEFAULT_N, color=C_GRAY, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks(N_GRID)
        ax.set_xticklabels([str(n) for n in N_GRID], fontsize=8.5)
    else:
        ax.axvline(M_GRID.index(DEFAULT_M), color=C_GRAY, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks(np.arange(len(M_GRID)))
        ax.set_xticklabels(M_TICK_LABELS, fontsize=8.5)


def plot_grad_sensitivity(df_grad: pd.DataFrame, point_name: str, out_stem: str):
    sub_all = df_grad[df_grad["point"] == point_name]
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.5), sharex="col", sharey="row")

    cols = [
        ("tau", "Temperature, $\\tau$"),
        ("N", "Differentiable batch, $N$"),
        ("M", "Baseline batch, $M$"),
    ]

    for c_idx, (col_key, col_title) in enumerate(cols):
        if col_key in ("tau", "N"):
            sub = _select_sweep(sub_all, col_key)
            x = sub[col_key].to_numpy(dtype=float)

            # Row 0: cosine similarity
            ax = axes[0, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, col_key)
            ax.fill_between(x, sub["cos_q25"], sub["cos_q75"], color=C_BLUE, alpha=0.2)
            ax.plot(x, sub["cos_med"], "-o", color=C_BLUE, markersize=4.5, lw=1.8, label="Single draw (med/IQR)")
            ax.plot(x, sub["cos_expected_grad"], "--s", color=C_DARK, markersize=3.8, lw=1.3, label="$\\cos(\\mathbb{E}[g], g_{\\mathrm{ref}})$")
            ax.axhline(1.0, color=C_GRAY, ls=":", lw=0.9, alpha=0.7)
            ax.axhline(0.0, color=C_GRAY, ls=":", lw=0.7, alpha=0.5)
            ax.set_ylim(-0.2, 1.08)
            ax.set_title(col_title, fontsize=12, pad=8)
            if c_idx == 0:
                ax.set_ylabel("Cosine similarity\n$\\cos(g, g_{\\mathrm{ref}})$", fontsize=10.5)
                ax.legend(fontsize=8.5, frameon=False, loc="lower left")

            # Row 1: magnitude ratio
            ax = axes[1, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, col_key)
            ax.fill_between(x, sub["mag_ratio_q25"], sub["mag_ratio_q75"], color=C_BLUE, alpha=0.2)
            ax.plot(x, sub["mag_ratio_med"], "-o", color=C_BLUE, markersize=4.5, lw=1.8, label="Raw $\\|g\\|/\\|g_{\\mathrm{ref}}\\|$")
            if col_key == "N":
                ax.plot(
                    x,
                    sub["rescaled_mag_med"],
                    "--^",
                    color=C_DARK,
                    markersize=4.0,
                    lw=1.3,
                    label="Rescaled $\\frac{N+M}{N}\\|g\\|/\\|g_{\\mathrm{ref}}\\|$",
                )
                ax.axhline(1.0, color=C_GRAY, ls=":", lw=0.9, alpha=0.7)
                ax.legend(fontsize=8.2, frameon=False, loc="lower right")
            ax.set_yscale("log")
            if c_idx == 0:
                ax.set_ylabel("Magnitude ratio\n$\\|g\\| / \\|g_{\\mathrm{ref}}\\|$", fontsize=10.5)

            # Row 2: gradient CV
            ax = axes[2, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, col_key)
            ax.plot(x, sub["grad_cv"], "-o", color=C_BLUE, markersize=4.5, lw=1.8, label="Observed CV")
            if col_key == "N":
                ref_idx = np.argmin(np.abs(x - DEFAULT_N))
                cv_ref = float(sub["grad_cv"].iloc[ref_idx])
                ax.plot(x, cv_ref * np.sqrt(DEFAULT_N / x), ":", color=C_DARK, lw=1.4, label="$\\propto N^{-1/2}$")
                ax.legend(fontsize=8.5, frameon=False, loc="upper right")
            ax.set_yscale("log")
            ax.set_xlabel(col_title, fontsize=10.5)
            if c_idx == 0:
                ax.set_ylabel("Gradient dispersion\n$\\mathrm{RMS}(\\mathrm{std}\\,g)/\\|\\bar{g}\\|$", fontsize=10.5)
        else:
            sub512 = _select_sweep(sub_all, "M_N512")
            sub32 = _select_sweep(sub_all, "M_N32")
            x512 = _m_positions(sub512["M"].to_numpy())
            x32 = _m_positions(sub32["M"].to_numpy())

            # Row 0: cosine similarity
            ax = axes[0, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, "M")
            ax.fill_between(x512, sub512["cos_q25"], sub512["cos_q75"], color=C_BLUE, alpha=0.18)
            ax.plot(x512, sub512["cos_med"], "-o", color=C_BLUE, markersize=4.5, lw=1.8, label="$N = 512$ (single draw)")
            ax.plot(x512, sub512["cos_expected_grad"], "--", color=C_BLUE, lw=1.2, alpha=0.8)
            ax.fill_between(x32, sub32["cos_q25"], sub32["cos_q75"], color=C_ORANGE, alpha=0.18)
            ax.plot(x32, sub32["cos_med"], "-s", color=C_ORANGE, markersize=4.2, lw=1.8, label="$N = 32$ (single draw)")
            ax.plot(x32, sub32["cos_expected_grad"], "--", color=C_ORANGE, lw=1.2, alpha=0.8)
            ax.axhline(1.0, color=C_GRAY, ls=":", lw=0.9, alpha=0.7)
            ax.axhline(0.0, color=C_GRAY, ls=":", lw=0.7, alpha=0.5)
            ax.set_ylim(-0.2, 1.08)
            ax.set_title(col_title, fontsize=12, pad=8)
            ax.legend(fontsize=8.5, frameon=False, loc="lower right")

            # Row 1: magnitude ratio (raw + shrinkage-corrected)
            ax = axes[1, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, "M")
            ax.fill_between(x512, sub512["mag_ratio_q25"], sub512["mag_ratio_q75"], color=C_BLUE, alpha=0.18)
            ax.plot(x512, sub512["mag_ratio_med"], "-o", color=C_BLUE, markersize=4.5, lw=1.8, label="$N=512$ raw")
            ax.plot(x512, sub512["rescaled_mag_med"], "--o", color=C_BLUE, markersize=3.5, lw=1.2, alpha=0.75, mfc="none", label="$N=512$ rescaled")
            ax.fill_between(x32, sub32["mag_ratio_q25"], sub32["mag_ratio_q75"], color=C_ORANGE, alpha=0.18)
            ax.plot(x32, sub32["mag_ratio_med"], "-s", color=C_ORANGE, markersize=4.2, lw=1.8, label="$N=32$ raw")
            ax.plot(x32, sub32["rescaled_mag_med"], "--s", color=C_ORANGE, markersize=3.5, lw=1.2, alpha=0.75, mfc="none", label="$N=32$ rescaled")
            ax.set_yscale("log")
            ax.legend(fontsize=7.8, frameon=False, loc="lower left", ncol=2)

            # Row 2: gradient CV
            ax = axes[2, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, "M")
            ax.plot(x512, sub512["grad_cv"], "-o", color=C_BLUE, markersize=4.5, lw=1.8, label="$N = 512$")
            ax.plot(x32, sub32["grad_cv"], "-s", color=C_ORANGE, markersize=4.2, lw=1.8, label="$N = 32$")
            ax.set_yscale("log")
            ax.set_xlabel(col_title, fontsize=10.5)
            ax.legend(fontsize=8.5, frameon=False, loc="upper right")

    subtitle = "initial point (seed 42)" if point_name == "init" else "near-optimum point"
    fig.suptitle(f"Part A: Fixed-parameter gradient quality at {subtitle} (Net 2)", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(RESULTS_DIR / f"{out_stem}.png", dpi=300)
    fig.savefig(RESULTS_DIR / f"{out_stem}.pdf")
    plt.close(fig)


def plot_fit_sensitivity(df_sum: pd.DataFrame, df_seeds: pd.DataFrame, floor_w1: float, floor_kl: float, mode: str, out_stem: str):
    sub_sum = df_sum[df_sum["mode"] == mode]
    sub_seeds = df_seeds[df_seeds["mode"] == mode]

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.5), sharex="col", sharey="row")

    cols = [
        ("tau", "Temperature, $\\tau$"),
        ("N", "Differentiable batch, $N$"),
        ("M", "Baseline batch, $M$"),
    ]
    rows = [
        ("eval_w1_target", "Evaluated $W_1$ distance", floor_w1, True),
        ("eval_kl_target", "Evaluated KL divergence", floor_kl, True),
        ("mean_log10_param_err", "Mean $|\\log_{10}(\\hat{k}/k^*)|$", None, False),
    ]

    for c_idx, (col_key, col_title) in enumerate(cols):
        for r_idx, (metric, ylabel, floor_val, use_log) in enumerate(rows):
            ax = axes[r_idx, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, col_key)

            if col_key in ("tau", "N"):
                df_c = _select_sweep(sub_sum, col_key)
                x = df_c[col_key].to_numpy(dtype=float)

                # Individual seeds
                seed_sub = _select_sweep(sub_seeds, col_key)
                ax.scatter(
                    seed_sub[col_key].to_numpy(dtype=float),
                    seed_sub[metric].to_numpy(dtype=float),
                    color=C_BLUE,
                    s=14,
                    alpha=0.22,
                    linewidths=0,
                    zorder=2,
                )
                ax.fill_between(x, df_c[f"{metric}_q25"], df_c[f"{metric}_q75"], color=C_BLUE, alpha=0.2, zorder=3)
                ax.plot(x, df_c[f"{metric}_med"], "-o", color=C_BLUE, markersize=4.8, lw=1.8, zorder=4, label="Median (IQR)")
            else:
                df_512 = _select_sweep(sub_sum, "M_N512")
                df_32 = _select_sweep(sub_sum, "M_N32")
                x512 = _m_positions(df_512["M"].to_numpy())
                x32 = _m_positions(df_32["M"].to_numpy())

                s512 = _select_sweep(sub_seeds, "M_N512")
                s32 = _select_sweep(sub_seeds, "M_N32")
                ax.scatter(_m_positions(s512["M"].to_numpy()) - 0.08, s512[metric], color=C_BLUE, s=12, alpha=0.18, linewidths=0, zorder=2)
                ax.scatter(_m_positions(s32["M"].to_numpy()) + 0.08, s32[metric], color=C_ORANGE, s=12, alpha=0.18, linewidths=0, zorder=2)

                ax.fill_between(x512, df_512[f"{metric}_q25"], df_512[f"{metric}_q75"], color=C_BLUE, alpha=0.18, zorder=3)
                ax.plot(x512, df_512[f"{metric}_med"], "-o", color=C_BLUE, markersize=4.6, lw=1.8, zorder=4, label="$N = 512$")
                ax.fill_between(x32, df_32[f"{metric}_q25"], df_32[f"{metric}_q75"], color=C_ORANGE, alpha=0.18, zorder=3)
                ax.plot(x32, df_32[f"{metric}_med"], "-s", color=C_ORANGE, markersize=4.3, lw=1.8, zorder=4, label="$N = 32$")

            if floor_val is not None:
                ax.axhline(floor_val, color=C_DARK, ls=":", lw=1.1, alpha=0.75, label="50k target floor")
            if use_log:
                ax.set_yscale("log")
            if r_idx == 0:
                ax.set_title(col_title, fontsize=12, pad=8)
                if c_idx in (0, 2):
                    ax.legend(fontsize=8.2, frameon=False, loc="upper left" if c_idx == 0 else "upper right")
            if r_idx == 2:
                ax.set_xlabel(col_title, fontsize=10.5)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=10.5)

    mode_label = "final-epoch rates" if mode == "final" else "last-10-epoch geometric-mean rates"
    fig.suptitle(f"Part B: Optimization fit quality after 100 epochs ({mode_label}, 10 seeds, Net 2)", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(RESULTS_DIR / f"{out_stem}.png", dpi=300)
    fig.savefig(RESULTS_DIR / f"{out_stem}.pdf")
    plt.close(fig)


def plot_training_curves():
    configs = build_config_list()
    cfg_by_id = {c["idx"]: c for c in configs}
    losses_by_id = {}
    for c in configs:
        z = np.load(FITS_DIR / f"cfg_{c['idx']:02d}.npz", allow_pickle=False)
        losses_by_id[c["idx"]] = z["losses"]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), sharex=True, sharey=True)
    panels = [
        (axes[0, 0], "tau", "Temperature sweep ($N=512, M=4488$)", "viridis", lambda c: f"$\\tau = {c['tau']:g}$"),
        (axes[0, 1], "N", "Differentiable batch sweep ($M=4488, \\tau=1$)", "plasma", lambda c: f"$N = {c['N']}$"),
        (axes[1, 0], "M_N512", "Baseline sweep at $N=512$ ($\\tau=1$)", "cividis", lambda c: f"$M = {c['M']}$"),
        (axes[1, 1], "M_N32", "Baseline sweep at $N=32$ ($\\tau=1$)", "cividis", lambda c: f"$M = {c['M']}$"),
    ]

    for ax, sweep_name, title, cmap_name, lbl_fn in panels:
        _style_ax(ax)
        group = [c for c in configs if sweep_name in c["sweeps"]]
        sort_key = {"tau": "tau", "N": "N", "M_N512": "M", "M_N32": "M"}[sweep_name]
        group.sort(key=lambda c: c[sort_key])
        cmap = plt.get_cmap(cmap_name)
        colors = [cmap(v) for v in np.linspace(0.12, 0.88, len(group))]

        for c, col in zip(group, colors):
            is_default = (c["N"] == DEFAULT_N and c["M"] == DEFAULT_M and c["tau"] == DEFAULT_TAU)
            med_curve = np.median(losses_by_id[c["idx"]], axis=0)
            epochs = np.arange(1, len(med_curve) + 1)
            ax.plot(
                epochs,
                med_curve,
                color="black" if is_default else col,
                lw=2.3 if is_default else 1.5,
                ls="--" if is_default else "-",
                label=lbl_fn(c) + (" *" if is_default else ""),
                alpha=0.95,
            )

        ax.set_yscale("log")
        ax.set_title(title, fontsize=11.5)
        ax.legend(fontsize=7.8, frameon=False, ncol=2, loc="upper right")

    axes[1, 0].set_xlabel("Epoch", fontsize=10.5)
    axes[1, 1].set_xlabel("Epoch", fontsize=10.5)
    axes[0, 0].set_ylabel("Median training $W_1$ loss", fontsize=10.5)
    axes[1, 0].set_ylabel("Median training $W_1$ loss", fontsize=10.5)

    fig.suptitle("Training convergence across hyperparameter sweeps (median over 10 seeds, Net 2)", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(RESULTS_DIR / "training_curves.png", dpi=300)
    fig.savefig(RESULTS_DIR / "training_curves.pdf")
    plt.close(fig)


def main():
    df_grad = pd.read_csv(RESULTS_DIR / "grad_summary.csv")
    df_sum = pd.read_csv(RESULTS_DIR / "fit_summary.csv")
    df_seeds = pd.read_csv(RESULTS_DIR / "fit_summary_seeds.csv")
    eval_npz = np.load(RESULTS_DIR / "eval_fits.npz", allow_pickle=False)
    floor_w1 = float(eval_npz["floor_w1"])
    floor_kl = float(eval_npz["floor_kl"])

    plot_grad_sensitivity(df_grad, "init", "grad_sensitivity")
    plot_grad_sensitivity(df_grad, "near", "grad_sensitivity_near")
    plot_fit_sensitivity(df_sum, df_seeds, floor_w1, floor_kl, "final", "fit_sensitivity")
    plot_fit_sensitivity(df_sum, df_seeds, floor_w1, floor_kl, "avg10", "fit_sensitivity_avg10")
    plot_training_curves()

    print("=== Part A Summary (init point) ===")
    cols_a = ["N", "M", "tau", "cos_med", "cos_expected_grad", "mag_ratio_med", "rescaled_mag_med", "grad_cv"]
    print(df_grad[df_grad["point"] == "init"][cols_a].to_string(index=False))

    print("\n=== Part B Summary (final-epoch rates) ===")
    cols_b = ["N", "M", "tau", "eval_w1_target_med", "eval_kl_target_med", "mean_log10_param_err_med", "max_train_overflow", "wall_time_s_med"]
    print(df_sum[df_sum["mode"] == "final"][cols_b].to_string(index=False))


if __name__ == "__main__":
    main()
