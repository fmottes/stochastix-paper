#!/usr/bin/env python3
"""Generate publication-quality summary plots and tables for exp 02a.

Reads:
  - results/grad_analysis.npz & results/grad_summary.csv
  - results/eval_fits.npz & results/fit_summary.csv & results/fit_summary_seeds.csv
  - results/fits/cfg_*.npz

Writes (to results/):
  - grad_sensitivity.{png,pdf}
  - grad_sensitivity_near.{png,pdf}
  - grad_sensitivity_close.{png,pdf}
  - fit_sensitivity.{png,pdf}
  - fit_sensitivity_avg10.{png,pdf}
  - training_curves.{png,pdf}
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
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
C_GREEN = "#1b7837"
C_PURPLE = "#7b3294"
C_DARK = "#222222"
C_GRAY = "#666666"
SPINE_GRAY = "#444444"

M_TICK_LABELS = ["0", "64", "256", "512", "1k", "2k", "4.5k", "9.5k"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.labelsize": 9.2,
        "axes.titlesize": 9.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_edgecolor(SPINE_GRAY)
        ax.spines[side].set_linewidth(0.75)
    ax.tick_params(which="both", color=SPINE_GRAY, width=0.75, direction="out")
    ax.grid(alpha=0.22, linewidth=0.5)


def _add_panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.02,
        1.03,
        letter,
        transform=ax.transAxes,
        fontsize=10.8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _style_legend(leg) -> None:
    leg.get_frame().set_linewidth(0.55)
    leg.get_frame().set_edgecolor(SPINE_GRAY)


def _select_sweep(df: pd.DataFrame, sweep: str) -> pd.DataFrame:
    if sweep == "tau":
        sub = df[(df["N"] == DEFAULT_N) & (df["M"] == DEFAULT_M) & (df["tau"].isin(TAU_GRID))]
        return sub.sort_values("tau")
    if sweep == "N":
        sub = df[(df["M"] == DEFAULT_M) & (df["tau"] == DEFAULT_TAU) & (df["N"].isin(N_GRID))]
        return sub.sort_values("N")
    if sweep == "N_M0":
        sub = df[(df["M"] == 0) & (df["tau"] == DEFAULT_TAU) & (df["N"].isin(N_GRID))]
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
        ax.axvline(DEFAULT_TAU, color=C_GRAY, linestyle="--", linewidth=0.9, alpha=0.7)
        ax.set_xticks([0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10])
        ax.set_xticklabels(["0.01", "0.05", "0.1", "0.25", "0.5", "1", "2", "5", "10"], fontsize=7.0)
        ax.xaxis.set_minor_formatter(NullFormatter())
    elif sweep_type == "N":
        ax.set_xscale("log", base=2)
        ax.axvline(DEFAULT_N, color=C_GRAY, linestyle="--", linewidth=0.9, alpha=0.7)
        ax.set_xticks(N_GRID)
        ax.set_xticklabels([str(n) for n in N_GRID], fontsize=7.6)
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.axvline(M_GRID.index(DEFAULT_M), color=C_GRAY, linestyle="--", linewidth=0.9, alpha=0.7)
        ax.set_xticks(np.arange(len(M_GRID)))
        ax.set_xticklabels(M_TICK_LABELS, fontsize=7.6)


def plot_grad_sensitivity(df_grad: pd.DataFrame, point_name: str, out_stem: str):
    sub_all = df_grad[df_grad["point"] == point_name]
    has_neg = float(sub_all[["cos_q25", "cos_med", "cos_expected_grad"]].min().min()) < 0.0
    cos_ylim = (-1.08, 1.08) if has_neg else (0.0, 1.08)
    cos_yticks = [-1.0, -0.5, 0.0, 0.5, 1.0] if has_neg else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 4.75), sharex="col", sharey="row")
    letters = [["a", "b", "c"], ["d", "e", "f"]]

    cols = [
        ("tau", "Temperature, $\\tau$"),
        ("N", "Differentiable batch, $N$"),
        ("M", "Baseline batch, $M$"),
    ]

    for c_idx, (col_key, col_title) in enumerate(cols):
        if col_key == "tau":
            sub = _select_sweep(sub_all, col_key)
            x = sub[col_key].to_numpy(dtype=float)

            # Row 0: cosine similarity of full loss gradient g = grad_{log k} W_1 vs exact reference
            ax = axes[0, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, col_key)
            ax.fill_between(x, sub["cos_q25"], sub["cos_q75"], color=C_BLUE, alpha=0.20, lw=0)
            ax.plot(x, sub["cos_med"], "-o", color=C_BLUE, markersize=3.8, lw=1.6, label="Single draw (med/IQR)")
            ax.plot(x, sub["cos_expected_grad"], "--s", color=C_DARK, markersize=3.2, lw=1.2, label="$\\cos(\\mathbb{E}[g],\\, g_{\\mathrm{exact}})$")
            ax.axhline(1.0, color=C_GRAY, ls=":", lw=0.85, alpha=0.7)
            if has_neg:
                ax.axhline(0.0, color=C_DARK, ls="--", lw=0.75, alpha=0.55)
            ax.set_ylim(*cos_ylim)
            ax.set_yticks(cos_yticks)
            ax.set_title(col_title, fontsize=9.8, pad=8)
            _add_panel_letter(ax, letters[0][c_idx])
            ax.set_ylabel("Loss-gradient alignment\n$\\cos(\\nabla W_1,\\, g_{\\mathrm{exact}})$", fontsize=9.0)
            _style_legend(ax.legend(fontsize=7.3, frameon=True, framealpha=0.92, loc="lower left", borderpad=0.32, labelspacing=0.22))

            # Row 1: relative gradient noise (CV)
            ax = axes[1, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, col_key)
            ax.plot(x, sub["grad_cv"], "-o", color=C_BLUE, markersize=3.8, lw=1.6, label="Observed CV")
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(col_title, fontsize=9.0, labelpad=3)
            _add_panel_letter(ax, letters[1][c_idx])
            ax.set_ylabel("Loss-gradient noise (CV)\n$\\mathrm{RMS}(\\mathrm{std}\\,g)/\\|\\bar{g}\\|$", fontsize=9.0)
        elif col_key == "N":
            sub_m4488 = _select_sweep(sub_all, "N")
            sub_m0 = _select_sweep(sub_all, "N_M0")
            x_m4488 = sub_m4488["N"].to_numpy(dtype=float)
            x_m0 = sub_m0["N"].to_numpy(dtype=float)

            # Row 0: cosine similarity
            ax = axes[0, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, "N")
            ax.fill_between(x_m4488, sub_m4488["cos_q25"], sub_m4488["cos_q75"], color=C_GREEN, alpha=0.18, lw=0)
            ax.plot(x_m4488, sub_m4488["cos_med"], "-o", color=C_GREEN, markersize=3.8, lw=1.6, label="$M = 4488$")
            ax.plot(x_m4488, sub_m4488["cos_expected_grad"], "--", color=C_GREEN, lw=1.1, alpha=0.8)
            ax.fill_between(x_m0, sub_m0["cos_q25"], sub_m0["cos_q75"], color=C_PURPLE, alpha=0.18, lw=0)
            ax.plot(x_m0, sub_m0["cos_med"], "-s", color=C_PURPLE, markersize=3.6, lw=1.6, label="$M = 0$")
            ax.plot(x_m0, sub_m0["cos_expected_grad"], "--", color=C_PURPLE, lw=1.1, alpha=0.8)
            ax.axhline(1.0, color=C_GRAY, ls=":", lw=0.85, alpha=0.7)
            if has_neg:
                ax.axhline(0.0, color=C_DARK, ls="--", lw=0.75, alpha=0.55)
            ax.set_ylim(*cos_ylim)
            ax.set_title(col_title, fontsize=9.8, pad=8)
            _add_panel_letter(ax, letters[0][c_idx])
            if has_neg:
                leg = ax.legend(fontsize=7.3, frameon=True, framealpha=0.92, loc="center left", bbox_to_anchor=(0.01, 0.62), borderpad=0.30, labelspacing=0.20)
            else:
                leg = ax.legend(fontsize=7.3, frameon=True, framealpha=0.92, loc="lower right", borderpad=0.30, labelspacing=0.20)
            _style_legend(leg)

            # Row 1: relative gradient noise (CV)
            ax = axes[1, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, "N")
            ax.plot(x_m4488, sub_m4488["grad_cv"], "-o", color=C_GREEN, markersize=3.8, lw=1.6, label="$M = 4488$")
            ax.plot(x_m0, sub_m0["grad_cv"], "-s", color=C_PURPLE, markersize=3.6, lw=1.6, label="$M = 0$")
            ref_idx = np.argmin(np.abs(x_m4488 - DEFAULT_N))
            cv_ref = float(sub_m4488["grad_cv"].iloc[ref_idx])
            ax.plot(x_m4488, cv_ref * np.sqrt(DEFAULT_N / x_m4488), ":", color=C_DARK, lw=1.3, label="$\\propto N^{-1/2}$")
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(col_title, fontsize=9.0, labelpad=3)
            _add_panel_letter(ax, letters[1][c_idx])
            _style_legend(
                ax.legend(
                    fontsize=7.3,
                    frameon=True,
                    framealpha=0.92,
                    loc="upper left" if has_neg else "upper right",
                    borderpad=0.30,
                    labelspacing=0.20,
                )
            )
        else:
            sub512 = _select_sweep(sub_all, "M_N512")
            sub32 = _select_sweep(sub_all, "M_N32")
            x512 = _m_positions(sub512["M"].to_numpy())
            x32 = _m_positions(sub32["M"].to_numpy())

            # Row 0: cosine similarity
            ax = axes[0, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, "M")
            ax.fill_between(x512, sub512["cos_q25"], sub512["cos_q75"], color=C_BLUE, alpha=0.18, lw=0)
            ax.plot(x512, sub512["cos_med"], "-o", color=C_BLUE, markersize=3.8, lw=1.6, label="$N = 512$")
            ax.plot(x512, sub512["cos_expected_grad"], "--", color=C_BLUE, lw=1.1, alpha=0.8)
            ax.fill_between(x32, sub32["cos_q25"], sub32["cos_q75"], color=C_ORANGE, alpha=0.18, lw=0)
            ax.plot(x32, sub32["cos_med"], "-s", color=C_ORANGE, markersize=3.6, lw=1.6, label="$N = 32$")
            ax.plot(x32, sub32["cos_expected_grad"], "--", color=C_ORANGE, lw=1.1, alpha=0.8)
            ax.axhline(1.0, color=C_GRAY, ls=":", lw=0.85, alpha=0.7)
            if has_neg:
                ax.axhline(0.0, color=C_DARK, ls="--", lw=0.75, alpha=0.55)
            ax.set_ylim(*cos_ylim)
            ax.set_title(col_title, fontsize=9.8, pad=8)
            _add_panel_letter(ax, letters[0][c_idx])
            _style_legend(ax.legend(fontsize=7.3, frameon=True, framealpha=0.92, loc="lower right", borderpad=0.30, labelspacing=0.20))

            # Row 1: relative gradient noise (CV)
            ax = axes[1, c_idx]
            _style_ax(ax)
            _setup_col_axis(ax, "M")
            ax.plot(x512, sub512["grad_cv"], "-o", color=C_BLUE, markersize=3.8, lw=1.6, label="$N = 512$")
            ax.plot(x32, sub32["grad_cv"], "-s", color=C_ORANGE, markersize=3.6, lw=1.6, label="$N = 32$")
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(col_title, fontsize=9.0, labelpad=3)
            _add_panel_letter(ax, letters[1][c_idx])
            _style_legend(ax.legend(fontsize=7.3, frameon=True, framealpha=0.92, loc="upper right", borderpad=0.30, labelspacing=0.20))

    fig.subplots_adjust(left=0.098, right=0.988, bottom=0.105, top=0.925, wspace=0.10, hspace=0.22)
    fig.savefig(RESULTS_DIR / f"{out_stem}.png", dpi=240)
    fig.savefig(RESULTS_DIR / f"{out_stem}.pdf")
    plt.close(fig)


def plot_fit_sensitivity(df_sum: pd.DataFrame, df_seeds: pd.DataFrame, floor_w1: float, floor_kl: float, mode: str, out_stem: str):
    sub_sum = df_sum[df_sum["mode"] == mode]
    sub_seeds = df_seeds[df_seeds["mode"] == mode]

    fig, axes = plt.subplots(3, 3, figsize=(9.2, 6.5), sharex="col", sharey="row")
    letters = [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]]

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

            if col_key == "tau":
                df_c = _select_sweep(sub_sum, col_key)
                x = df_c[col_key].to_numpy(dtype=float)

                # Individual seeds
                seed_sub = _select_sweep(sub_seeds, col_key)
                ax.scatter(
                    seed_sub[col_key].to_numpy(dtype=float),
                    seed_sub[metric].to_numpy(dtype=float),
                    color=C_BLUE,
                    s=11,
                    alpha=0.22,
                    linewidths=0,
                    zorder=2,
                )
                ax.fill_between(x, df_c[f"{metric}_q25"], df_c[f"{metric}_q75"], color=C_BLUE, alpha=0.20, lw=0, zorder=3)
                ax.plot(x, df_c[f"{metric}_med"], "-o", color=C_BLUE, markersize=4.0, lw=1.6, zorder=4, label=f"$N = {DEFAULT_N},\\; M = {DEFAULT_M}$")
            elif col_key == "N":
                df_m4488 = _select_sweep(sub_sum, "N")
                df_m0 = _select_sweep(sub_sum, "N_M0")
                x_m4488 = df_m4488["N"].to_numpy(dtype=float)
                x_m0 = df_m0["N"].to_numpy(dtype=float)

                s_m4488 = _select_sweep(sub_seeds, "N")
                s_m0 = _select_sweep(sub_seeds, "N_M0")
                ax.scatter(s_m4488["N"].to_numpy(dtype=float) * (2.0 ** -0.08), s_m4488[metric], color=C_GREEN, s=10, alpha=0.18, linewidths=0, zorder=2)
                ax.scatter(s_m0["N"].to_numpy(dtype=float) * (2.0 ** 0.08), s_m0[metric], color=C_PURPLE, s=10, alpha=0.18, linewidths=0, zorder=2)

                ax.fill_between(x_m4488, df_m4488[f"{metric}_q25"], df_m4488[f"{metric}_q75"], color=C_GREEN, alpha=0.18, lw=0, zorder=3)
                ax.plot(x_m4488, df_m4488[f"{metric}_med"], "-o", color=C_GREEN, markersize=3.8, lw=1.6, zorder=4, label="$M = 4488$")
                ax.fill_between(x_m0, df_m0[f"{metric}_q25"], df_m0[f"{metric}_q75"], color=C_PURPLE, alpha=0.18, lw=0, zorder=3)
                ax.plot(x_m0, df_m0[f"{metric}_med"], "-s", color=C_PURPLE, markersize=3.6, lw=1.6, zorder=4, label="$M = 0$")
            else:
                df_512 = _select_sweep(sub_sum, "M_N512")
                df_32 = _select_sweep(sub_sum, "M_N32")
                x512 = _m_positions(df_512["M"].to_numpy())
                x32 = _m_positions(df_32["M"].to_numpy())

                s512 = _select_sweep(sub_seeds, "M_N512")
                s32 = _select_sweep(sub_seeds, "M_N32")
                ax.scatter(_m_positions(s512["M"].to_numpy()) - 0.08, s512[metric], color=C_BLUE, s=10, alpha=0.18, linewidths=0, zorder=2)
                ax.scatter(_m_positions(s32["M"].to_numpy()) + 0.08, s32[metric], color=C_ORANGE, s=10, alpha=0.18, linewidths=0, zorder=2)

                ax.fill_between(x512, df_512[f"{metric}_q25"], df_512[f"{metric}_q75"], color=C_BLUE, alpha=0.18, lw=0, zorder=3)
                ax.plot(x512, df_512[f"{metric}_med"], "-o", color=C_BLUE, markersize=3.8, lw=1.6, zorder=4, label="$N = 512$")
                ax.fill_between(x32, df_32[f"{metric}_q25"], df_32[f"{metric}_q75"], color=C_ORANGE, alpha=0.18, lw=0, zorder=3)
                ax.plot(x32, df_32[f"{metric}_med"], "-s", color=C_ORANGE, markersize=3.6, lw=1.6, zorder=4, label="$N = 32$")

            if floor_val is not None:
                ax.axhline(floor_val, color=C_DARK, ls=":", lw=1.0, alpha=0.75, label="50k target floor")
            if use_log:
                ax.set_yscale("log")
                ax.yaxis.set_minor_formatter(NullFormatter())
            _add_panel_letter(ax, letters[r_idx][c_idx])
            if r_idx == 0:
                ax.set_title(col_title, fontsize=9.8, pad=8)
                _style_legend(ax.legend(fontsize=7.2, frameon=True, framealpha=0.92, loc="upper right", borderpad=0.30, labelspacing=0.20))
            if r_idx == 2:
                ax.set_xlabel(col_title, fontsize=9.0, labelpad=3)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=9.0)

    fig.subplots_adjust(left=0.088, right=0.988, bottom=0.075, top=0.945, wspace=0.10, hspace=0.20)
    fig.savefig(RESULTS_DIR / f"{out_stem}.png", dpi=240)
    fig.savefig(RESULTS_DIR / f"{out_stem}.pdf")
    plt.close(fig)


def plot_training_curves():
    configs = build_config_list()
    losses_by_id = {}
    for c in configs:
        z = np.load(FITS_DIR / f"cfg_{c['idx']:02d}.npz", allow_pickle=False)
        losses_by_id[c["idx"]] = z["losses"]

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 5.8), sharex=True, sharey=True)
    panels = [
        (axes[0, 0], "a", "tau", "Temperature sweep ($N=512, M=4488$)", "viridis", lambda c: f"$\\tau = {c['tau']:g}$"),
        (axes[0, 1], "b", "N", "Differentiable batch ($M=4488, \\tau=1$)", "plasma", lambda c: f"$N = {c['N']}$"),
        (axes[0, 2], "c", "M_N512", "Baseline sweep at $N=512$ ($\\tau=1$)", "cividis", lambda c: f"$M = {c['M']}$"),
        (axes[1, 1], "d", "N_M0", "Differentiable batch ($M=0, \\tau=1$)", "plasma", lambda c: f"$N = {c['N']}$"),
        (axes[1, 2], "e", "M_N32", "Baseline sweep at $N=32$ ($\\tau=1$)", "cividis", lambda c: f"$M = {c['M']}$"),
    ]
    axes[1, 0].axis("off")

    for ax, letter, sweep_name, title, cmap_name, lbl_fn in panels:
        _style_ax(ax)
        group = [c for c in configs if sweep_name in c["sweeps"]]
        sort_key = {"tau": "tau", "N": "N", "N_M0": "N", "M_N512": "M", "M_N32": "M"}[sweep_name]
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
                lw=2.0 if is_default else 1.3,
                ls="--" if is_default else "-",
                label=lbl_fn(c) + (" *" if is_default else ""),
                alpha=0.95,
            )

        ax.set_yscale("log")
        ax.set_title(title, fontsize=9.4, pad=6)
        _add_panel_letter(ax, letter)
        leg_loc = "lower left" if sweep_name == "N_M0" else "upper right"
        _style_legend(ax.legend(fontsize=6.6, frameon=True, framealpha=0.92, ncol=2, loc=leg_loc, borderpad=0.28, labelspacing=0.18))

    axes[0, 0].tick_params(labelbottom=True)
    axes[0, 0].set_xlabel("Epoch", fontsize=9.2)
    axes[1, 1].set_xlabel("Epoch", fontsize=9.2)
    axes[1, 2].set_xlabel("Epoch", fontsize=9.2)
    axes[0, 0].set_ylabel("Median training $W_1$ loss", fontsize=9.2)
    axes[1, 1].tick_params(labelleft=True)
    axes[1, 1].set_ylabel("Median training $W_1$ loss", fontsize=9.2)

    fig.subplots_adjust(left=0.075, right=0.988, bottom=0.085, top=0.935, wspace=0.14, hspace=0.26)
    fig.savefig(RESULTS_DIR / "training_curves.png", dpi=240)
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
    if "near" in set(df_grad["point"]):
        plot_grad_sensitivity(df_grad, "near", "grad_sensitivity_near")
    if "close" in set(df_grad["point"]):
        plot_grad_sensitivity(df_grad, "close", "grad_sensitivity_close")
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
