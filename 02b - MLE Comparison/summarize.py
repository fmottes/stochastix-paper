#!/usr/bin/env python3
"""Generate the standalone 2x2 SI comparison figure for exp 02b (ST-GS W1 vs. Analytic MLE).

Reads:
  - results/mle_results_best.csv

Writes (to results/):
  - mle_comparison.{png,pdf}

Uses the unified Figure 3 visual style: Deep Teal (#1B7F79) for Analytic MLE, vermillion
(#E34234) for ST-GS W1, ST-GS W1 dots in foreground, and clean median/IQR error summaries.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

OPT_RED = "#E34234"
MLE_TEAL = "#1B7F79"
SPINE_GRAY = "#444444"


def _style_spines(ax) -> None:
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_GRAY)
        sp.set_linewidth(0.75)
    ax.tick_params(which="both", color=SPINE_GRAY, width=0.75)


def make_standalone_si_figure(df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13.0,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 11.2), facecolor="white")

    # --- Panel (a): Identifiable rate k_tx ---
    ax = axes[0, 0]
    t_tx = df["True_k_tx"].values
    s_tx = df["Stx_k_tx"].values
    m_tx = df["MLE_box_k_tx"].values
    lims = (1.0, 100.0)
    ax.plot(lims, lims, "k--", alpha=0.45, lw=1.2, zorder=0)
    ax.scatter(
        t_tx,
        m_tx,
        marker="D",
        facecolors="none",
        edgecolors=MLE_TEAL,
        linewidths=1.65,
        s=62,
        alpha=0.92,
        zorder=3,
        label=f"Analytic MLE ($r$ = {np.corrcoef(t_tx, m_tx)[0, 1]:.3f})",
    )
    ax.scatter(
        t_tx,
        s_tx,
        c=OPT_RED,
        edgecolor="k",
        linewidths=0.9,
        s=64,
        alpha=0.92,
        zorder=4,
        label=f"ST-GS $W_1$ ($r$ = {np.corrcoef(t_tx, s_tx)[0, 1]:.3f})",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"True $k_{tx}$ ($\mathrm{min}^{-1}$)")
    ax.set_ylabel(r"Estimated $k_{tx}$ ($\mathrm{min}^{-1}$)")
    ax.set_title(r"(a) Identifiable rate: $k_{tx}$")
    ax.grid(alpha=0.20)
    _style_spines(ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", fontsize=10.0, framealpha=0.94, edgecolor=SPINE_GRAY)

    # --- Panel (b): Identifiable ratio k_on / k_mdeg ---
    ax = axes[0, 1]
    t_rat = df["True_k_on"].values / df["True_k_mdeg"].values
    s_rat = df["Stx_k_on"].values / df["Stx_k_mdeg"].values
    m_rat = df["MLE_box_k_on"].values / df["MLE_box_k_mdeg"].values
    no10 = df["idx"].values != 10
    lims = (0.15, 22.0)
    ax.plot(lims, lims, "k--", alpha=0.45, lw=1.2, zorder=0)
    ax.scatter(
        t_rat,
        m_rat,
        marker="D",
        facecolors="none",
        edgecolors=MLE_TEAL,
        linewidths=1.65,
        s=62,
        alpha=0.92,
        zorder=3,
        label=f"Analytic MLE ($r$ = {np.corrcoef(t_rat, m_rat)[0, 1]:.3f})",
    )
    ax.scatter(
        t_rat,
        s_rat,
        c=OPT_RED,
        edgecolor="k",
        linewidths=0.9,
        s=64,
        alpha=0.92,
        zorder=4,
        label=f"ST-GS $W_1$ ($r$ = {np.corrcoef(t_rat[no10], s_rat[no10])[0, 1]:.3f}, excl. #10)",
    )
    ax.annotate(
        "Set #10\n(finite-T transient)",
        xy=(t_rat[10], s_rat[10]),
        xytext=(3.2, 11.5),
        ha="left",
        va="center",
        fontsize=9.8,
        color=OPT_RED,
        arrowprops=dict(arrowstyle="->", color=OPT_RED, lw=1.2, shrinkA=2, shrinkB=6),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"True $k_{on} / k_{mdeg}$")
    ax.set_ylabel(r"Estimated $k_{on} / k_{mdeg}$")
    ax.set_title(r"(b) Identifiable ratio: $k_{on} / k_{mdeg}$")
    ax.grid(alpha=0.20)
    _style_spines(ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower right", fontsize=10.0, framealpha=0.94, edgecolor=SPINE_GRAY)

    # --- Panel (c): Collinear degeneracy ridge ---
    ax = axes[1, 0]
    rx_s = df["Stx_k_on"].values / df["True_k_on"].values
    ry_s = df["Stx_k_mdeg"].values / df["True_k_mdeg"].values
    rx_m = df["MLE_box_k_on"].values / df["True_k_on"].values
    ry_m = df["MLE_box_k_mdeg"].values / df["True_k_mdeg"].values
    lims = (3.5e-2, 2e1)
    ax.axhline(1.0, color="0.7", ls=":", lw=1.0, zorder=0)
    ax.axvline(1.0, color="0.7", ls=":", lw=1.0, zorder=0)
    ax.scatter(
        rx_m,
        ry_m,
        marker="D",
        facecolors="none",
        edgecolors=MLE_TEAL,
        linewidths=1.65,
        s=62,
        alpha=0.92,
        zorder=3,
        label="Analytic MLE ([0.2, 5]×)",
    )
    ax.scatter(
        rx_s,
        ry_s,
        c=OPT_RED,
        edgecolor="k",
        linewidths=0.9,
        s=64,
        alpha=0.92,
        zorder=4,
        label=r"ST-GS $W_1$",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Est. / True $k_{on}$")
    ax.set_ylabel(r"Est. / True $k_{mdeg}$")
    ax.set_title(r"(c) Collinear ridge: both follow $k_{on} \propto k_{mdeg}$")
    ax.grid(alpha=0.20)
    _style_spines(ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", fontsize=10.0, framealpha=0.94, edgecolor=SPINE_GRAY)

    # --- Panel (d): Relative error stripplot + median & IQR ---
    ax = axes[1, 1]
    labels_x = [r"$k_{tx}$", r"$k_{on}/k_{mdeg}$", r"$k_{on}$", r"$k_{mdeg}$"]
    stx_errs = [
        np.abs(df["Stx_k_tx"] / df["True_k_tx"] - 1.0) * 100.0,
        np.abs((df["Stx_k_on"] / df["Stx_k_mdeg"]) / (df["True_k_on"] / df["True_k_mdeg"]) - 1.0) * 100.0,
        np.abs(df["Stx_k_on"] / df["True_k_on"] - 1.0) * 100.0,
        np.abs(df["Stx_k_mdeg"] / df["True_k_mdeg"] - 1.0) * 100.0,
    ]
    mle_errs = [
        np.abs(df["MLE_box_k_tx"] / df["True_k_tx"] - 1.0) * 100.0,
        np.abs((df["MLE_box_k_on"] / df["MLE_box_k_mdeg"]) / (df["True_k_on"] / df["True_k_mdeg"]) - 1.0) * 100.0,
        np.abs(df["MLE_box_k_on"] / df["True_k_on"] - 1.0) * 100.0,
        np.abs(df["MLE_box_k_mdeg"] / df["True_k_mdeg"] - 1.0) * 100.0,
    ]

    x = np.arange(len(labels_x), dtype=float)
    dx = 0.16
    rng = np.random.default_rng(7)
    for i in range(len(labels_x)):
        jit_s = rng.uniform(-0.055, 0.055, size=len(stx_errs[i]))
        jit_m = rng.uniform(-0.055, 0.055, size=len(mle_errs[i]))

        ax.scatter(x[i] - dx + jit_s, stx_errs[i], color=OPT_RED, s=22, alpha=0.38, edgecolors="none", zorder=2)
        ax.scatter(
            x[i] + dx + jit_m,
            mle_errs[i],
            facecolors="none",
            edgecolors=MLE_TEAL,
            linewidths=1.1,
            s=24,
            alpha=0.58,
            zorder=2,
        )

        q25_s, med_s, q75_s = np.percentile(stx_errs[i], [25, 50, 75])
        q25_m, med_m, q75_m = np.percentile(mle_errs[i], [25, 50, 75])

        ax.errorbar(
            x[i] - dx,
            med_s,
            yerr=[[med_s - q25_s], [q75_s - med_s]],
            fmt="o",
            color="#a50f15",
            markerfacecolor=OPT_RED,
            markeredgecolor="k",
            markeredgewidth=1.0,
            ecolor="#a50f15",
            elinewidth=2.3,
            capsize=4.5,
            markersize=8.2,
            zorder=5,
            label=r"ST-GS $W_1$ (median & IQR)" if i == 0 else None,
        )
        ax.errorbar(
            x[i] + dx,
            med_m,
            yerr=[[med_m - q25_m], [q75_m - med_m]],
            fmt="D",
            color=MLE_TEAL,
            markerfacecolor="white",
            markeredgecolor=MLE_TEAL,
            markeredgewidth=1.9,
            ecolor=MLE_TEAL,
            elinewidth=2.3,
            capsize=4.5,
            markersize=7.0,
            zorder=5,
            label="Analytic MLE (median & IQR)" if i == 0 else None,
        )

    ax.set_yscale("log")
    ax.set_ylim(0.35, 3000)
    ax.set_xlim(-0.55, 3.55)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, fontsize=13.0)
    ax.set_ylabel("Relative error |Est. / True − 1| (%)")
    ax.set_title("(d) Relative error across 25 networks ($N = 5000$)")
    ax.grid(axis="y", alpha=0.22)
    _style_spines(ax)
    ax.legend(loc="upper left", fontsize=10.0, framealpha=0.94, edgecolor=SPINE_GRAY)

    d_nll = float(np.median((df["LL_MLE_box"].values - df["LL_Stx"].values) / 5000.0))
    ax.text(
        0.97,
        0.96,
        f"Median $\\Delta$NLL (MLE vs. ST-GS $W_1$):\n{d_nll:.4f} nats / cell",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.6,
        bbox=dict(facecolor="white", edgecolor=SPINE_GRAY, alpha=0.94, boxstyle="round,pad=0.3"),
    )

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS_DIR / f"mle_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {RESULTS_DIR / 'mle_comparison.{png,pdf}'}")


def main() -> None:
    df = pd.read_csv(RESULTS_DIR / "mle_results_best.csv")
    make_standalone_si_figure(df)


if __name__ == "__main__":
    main()
