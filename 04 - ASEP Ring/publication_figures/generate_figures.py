#!/usr/bin/env python3
"""Generate all publication-quality Figure 5 and diagnostic PDFs for Experiment 04 (ASEP Ring).

Reads `../pareto_L10/` and `../pareto_L30/` collected results plus per-density `.npz`
histories, and writes `df_pareto_combined.csv` plus all 7 vector PDFs into this directory.

Usage:
    python generate_figures.py
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
PARETO_RESULTS_L10 = EXP_DIR / "pareto_L10"
PARETO_RESULTS_L30 = EXP_DIR / "pareto_L30"


def mean_field_current(rho: np.ndarray, k_bar: float) -> np.ndarray:
    """Mean-field ASEP fundamental diagram: J = k_bar * rho * (1 - rho)."""
    return k_bar * rho * (1.0 - rho)


def finite_size_current(rho: np.ndarray, k_bar: float, L: int) -> np.ndarray:
    """Finite-size corrected ASEP current: J = k_bar * rho * (1 - rho) * L / (L - 1)."""
    return k_bar * rho * (1.0 - rho) * L / (L - 1)


def extract_data(successful_results: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract and sort density, current, average forward rate, and rate CV."""
    densities = np.array([r["density"] for r in successful_results], dtype=float)
    J_values = np.array([r["J"] for r in successful_results], dtype=float)
    k_bar_values = np.array([r["k_bar"] for r in successful_results], dtype=float)
    rate_cv_values = np.array([r["rate_cv"] for r in successful_results], dtype=float)

    sort_idx = np.argsort(densities)
    return (
        densities[sort_idx],
        J_values[sort_idx],
        k_bar_values[sort_idx],
        rate_cv_values[sort_idx],
    )


def load_rate_cv_history(pareto_dir: Path) -> list[dict]:
    """Load per-epoch rate_cv histories from each density's optimization_results.npz."""
    histories = []
    for subdir in sorted(p for p in pareto_dir.glob("N_*") if p.is_dir()):
        npz_file = subdir / "optimization_results.npz"
        if not npz_file.exists():
            continue
        data = np.load(npz_file, allow_pickle=True)
        density = float(data["density"]) if "density" in data.files else float(subdir.name.split("_")[-1])
        if "history_rate_cv" in data.files:
            histories.append({"density": density, "rate_cv": np.asarray(data["history_rate_cv"])})
    return histories


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 20,
            "axes.titlesize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 13,
            "figure.titlesize": 16,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    with open(PARETO_RESULTS_L10 / "collected_results.pkl", "rb") as f:
        data_L10 = pickle.load(f)
    with open(PARETO_RESULTS_L30 / "collected_results.pkl", "rb") as f:
        data_L30 = pickle.load(f)

    L10 = int(data_L10["L"])
    k_bar_target_L10 = float(data_L10.get("k_bar_target", 1.0))
    successful_L10 = [r for r in data_L10["results"] if r is not None]

    L30 = int(data_L30["L"])
    k_bar_target_L30 = float(data_L30.get("k_bar_target", 1.0))
    successful_L30 = [r for r in data_L30["results"] if r is not None]

    densities_L10, J_values_L10, k_bar_values_L10, rate_cv_L10 = extract_data(successful_L10)
    densities_L30, J_values_L30, k_bar_values_L30, rate_cv_L30 = extract_data(successful_L30)

    J_theory_L10_pts = finite_size_current(densities_L10, k_bar_target_L10, L10)
    J_rel_err_L10 = (J_values_L10 - J_theory_L10_pts) / J_theory_L10_pts * 100.0

    J_theory_L30_pts = mean_field_current(densities_L30, k_bar_target_L30)
    J_rel_err_L30 = (J_values_L30 - J_theory_L30_pts) / J_theory_L30_pts * 100.0

    df_L10 = pd.DataFrame(
        {
            "L": L10,
            "density": densities_L10,
            "J": J_values_L10,
            "J_theory": J_theory_L10_pts,
            "J_rel_err_pct": J_rel_err_L10,
            "k_bar": k_bar_values_L10,
            "rate_cv": rate_cv_L10,
        }
    )
    df_L30 = pd.DataFrame(
        {
            "L": L30,
            "density": densities_L30,
            "J": J_values_L30,
            "J_theory": J_theory_L30_pts,
            "J_rel_err_pct": J_rel_err_L30,
            "k_bar": k_bar_values_L30,
            "rate_cv": rate_cv_L30,
        }
    )
    df_combined = pd.concat([df_L10, df_L30], ignore_index=True)
    df_combined.to_csv(HERE / "df_pareto_combined.csv", index=False)

    rho_grid = np.linspace(0.01, 0.99, 1000)
    J_theory_L10 = finite_size_current(rho_grid, k_bar_target_L10, L10)
    J_theory_L30 = mean_field_current(rho_grid, k_bar_target_L30)

    # 1. Fundamental diagram (combined L=10 and L=30)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(rho_grid, J_theory_L10, "k:", lw=2, label=f"Finite-size theory (L={L10})")
    ax.plot(rho_grid, J_theory_L30, "k--", lw=2, label="Mean-field theory")
    ax.scatter(
        densities_L10, J_values_L10, s=150, c="steelblue", edgecolor="k", lw=1.2,
        zorder=5, marker="o", label=f"L={L10} optimized",
    )
    ax.scatter(
        densities_L30, J_values_L30, s=150, c="crimson", edgecolor="k", lw=1.2,
        zorder=5, marker="s", label=f"L={L30} optimized",
    )
    ax.set_xlabel(r"Density $\rho = N/L$")
    ax.set_ylabel(r"Current $J$")
    ax.legend(loc="lower center", framealpha=0.95, ncol=2)
    ax.grid(alpha=0.3, linestyle=":")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, None])
    plt.tight_layout()
    fig.savefig(HERE / "pareto-front-combined.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Relative errors
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(
        densities_L10, J_rel_err_L10, "-o", c="steelblue", markersize=12,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=f"L={L10} (vs finite-size)",
    )
    ax.plot(
        densities_L30, J_rel_err_L30, "-s", c="crimson", markersize=12,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=f"L={L30} (vs mean-field)",
    )
    ax.axhspan(-3, 3, color="lightgray", alpha=0.4, label=r"$\pm 3\%$")
    ax.axhline(0, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_ylim(-10, 10)
    ax.set_xlabel(r"Density $\rho$")
    ax.set_ylabel("Max. current relative error (%)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3, linestyle=":")
    plt.tight_layout()
    fig.savefig(HERE / "relative-errors.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Absolute errors
    J_abs_err_L10 = J_values_L10 - J_theory_L10_pts
    J_abs_err_L30 = J_values_L30 - J_theory_L30_pts
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(
        densities_L10, J_abs_err_L10, "-o", c="steelblue", markersize=12,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=f"L={L10} (vs finite-size)",
    )
    ax.plot(
        densities_L30, J_abs_err_L30, "-s", c="crimson", markersize=12,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=f"L={L30} (vs mean-field)",
    )
    ax.axhline(0, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_xlabel(r"Density $\rho$")
    ax.set_ylabel("Absolute error in $J$")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3, linestyle=":")
    ax.set_ylim(-0.010, 0.010)
    plt.tight_layout()
    fig.savefig(HERE / "absolute-errors.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Rate uniformity (final CV across densities)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        densities_L10, rate_cv_L10, "-o", c="steelblue", markersize=8,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=f"L={L10}",
    )
    ax.plot(
        densities_L30, rate_cv_L30, "-s", c="crimson", markersize=8,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=f"L={L30}",
    )
    ax.axhline(0, color="k", ls="--", lw=1, alpha=0.5, label="Perfect uniformity")
    ax.set_xlabel(r"Density $\rho$")
    ax.set_ylabel("Rate Coefficient of Variation")
    ax.legend()
    ax.grid(alpha=0.3, linestyle=":")
    plt.tight_layout()
    fig.savefig(HERE / "rate-uniformity.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. Average forward rate k_bar per density (with across-site std error bars)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.axhline(k_bar_target_L30, color="k", ls="--", lw=2, label=r"Target $\bar{k}$")
    ax.errorbar(
        densities_L10, k_bar_values_L10, yerr=rate_cv_L10 * k_bar_values_L10,
        fmt="-o", c="steelblue", markersize=11, markeredgecolor="k", markeredgewidth=1,
        lw=1.5, capsize=4, label=f"L={L10}",
    )
    ax.errorbar(
        densities_L30, k_bar_values_L30, yerr=rate_cv_L30 * k_bar_values_L30,
        fmt="-s", c="crimson", markersize=11, markeredgecolor="k", markeredgewidth=1,
        lw=1.5, capsize=4, label=f"L={L30}",
    )
    ax.set_xlabel(r"Density $\rho$")
    ax.set_ylabel(r"Average Rate $\bar{k}$")
    ax.set_ylim(0.998, 1.10)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3, linestyle=":")
    plt.tight_layout()
    fig.savefig(HERE / "k-bar-values.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 6. Rate profile before and after optimization for rho=0.5, L=30 (loaded directly from .npz)
    npz_05 = PARETO_RESULTS_L30 / "N_015_rho_0.5000" / "optimization_results.npz"
    if npz_05.exists():
        d05 = np.load(npz_05, allow_pickle=True)
        rates_init = np.asarray(d05["rates_init_forward"], dtype=float)
        rates_final = np.asarray(d05["final_rates_forward"], dtype=float)
        sites = np.arange(L30)
        bar_width = 0.4

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(
            sites - bar_width / 2, rates_init, bar_width, color="coral",
            edgecolor="k", linewidth=0.5, alpha=0.8, label="Initialization",
        )
        ax.bar(
            sites + bar_width / 2, rates_final, bar_width, color="steelblue",
            edgecolor="k", linewidth=0.5, alpha=0.8, label="Optimized",
        )
        ax.axhline(k_bar_target_L30, color="k", ls="--", lw=2, alpha=0.7, label=r"Target $\bar{k}$")
        ax.set_xlabel("Site $i$")
        ax.set_ylabel("Rate $k_i$")
        ax.set_title(rf"Rate Profile ($\rho=0.5$, L={L30})")
        ax.legend(loc="upper right")
        ax.set_xlim(-0.5, L30 - 0.5)
        ax.grid(alpha=0.3, linestyle=":", axis="y")

        cv_init = float(np.std(rates_init) / np.mean(rates_init))
        cv_final = float(np.std(rates_final) / np.mean(rates_final))
        ax.text(
            0.02, 0.95, f"Initial CV: {cv_init:.3f}\nFinal CV: {cv_final:.4f}",
            transform=ax.transAxes, fontsize=11, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
        plt.tight_layout()
        fig.savefig(HERE / "rate-histogram-before-after.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # 7. Rate CV evolution across training epochs
    histories_L10 = load_rate_cv_history(PARETO_RESULTS_L10)
    histories_L30 = load_rate_cv_history(PARETO_RESULTS_L30)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for h in histories_L10:
        ax.plot(np.arange(len(h["rate_cv"])) + 1, h["rate_cv"], c="steelblue", alpha=0.6, lw=1.5)
    for h in histories_L30:
        ax.plot(np.arange(len(h["rate_cv"])) + 1, h["rate_cv"], c="crimson", alpha=0.6, lw=1.5)
    ax.plot([], [], c="steelblue", lw=2, label=f"L={L10}")
    ax.plot([], [], c="crimson", lw=2, label=f"L={L30}")
    ax.axhline(0, color="k", ls="--", lw=1, alpha=0.5, label="Perfect uniformity")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Rate CV")
    ax.legend(loc="upper right", fontsize=14)
    ax.grid(alpha=0.3, linestyle=":")
    plt.tight_layout()
    fig.savefig(HERE / "rate-cv-evolution.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(
        f"L={L10}: J rel err mean={np.mean(np.abs(J_rel_err_L10)):.4f}%, "
        f"max={np.max(np.abs(J_rel_err_L10)):.4f}%, mean CV={np.mean(rate_cv_L10):.4f}"
    )
    print(
        f"L={L30}: J rel err mean={np.mean(np.abs(J_rel_err_L30)):.4f}%, "
        f"max={np.max(np.abs(J_rel_err_L30)):.4f}%, mean CV={np.mean(rate_cv_L30):.4f}"
    )
    print(f"Generated df_pareto_combined.csv and all 7 publication PDFs in {HERE}")


if __name__ == "__main__":
    main()
