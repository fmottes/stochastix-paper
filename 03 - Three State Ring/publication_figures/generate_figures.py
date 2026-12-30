#!/usr/bin/env python3
"""Generate all publication-quality Figure 4 and SI ring PDFs for Experiment 03.

Reads `../pareto_results/pareto_results.pkl` and writes `df_pareto.csv` plus all
9 vector PDFs into this directory.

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
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
PARETO_RESULTS_DIR = EXP_DIR / "pareto_results"

K_TOT_TARGET = 1.0


def compute_theory_predictions(sigma: float, K_tot: float = 1.0) -> dict:
    """Theory predictions for a symmetric 3-state ring.

    J(F) = (K_tot / 9) * tanh(F / 2), sigma = J * 3 * F,
    k+ = K_tot / (3 * (1 + exp(-F))), k- = K_tot / (3 * (1 + exp(F))).
    """
    if sigma <= 0:
        return {
            "F": 0.0,
            "J_theory": 0.0,
            "k_plus_theory": K_tot / 6.0,
            "k_minus_theory": K_tot / 6.0,
        }

    def sigma_residual(F: float) -> float:
        return (K_tot / 9.0) * np.tanh(F / 2.0) * 3.0 * F - sigma

    F_min, F_max = 1e-6, 50.0
    sigma_at_max = (K_tot / 9.0) * np.tanh(F_max / 2.0) * 3.0 * F_max

    if sigma > sigma_at_max:
        F = F_max
    else:
        try:
            F = float(brentq(sigma_residual, F_min, F_max))
        except ValueError:
            F_grid = np.linspace(F_min, F_max, 10000)
            sigma_grid = (K_tot / 9.0) * np.tanh(F_grid / 2.0) * 3.0 * F_grid
            F = float(F_grid[np.argmin(np.abs(sigma_grid - sigma))])

    J_theory = (K_tot / 9.0) * np.tanh(F / 2.0)
    k_plus_theory = K_tot / (3.0 * (1.0 + np.exp(-F)))
    k_minus_theory = K_tot / (3.0 * (1.0 + np.exp(F)))

    return {
        "F": F,
        "J_theory": float(J_theory),
        "k_plus_theory": float(k_plus_theory),
        "k_minus_theory": float(k_minus_theory),
    }


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 24,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )

    with open(PARETO_RESULTS_DIR / "pareto_results.pkl", "rb") as f:
        pareto_data = pickle.load(f)

    results = pareto_data["results"]
    n_failed = pareto_data["n_failed"]
    successful_results = [r for r in results if r is not None]
    print(f"Loaded {len(successful_results)} successful / {n_failed} failed")

    sigma_targets = np.array([r["sigma_target"] for r in successful_results])
    sigma_achieved = np.array([r["sigma_achieved"] for r in successful_results])
    J_values = np.array([r["J"] for r in successful_results])
    K_tot_values = np.array([r["K_tot"] for r in successful_results])
    losses = np.array([r["loss"] for r in successful_results])
    rates = np.array([r["rates"] for r in successful_results])  # (n_results, 6)

    J_sem = np.array([r.get("J_sem") for r in successful_results])
    sigma_sem = np.array([r.get("sigma_sem") for r in successful_results])
    has_uncertainty = not any(v is None for v in J_sem)

    sort_idx = np.argsort(sigma_achieved)
    sigma_targets = sigma_targets[sort_idx]
    sigma_achieved = sigma_achieved[sort_idx]
    J_values = J_values[sort_idx]
    K_tot_values = K_tot_values[sort_idx]
    losses = losses[sort_idx]
    rates = rates[sort_idx]
    if has_uncertainty:
        J_sem = J_sem[sort_idx]
        sigma_sem = sigma_sem[sort_idx]

    theory_predictions = [compute_theory_predictions(s, K_TOT_TARGET) for s in sigma_achieved]
    F_theory = np.array([t["F"] for t in theory_predictions])
    J_theory = np.array([t["J_theory"] for t in theory_predictions])
    k_plus_theory = np.array([t["k_plus_theory"] for t in theory_predictions])
    k_minus_theory = np.array([t["k_minus_theory"] for t in theory_predictions])

    sigma_rel_err = (sigma_achieved - sigma_targets) / sigma_targets * 100.0
    J_rel_err = (J_values - J_theory) / J_theory * 100.0
    K_tot_rel_err = (K_tot_values - K_TOT_TARGET) / K_TOT_TARGET * 100.0

    print(
        f"Sigma: [{sigma_achieved.min():.4f}, {sigma_achieved.max():.4f}], "
        f"J: [{J_values.min():.4f}, {J_values.max():.4f}]"
    )
    print(f"Avg J error: {np.mean(J_rel_err):.4f}%, Avg K_tot error: {np.mean(K_tot_rel_err):.4f}%")

    df_pareto = pd.DataFrame(
        {
            "sigma_target": sigma_targets,
            "sigma_achieved": sigma_achieved,
            "sigma_rel_err_pct": sigma_rel_err,
            "J": J_values,
            "J_theory": J_theory,
            "J_rel_err_pct": J_rel_err,
            "K_tot": K_tot_values,
            "K_tot_rel_err_pct": K_tot_rel_err,
            "loss": losses,
            "F_theory": F_theory,
            "k12_plus": rates[:, 0],
            "k23_plus": rates[:, 1],
            "k31_plus": rates[:, 2],
            "k12_minus": rates[:, 3],
            "k23_minus": rates[:, 4],
            "k31_minus": rates[:, 5],
            "k_plus_theory": k_plus_theory,
            "k_minus_theory": k_minus_theory,
        }
    )
    if has_uncertainty:
        df_pareto["J_sem"] = J_sem
        df_pareto["sigma_sem"] = sigma_sem

    df_pareto.to_csv(HERE / "df_pareto.csv", index=False)

    # Smooth theory curve
    F_grid = np.linspace(0.1, 10, 500)
    J_theory_curve = (K_TOT_TARGET / 9.0) * np.tanh(F_grid / 2.0)
    sigma_theory_curve = J_theory_curve * 3.0 * F_grid

    # 1. Pareto front (linear)
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.plot(sigma_theory_curve, J_theory_curve, "k--", lw=2.5, label="Theory")
    ax.scatter(
        sigma_achieved, J_values, s=120, c="dodgerblue", edgecolor="k", lw=1.5, zorder=5, label="Optimized"
    )
    ax.set_xlabel(r"$\sigma$")
    ax.set_ylabel(r"$J$")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(HERE / "pareto-front-linear.pdf")
    plt.close(fig)

    # 2. Pareto front (log-log)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.plot(sigma_theory_curve, J_theory_curve, "k--", lw=2, label="Theory")
    ax.scatter(
        sigma_achieved, J_values, s=120, c="dodgerblue", edgecolor="k", lw=1.0, zorder=5, label="Optimized"
    )
    sigma_ref = np.logspace(-2.8, -1.0, 100)
    ax.plot(sigma_ref, 0.18 * np.sqrt(sigma_ref), ":", color="gray", lw=2)
    ax.text(0.2, 0.5, r"$J \propto \sqrt{\sigma}$", transform=ax.transAxes, fontsize=18)
    ax.set_xlabel(r"Entropy production $\sigma$")
    ax.set_ylabel(r"Cycle current $J$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=18)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(HERE / "pareto-front-loglog.pdf")
    plt.close(fig)

    # 3. Pareto front combined (log-log with linear inset)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.plot(sigma_theory_curve, J_theory_curve, "k--", lw=2, label="Theory")
    ax.scatter(
        sigma_achieved, J_values, s=120, c="dodgerblue", edgecolor="k", lw=1.0, zorder=5, label="Optimized"
    )
    ax.plot(sigma_ref, 0.18 * np.sqrt(sigma_ref), ":", color="gray", lw=2)
    ax.text(0.2, 0.5, r"$J \propto \sqrt{\sigma}$", transform=ax.transAxes, fontsize=18)
    ax.set_xlabel(r"Entropy production rate $\sigma$")
    ax.set_ylabel(r"Cycle current  $J$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=20)
    ax.grid(alpha=0.2)

    ax_inset = fig.add_axes([0.59, 0.18, 0.28, 0.32])
    ax_inset.plot(sigma_theory_curve, J_theory_curve, "k--", lw=1.5)
    ax_inset.scatter(sigma_achieved, J_values, s=40, c="dodgerblue", edgecolor="k", lw=0.5, zorder=5)
    ax_inset.tick_params(labelsize=12)
    ax_inset.grid(alpha=0.2)
    fig.savefig(HERE / "pareto-front-combined.pdf", bbox_inches="tight")
    plt.close(fig)

    # 4. Relative errors
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.plot(
        sigma_achieved, J_rel_err, "-o", c="steelblue", markersize=10,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$J$ (vs theory)",
    )
    ax.plot(
        sigma_achieved, sigma_rel_err, "-s", c="tomato", markersize=10,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$\sigma$ (vs target)",
    )
    ax.plot(
        sigma_achieved, K_tot_rel_err, "-^", c="forestgreen", markersize=10,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$K_{\rm tot}$ (vs target)",
    )
    ax.axhspan(-1, 1, color="lightgray", alpha=0.4, label=r"$\pm 1\%$")
    ax.axhline(0, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_ylim(-10, 10)
    ax.set_xlabel(r"Entropy production rate $\sigma$")
    ax.set_ylabel("Relative error (%)")
    ax.set_xscale("log")
    ax.legend(fontsize=14)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(HERE / "relative-errors.pdf")
    plt.close(fig)

    # 5. Absolute errors
    J_abs_err = J_values - J_theory
    sigma_abs_err = sigma_achieved - sigma_targets
    K_tot_abs_err = K_tot_values - K_TOT_TARGET

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.plot(
        sigma_achieved, J_abs_err, "-o", c="steelblue", markersize=10,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$J$ (vs theory)",
    )
    ax.plot(
        sigma_achieved, sigma_abs_err, "-s", c="tomato", markersize=10,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$\sigma$ (vs target)",
    )
    ax.plot(
        sigma_achieved, K_tot_abs_err, "-^", c="forestgreen", markersize=10,
        markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$K_{\rm tot}$ (vs target)",
    )
    ax.axhline(0, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_ylim(-0.005, 0.005)
    ax.set_xlabel(r"Entropy production rate $\sigma$")
    ax.set_ylabel("Absolute error")
    ax.set_xscale("log")
    ax.legend(fontsize=14)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(HERE / "absolute-errors.pdf")
    plt.close(fig)

    k_plus_avg = df_pareto[["k12_plus", "k23_plus", "k31_plus"]].mean(axis=1)

    # 6. Forward rates
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(df_pareto["sigma_target"], df_pareto["k_plus_theory"], "k--", lw=2, label="Theory")
    for col, marker, color, label in (
        ("k12_plus", "-o", "#1b7837", r"$k_{12}^+$"),
        ("k23_plus", "-s", "#5aae61", r"$k_{23}^+$"),
        ("k31_plus", "-^", "#a6dba0", r"$k_{31}^+$"),
    ):
        ax.plot(
            df_pareto["sigma_target"], df_pareto[col], marker, c=color,
            markersize=10, markeredgecolor="k", markeredgewidth=1, lw=1.5, label=label,
        )
    ax.plot(
        df_pareto["sigma_target"], k_plus_avg, "-d", c="gray",
        markersize=10, markeredgecolor="k", markeredgewidth=1, lw=2, label=r"$\langle k^+ \rangle$", alpha=0.5,
    )
    ax.set_xlabel(r"Entropy production rate $\sigma$")
    ax.set_ylabel(r"Forward rate $k^+$")
    ax.set_xscale("log")
    ax.legend(fontsize=14)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(HERE / "forward-rates.pdf")
    plt.close(fig)

    # 7. Backward rates
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(df_pareto["sigma_target"], df_pareto["k_minus_theory"], "k--", lw=2, label="Theory")
    ax.plot(
        df_pareto["sigma_target"], df_pareto["k12_minus"], "-s", c="#9970ab",
        markersize=10, markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$k^-$",
    )
    ax.set_xlabel(r"Entropy production rate $\sigma$")
    ax.set_ylabel(r"Backward rate $k^-$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=14)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(HERE / "backward-rates.pdf")
    plt.close(fig)

    # 8. Forward + backward rates (2-panel stacked)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    ax1.plot(df_pareto["sigma_target"], df_pareto["k_plus_theory"], "k--", lw=2, label="Theory")
    for col, marker, color, label in (
        ("k12_plus", "-o", "#1b7837", r"$k_{12}^+$"),
        ("k23_plus", "-s", "#5aae61", r"$k_{23}^+$"),
        ("k31_plus", "-^", "#a6dba0", r"$k_{31}^+$"),
    ):
        ax1.plot(
            df_pareto["sigma_target"], df_pareto[col], marker, c=color,
            markersize=10, markeredgecolor="k", markeredgewidth=1, lw=1.5, label=label,
        )
    ax1.plot(
        df_pareto["sigma_target"], k_plus_avg, "-d", c="gray",
        markersize=10, markeredgecolor="k", markeredgewidth=1, lw=2, label=r"$\langle k^+ \rangle$", alpha=0.5,
    )
    ax1.set_ylabel(r"Forward rate $k^+$", labelpad=20, fontsize=22)
    ax1.set_xscale("log")
    ax1.legend(fontsize=12)
    ax1.grid(alpha=0.2)

    ax2.plot(df_pareto["sigma_target"], df_pareto["k_minus_theory"], "k--", lw=2, label="Theory")
    ax2.plot(
        df_pareto["sigma_target"], df_pareto["k12_minus"], "-s", c="#9970ab",
        markersize=10, markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$k^-$",
    )
    ax2.set_xlabel(r"Entropy production rate $\sigma$", fontsize=22)
    ax2.set_ylabel(r"Backward rate $k^-$", fontsize=22)
    ax2.set_yscale("log")
    ax2.legend(fontsize=12, loc="lower left")
    ax2.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(HERE / "forward-backward-rates.pdf")
    plt.close(fig)

    # 9. Combined forward & backward rates (single axis, linear y-scale)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.plot(df_pareto["sigma_target"], df_pareto["k_plus_theory"], "k--", lw=2, label=r"$k^+$ Theory")
    for col, marker, color, label in (
        ("k12_plus", "-o", "#1b7837", r"$k_{12}^+$"),
        ("k23_plus", "-s", "#5aae61", r"$k_{23}^+$"),
        ("k31_plus", "-^", "#a6dba0", r"$k_{31}^+$"),
    ):
        ax.plot(
            df_pareto["sigma_target"], df_pareto[col], marker, c=color,
            markersize=10, markeredgecolor="k", markeredgewidth=1, lw=1.5, label=label, alpha=0.5,
        )
    ax.plot(
        df_pareto["sigma_target"], k_plus_avg, "-d", c="#1b7837",
        markersize=10, markeredgecolor="k", markeredgewidth=1, lw=2, label=r"$\langle k^+ \rangle$",
    )
    ax.plot(df_pareto["sigma_target"], df_pareto["k_minus_theory"], "k:", lw=3, label=r"$k^-$ Theory")
    ax.plot(
        df_pareto["sigma_target"], df_pareto["k12_minus"], "-s", c="#9970ab",
        markersize=10, markeredgecolor="k", markeredgewidth=1, lw=1.5, label=r"$k^-$",
    )
    ax.set_xlabel(r"Entropy production rate $\sigma$")
    ax.set_ylabel(r"Rate $k$ (1/time)")
    ax.set_xscale("log")
    ax.legend(fontsize=14, loc="center left", bbox_to_anchor=(0.77, 0.43))
    ax.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(HERE / "forward-backward-rates-combined.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Generated df_pareto.csv and all 9 publication PDFs in {HERE}")


if __name__ == "__main__":
    main()
