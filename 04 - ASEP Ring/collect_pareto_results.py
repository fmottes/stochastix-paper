#!/usr/bin/env python
"""
Collect results from SLURM job array runs and generate Fundamental Diagram plot.
Run this after all jobs have completed.

The "Restoring Symmetry in Disordered Transport" problem:
- Method: Maximum Entropy Production (MEP) formulation
- Objective: Maximize σ = J × A (entropy production)
- Constraint: Fixed sum of forward rates Σk⁺ = L (average rate = 1)
- Expected: J = k̄ * ρ * (1 - ρ) (the parabolic fundamental diagram)

Usage:
    python collect_pareto_results.py --output-dir pareto_L30

This will:
1. Load results from each N_* subdirectory
2. Compute theory predictions (J = k_bar * rho * (1 - rho))
3. Generate Fundamental Diagram plot (J vs rho)
4. Save comprehensive summary files
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_theory_current(density: float, k_bar: float) -> float:
    """
    Compute theoretical current for homogeneous ASEP.

    For homogeneous ASEP with uniform rate k and density rho:
        J = k * rho * (1 - rho)

    Args:
        density: Particle density rho = N/L
        k_bar: Average rate (uniform rates optimal)

    Returns:
        Theoretical current J
    """
    return k_bar * density * (1 - density)


def save_fundamental_diagram_summary_txt(
    results: list, output_dir: Path, L: int, k_bar_target: float
):
    """
    Save a comprehensive TXT summary of the Fundamental Diagram with theory comparisons.
    """
    successful = [r for r in results if r is not None]

    if len(successful) == 0:
        print("No successful runs to save!")
        return

    # Sort by density
    successful = sorted(successful, key=lambda r: r["density"])

    output_file = output_dir / "fundamental_diagram_summary.txt"

    with open(output_file, "w") as f:
        # Header
        f.write("=" * 180 + "\n")
        f.write("ASEP FUNDAMENTAL DIAGRAM SUMMARY\n")
        f.write("Restoring Symmetry in Disordered Transport\n")
        f.write("-" * 180 + "\n")
        f.write(f"L = {L}, k_bar_target = {k_bar_target:.4f}\n")
        f.write(f"Number of successful runs: {len(successful)}\n")
        f.write("=" * 180 + "\n\n")

        # Main quantities
        f.write("MAIN QUANTITIES\n")
        f.write("-" * 180 + "\n")
        header1 = (
            f"{'idx':>4} | "
            f"{'N':>5} | "
            f"{'rho':>8} | "
            f"{'J_achieved':>12} | "
            f"{'J_theory':>12} | "
            f"{'J_err%':>10} | "
            f"{'k_bar':>10} | "
            f"{'k_bar_err%':>10} | "
            f"{'rate_cv':>10} | "
            f"{'loss':>12}"
        )
        f.write(header1 + "\n")
        f.write("-" * 180 + "\n")

        for idx, r in enumerate(successful):
            J_theory = compute_theory_current(r["density"], k_bar_target)

            J_rel_err = (r["J"] - J_theory) / J_theory * 100.0 if J_theory != 0 else 0.0
            k_bar_rel_err = (
                (r["k_bar"] - k_bar_target) / k_bar_target * 100.0
                if k_bar_target != 0
                else 0.0
            )

            line = (
                f"{idx:>4} | "
                f"{r['N']:>5} | "
                f"{r['density']:>8.4f} | "
                f"{r['J']:>12.6f} | "
                f"{J_theory:>12.6f} | "
                f"{J_rel_err:>+10.2f} | "
                f"{r['k_bar']:>10.4f} | "
                f"{k_bar_rel_err:>+10.2f} | "
                f"{r['rate_cv']:>10.4f} | "
                f"{r['loss']:>12.6f}"
            )
            f.write(line + "\n")

        f.write("\n\n")

        # Rate statistics
        f.write("RATE STATISTICS (uniformity check - optimal is CV=0)\n")
        f.write("-" * 120 + "\n")
        header2 = (
            f"{'idx':>4} | "
            f"{'N':>5} | "
            f"{'rate_min':>12} | "
            f"{'rate_max':>12} | "
            f"{'rate_mean':>12} | "
            f"{'rate_std':>12} | "
            f"{'rate_cv':>12}"
        )
        f.write(header2 + "\n")
        f.write("-" * 120 + "\n")

        for idx, r in enumerate(successful):
            rates = np.asarray(r["rates"])

            line = (
                f"{idx:>4} | "
                f"{r['N']:>5} | "
                f"{np.min(rates):>12.6f} | "
                f"{np.max(rates):>12.6f} | "
                f"{np.mean(rates):>12.6f} | "
                f"{np.std(rates):>12.6f} | "
                f"{r['rate_cv']:>12.6f}"
            )
            f.write(line + "\n")

        f.write("\n\n")

        # Summary statistics
        f.write("SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")

        all_J_errs = []
        all_k_bar_errs = []
        all_rate_cvs = []

        for r in successful:
            J_theory = compute_theory_current(r["density"], k_bar_target)
            J_rel_err = (r["J"] - J_theory) / J_theory * 100.0 if J_theory != 0 else 0.0
            k_bar_rel_err = (
                (r["k_bar"] - k_bar_target) / k_bar_target * 100.0
                if k_bar_target != 0
                else 0.0
            )
            all_J_errs.append(J_rel_err)
            all_k_bar_errs.append(k_bar_rel_err)
            all_rate_cvs.append(r["rate_cv"])

        all_J_errs = np.array(all_J_errs)
        all_k_bar_errs = np.array(all_k_bar_errs)
        all_rate_cvs = np.array(all_rate_cvs)

        f.write(
            f"{'Quantity':<20} | {'Mean':>12} | {'Std':>12} | {'Min':>12} | {'Max':>12}\n"
        )
        f.write("-" * 80 + "\n")
        f.write(
            f"{'J error (%)':>20} | "
            f"{np.mean(all_J_errs):>+12.4f} | "
            f"{np.std(all_J_errs):>12.4f} | "
            f"{np.min(all_J_errs):>+12.4f} | "
            f"{np.max(all_J_errs):>+12.4f}\n"
        )
        f.write(
            f"{'k_bar error (%)':>20} | "
            f"{np.mean(all_k_bar_errs):>+12.4f} | "
            f"{np.std(all_k_bar_errs):>12.4f} | "
            f"{np.min(all_k_bar_errs):>+12.4f} | "
            f"{np.max(all_k_bar_errs):>+12.4f}\n"
        )
        f.write(
            f"{'Rate CV':>20} | "
            f"{np.mean(all_rate_cvs):>12.4f} | "
            f"{np.std(all_rate_cvs):>12.4f} | "
            f"{np.min(all_rate_cvs):>12.4f} | "
            f"{np.max(all_rate_cvs):>12.4f}\n"
        )

        f.write("\n" + "=" * 180 + "\n")
        f.write("Notes:\n")
        f.write(
            "  - J_err%: (J_achieved - J_theory) / J_theory * 100, where J_theory = k_bar * rho * (1-rho)\n"
        )
        f.write(
            "  - k_bar_err%: (k_bar_achieved - k_bar_target) / k_bar_target * 100\n"
        )
        f.write(
            "  - rate_cv: coefficient of variation = std(rates) / mean(rates). Optimal is CV=0 (uniform rates).\n"
        )
        f.write(
            "  - For optimal rates, all k_i = k_bar_target, giving J = k_bar * rho * (1-rho)\n"
        )
        f.write("=" * 180 + "\n")

    print(f"Comprehensive summary saved to: {output_file}")


def plot_fundamental_diagram(
    results: list, output_dir: Path, L: int, k_bar_target: float
):
    """
    Plot the Fundamental Diagram (J vs rho) from collected results.
    """
    results = [r for r in results if r is not None]

    if len(results) == 0:
        print("No successful runs to plot!")
        return

    # Extract data
    densities = np.array([r["density"] for r in results])
    J_values = np.array([r["J"] for r in results])
    N_values = np.array([r["N"] for r in results])

    # Extract uncertainty data
    J_sem = np.array([r.get("J_sem") for r in results])
    has_uncertainty = not any(v is None for v in J_sem)

    # Sort by density for clean plotting
    sort_idx = np.argsort(densities)
    densities = densities[sort_idx]
    J_values = J_values[sort_idx]
    N_values = N_values[sort_idx]
    if has_uncertainty:
        J_sem = J_sem[sort_idx]

    # Theoretical curve: J = k_bar * rho * (1 - rho)
    rho_grid = np.linspace(0, 1, 200)
    J_theory_grid = k_bar_target * rho_grid * (1 - rho_grid)

    # Create figure with two panels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Panel 1: Full Fundamental Diagram ---
    ax1.plot(
        rho_grid,
        J_theory_grid,
        color="red",
        linewidth=2.5,
        linestyle="--",
        label=r"Theory: $J = \bar{k}\rho(1-\rho)$",
    )

    if has_uncertainty:
        ax1.errorbar(
            densities,
            J_values,
            yerr=J_sem,
            fmt="o",
            markersize=10,
            color="dodgerblue",
            markeredgecolor="black",
            markeredgewidth=1.5,
            capsize=4,
            elinewidth=1.5,
            zorder=5,
            label="Optimized (± SEM)",
        )
    else:
        ax1.scatter(
            densities,
            J_values,
            s=120,
            color="dodgerblue",
            edgecolor="black",
            linewidth=1.5,
            zorder=5,
            label="Optimized",
        )

    ax1.set_xlabel(r"Density $\rho = N/L$", fontsize=14)
    ax1.set_ylabel(r"Current $J$", fontsize=14)
    ax1.set_title(
        f"ASEP Fundamental Diagram (L={L}, $\\bar{{k}}$={k_bar_target})", fontsize=14
    )
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, k_bar_target * 0.3)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=11)

    # --- Panel 2: Error vs Density ---
    J_theory_at_points = k_bar_target * densities * (1 - densities)
    relative_errors = (J_values - J_theory_at_points) / J_theory_at_points * 100

    ax2.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax2.scatter(
        densities,
        relative_errors,
        s=100,
        color="coral",
        edgecolor="black",
        linewidth=1.5,
        zorder=5,
    )
    ax2.plot(densities, relative_errors, "k--", alpha=0.3, linewidth=1)

    ax2.set_xlabel(r"Density $\rho = N/L$", fontsize=14)
    ax2.set_ylabel(r"Relative Error (\%)", fontsize=14)
    ax2.set_title("Deviation from Mean-Field Theory", fontsize=14)
    ax2.set_xlim(0, 1)
    ax2.grid(True, alpha=0.3)

    # Add mean error annotation
    mean_err = np.mean(np.abs(relative_errors))
    ax2.text(
        0.05,
        0.95,
        f"Mean |error|: {mean_err:.2f}%",
        transform=ax2.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(output_dir / "fundamental-diagram.pdf")
    plt.savefig(output_dir / "fundamental-diagram.png", dpi=150)
    plt.close()

    print(
        f"Fundamental diagram plot saved to: {output_dir / 'fundamental-diagram.pdf'}"
    )


def plot_rate_profiles(results: list, output_dir: Path, L: int, k_bar_target: float):
    """
    Plot rate profiles for all runs to visualize uniformity.
    """
    results = [r for r in results if r is not None]

    if len(results) == 0:
        return

    # Sort by density
    results = sorted(results, key=lambda r: r["density"])

    n_results = len(results)
    n_cols = min(4, n_results)
    n_rows = (n_results + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    if n_results == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    sites = np.arange(L)

    for idx, r in enumerate(results):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]

        rates = np.asarray(r["rates"])
        k_mean = np.mean(rates)

        ax.bar(sites, rates, color="steelblue", alpha=0.7, width=0.8)
        ax.axhline(
            k_bar_target,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"target={k_bar_target:.2f}",
        )
        ax.axhline(
            k_mean,
            color="orange",
            linestyle=":",
            linewidth=1.5,
            label=f"mean={k_mean:.3f}",
        )
        ax.set_xlabel("Site i")
        ax.set_ylabel("Rate k_i")
        ax.set_title(f"N={r['N']}, rho={r['density']:.2f}, CV={r['rate_cv']:.3f}")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3, axis="y")

    # Hide empty subplots
    for idx in range(n_results, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / "rate-profiles.pdf")
    plt.savefig(output_dir / "rate-profiles.png", dpi=150)
    plt.close()

    print(f"Rate profiles saved to: {output_dir / 'rate-profiles.pdf'}")


def plot_rate_uniformity_vs_density(results: list, output_dir: Path):
    """
    Plot rate CV (uniformity) as a function of density.
    """
    results = [r for r in results if r is not None]

    if len(results) == 0:
        return

    densities = np.array([r["density"] for r in results])
    rate_cvs = np.array([r["rate_cv"] for r in results])

    # Sort by density
    sort_idx = np.argsort(densities)
    densities = densities[sort_idx]
    rate_cvs = rate_cvs[sort_idx]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        densities,
        rate_cvs,
        s=100,
        color="purple",
        edgecolor="black",
        linewidth=1.5,
        zorder=5,
    )
    ax.plot(densities, rate_cvs, "k--", alpha=0.3, linewidth=1)

    ax.axhline(
        0,
        color="green",
        linestyle="--",
        linewidth=2,
        alpha=0.7,
        label="Optimal (uniform rates)",
    )

    ax.set_xlabel(r"Density $\rho = N/L$", fontsize=14)
    ax.set_ylabel("Rate Coefficient of Variation (CV)", fontsize=14)
    ax.set_title("Rate Uniformity vs Density", fontsize=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / "rate-uniformity.pdf")
    plt.savefig(output_dir / "rate-uniformity.png", dpi=150)
    plt.close()

    print(f"Rate uniformity plot saved to: {output_dir / 'rate-uniformity.pdf'}")


def find_latest_output_dir() -> Path:
    """Find the highest-indexed fundamental_diagram_results directory."""
    cwd = Path.cwd()

    candidates = (
        list(cwd.glob("fundamental_diagram_results"))
        + list(cwd.glob("fundamental_diagram_results_*"))
        + list(cwd.glob("pareto_results"))  # For backwards compatibility
        + list(cwd.glob("pareto_results_*"))
    )

    if not candidates:
        return None

    def get_idx(p):
        name = p.name
        if name == "fundamental_diagram_results":
            return 1000  # Prefer this over pareto_results
        elif name == "pareto_results":
            return -1
        elif name.startswith("fundamental_diagram_results_"):
            try:
                return 1000 + int(name.replace("fundamental_diagram_results_", ""))
            except ValueError:
                return -2
        elif name.startswith("pareto_results_"):
            try:
                return int(name.replace("pareto_results_", ""))
            except ValueError:
                return -2
        return -2

    candidates = [c for c in candidates if c.is_dir()]
    if not candidates:
        return None

    return max(candidates, key=get_idx)


def main():
    parser = argparse.ArgumentParser(
        description="Collect ASEP results from SLURM job array and generate Fundamental Diagram"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory with results. If not specified, uses latest fundamental_diagram_results* dir",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        output_dir = find_latest_output_dir()
        if output_dir is None:
            print(
                "ERROR: No fundamental_diagram_results* or pareto_results* directories found"
            )
            return
        print(f"Using latest output directory: {output_dir}")
    else:
        output_dir = Path(args.output_dir).resolve()

    if not output_dir.exists():
        print(f"ERROR: Output directory {output_dir} does not exist")
        return

    # Read config to get L and k_bar
    config_file = output_dir / "config.txt"
    L = 30  # Default
    k_bar_target = 1.0  # Default

    if config_file.exists():
        with open(config_file) as f:
            for line in f:
                if line.startswith("L="):
                    L = int(line.strip().split("=")[1])
                elif line.startswith("k_bar=") or line.startswith("k-bar="):
                    k_bar_target = float(line.strip().split("=")[1])
        print(f"Read from config: L={L}, k_bar_target={k_bar_target}")

    # Find all N_* directories (new format) or power_* directories (old format)
    result_dirs = sorted(p for p in output_dir.glob("N_*") if p.is_dir()) or sorted(
        p for p in output_dir.glob("power_*") if p.is_dir()
    )

    if len(result_dirs) == 0:
        print(f"ERROR: No N_* or power_* directories found in {output_dir}")
        return

    print(f"Found {len(result_dirs)} result directories")

    results = []
    failed = []

    for result_dir in result_dirs:
        # Parse directory name to get N and density
        dir_name = result_dir.name

        # New format: N_XXX_rho_Y.YYYY
        if dir_name.startswith("N_"):
            parts = dir_name.split("_")
            try:
                N = int(parts[1])
                density = N / L
            except (ValueError, IndexError):
                print(f"  Skipping {dir_name}: invalid format")
                continue
        # Old format: power_X.XXXXXX (backwards compatibility)
        elif dir_name.startswith("power_"):
            # Try to extract N from the results file
            N = None
            density = None
        else:
            continue

        results_file = result_dir / "optimization_results.pkl"
        npz_file = result_dir / "optimization_results.npz"

        if not results_file.exists() and not npz_file.exists():
            print(f"  {dir_name}: MISSING results file")
            failed.append(dir_name)
            results.append(None)
            continue

        try:
            if results_file.exists():
                with open(results_file, "rb") as f:
                    data = pickle.load(f)

                # Get N from hyperparameters if not parsed from directory
                if N is None:
                    N = data["hyperparameters"]["N"]
                    density = N / L

                # Handle both old format ('rates') and new format ('rates_forward')
                fm = data["final_metrics"]
                rates = fm.get("rates_forward", fm.get("rates"))

                result = {
                    "N": N,
                    "density": density,
                    "J": fm["J"],
                    "k_bar": fm["k_bar"],
                    "rates": rates,
                    "rate_sum": fm["rate_sum"],
                    "rate_cv": fm["rate_cv"],
                    "loss": fm["loss"],
                    "run_dir": result_dir.name,
                }

                # Extract uncertainty data if available
                if "uncertainty" in data:
                    unc = data["uncertainty"]
                    result["J_sem"] = unc.get("J_sem")
                    result["J_mean"] = unc.get("J_mean")
                else:
                    result["J_sem"] = None
                    result["J_mean"] = None
            else:
                npz = np.load(npz_file, allow_pickle=True)
                if N is None:
                    N = int(npz["N"])
                    density = N / L
                rates = np.asarray(
                    npz["final_rates_forward"] if "final_rates_forward" in npz.files else npz["final_rates"]
                )
                result = {
                    "N": N,
                    "density": density,
                    "J": float(npz["final_J"]),
                    "k_bar": float(npz["final_k_bar"]),
                    "rates": rates,
                    "rate_sum": float(npz["final_rate_sum"]),
                    "rate_cv": float(npz["final_rate_cv"]),
                    "loss": float(npz["final_loss"]),
                    "run_dir": result_dir.name,
                    "J_sem": float(npz["J_sem"]) if "J_sem" in npz.files else None,
                    "J_mean": float(npz["J_mean"]) if "J_mean" in npz.files else None,
                }

            results.append(result)

            # Compute theory for comparison
            J_theory = compute_theory_current(density, k_bar_target)
            J_err = (result["J"] - J_theory) / J_theory * 100 if J_theory > 0 else 0

            print(
                f"  {dir_name}: N={N}, rho={density:.4f}, J={result['J']:.6f} "
                f"(theory: {J_theory:.6f}, err: {J_err:+.1f}%), CV={result['rate_cv']:.4f}"
            )

        except Exception as e:
            print(f"  {dir_name}: ERROR loading - {e}")
            failed.append(dir_name)
            results.append(None)

    # Save collected results
    results_file = output_dir / "collected_results.pkl"
    with open(results_file, "wb") as f:
        pickle.dump(
            {
                "results": results,
                "L": L,
                "k_bar_target": k_bar_target,
                "n_successful": len([r for r in results if r is not None]),
                "n_failed": len(failed),
            },
            f,
        )
    print(f"\nCollected results saved to: {results_file}")

    # Save as DataFrame
    successful = [r for r in results if r is not None]
    if successful:
        df = pd.DataFrame(
            [
                {
                    "N": r["N"],
                    "density": r["density"],
                    "J": r["J"],
                    "J_theory": compute_theory_current(r["density"], k_bar_target),
                    "k_bar": r["k_bar"],
                    "rate_sum": r["rate_sum"],
                    "rate_cv": r["rate_cv"],
                    "J_sem": r.get("J_sem"),
                    "loss": r["loss"],
                }
                for r in successful
            ]
        )
        df["J_error_pct"] = (df["J"] - df["J_theory"]) / df["J_theory"] * 100
        df = df.sort_values("density")
        df.to_csv(output_dir / "df_fundamental_diagram.csv", index=False)
        print(f"DataFrame saved to: {output_dir / 'df_fundamental_diagram.csv'}")

    # Generate plots
    plot_fundamental_diagram(results, output_dir, L, k_bar_target)
    plot_rate_profiles(results, output_dir, L, k_bar_target)
    plot_rate_uniformity_vs_density(results, output_dir)

    # Save comprehensive TXT summary
    save_fundamental_diagram_summary_txt(results, output_dir, L, k_bar_target)

    # Print summary table
    print("\n" + "=" * 100)
    print("FUNDAMENTAL DIAGRAM SUMMARY")
    print("=" * 100)
    print(
        f"{'N':>5} {'rho':>8} {'J':>12} {'J_theory':>12} {'J_err%':>10} {'k_bar':>10} {'rate_cv':>10} {'Status':>8}"
    )
    print("-" * 100)
    for r in results:
        if r is not None:
            J_theory = compute_theory_current(r["density"], k_bar_target)
            J_err = (r["J"] - J_theory) / J_theory * 100 if J_theory > 0 else 0
            print(
                f"{r['N']:>5} {r['density']:>8.4f} {r['J']:>12.6f} {J_theory:>12.6f} "
                f"{J_err:>+10.2f} {r['k_bar']:>10.4f} {r['rate_cv']:>10.4f} {'OK':>8}"
            )
        else:
            print(
                f"{'N/A':>5} {'N/A':>8} {'N/A':>12} {'N/A':>12} "
                f"{'N/A':>10} {'N/A':>10} {'N/A':>10} {'FAILED':>8}"
            )
    print("=" * 100)
    print(f"\nSuccessful: {len(successful)}/{len(results)}")

    if failed:
        print(f"Failed directories: {failed}")


if __name__ == "__main__":
    main()
