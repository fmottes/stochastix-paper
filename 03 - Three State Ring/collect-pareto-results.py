#!/usr/bin/env python
"""
Collect results from SLURM job array runs and generate Pareto front plot.
Run this after all jobs have completed.
"""

import argparse
import importlib.util
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


def compute_theory_predictions(sigma: float, K_tot: float = 1.0) -> dict:
    """
    Compute theoretical predictions for the symmetric 3-state ring at a given sigma.

    For the symmetric ring:
    - J(F) = (K_tot/9) * tanh(F/2)
    - sigma = J * 3*F
    - k+ = K_tot / (3*(1 + exp(-F)))
    - k- = K_tot / (3*(1 + exp(F)))

    Args:
        sigma: Entropy production rate
        K_tot: Total rate constraint

    Returns:
        Dictionary with F, J_theory, k_plus_theory, k_minus_theory
    """
    if sigma <= 0:
        return {
            "F": 0.0,
            "J_theory": 0.0,
            "k_plus_theory": K_tot / 6.0,
            "k_minus_theory": K_tot / 6.0,
        }

    # Define the function to find root: sigma(F) - sigma_target = 0
    def sigma_residual(F):
        J = (K_tot / 9.0) * np.tanh(F / 2.0)
        return J * 3.0 * F - sigma

    # Find F by root-finding
    # For very small sigma, F is small; for large sigma, F can be large
    # sigma_max at F->inf is (K_tot/9) * 1 * 3*F -> inf, so we need upper bound
    # At F=0.01: sigma ~ (K_tot/9) * (0.005) * 0.03 ~ very small
    # At F=20: sigma ~ (K_tot/9) * 1 * 60 ~ 6.7 for K_tot=1

    # Find appropriate bracket
    F_min = 1e-6
    F_max = 50.0

    # Check if sigma is achievable
    sigma_at_max = (K_tot / 9.0) * np.tanh(F_max / 2.0) * 3.0 * F_max
    if sigma > sigma_at_max:
        # Use the max F
        F = F_max
    else:
        try:
            F = brentq(sigma_residual, F_min, F_max)
        except ValueError:
            # Fallback: use interpolation
            F_grid = np.linspace(F_min, F_max, 10000)
            J_grid = (K_tot / 9.0) * np.tanh(F_grid / 2.0)
            sigma_grid = J_grid * 3.0 * F_grid
            idx = np.argmin(np.abs(sigma_grid - sigma))
            F = F_grid[idx]

    # Compute theory predictions at this F
    J_theory = (K_tot / 9.0) * np.tanh(F / 2.0)
    k_plus_theory = K_tot / (3.0 * (1.0 + np.exp(-F)))
    k_minus_theory = K_tot / (3.0 * (1.0 + np.exp(F)))

    return {
        "F": F,
        "J_theory": J_theory,
        "k_plus_theory": k_plus_theory,
        "k_minus_theory": k_minus_theory,
    }


def save_pareto_summary_txt(results: list, output_dir: Path, K_tot_target: float = 1.0):
    """
    Save a comprehensive TXT summary of the Pareto front with theory comparisons.

    Includes achieved values, theory predictions, and percent relative errors.
    """
    # Filter out failed runs
    successful = [r for r in results if r is not None]

    if len(successful) == 0:
        print("No successful runs to save!")
        return

    # Sort by sigma_achieved
    successful = sorted(successful, key=lambda r: r["sigma_achieved"])

    output_file = output_dir / "pareto_summary.txt"

    with open(output_file, "w") as f:
        # Header
        f.write("=" * 200 + "\n")
        f.write("COMPREHENSIVE PARETO FRONT SUMMARY\n")
        f.write(f"K_tot_target = {K_tot_target:.6f}\n")
        f.write(f"Number of successful runs: {len(successful)}\n")
        f.write("=" * 200 + "\n\n")

        # Column headers - main quantities
        f.write("MAIN QUANTITIES\n")
        f.write("-" * 200 + "\n")
        header1 = (
            f"{'idx':>4} | "
            f"{'sigma_target':>12} | "
            f"{'sigma_ach':>12} | "
            f"{'sigma_err%':>10} | "
            f"{'J_achieved':>12} | "
            f"{'J_theory':>12} | "
            f"{'J_err%':>10} | "
            f"{'K_tot_ach':>10} | "
            f"{'K_tot_err%':>10} | "
            f"{'F_theory':>10} | "
            f"{'loss':>12}"
        )
        f.write(header1 + "\n")
        f.write("-" * 200 + "\n")

        for idx, r in enumerate(successful):
            # Compute theory predictions at achieved sigma
            theory = compute_theory_predictions(r["sigma_achieved"], K_tot_target)

            # Relative errors (as percentages)
            sigma_rel_err = (
                (r["sigma_achieved"] - r["sigma_target"]) / r["sigma_target"] * 100.0
            )
            J_rel_err = (r["J"] - theory["J_theory"]) / theory["J_theory"] * 100.0
            K_tot_rel_err = (r["K_tot"] - K_tot_target) / K_tot_target * 100.0

            line = (
                f"{idx:>4} | "
                f"{r['sigma_target']:>12.6f} | "
                f"{r['sigma_achieved']:>12.6f} | "
                f"{sigma_rel_err:>+10.2f} | "
                f"{r['J']:>12.6f} | "
                f"{theory['J_theory']:>12.6f} | "
                f"{J_rel_err:>+10.2f} | "
                f"{r['K_tot']:>10.6f} | "
                f"{K_tot_rel_err:>+10.2f} | "
                f"{theory['F']:>10.4f} | "
                f"{r['loss']:>12.6f}"
            )
            f.write(line + "\n")

        f.write("\n\n")

        # Individual rates section
        f.write(
            "INDIVIDUAL RATES (forward: k12+, k23+, k31+; backward: k12-, k23-, k31-)\n"
        )
        f.write("-" * 200 + "\n")
        header2 = (
            f"{'idx':>4} | "
            f"{'k12+':>10} | "
            f"{'k23+':>10} | "
            f"{'k31+':>10} | "
            f"{'k12-':>10} | "
            f"{'k23-':>10} | "
            f"{'k31-':>10} | "
            f"{'k+_theory':>10} | "
            f"{'k-_theory':>10}"
        )
        f.write(header2 + "\n")
        f.write("-" * 200 + "\n")

        for idx, r in enumerate(successful):
            rates = np.asarray(r["rates"])
            theory = compute_theory_predictions(r["sigma_achieved"], K_tot_target)

            # rates order: [k12+, k23+, k31+, k12-, k23-, k31-]
            line = (
                f"{idx:>4} | "
                f"{rates[0]:>10.6f} | "
                f"{rates[1]:>10.6f} | "
                f"{rates[2]:>10.6f} | "
                f"{rates[3]:>10.6f} | "
                f"{rates[4]:>10.6f} | "
                f"{rates[5]:>10.6f} | "
                f"{theory['k_plus_theory']:>10.6f} | "
                f"{theory['k_minus_theory']:>10.6f}"
            )
            f.write(line + "\n")

        f.write("\n\n")

        # Rate relative errors section
        f.write(
            "RATE RELATIVE ERRORS (%) - individual rate vs symmetric theory prediction\n"
        )
        f.write("-" * 200 + "\n")
        header3 = (
            f"{'idx':>4} | "
            f"{'k12+_err%':>10} | "
            f"{'k23+_err%':>10} | "
            f"{'k31+_err%':>10} | "
            f"{'k12-_err%':>10} | "
            f"{'k23-_err%':>10} | "
            f"{'k31-_err%':>10} | "
            f"{'avg_k+_err%':>12} | "
            f"{'avg_k-_err%':>12}"
        )
        f.write(header3 + "\n")
        f.write("-" * 200 + "\n")

        for idx, r in enumerate(successful):
            rates = np.asarray(r["rates"])
            theory = compute_theory_predictions(r["sigma_achieved"], K_tot_target)

            # Rate relative errors
            k_plus_errs = [
                (rates[i] - theory["k_plus_theory"]) / theory["k_plus_theory"] * 100.0
                for i in range(3)
            ]
            k_minus_errs = [
                (rates[i + 3] - theory["k_minus_theory"])
                / theory["k_minus_theory"]
                * 100.0
                for i in range(3)
            ]

            avg_k_plus_err = np.mean(k_plus_errs)
            avg_k_minus_err = np.mean(k_minus_errs)

            line = (
                f"{idx:>4} | "
                f"{k_plus_errs[0]:>+10.2f} | "
                f"{k_plus_errs[1]:>+10.2f} | "
                f"{k_plus_errs[2]:>+10.2f} | "
                f"{k_minus_errs[0]:>+10.2f} | "
                f"{k_minus_errs[1]:>+10.2f} | "
                f"{k_minus_errs[2]:>+10.2f} | "
                f"{avg_k_plus_err:>+12.2f} | "
                f"{avg_k_minus_err:>+12.2f}"
            )
            f.write(line + "\n")

        f.write("\n\n")

        # Summary statistics
        f.write("SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")

        # Collect all errors for statistics
        all_J_errs = []
        all_K_tot_errs = []
        all_sigma_errs = []

        for r in successful:
            theory = compute_theory_predictions(r["sigma_achieved"], K_tot_target)
            sigma_rel_err = (
                (r["sigma_achieved"] - r["sigma_target"]) / r["sigma_target"] * 100.0
            )
            J_rel_err = (r["J"] - theory["J_theory"]) / theory["J_theory"] * 100.0
            K_tot_rel_err = (r["K_tot"] - K_tot_target) / K_tot_target * 100.0

            all_sigma_errs.append(sigma_rel_err)
            all_J_errs.append(J_rel_err)
            all_K_tot_errs.append(K_tot_rel_err)

        all_sigma_errs = np.array(all_sigma_errs)
        all_J_errs = np.array(all_J_errs)
        all_K_tot_errs = np.array(all_K_tot_errs)

        f.write(
            f"{'Quantity':<20} | {'Mean err%':>12} | {'Std err%':>12} | {'Min err%':>12} | {'Max err%':>12}\n"
        )
        f.write("-" * 80 + "\n")
        f.write(
            f"{'sigma (vs target)':<20} | "
            f"{np.mean(all_sigma_errs):>+12.4f} | "
            f"{np.std(all_sigma_errs):>12.4f} | "
            f"{np.min(all_sigma_errs):>+12.4f} | "
            f"{np.max(all_sigma_errs):>+12.4f}\n"
        )
        f.write(
            f"{'J (vs theory)':<20} | "
            f"{np.mean(all_J_errs):>+12.4f} | "
            f"{np.std(all_J_errs):>12.4f} | "
            f"{np.min(all_J_errs):>+12.4f} | "
            f"{np.max(all_J_errs):>+12.4f}\n"
        )
        f.write(
            f"{'K_tot (vs target)':<20} | "
            f"{np.mean(all_K_tot_errs):>+12.4f} | "
            f"{np.std(all_K_tot_errs):>12.4f} | "
            f"{np.min(all_K_tot_errs):>+12.4f} | "
            f"{np.max(all_K_tot_errs):>+12.4f}\n"
        )

        f.write("\n" + "=" * 200 + "\n")
        f.write("Notes:\n")
        f.write(
            "  - sigma_err%: (sigma_achieved - sigma_target) / sigma_target * 100\n"
        )
        f.write(
            "  - J_err%: (J_achieved - J_theory) / J_theory * 100 (theory at achieved sigma)\n"
        )
        f.write(
            "  - K_tot_err%: (K_tot_achieved - K_tot_target) / K_tot_target * 100\n"
        )
        f.write("  - Rate errors: (rate_achieved - rate_theory) / rate_theory * 100\n")
        f.write("  - Theory predictions assume optimal symmetric 3-state ring\n")
        n_avg = successful[0].get("avg_last_n", 1)
        f.write(
            f"  - Final fitted rates and K_tot are the parameters averaged over the last {n_avg} "
            "training epoch(s);\n"
            f"    achieved sigma, J and loss are averaged over the same {n_avg} epoch(s)\n"
        )
        f.write(
            "  - F_theory is the cycle affinity per edge (total affinity A = 3*F)\n"
        )
        f.write("=" * 200 + "\n")

    print(f"Comprehensive summary saved to: {output_file}")


def plot_pareto_front(results: list, output_dir: Path, K_tot_target: float = 1.0):
    """
    Plot the Pareto front from collected results with error bars.
    """
    # Filter out failed runs
    results = [r for r in results if r is not None]

    if len(results) == 0:
        print("No successful runs to plot!")
        return

    # Extract data
    sigma_achieved = np.array([r["sigma_achieved"] for r in results])
    J_values = np.array([r["J"] for r in results])
    sigma_targets = np.array([r["sigma_target"] for r in results])

    # Extract uncertainty data (SEM, may be None for older runs)
    J_sem = np.array([r.get("J_sem") for r in results])
    sigma_sem = np.array([r.get("sigma_sem") for r in results])

    # Check if uncertainty data is available
    has_uncertainty = not any(v is None for v in J_sem)

    # Sort by sigma for clean plotting
    sort_idx = np.argsort(sigma_achieved)
    sigma_achieved = sigma_achieved[sort_idx]
    J_values = J_values[sort_idx]
    sigma_targets = sigma_targets[sort_idx]
    if has_uncertainty:
        J_sem = J_sem[sort_idx]
        sigma_sem = sigma_sem[sort_idx]

    # Theoretical curve (symmetric ring)
    F_grid = np.linspace(0.1, 10.0, 1000)
    J_theory = (K_tot_target / 9.0) * np.tanh(F_grid / 2.0)
    sigma_theory = J_theory * (3.0 * F_grid)

    # Create figure with two panels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Use SEM for symmetric error bars if available
    if has_uncertainty:
        yerr = J_sem
        xerr = sigma_sem
    else:
        yerr = None
        xerr = None

    # LINEAR SCALE
    ax1.plot(
        sigma_theory,
        J_theory,
        color="red",
        linewidth=2.5,
        label=f"Theory (symmetric ring, $K_{{\\rm tot}}={K_tot_target:.3f}$)",
    )
    ax1.errorbar(
        sigma_achieved,
        J_values,
        yerr=yerr,
        xerr=xerr,
        fmt="o",
        markersize=8,
        color="dodgerblue",
        markeredgecolor="black",
        markeredgewidth=1.5,
        capsize=3,
        elinewidth=1.5,
        zorder=5,
        label="Optimized points (± SEM)" if has_uncertainty else "Optimized points",
    )
    ax1.plot(
        sigma_achieved,
        J_values,
        "b--",
        alpha=0.5,
        linewidth=1,
    )

    ax1.set_xlabel(r"Entropy production $\sigma$", fontsize=12)
    ax1.set_ylabel(r"Cycle current $J$ (cycles/time)", fontsize=12)
    ax1.set_title("Pareto Front (Linear Scale)", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    # LOG-LOG SCALE
    ax2.plot(
        sigma_theory,
        J_theory,
        color="red",
        linewidth=2.5,
        label=f"Theory (symmetric ring, $K_{{\\rm tot}}={K_tot_target:.3f}$)",
    )
    ax2.errorbar(
        sigma_achieved,
        J_values,
        yerr=yerr,
        xerr=xerr,
        fmt="o",
        markersize=8,
        color="dodgerblue",
        markeredgecolor="black",
        markeredgewidth=1.5,
        capsize=3,
        elinewidth=1.5,
        zorder=5,
        label="Optimized points (± SEM)" if has_uncertainty else "Optimized points",
    )
    ax2.plot(
        sigma_achieved,
        J_values,
        "b--",
        alpha=0.5,
        linewidth=1,
    )

    ax2.set_xlabel(r"Entropy production $\sigma$", fontsize=12)
    ax2.set_ylabel(r"Cycle current $J$ (cycles/time)", fontsize=12)
    ax2.set_title("Pareto Front (Log-Log Scale)", fontsize=14)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    plt.tight_layout()
    plt.savefig(output_dir / "pareto-front.pdf")
    plt.close()

    print(f"\nPareto front plot saved to: {output_dir / 'pareto-front.pdf'}")


def find_latest_output_dir() -> Path:
    """Find the highest-indexed pareto_results directory."""
    cwd = Path.cwd()

    # Look for pareto_results and pareto_results_N directories
    candidates = list(cwd.glob("pareto_results")) + list(cwd.glob("pareto_results_*"))

    if not candidates:
        return None

    # Sort by index (base pareto_results = -1, pareto_results_1 = 1, etc.)
    def get_idx(p):
        if p.name == "pareto_results":
            return -1
        try:
            return int(p.name.replace("pareto_results_", ""))
        except ValueError:
            return -2

    candidates = [c for c in candidates if c.is_dir()]
    if not candidates:
        return None

    return max(candidates, key=get_idx)


_TRAINING_MODULE = None


def _training_module():
    """Import single-3-states-loop.py (hyphenated name) for its model/current helpers."""
    global _TRAINING_MODULE
    if _TRAINING_MODULE is None:
        path = Path(__file__).resolve().parent / "single-3-states-loop.py"
        spec = importlib.util.spec_from_file_location("single_3_states_loop", path)
        _TRAINING_MODULE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_TRAINING_MODULE)  # also enables jax x64, as in training
    return _TRAINING_MODULE


def resimulate_uncertainty(rates, hyperparameters, n_resim, seed):
    """
    Resimulate n_resim trajectories at the given (final fitted) rates and return
    mean/std/SEM of J and sigma, computed exactly as in single-3-states-loop.py.

    rates: [k12+, k23+, k31+, k12-, k23-, k31-] (actual rates, not logs)
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import stochastix as stx

    m = _training_module()
    log_rates = jnp.log(jnp.asarray(rates, dtype=jnp.float64))
    log_rates_forward, log_rates_backward = log_rates[:3], log_rates[3:]
    model = stx.StochasticModel(
        m.build_3state_ring(log_rates_forward, log_rates_backward),
        solver=stx.DifferentiableDirect(),
        T=hyperparameters["T_sim"],
        max_steps=hyperparameters["max_steps_per_sim"],
    )
    x0 = jnp.zeros(model.network.n_species).at[0].set(1.0)
    keys = jax.random.split(jax.random.PRNGKey(seed), n_resim)
    sims = eqx.filter_vmap(lambda k: model(k, x0, save_propensities=False))(keys)

    J = eqx.filter_vmap(m.compute_current)(sims)
    sigma = J * m.compute_affinity(log_rates_forward, log_rates_backward)
    J_std, sigma_std = float(jnp.std(J)), float(jnp.std(sigma))
    return {
        "n_resim": n_resim,
        "seed": seed,
        # Fraction of trajectories that used every step before reaching T. (stochastix's
        # time_overflow flag is not used: with save_propensities=False it also fires when the
        # final time, rebuilt by summing waiting times, lands ~1e-13 below T.)
        "hit_max_steps_frac": float(
            jnp.mean((sims.reactions >= 0).sum(axis=-1) >= hyperparameters["max_steps_per_sim"])
        ),
        "J_mean": float(jnp.mean(J)),
        "J_std": J_std,
        "J_sem": J_std / float(jnp.sqrt(n_resim)),
        "sigma_mean": float(jnp.mean(sigma)),
        "sigma_std": sigma_std,
        "sigma_sem": sigma_std / float(jnp.sqrt(n_resim)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Collect results from SLURM job array and generate Pareto plot"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory with results. If not specified, uses latest pareto_results* dir",
    )
    parser.add_argument(
        "--avg-last-n",
        type=int,
        default=100,
        help="Report sigma, J, K_tot, rates and loss as the mean over the last N training "
        "epochs instead of the final epoch's single-batch estimate (default: 100; "
        "1 = final epoch only)",
    )
    parser.add_argument(
        "--n-resim",
        type=int,
        default=500,
        help="Trajectories resimulated at the final fitted (averaged) rates for the "
        "J/sigma uncertainty estimates (default: 500, as in training; 0 = keep the "
        "training-time estimates, which used the last-epoch rates)",
    )
    parser.add_argument(
        "--resim-seed",
        type=int,
        default=0,
        help="Base PRNG seed for the resimulation (sigma point i uses seed + i; default: 0)",
    )
    args = parser.parse_args()
    if args.avg_last_n < 1:
        parser.error("--avg-last-n must be >= 1")
    if args.n_resim < 0:
        parser.error("--n-resim must be >= 0")

    if args.output_dir is None:
        output_dir = find_latest_output_dir()
        if output_dir is None:
            print("ERROR: No pareto_results* directories found")
            return
        print(f"Using latest output directory: {output_dir}")
    else:
        output_dir = Path(args.output_dir).resolve()

    if not output_dir.exists():
        print(f"ERROR: Output directory {output_dir} does not exist")
        return

    # Find all sigma directories
    sigma_dirs = sorted(p for p in output_dir.glob("sigma_*") if p.is_dir())

    if len(sigma_dirs) == 0:
        print(f"ERROR: No sigma_* directories found in {output_dir}")
        return

    print(f"Found {len(sigma_dirs)} result directories")

    results = []
    failed = []

    for sigma_dir in sigma_dirs:
        sigma_str = sigma_dir.name.replace("sigma_", "")
        try:
            sigma_target = float(sigma_str)
        except ValueError:
            print(f"  Skipping {sigma_dir.name}: invalid sigma format")
            continue

        results_file = sigma_dir / "optimization_results.pkl"

        if not results_file.exists():
            print(f"  {sigma_dir.name}: MISSING results file")
            failed.append(sigma_target)
            results.append(None)
            continue

        try:
            with open(results_file, "rb") as f:
                data = pickle.load(f)

            # Final fitted values: rates and K_tot are the parameters averaged over the last
            # N epochs; sigma, J and loss (single-batch estimates that fluctuate from epoch
            # to epoch) are averaged over the same window.
            history = data["history"]
            n_avg = min(args.avg_last_n, len(history["loss"]))

            def tail_mean(key):
                return np.asarray(history[key])[-n_avg:].mean(axis=0)

            result = {
                "sigma_target": sigma_target,
                "sigma_achieved": float(tail_mean("sigma_hat")),
                "J": float(tail_mean("J_hat_exact")),
                "rates": tail_mean("rates"),
                "K_tot": float(tail_mean("K_tot")),
                "loss": float(tail_mean("loss")),
                "avg_last_n": n_avg,
                "run_dir": sigma_dir.name,
            }

            # Uncertainty (SEM): resimulate at the final fitted (averaged) rates so the
            # statistics describe the reported model; fall back to training-time estimates.
            if args.n_resim > 0:
                unc = resimulate_uncertainty(
                    result["rates"],
                    data["hyperparameters"],
                    args.n_resim,
                    args.resim_seed + len(results),
                )
                result["uncertainty"] = unc
                result["J_sem"] = unc["J_sem"]
                result["sigma_sem"] = unc["sigma_sem"]
            elif "uncertainty" in data:
                unc = data["uncertainty"]
                result["J_sem"] = unc.get("J_sem")
                result["sigma_sem"] = unc.get("sigma_sem")
            else:
                result["J_sem"] = None
                result["sigma_sem"] = None

            results.append(result)
            print(
                f"  {sigma_dir.name}: J={result['J']:.6f}, σ={result['sigma_achieved']:.6f}"
            )

        except Exception as e:
            print(f"  {sigma_dir.name}: ERROR loading - {e}")
            failed.append(sigma_target)
            results.append(None)

    # Save collected results
    results_file = output_dir / "pareto_results.pkl"
    with open(results_file, "wb") as f:
        pickle.dump(
            {
                "results": results,
                "n_successful": len([r for r in results if r is not None]),
                "n_failed": len(failed),
            },
            f,
        )
    print(f"\nCollected results saved to: {results_file}")

    # Plot Pareto front
    plot_pareto_front(results, output_dir)

    # Save comprehensive TXT summary
    save_pareto_summary_txt(results, output_dir)

    # Print summary table
    successful = [r for r in results if r is not None]

    print("\n" + "=" * 70)
    print("PARETO FRONT SUMMARY")
    print("=" * 70)
    print(f"{'σ_target':>12} {'σ_achieved':>12} {'J':>12} {'K_tot':>12} {'Status':>10}")
    print("-" * 70)
    for r in results:
        if r is not None:
            print(
                f"{r['sigma_target']:>12.6f} {r['sigma_achieved']:>12.6f} "
                f"{r['J']:>12.6f} {r['K_tot']:>12.4f} {'OK':>10}"
            )
        else:
            print(f"{'N/A':>12} {'N/A':>12} {'N/A':>12} {'N/A':>12} {'FAILED':>10}")
    print("=" * 70)
    print(f"\nSuccessful: {len(successful)}/{len(results)}")

    if failed:
        print(f"Failed sigma values: {failed}")


if __name__ == "__main__":
    main()
