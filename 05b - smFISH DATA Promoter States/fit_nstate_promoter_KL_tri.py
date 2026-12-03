"""Fit N-State Promoter Models to Li & Neuert 2019 smFISH Data

Companion to ../05 - smFISH DATA (4-state promoter) and ../05a - smFISH DATA Telegraph
(2-state promoter): identical data, time points, loss, optimizer and hyperparameters, but
the number of promoter states N is a command-line argument (--n-states). Used to compare
the fit quality of N = 2 (telegraph), 3, 4, 5 and 6 promoter states as a demonstration.

We fit only the rising phase (0-20 min) with constant rates (1/min), where the Hog1
signal is active.

Model structure (linear chain, transcription from the last state):
    S1 ↔ S2 ↔ ... ↔ SN
                    ↓
                 SN + RNA
    RNA → ∅  (degradation)

N = 2 is the telegraph model and N = 4 is the 4-state model of experiment 05 (same
reaction order and initialization, so those two fits reproduce 05a and 05).

Data source: Li & Neuert 2019 smFISH data (STL1_04M_nuclear)
Approach: Constant-rate model fitted to rising phase using histogram matching. Rates in 1/min, time in minutes.
"""

import argparse
import json
import os
import pickle
from datetime import datetime
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as rng
import matplotlib.pyplot as plt
import numpy as np
import optax
import pandas as pd
import stochastix as stx
from stochastix import Reaction, ReactionNetwork
from stochastix.analysis import kde_triangular
from stochastix.kinetics import MassAction
from tqdm import tqdm

# Simulate past the observation time so stochastix's adaptive time kernel sees events on
# both sides of it (otherwise its gradient is one-sided). Forward values at T are unchanged.
T_SIM_FACTOR = 1.5

# Enable 64-bit precision
# jax.config.update("jax_enable_x64", True)

# ==============================================================================
# Data Loading
# ==============================================================================


def load_smfish_data(
    data_dir: Path,
    time_points_to_fit: list = None,
    replicate: int = None,
    filter_min_count: int = 10,
    bw_multiplier: float = 1.0,
):
    """
    Load Li & Neuert 2019 smFISH data (STL1_04M_nuclear).

    Args:
        data_dir: Path to data directory containing the 3 replicate CSV files
        time_points_to_fit: List of time points (in minutes) to include in fitting.
                           If None, uses all available time points.
        replicate: Replicate to use (1, 2, or 3). If None, merge all.
        filter_min_count: Filter out right-tail bins with probability < filter_min_count/n_samples
                          for fitting purposes. Full distributions are retained for plotting.

    Returns:
        Dictionary with:
        - 'time_points': Array of time points in minutes
        - 'counts_list': List of raw RNA counts for each time point
        - 'n_cells': List of number of cells per time point
        - 'target_pdfs': List of (grid, pdf) for fitting (filtered)
        - 'min_max_vals': List of (min, max) for fitting (filtered)
        - 'n_grid_points': List of grid sizes for fitting (filtered)
        - 'target_pdfs_full': List of (grid, pdf) for plotting (full)
        - 'min_max_vals_full': List of (min, max) for plotting (full)
        - 'n_grid_points_full': List of grid sizes for plotting (full)
    """
    # Define column names (time points in minutes)
    all_time_points = np.array(
        [0, 1, 2, 4, 6, 8, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]
    )

    # Load all three replicates
    rep_files = [
        "Result_Exp2_rep1_RNA_TMR_nuclear.csv",
        "Result_Exp2_rep2_RNA_TMR_nuclear.csv",
        "Result_Exp2_rep3_RNA_TMR_nuclear.csv",
    ]

    all_data = []
    for rep_file in rep_files:
        df = pd.read_csv(data_dir / rep_file)
        # Remove any columns containing "NaN" in the column name
        df = df.loc[:, ~df.columns.str.contains("NaN", na=False)]
        # Rename columns to remove "min" suffix and convert to int
        df.columns = [int(col.replace("min", "")) for col in df.columns]

        # Add replicate identifier
        # Extract replicate number (e.g., "rep1" -> 1)
        df["replicate"] = int(rep_file.split("_")[2].replace("rep", ""))

        all_data.append(df)

    # Concatenate all replicates
    combined_data = pd.concat(all_data, axis=0, ignore_index=True)

    # Filter by replicate if specified
    if replicate is not None:
        combined_data = combined_data[combined_data["replicate"] == replicate]

    # Filter to selected time points if specified
    if time_points_to_fit is not None:
        time_points = np.array(time_points_to_fit)
        data_subset = combined_data[time_points]
    else:
        time_points = all_time_points
        data_subset = combined_data

    # extract counts for each timepoint, drop nans
    counts_list = [data_subset[t].dropna().values for t in time_points]

    n_cells_per_time = [len(counts) for counts in counts_list]

    # Compute FULL histogram for each time point (for presentation/plotting, exact bw=1.0)
    # Use fixed grid: min=0, max=10, 11 points
    target_pdfs_full = [
        kde_triangular(
            jnp.array(counts),
            n_grid_points=11,
            min_max_vals=(0, 10),
            density=True,
            bw_multiplier=1.0,
        )
        for counts in counts_list
    ]

    min_max_vals_full = [
        (grid[0], grid[-1]) for (grid, pdf) in target_pdfs_full
    ]  # min max values (full)

    n_grid_points_full = [len(grid) for (grid, pdf) in target_pdfs_full]

    # Compute target histograms for training with the same bw_multiplier used by the loss
    target_pdfs_train = [
        kde_triangular(
            jnp.array(counts),
            n_grid_points=11,
            min_max_vals=(0, 10),
            density=True,
            bw_multiplier=bw_multiplier,
        )
        for counts in counts_list
    ]

    # Compute FILTERED grids for fitting:
    # Filter out right-tail bins where probability < filter_min_count / n_samples
    target_pdfs = []
    min_max_vals = []
    n_grid_points = []

    for i, (grid, pdf) in enumerate(target_pdfs_train):
        n_samples = n_cells_per_time[i]
        prob_threshold = filter_min_count / n_samples

        # Find the first bin in the right tail with probability < threshold
        # (Scan from right to left to find where to cut)
        # Actually, scan from left to right and find the first bin < threshold
        cutoff_idx = len(pdf)  # default: keep all
        for j in range(len(pdf)):
            if pdf[j] < prob_threshold:
                cutoff_idx = j
                break

        # Keep at least one bin
        cutoff_idx = max(cutoff_idx, 1)

        filtered_grid = grid[:cutoff_idx]
        filtered_pdf = pdf[:cutoff_idx]
        # Renormalize the filtered PDF
        filtered_pdf = filtered_pdf / jnp.sum(filtered_pdf)

        target_pdfs.append((filtered_grid, filtered_pdf))
        min_max_vals.append((float(filtered_grid[0]), float(filtered_grid[-1])))
        n_grid_points.append(len(filtered_grid))

    return {
        "time_points": time_points,
        "counts_list": counts_list,
        "n_cells": n_cells_per_time,
        # Filtered for fitting
        "target_pdfs": target_pdfs,
        "min_max_vals": min_max_vals,
        "n_grid_points": n_grid_points,
        # Full for plotting
        "target_pdfs_full": target_pdfs_full,
        "min_max_vals_full": min_max_vals_full,
        "n_grid_points_full": n_grid_points_full,
    }


# ==============================================================================
# Model Construction
# ==============================================================================


def rate_names(n_states: int) -> list:
    """Parameter names in reaction order: k12, k21, k23, k32, ..., k_tx, k_deg."""
    names = []
    for i in range(1, n_states):
        names += [f"k{i}{i + 1}", f"k{i + 1}{i}"]
    return names + ["k_tx", "k_deg"]


def build_nstate_network(
    n_states: int,
    log_switch_rates,
    log_k_tx: float,
    log_k_deg: float,
) -> ReactionNetwork:
    """
    Build an N-state linear-chain promoter model ReactionNetwork.

    Species: S1, ..., SN, RNA

    Reactions (in this order):
        Si → Si+1       (k_{i,i+1}),  i = 1..N-1
        Si+1 → Si       (k_{i+1,i})
        SN → SN + RNA   (k_tx: transcription)
        RNA → ∅         (k_deg: degradation)

    Args:
        n_states: Number of promoter states N (>= 2; N <= 9 keeps species names sortable)
        log_switch_rates: 2*(N-1) log switching rates, ordered k12, k21, k23, k32, ...
        log_k_tx, log_k_deg: Log of rate constants (1/min)

    Returns:
        ReactionNetwork with 2*(N-1) + 2 reactions
    """
    assert 2 <= n_states <= 9, "n_states must be between 2 and 9"
    assert len(log_switch_rates) == 2 * (n_states - 1)
    reactions = []
    for i in range(1, n_states):
        reactions.append(
            Reaction(
                f"S{i} -> S{i + 1}",
                MassAction(log_switch_rates[2 * (i - 1)], transform=jnp.exp),
                name=f"k{i}{i + 1}",
            )
        )
        reactions.append(
            Reaction(
                f"S{i + 1} -> S{i}",
                MassAction(log_switch_rates[2 * (i - 1) + 1], transform=jnp.exp),
                name=f"k{i + 1}{i}",
            )
        )
    reactions.append(
        Reaction(
            f"S{n_states} -> S{n_states} + RNA",
            MassAction(log_k_tx, transform=jnp.exp),
            name="transcription",
        )
    )
    reactions.append(
        Reaction(
            "RNA -> 0",
            MassAction(log_k_deg, transform=jnp.exp),
            name="degradation",
        )
    )

    return ReactionNetwork(reactions)


def create_initial_state(network: ReactionNetwork) -> jax.Array:
    """
    Create initial state: all cells in S1 with RNA=0.

    Args:
        network: ReactionNetwork

    Returns:
        Initial state array [RNA=0, S1=1, S2=0, ..., SN=0]
    """
    n_states = len(network.species) - 1
    # Species ordering (alphabetical): RNA, S1, ..., SN
    expected_species = ("RNA",) + tuple(f"S{i}" for i in range(1, n_states + 1))
    assert network.species == expected_species, (
        f"Species ordering mismatch.\n"
        f"Expected: {expected_species}\n"
        f"Got: {network.species}"
    )

    # Initial state: S1=1, all others=0
    x0 = jnp.zeros(n_states + 1).at[1].set(1.0)  # [RNA, S1, ..., SN]
    return x0


def extract_log_rates_from_model(model):
    """
    Extract log-rates from a StochasticModel.

    Returns:
        Dictionary with keys k12, k21, ..., k_tx, k_deg (log of rates in 1/min)
    """
    reactions = model.network.reactions
    n_states = len(model.network.species) - 1
    names = rate_names(n_states)
    assert len(names) == len(reactions)
    return {name: jnp.asarray(r.kinetics.k) for name, r in zip(names, reactions)}


def extract_rates_from_model(model):
    """
    Extract actual rates (exponentiated log-rates) from a StochasticModel.
    Units: 1/min.
    """
    log_rates = extract_log_rates_from_model(model)
    return {k: jnp.exp(v) for k, v in log_rates.items()}


# ==============================================================================
# Differentiable Histogram Utilities
# ==============================================================================
# Using kde_triangular from stochastix.analysis module
# It is assumed kde_triangular returns (grid, pdf)


# ==============================================================================
# Loss Function
# ==============================================================================


def loss_fn(
    model,
    x0: jax.Array,
    sim_keys: jax.Array,
    baseline_keys: jax.Array,
    target_pdfs_list: list,  # List of Precomputed target PDFs (smoothed), each shape (n_bins_t,)
    time_points: jax.Array,
    min_max_vals_list: list,  # List of (min, max) tuples
    n_grid_points_list: list,  # List of ints
    n_cells_list: list,  # List of ints (number of observed cells per time point)
    bw_multiplier: float = 1.5,
):
    """
    Multi-timepoint histogram matching loss.

    Approach:
    1. Simulate a single batch of trajectories past T_max = max(time_points) (to T_SIM_FACTOR * T_max)
    2. Interpolate all trajectories at each time point
    3. Apply kde_triangular to simulated samples (consistent smoothing) using
       the SAME grid parameters as the target for that time point.
    4. Compare with PRECOMPUTED target PDFs
    5. Compute KL divergence loss

    Args:
        model: StochasticModel (T should be set to T_SIM_FACTOR * max(time_points))
        x0: Initial state
        sim_keys: Random keys for differentiable samples, shape (batch_size,)
        baseline_keys: Random keys for baseline (stop_gradient) samples
        target_pdfs_list: List of Precomputed target PDFs (smoothed), each shape (n_bins_t,)
        time_points: Array of time points to evaluate, shape (n_timepoints,)
        min_max_vals_list: List of (min, max) for each time point
        n_grid_points_list: List of grid sizes for each time point

    Returns:
        Tuple of (kl_loss, info_dict_with_cdf_l1)
    """
    rna_idx = 0  # RNA species index (alphabetical ordering: RNA, S1, ..., SN)

    # Simulate differentiable batch past the last time point (model.T = T_SIM_FACTOR * T_max)
    # Propensities are saved so interpolate() can use stochastix's default
    # adaptive time-kernel gradient estimator (time_kernel_bw='adaptive').
    sim_batch_fn = eqx.filter_vmap(lambda k: model(k, x0, save_propensities=True))
    # We could JIT this part, but typically the whole update step is JITed.
    sim_results = sim_batch_fn(sim_keys)

    # Simulate baseline batch (stop gradient for stability)
    baseline_results = sim_batch_fn(baseline_keys)

    # Interpolate both batches at all time points
    # Results shape after interpolate: x has shape (batch, n_timepoints, n_species)
    sim_interp = sim_results.interpolate(time_points)
    baseline_interp = baseline_results.interpolate(time_points)

    # Extract RNA counts at all time points
    # Shape: (batch, n_timepoints)
    sim_rna_all = sim_interp.x[:, :, rna_idx]
    baseline_rna_all = jax.lax.stop_gradient(baseline_interp.x[:, :, rna_idx])

    # Compute loss for each time point (unrolled loop to handle variable grid sizes)
    cdf_losses = []
    kl_losses = []

    for t_idx in range(len(time_points)):
        # Get simulated RNA samples for this time point
        sim_rna = sim_rna_all[:, t_idx]
        baseline_rna = baseline_rna_all[:, t_idx]

        # Adaptive baseline logic
        # target n_samples = n_cells_list[t_idx]
        # n_grad = batch_size (len(sim_rna))
        # n_baseline_max = len(baseline_rna)
        # We want: n_grad + n_baseline_use = n_cells
        # So: n_baseline_use = n_cells - n_grad
        # Constraints: 0 <= n_baseline_use <= n_baseline_max

        n_grad = sim_rna.shape[0]
        n_cells = n_cells_list[t_idx]
        n_baseline_max = baseline_rna.shape[0]

        n_needed = n_cells - n_grad
        # Use jnp.clip or similar logic, but n_baseline_max is static int usually?
        # Actually n_grad and n_baseline_max are static shapes in JIT.
        # n_cells is an int from the list.

        # We can implement this with python logic since n_cells_list items are ints and shapes are static
        n_baseline_use = max(0, min(n_needed, n_baseline_max))

        # Slice baseline
        baseline_use = baseline_rna[:n_baseline_use]

        sim_samples = jnp.concatenate([sim_rna, baseline_use])

        # Get PRECOMPUTED target PDF and grid params for this time point
        p = target_pdfs_list[t_idx]
        min_v, max_v = min_max_vals_list[t_idx]
        n_grid = n_grid_points_list[t_idx]

        # Apply kde_triangular to simulated distribution ONLY
        # CRITICAL: Use SAME min_val, max_val as used for target_pdfs
        _, q = kde_triangular(
            sim_samples,
            n_grid_points=n_grid,
            min_max_vals=(min_v, max_v),
            density=True,
            bw_multiplier=bw_multiplier,
        )

        # KL divergence (TRAINING LOSS)
        # Add epsilon to q to avoid log(0)
        kl_loss = jnp.sum(p * jnp.log(p / (q + 1e-10)))
        kl_losses.append(kl_loss)

        # CDF L1 loss (FOR LOGGING ONLY)
        p_cdf = jnp.cumsum(p)
        q_cdf = jnp.cumsum(q)
        cdf_loss = jnp.sum(jnp.abs(p_cdf - q_cdf))
        cdf_losses.append(cdf_loss)

    total_kl_loss = jnp.sum(jnp.array(kl_losses))
    total_cdf_loss = jnp.sum(jnp.array(cdf_losses))

    # Track time overflow (fraction of simulations that overflowed)
    time_overflow_frac = jnp.mean(sim_results.time_overflow.astype(jnp.float32))

    return total_kl_loss, {
        "kl_loss": total_kl_loss,
        "cdf_loss": total_cdf_loss,
        "time_overflow_frac": time_overflow_frac,
    }


# ==============================================================================
# Training
# ==============================================================================


def train_model(
    model,
    x0: jax.Array,
    target_data_dict: dict,  # Contains target_pdfs, min_max_vals, n_grid_points
    time_points: jax.Array,
    learning_rate: float = 0.1,
    lr_schedule: str = "cosine",
    batch_size: int = 512,
    n_baseline: int = 4000,
    n_epochs: int = 200,
    crn_epochs: int = 1,
    key=None,
    verbose: bool = True,
    bw_multiplier: float = 1.5,
):
    """
    Train N-state promoter model to match observed histograms.

    Args:
        model: Initial StochasticModel
        x0: Initial state
        target_data_dict: Dictionary from load_smfish_data
        time_points: Array of time points (minutes)
        learning_rate: Peak/initial Adam learning rate
        lr_schedule: Learning-rate schedule ('constant' or 'cosine')
        batch_size: Number of differentiable samples per batch
        n_baseline: Number of baseline (stop_gradient) samples
        n_epochs: Number of training epochs
        crn_epochs: Reuse random keys for this many epochs (common random numbers)
        key: Random key
        verbose: Print progress

    Returns:
        Dictionary with model, history, and final_metrics
    """
    # Extract data for loss function
    # target_pdfs in dict is list of (grid, pdf) tuples
    target_pdfs_list = [pdf for (grid, pdf) in target_data_dict["target_pdfs"]]
    min_max_vals_list = target_data_dict["min_max_vals"]
    n_grid_points_list = target_data_dict["n_grid_points"]
    n_cells_list = target_data_dict["n_cells"]

    # Simulate past the latest observation time (see T_SIM_FACTOR)
    T_max = float(jnp.max(time_points))
    model = eqx.tree_at(lambda m: m.T, model, T_SIM_FACTOR * T_max)

    # Wrap loss for gradient computation
    # IMPORTANT: JIT compile the update/loss function for performance
    @eqx.filter_jit
    def loss_and_grad_train(model, sim_keys, baseline_keys):
        def loss_wrapper(m):
            loss_val, info = loss_fn(
                m,
                x0,
                sim_keys,
                baseline_keys,
                target_pdfs_list,
                time_points,
                min_max_vals_list,
                n_grid_points_list,
                n_cells_list,
                bw_multiplier=bw_multiplier,
            )
            return loss_val, info

        (loss_val, info), grad = eqx.filter_value_and_grad(loss_wrapper, has_aux=True)(
            model
        )
        return loss_val, grad, info

    # Initialize optimizer
    if lr_schedule == "cosine":
        lr = optax.cosine_decay_schedule(
            init_value=learning_rate, decay_steps=n_epochs, alpha=0.01
        )
    elif lr_schedule == "constant":
        lr = learning_rate
    else:
        raise ValueError(f"Unknown lr_schedule: {lr_schedule!r}")
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    # Initialize history storage
    history = {
        "loss": [],
        "cdf_loss": [],
        "kl_loss": [],
        "time_overflow_frac": [],
        "rates": [],
    }

    if verbose:
        print(f"{len(model.network.species) - 1}-State Promoter Model Fitting")
        print("=" * 60)
        print(f"Time points: {time_points}")
        print(f"Training: {n_epochs} epochs, batch size {batch_size}")
        print(f"Learning rate: {learning_rate} (schedule: {lr_schedule})")
        print(f"Baseline samples: {n_baseline}")
        print(f"CRN epochs: {crn_epochs}")
        print("=" * 60)
        print()

    iterator = tqdm(range(n_epochs)) if verbose else range(n_epochs)

    # Pre-generate keys for CRN
    # Reuse same keys for crn_epochs consecutive epochs
    n_key_sets = (n_epochs + crn_epochs - 1) // crn_epochs
    key, *key_sets = rng.split(key, n_key_sets + 1)
    key_sets = jnp.array(key_sets)

    for iteration in iterator:
        try:
            # Select key set based on CRN schedule
            key_set_idx = iteration // crn_epochs
            epoch_key = key_sets[key_set_idx]

            # Generate batch keys
            epoch_key, sim_subkey, baseline_subkey = rng.split(epoch_key, 3)
            sim_keys = rng.split(sim_subkey, batch_size)
            baseline_keys = rng.split(baseline_subkey, n_baseline)

            # Compute loss and gradient
            loss_val, grad, info = loss_and_grad_train(model, sim_keys, baseline_keys)

            # Update model parameters
            updates, opt_state = optimizer.update(
                grad, opt_state, eqx.filter(model, eqx.is_array)
            )
            model = eqx.apply_updates(model, updates)

            # Store history
            rates_current = extract_rates_from_model(model)
            history["loss"].append(float(loss_val))
            history["cdf_loss"].append(float(info["cdf_loss"]))
            history["kl_loss"].append(float(info["kl_loss"]))
            history["time_overflow_frac"].append(float(info["time_overflow_frac"]))
            history["rates"].append({k: float(v) for k, v in rates_current.items()})

            # Update progress bar
            if verbose:
                iterator.set_postfix(
                    loss=f"{loss_val:.4f}",
                    kl=f"{info['kl_loss']:.4f}",
                    cdf=f"{info['cdf_loss']:.4f}",
                )

        except KeyboardInterrupt:
            if verbose:
                print("Keyboard interrupt. Saving current state...")
            break

    # Convert history lists to arrays (except rates which stays as list of dicts)
    for key_name in ["loss", "cdf_loss", "kl_loss", "time_overflow_frac"]:
        history[key_name] = jnp.array(history[key_name])

    # Extract final metrics
    rates_final = extract_rates_from_model(model)
    log_rates_final = extract_log_rates_from_model(model)

    final_metrics = {
        "rates": rates_final,
        "log_rates": log_rates_final,
        "loss": float(history["loss"][-1]),
        "cdf_loss": float(history["cdf_loss"][-1]),
        "kl_loss": float(history["kl_loss"][-1]),
    }

    if verbose:
        print("\nOptimization complete.")
        print("\nFinal rates (1/min):")
        for name, value in rates_final.items():
            print(f"  {name}: {value:.6f}")

    return {
        "model": model,
        "history": history,
        "final_metrics": final_metrics,
    }


# ==============================================================================
# Evaluation
# ==============================================================================


def simulate_distributions(model, x0, time_points, n_samples=10000, key=None):
    """
    Simulate distributions at specified time points.

    Uses a single batch of simulations to T_max and interpolates at each time point.

    Args:
        model: Trained StochasticModel
        x0: Initial state
        time_points: Array of time points (minutes)
        n_samples: Number of cells to simulate
        key: Random key

    Returns:
        Dictionary with RNA distributions at each time point
    """
    time_points = jnp.asarray(time_points)
    T_max = float(jnp.max(time_points))

    # Set model to simulate to T_max
    model = eqx.tree_at(lambda m: m.T, model, T_max)

    # Generate keys for all samples
    sample_keys = rng.split(key, n_samples)

    # Simulate batch to T_max (forward-only evaluation: no propensities needed)
    sim_batch_fn = eqx.filter_vmap(lambda k: model(k, x0, save_propensities=False))
    sim_results = sim_batch_fn(sample_keys)

    # Interpolate at all time points (exact forward values; time_kernel_bw=0 skips gradient kernel)
    # After interpolation: x has shape (n_samples, n_timepoints, n_species)
    interp_results = sim_results.interpolate(time_points, time_kernel_bw=0)

    # Extract RNA counts at each time point
    # RNA is first species (index 0)
    rna_all = interp_results.x[:, :, 0]  # Shape: (n_samples, n_timepoints)

    # Build dictionary of distributions
    distributions = {}
    for t_idx, t in enumerate(time_points):
        distributions[float(t)] = rna_all[:, t_idx]

    return distributions


# ==============================================================================
# Plotting Functions
# ==============================================================================


def plot_training_traces(history, output_dir):
    """Plot training loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    iterations = np.arange(len(history["loss"]))

    # KL divergence (the actual training loss)
    axes[0].plot(iterations, history["kl_loss"], "r-", linewidth=2)
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("KL Divergence")
    axes[0].set_title("KL Divergence (Training Loss)")
    axes[0].grid(True, alpha=0.3)

    # CDF L1 loss (logged for reference only, not used in training)
    axes[1].plot(iterations, history["cdf_loss"], "b-", linewidth=2)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("CDF L1 Loss")
    axes[1].set_title("CDF L1 Loss (Logging Only)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "training_losses.png", dpi=150)
    plt.close()


def plot_distributions(
    fitted_distributions,
    target_data,
    time_points,
    output_dir,
    init_distributions=None,
    log_scale=True,
    filter_min_count=None,
    bw_multiplier: float = 1.5,
):
    """Plot observed vs fitted distributions.

    Args:
        filter_min_count: If provided, draw a horizontal line at filter_min_count/n_samples
                         to show the filtering threshold.
    """
    n_times = len(time_points)
    n_cols = 3
    n_rows = (n_times + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten() if n_times > 1 else [axes]

    for i, t in enumerate(time_points):
        ax = axes[i]

        # Observed PDF (use full distributions for plotting)
        target_grid, target_pdf = target_data["target_pdfs_full"][i]

        # Get grid parameters for reconstruction (use full for plotting)
        min_v, max_v = target_data["min_max_vals_full"][i]
        n_grid = target_data["n_grid_points_full"][i]

        # Fitted distribution
        fitted_rna = fitted_distributions[float(t)]

        # Compute fitted PDF on the SAME grid using kde_triangular
        _, fitted_pdf = kde_triangular(
            jnp.array(fitted_rna),
            n_grid_points=n_grid,
            min_max_vals=(min_v, max_v),
            density=True,
            bw_multiplier=bw_multiplier,
        )

        # Plot observed (points)
        ax.plot(
            target_grid,
            target_pdf,
            "o:",
            color="k",
            label="Observed",
            markersize=10,
            alpha=0.9,
        )

        # Plot fitted (points)
        ax.plot(
            target_grid,
            fitted_pdf,
            "o:",
            color="crimson",
            label="Fitted",
            markersize=10,
        )

        # Plot initial (points) if available
        if init_distributions is not None:
            init_rna = init_distributions[float(t)]
            _, init_pdf = kde_triangular(
                jnp.array(init_rna),
                n_grid_points=n_grid,
                min_max_vals=(min_v, max_v),
                density=True,
                bw_multiplier=bw_multiplier,
            )
            ax.plot(
                target_grid,
                init_pdf,
                "o:",
                color="k",
                label="Initial",
                markersize=10,
                alpha=0.3,
            )

        # Add filtering threshold line if specified (only if filter_min_count > 0)
        if filter_min_count is not None and filter_min_count > 0:
            n_samples = target_data["n_cells"][i]
            threshold = filter_min_count / n_samples
            ax.axhline(
                y=threshold,
                color="blue",
                linestyle="--",
                linewidth=1.5,
                alpha=0.7,
                label=f"Filter threshold ({filter_min_count}/{n_samples})",
            )

        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-5)

        ax.set_xlabel("RNA count")
        ax.set_ylabel("Probability density")
        ax.set_title(f"t = {t} min")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis="y")

    # Hide unused subplots
    for i in range(n_times, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    filename = (
        "fitted_distributions.png" if log_scale else "fitted_distributions_linear.png"
    )
    plt.savefig(output_dir / filename, dpi=150)
    plt.close()


def plot_distributions_with_replicates(
    fitted_distributions,
    data_dir,
    time_points,
    output_dir,
    log_scale=True,
    bw_multiplier: float = 1.5,
):
    """Plot fitted distribution vs all three replicate distributions.

    Creates a single plot per timepoint showing:
    - Fitted distribution (from model simulation)
    - Distribution from each replicate (replicate 1, 2, 3)

    Args:
        fitted_distributions: Dict mapping time (float) -> RNA samples from fitted model
        data_dir: Path to the data directory containing the replicate CSV files
        time_points: List of time points to plot
        output_dir: Directory to save plots
        log_scale: Whether to use log scale on y-axis
    """

    # Load all three replicates separately
    rep_files = [
        "Result_Exp2_rep1_RNA_TMR_nuclear.csv",
        "Result_Exp2_rep2_RNA_TMR_nuclear.csv",
        "Result_Exp2_rep3_RNA_TMR_nuclear.csv",
    ]

    replicate_data = {}
    for rep_idx, rep_file in enumerate(rep_files, start=1):
        df = pd.read_csv(data_dir / rep_file)
        # Remove any columns containing "NaN" in the column name
        df = df.loc[:, ~df.columns.str.contains("NaN", na=False)]
        # Rename columns to remove "min" suffix and convert to int
        df.columns = [int(col.replace("min", "")) for col in df.columns]
        replicate_data[rep_idx] = df

    n_times = len(time_points)
    n_cols = 3
    n_rows = (n_times + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten() if n_times > 1 else [axes]

    # Colors for replicates
    rep_colors = ["#1f77b4", "#2ca02c", "#9467bd"]  # Blue, Green, Purple

    for i, t in enumerate(time_points):
        ax = axes[i]

        # Use standardized grid: min=0, max=10, 11 points
        min_v = 0.0
        max_v = 10.0
        n_grid = 11

        fitted_rna = fitted_distributions[float(t)]

        # Plot each replicate
        for rep_idx in [1, 2, 3]:
            rep_counts = replicate_data[rep_idx][t].dropna().values
            grid, pdf = kde_triangular(
                jnp.array(rep_counts),
                n_grid_points=n_grid,
                min_max_vals=(min_v, max_v),
                density=True,
                bw_multiplier=bw_multiplier,
            )
            ax.plot(
                grid,
                pdf,
                "o:",
                color=rep_colors[rep_idx - 1],
                label=f"Replicate {rep_idx}",
                markersize=6,
                alpha=0.7,
            )

        # Fitted distribution
        _, fitted_pdf = kde_triangular(
            jnp.array(fitted_rna),
            n_grid_points=n_grid,
            min_max_vals=(min_v, max_v),
            density=True,
            bw_multiplier=bw_multiplier,
        )
        ax.plot(
            grid,
            fitted_pdf,
            "o-",
            color="crimson",
            label="Fitted",
            markersize=8,
            linewidth=2,
        )

        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-5)

        ax.set_xlabel("RNA count")
        ax.set_ylabel("Probability density")
        ax.set_title(f"t = {t} min")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

    # Hide unused subplots
    for i in range(n_times, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    filename = (
        "fitted_vs_replicates.png" if log_scale else "fitted_vs_replicates_linear.png"
    )
    plt.savefig(output_dir / filename, dpi=150)
    plt.close()


def plot_parameter_convergence(history, output_dir, log_scale=True):
    """Plot all fitted parameter values over training."""
    fig, ax = plt.subplots(figsize=(10, 6))

    iterations = np.arange(len(history["loss"]))

    # Extract rate history - handle both dict of arrays and list of dicts formats
    if isinstance(history["rates"], dict):
        all_names = list(history["rates"].keys())
        series = {name: history["rates"][name] for name in all_names}
    else:
        all_names = list(history["rates"][0].keys())
        series = {
            name: [rates[name] for rates in history["rates"]] for name in all_names
        }

    # Style switching-rate pairs with shared hue (solid forward, dashed backward)
    # so models with up to 12 parameters have zero color collisions.
    cmap = plt.get_cmap("tab10")
    switch_names = [n for n in all_names if n not in ("k_tx", "k_deg")]
    for idx, name in enumerate(switch_names):
        pair_idx = idx // 2
        linestyle = "-" if idx % 2 == 0 else "--"
        ax.plot(
            iterations,
            series[name],
            linewidth=2,
            color=cmap(pair_idx % 10),
            linestyle=linestyle,
            label=name,
        )
    if "k_tx" in series:
        ax.plot(
            iterations, series["k_tx"], linewidth=2.2, color="black", linestyle="-", label="k_tx"
        )
    if "k_deg" in series:
        ax.plot(
            iterations, series["k_deg"], linewidth=2.2, color="0.45", linestyle="-.", label="k_deg"
        )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Rate (1/min)")
    ax.set_title("Parameter Convergence")
    if log_scale:
        ax.set_yscale("log")
    ax.legend(ncol=2 if len(all_names) > 6 else 1, fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filename = (
        "parameter_convergence.png" if log_scale else "parameter_convergence_linear.png"
    )
    plt.savefig(output_dir / filename, dpi=150)
    plt.close()


# ==============================================================================
# Main
# ==============================================================================


def main():
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    plt.rcParams["font.size"] = 12
    plt.rcParams["figure.figsize"] = (10, 6)

    parser = argparse.ArgumentParser(
        description="Fit an N-state (linear-chain) promoter model to Li & Neuert 2019 smFISH data. All time units are in minutes."
    )

    # Data parameters
    parser.add_argument(
        "--data-dir",
        type=str,
        default="../data/data_Li_Neuert_2019/STL1_04M_nuclear",
        help="Directory containing smFISH data CSV files",
    )
    parser.add_argument(
        "--exp-replicate",
        type=int,
        default=None,
        help="Replicate to train on (1, 2, or 3). Default: None (merge all).",
    )
    parser.add_argument(
        "--filter-min-count",
        type=int,
        default=0,
        help="Filter out right-tail bins with probability < filter_min_count/n_samples for fitting (default: 0)",
    )

    # Model parameters
    parser.add_argument(
        "--n-states",
        type=int,
        default=4,
        help="Number of promoter states N in the linear chain (2 = telegraph, default: 4)",
    )
    parser.add_argument(
        "--k-deg",
        type=float,
        default=0.3,
        help="Initial RNA degradation rate (1/min, default: 0.3); fitted along with the other rates",
    )

    # Training parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
        help="Initial/peak learning rate (default: 0.05)",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        choices=["constant", "cosine"],
        default="cosine",
        help="Learning-rate schedule (default: cosine)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Batch size for differentiable samples (default: 1024)",
    )
    parser.add_argument(
        "--n-baseline",
        type=int,
        default=4000,
        help="Number of baseline samples (stop_gradient, default: 4000)",
    )
    parser.add_argument(
        "--crn-epochs",
        type=int,
        default=1,
        help="Reuse random keys for this many epochs (default: 1)",
    )

    # Simulation parameters
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000,
        help="Max SSA steps per trajectory (default: 10000)",
    )
    parser.add_argument(
        "--n-sim-samples",
        type=int,
        default=10000,
        help="Number of samples for final distribution simulation (default: 10000)",
    )
    parser.add_argument(
        "--kde-kernel-bw",
        type=float,
        default=1.01,
        help="KDE kernel bandwidth multiplier (default: 1.01)",
    )

    # Output parameters
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for results (default: results/n{N}_states/seed_{seed}/)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0)",
    )

    args = parser.parse_args()

    # Create output directory
    n_states = args.n_states
    if args.output_dir is None:
        args.output_dir = f"results/n{n_states}_states/seed_{args.seed}"
    output_dir = Path(__file__).parent / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set random seed
    key = rng.PRNGKey(args.seed)

    print("=" * 70)
    print(f"{n_states}-State Promoter Model Fitting to Li & Neuert 2019 smFISH Data")
    print("=" * 70)
    print()

    # Load data (rising phase only: 0-20 min)
    print("Loading smFISH data...")
    data_dir = Path(__file__).parent / args.data_dir
    time_points_to_fit = [0, 2, 4, 6, 8, 10, 15, 20]  # Rising phase only
    target_data = load_smfish_data(
        data_dir,
        time_points_to_fit,
        replicate=args.exp_replicate,
        filter_min_count=args.filter_min_count,
        bw_multiplier=args.kde_kernel_bw,
    )

    print(f"  Time points (min): {target_data['time_points']}")
    print(f"  Number of cells per time point: {target_data['n_cells']}")
    print()

    # Initialize model (same fixed initialization as experiments 05/05a)
    print("Initializing model...")
    n_switch = 2 * (n_states - 1)
    # Advance PRNG stream identically to experiments 05/05a (for reproducibility under --lr-schedule constant);
    # switching rates and k_tx start at exp(-2) ≈ 0.135 /min and k_deg starts at --k-deg.
    key, *_ = rng.split(key, 8)
    log_rates_init = -2.0 * jnp.ones(n_switch + 1)  # switching rates + k_tx
    log_k_deg = jnp.log(args.k_deg)

    network = build_nstate_network(
        n_states,
        log_switch_rates=[log_rates_init[i] for i in range(n_switch)],
        log_k_tx=log_rates_init[n_switch],
        log_k_deg=log_k_deg,
    )

    model_init = stx.StochasticModel(
        network,
        solver=stx.DifferentiableDirect(),
        T=float(max(time_points_to_fit)),
        max_steps=args.max_steps,
    )

    x0 = create_initial_state(network)
    init_rates = {k: float(v) for k, v in extract_rates_from_model(model_init).items()}

    print(f"  Species: {network.species}")
    print(f"  Initial state: {x0}")
    print(f"  Seed: {args.seed}")
    print(f"  Initial k_deg: {args.k_deg} /min (fitted)")
    print()

    # Simulate initial distributions
    print("Simulating initial distributions...")
    key, init_sim_key = rng.split(key)
    init_distributions = simulate_distributions(
        model_init,
        x0,
        jnp.array(target_data["time_points"]),
        n_samples=args.n_sim_samples,
        key=init_sim_key,
    )
    print("  Done.")
    print()

    # Train model
    print("Training model...")
    result = train_model(
        model=model_init,
        x0=x0,
        target_data_dict=target_data,
        time_points=jnp.array(target_data["time_points"]),
        learning_rate=args.lr,
        lr_schedule=args.lr_schedule,
        batch_size=args.batch_size,
        n_baseline=args.n_baseline,
        n_epochs=args.epochs,
        crn_epochs=args.crn_epochs,
        key=key,
        verbose=True,
        bw_multiplier=args.kde_kernel_bw,
    )

    model = result["model"]
    history = result["history"]
    final_metrics = result["final_metrics"]

    print()
    print("Training complete!")
    print()

    # Simulate fitted distributions
    print("Simulating fitted distributions...")
    key, sim_key = rng.split(key)
    fitted_distributions = simulate_distributions(
        model,
        x0,
        jnp.array(target_data["time_points"]),
        n_samples=args.n_sim_samples,
        key=sim_key,
    )
    print("  Done.")
    print()

    # =========================================================================
    # Save all results for plot reconstruction
    # =========================================================================
    print("Saving results...")

    # 1. Save configuration (JSON) - human readable
    config = {
        "data_dir": str(args.data_dir),
        "exp_replicate": args.exp_replicate,
        "filter_min_count": args.filter_min_count,
        "n_states": n_states,
        "init_rates": init_rates,
        "k_deg": args.k_deg,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "lr_schedule": args.lr_schedule,
        "batch_size": args.batch_size,
        "n_baseline": args.n_baseline,
        "crn_epochs": args.crn_epochs,
        "max_steps": args.max_steps,
        "t_sim_factor": T_SIM_FACTOR,
        "n_sim_samples": args.n_sim_samples,
        "kde_kernel_bw": args.kde_kernel_bw,
        "seed": args.seed,
        "time_points_to_fit": time_points_to_fit,
        "timestamp": datetime.now().isoformat(),
        "script": Path(__file__).name,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"  Saved: {output_dir / 'config.json'}")

    # 2. Convert rate history to arrays for efficient storage
    param_names = list(history["rates"][0].keys())
    rate_history_arrays = {
        name: np.array([r[name] for r in history["rates"]]) for name in param_names
    }

    # 3. Save comprehensive pickle file with all data for plot reconstruction
    results_to_save = {
        # Configuration
        "config": config,
        # Training history
        "history": {
            "loss": np.asarray(history["loss"]),
            "cdf_loss": np.asarray(history["cdf_loss"]),
            "kl_loss": np.asarray(history["kl_loss"]),
            "time_overflow_frac": np.asarray(history["time_overflow_frac"]),
            "rates": rate_history_arrays,  # Dict of arrays, one per parameter
        },
        # Final metrics
        "final_metrics": {
            "rates": {k: float(v) for k, v in final_metrics["rates"].items()},
            "log_rates": {k: float(v) for k, v in final_metrics["log_rates"].items()},
            "loss": final_metrics["loss"],
            "cdf_loss": final_metrics["cdf_loss"],
            "kl_loss": final_metrics["kl_loss"],
        },
        # Simulated distributions (for plot reconstruction)
        "init_distributions": {
            float(t): np.asarray(v) for t, v in init_distributions.items()
        },
        "fitted_distributions": {
            float(t): np.asarray(v) for t, v in fitted_distributions.items()
        },
        # Target data (for plot reconstruction)
        "target_data": {
            "time_points": list(target_data["time_points"]),
            "n_cells": target_data["n_cells"],
            # Full distributions for plotting
            "target_pdfs_full": [
                (np.asarray(grid), np.asarray(pdf))
                for grid, pdf in target_data["target_pdfs_full"]
            ],
            "min_max_vals_full": target_data["min_max_vals_full"],
            "n_grid_points_full": target_data["n_grid_points_full"],
            # Filtered distributions (used for fitting)
            "target_pdfs": [
                (np.asarray(grid), np.asarray(pdf))
                for grid, pdf in target_data["target_pdfs"]
            ],
            "min_max_vals": target_data["min_max_vals"],
            "n_grid_points": target_data["n_grid_points"],
        },
        # Metadata
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "n_iterations_completed": len(history["loss"]),
        },
    }

    with open(output_dir / "results.pkl", "wb") as f:
        pickle.dump(results_to_save, f)
    print(f"  Saved: {output_dir / 'results.pkl'}")

    # 4. Save npz for quick numpy access to key arrays
    np.savez(
        output_dir / "results.npz",
        # Time points
        time_points=np.array(target_data["time_points"]),
        # Training history
        history_loss=np.asarray(history["loss"]),
        history_cdf_loss=np.asarray(history["cdf_loss"]),
        history_kl_loss=np.asarray(history["kl_loss"]),
        history_time_overflow_frac=np.asarray(history["time_overflow_frac"]),
        # Rate history (one array per parameter)
        **{f"history_{k}": v for k, v in rate_history_arrays.items()},
        # Final rates
        **{f"final_{k}": float(v) for k, v in final_metrics["rates"].items()},
        **{f"final_log_{k}": float(v) for k, v in final_metrics["log_rates"].items()},
        # Simulated distributions (stacked as 2D array)
        init_distributions=np.stack(
            [
                np.asarray(init_distributions[float(t)])
                for t in target_data["time_points"]
            ]
        ),
        fitted_distributions=np.stack(
            [
                np.asarray(fitted_distributions[float(t)])
                for t in target_data["time_points"]
            ]
        ),
    )
    print(f"  Saved: {output_dir / 'results.npz'}")

    # 5. Save summary CSV (human-readable final rates)
    summary_data = {
        "Parameter": list(final_metrics["rates"].keys()),
        "Value (1/min)": [
            float(final_metrics["rates"][k]) for k in final_metrics["rates"].keys()
        ],
        "Log Value": [
            float(final_metrics["log_rates"][k])
            for k in final_metrics["log_rates"].keys()
        ],
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_dir / "final_rates.csv", index=False)
    print(f"  Saved: {output_dir / 'final_rates.csv'}")

    # =========================================================================
    # Generate plots
    # =========================================================================
    print("Generating plots...")

    plot_training_traces(history, output_dir)
    print(f"  Saved: {output_dir / 'training_losses.png'}")

    plot_distributions(
        fitted_distributions,
        target_data,
        target_data["time_points"],
        output_dir,
        init_distributions=init_distributions,
        log_scale=True,
        filter_min_count=args.filter_min_count,
        bw_multiplier=1.0,
    )
    print(f"  Saved: {output_dir / 'fitted_distributions.png'}")

    plot_distributions(
        fitted_distributions,
        target_data,
        target_data["time_points"],
        output_dir,
        init_distributions=init_distributions,
        log_scale=False,
        filter_min_count=args.filter_min_count,
        bw_multiplier=1.0,
    )
    print(f"  Saved: {output_dir / 'fitted_distributions_linear.png'}")

    plot_parameter_convergence(history, output_dir, log_scale=True)
    print(f"  Saved: {output_dir / 'parameter_convergence.png'}")

    plot_parameter_convergence(history, output_dir, log_scale=False)
    print(f"  Saved: {output_dir / 'parameter_convergence_linear.png'}")

    plot_distributions_with_replicates(
        fitted_distributions,
        data_dir,
        target_data["time_points"],
        output_dir,
        log_scale=True,
        bw_multiplier=1.0,
    )
    print(f"  Saved: {output_dir / 'fitted_vs_replicates.png'}")

    plot_distributions_with_replicates(
        fitted_distributions,
        data_dir,
        target_data["time_points"],
        output_dir,
        log_scale=False,
        bw_multiplier=1.0,
    )
    print(f"  Saved: {output_dir / 'fitted_vs_replicates_linear.png'}")

    print()
    print("=" * 70)
    print("All done!")
    print(f"Results saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
