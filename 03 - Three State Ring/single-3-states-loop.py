#!/usr/bin/env python3
# Imports and Configuration
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as rng
import matplotlib.pyplot as plt
import optax
import stochastix as stx
from stochastix import Reaction, ReactionNetwork
from stochastix.kinetics import MassAction
from tqdm import tqdm

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

# Initialize random key
key = rng.PRNGKey(42)

# Set plot style
plt.rcParams["font.size"] = 12
plt.rcParams["figure.figsize"] = (10, 6)


def build_3state_ring(log_rates_forward, log_rates_backward):
    """
    Build a 3-state ring ReactionNetwork with given log-rates.
    """
    reactions = [
        # S1 <-> S2
        Reaction(
            "S1 -> S2",
            MassAction(log_rates_forward[0], transform=jnp.exp),
            name="S1_to_S2",
        ),
        Reaction(
            "S2 -> S1",
            MassAction(log_rates_backward[0], transform=jnp.exp),
            name="S2_to_S1",
        ),
        # S2 <-> S3
        Reaction(
            "S2 -> S3",
            MassAction(log_rates_forward[1], transform=jnp.exp),
            name="S2_to_S3",
        ),
        Reaction(
            "S3 -> S2",
            MassAction(log_rates_backward[1], transform=jnp.exp),
            name="S3_to_S2",
        ),
        # S3 <-> S1 (S3->S1 is forward in the cycle S1->S2->S3->S1)
        Reaction(
            "S3 -> S1",
            MassAction(log_rates_forward[2], transform=jnp.exp),
            name="S3_to_S1",
        ),
        Reaction(
            "S1 -> S3",
            MassAction(log_rates_backward[2], transform=jnp.exp),
            name="S1_to_S3",
        ),
    ]
    return ReactionNetwork(reactions)


def compute_current(sim_results):
    """
    Compute steady-state current from a trajectory (non-differentiable, for evaluation).

    Tracks net cycles: positive direction (0,2,4) minus negative direction (1,3,5).

    Args:
        sim_results: SimulationResults from stochsimsolve

    Returns:
        Current J = N_cyc / T
    """
    reactions = sim_results.reactions
    valid_mask = reactions >= 0  # Filter padding (1 for valid, 0 for padding)

    # Positive direction: S1->S2 (0), S2->S3 (2), S3->S1 (4)
    # Count each reaction type, masking out padding
    pos_0 = jnp.sum((reactions == 0) * valid_mask)
    pos_2 = jnp.sum((reactions == 2) * valid_mask)
    pos_4 = jnp.sum((reactions == 4) * valid_mask)

    # Negative direction: S2->S1 (1), S3->S2 (3), S1->S3 (5)
    neg_1 = jnp.sum((reactions == 1) * valid_mask)
    neg_3 = jnp.sum((reactions == 3) * valid_mask)
    neg_5 = jnp.sum((reactions == 5) * valid_mask)

    N_cyc = (pos_0 + pos_2 + pos_4) - (neg_1 + neg_3 + neg_5)
    T = sim_results.t[-1] - sim_results.t[0]

    return N_cyc / (3.0 * T)


def compute_current_differentiable(sim_results):
    """
    Compute differentiable current estimate from propensities.

    Uses time-weighted propensities instead of discrete reaction counts.
    J ≈ (1/T) * integral(a_forward - a_backward) dt

    Args:
        sim_results: SimulationResults with propensities saved

    Returns:
        Differentiable current estimate
    """
    propensities = sim_results.propensities  # (n_steps, n_reactions)
    t = sim_results.t

    # Compute time steps (dt between consecutive times)
    # t has n+1 entries (t0, t1, ..., tn), propensities has n entries (one per step)
    dt = jnp.diff(t)  # (n,) time steps

    # Match propensity length to dt length
    n_dt = dt.shape[0]
    a = propensities[:n_dt]  # truncate propensities to match dt

    # Forward reactions: 0, 2, 4; Backward: 1, 3, 5
    net_propensity = (a[:, 0] + a[:, 2] + a[:, 4]) - (a[:, 1] + a[:, 3] + a[:, 5])

    # Time-weighted integral - clip dt to avoid inf * 0 = nan
    dt_safe = jnp.where(jnp.isfinite(dt), dt, 0.0)
    integral = jnp.sum(net_propensity * dt_safe)
    T = jnp.sum(dt_safe)  # Use sum of finite dt instead of t[-1] - t[0]

    # Avoid division by zero
    T = jnp.maximum(T, 1e-10)

    return integral / (3.0 * T)


def compute_affinity(log_rates_forward, log_rates_backward):
    """
    Compute cycle affinity from log-rates.

    A = log(k+ product / k- product) = sum(log k+) - sum(log k-)
    """
    return log_rates_forward.sum() - log_rates_backward.sum()


def compute_entropy_production(J_hat, log_rates_forward, log_rates_backward):
    """
    Compute entropy production rate.
    sigma = J * A
    """
    A = compute_affinity(log_rates_forward, log_rates_backward)
    return J_hat * A


def extract_log_rates_from_model(model):
    """Extract log-rates from a StochasticModel."""
    log_rates_forward = jnp.array(
        [
            jnp.asarray(rxn.kinetics.k)
            for rxn in model.network.reactions
            if rxn.name in ["S1_to_S2", "S2_to_S3", "S3_to_S1"]
        ]
    )
    log_rates_backward = jnp.array(
        [
            jnp.asarray(rxn.kinetics.k)
            for rxn in model.network.reactions
            if rxn.name in ["S2_to_S1", "S3_to_S2", "S1_to_S3"]
        ]
    )
    return log_rates_forward, log_rates_backward


def extract_rates_from_model(model):
    """Extract actual rates (exponentiated log-rates) from a StochasticModel."""
    log_rates_forward, log_rates_backward = extract_log_rates_from_model(model)
    rates_forward = jnp.exp(log_rates_forward)
    rates_backward = jnp.exp(log_rates_backward)
    return jnp.concatenate([rates_forward, rates_backward])


def average_backward_gradients(grad, model):
    """Average gradients of backward rates so they move together."""
    reactions = model.network.reactions
    grad_reactions = grad.network.reactions

    # Identify backward reaction indices and extract their gradients
    backward_indices = []
    backward_grads = []
    for i, rxn in enumerate(reactions):
        if rxn.name in ["S2_to_S1", "S3_to_S2", "S1_to_S3"]:
            backward_indices.append(i)
            backward_grads.append(grad_reactions[i].kinetics.k)

    # Average the gradients
    avg_grad = jnp.mean(jnp.array(backward_grads))

    # Replace backward gradients with averaged value
    new_grad_reactions = list(grad_reactions)
    for i in backward_indices:
        new_grad_reactions[i] = eqx.tree_at(
            lambda r: r.kinetics.k, grad_reactions[i], avg_grad
        )

    return eqx.tree_at(lambda g: g.network.reactions, grad, tuple(new_grad_reactions))


def loss_fn(model, keys, lambda_sigma, sigma_target, lambda_k_tot, K_tot_target):
    """
    Compute loss for inverse design: maximize current under entropy and rate constraints.
    """
    # Simulate batch of trajectories (need propensities for differentiable current)
    x0 = jnp.zeros(model.network.n_species).at[0].set(1.0)
    sim_batch_fn = eqx.filter_vmap(lambda k: model(k, x0, save_propensities=True))
    sim_results_batch = sim_batch_fn(keys)

    # Check for time overflow (simulation ran out of steps)
    time_overflow_frac = jnp.mean(sim_results_batch.time_overflow.astype(jnp.float32))

    # Compute differentiable currents for each trajectory (using propensities)
    compute_current_batch = eqx.filter_vmap(compute_current_differentiable)
    J_batch = compute_current_batch(sim_results_batch)
    J_hat = jnp.mean(J_batch)

    # Compute exact current for each trajectory (not differentiable)
    compute_current_batch_exact = eqx.filter_vmap(compute_current)
    J_batch_exact = compute_current_batch_exact(sim_results_batch)
    J_exact = jnp.mean(J_batch_exact)

    # Extract rates from model
    log_rates_forward, log_rates_backward = extract_log_rates_from_model(model)

    # maximize current
    loss_current = -J_hat

    # Compute entropy production: sigma = J * Affinity
    sigma_hat = compute_entropy_production(J_hat, log_rates_forward, log_rates_backward)
    loss_entropy = lambda_sigma * (jnp.log(sigma_hat) - jnp.log(sigma_target)) ** 2

    # Add penalty for rate sum
    log_K_tot = jax.scipy.special.logsumexp(
        jnp.concatenate([log_rates_forward, log_rates_backward])
    )
    loss_k_tot = lambda_k_tot * (log_K_tot - jnp.log(K_tot_target)) ** 2

    total_loss = loss_current + loss_entropy + loss_k_tot

    return total_loss, {
        "J_hat": J_hat,
        "J_hat_exact": J_exact,
        "sigma_hat": sigma_hat,
        "loss_current": loss_current,
        "loss_entropy": loss_entropy,
        "loss_k_tot": loss_k_tot,
        "time_overflow_frac": time_overflow_frac,
        "K_tot": jnp.exp(log_K_tot),
    }


def train_model(
    model,
    K_tot=1.0,
    lambda_k_tot=1.0,
    sigma_target=1.0,
    lambda_sigma=1.0,
    learning_rate=1e-2,
    batch_size=64,
    n_epochs=250,
    T_sim=500.0,
    key=None,
    verbose=True,
    log_interval=None,
):
    """
    Train a 3-state ring model to maximize current under entropy constraints.
    """

    # Wrap loss for gradient computation
    def loss_and_grad_train(model, keys):
        """Compute loss and gradient with respect to model parameters."""

        def loss_wrapper(m):
            loss_val, info = loss_fn(
                m, keys, lambda_sigma, sigma_target, lambda_k_tot, K_tot
            )
            return loss_val, info

        (loss_val, info), grad = eqx.filter_value_and_grad(loss_wrapper, has_aux=True)(
            model
        )

        return loss_val, grad, info

    # Initialize optimizer
    optimizer = optax.adam(learning_rate, b1=0.8, b2=0.9)
    # optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    # Initialize history storage
    history = {
        "loss": [],
        "J_hat": [],
        "J_hat_exact": [],
        "sigma_hat": [],
        "rates": [],
        "loss_current": [],
        "loss_entropy": [],
        "loss_k_tot": [],
        "K_tot": [],
        "time_overflow_frac": [],
    }

    # Training loop

    if verbose:
        print(f"Starting optimization for {n_epochs} iterations...")
        print(f"Batch size: {batch_size}, Simulation time: {T_sim}")
        print(f"lambda_sigma: {lambda_sigma}, sigma_target: {sigma_target}")
        print(f"lambda_k_tot: {lambda_k_tot}, K_tot: {K_tot:.4f}\n")

    iterator = tqdm(range(n_epochs)) if verbose else range(n_epochs)

    for iteration in iterator:
        try:
            # Generate batch of keys
            key, subkey = rng.split(key)
            batch_keys = rng.split(subkey, batch_size)

            # Compute loss and gradient
            loss_val, grad, info = loss_and_grad_train(model, batch_keys)

            # Average backward rate gradients so they move together
            grad = average_backward_gradients(grad, model)

            # Update model parameters
            updates, opt_state = optimizer.update(
                grad, opt_state, eqx.filter(model, eqx.is_array)
            )
            model = eqx.apply_updates(model, updates)

            # Store history
            rates_current = extract_rates_from_model(model)
            history["loss"].append(float(loss_val))
            history["J_hat"].append(float(info["J_hat"]))
            history["J_hat_exact"].append(float(info["J_hat_exact"]))
            history["sigma_hat"].append(float(info["sigma_hat"]))
            history["rates"].append(rates_current.copy())
            history["loss_current"].append(float(info["loss_current"]))
            history["loss_entropy"].append(float(info["loss_entropy"]))
            history["loss_k_tot"].append(float(info["loss_k_tot"]))
            history["K_tot"].append(float(info["K_tot"]))
            history["time_overflow_frac"].append(float(info["time_overflow_frac"]))

            # Print progress
            if (
                verbose
                and log_interval is not None
                and (iteration + 1) % log_interval == 0
            ):
                print(f"\nIteration {iteration + 1}/{n_epochs}")
                print(f"  Loss: {loss_val:.4f}")
                print(f"  J_hat: {info['J_hat']:.4f}")
                print(f"  σ_hat: {info['sigma_hat']:.4f}")
                print(f"  K_tot: {info['K_tot']:.4f} (target: {K_tot:.4f})")
                print(f"  Time overflow: {info['time_overflow_frac']:.2%}")

        except KeyboardInterrupt:
            if verbose:
                print("Keyboard interrupt. Saving current state...")
            break

    # Convert history lists to arrays
    for hist_key in history:
        history[hist_key] = jnp.array(history[hist_key])

    # Extract final metrics
    rates_final = extract_rates_from_model(model)
    final_metrics = {
        "J": float(history["J_hat_exact"][-1]),
        "sigma": float(history["sigma_hat"][-1]),
        "rates": rates_final,
        "K_tot": float(history["K_tot"][-1]),
        "loss": float(history["loss"][-1]),
    }

    if verbose:
        print("\nOptimization complete.")

    return {
        "model": model,
        "history": history,
        "final_metrics": final_metrics,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Optimize 3-state ring for maximum current under entropy constraint"
    )
    parser.add_argument(
        "--sigma-target",
        type=float,
        default=0.01,
        help="Target entropy production rate (default: 0.01)",
    )
    parser.add_argument(
        "--lambda-sigma",
        type=float,
        default=10.0,
        help="Entropy production penalty weight (default: 10.0)",
    )
    parser.add_argument(
        "--lambda-k-tot",
        type=float,
        default=10.0,
        help="Rate regularization weight (default: 10.0)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="Number of training epochs (default: 300)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-1, help="Learning rate (default: 0.1)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size (default: 32)",
    )
    parser.add_argument(
        "--T-sim",
        type=float,
        default=500.0,
        help="Simulation time per trajectory (default: 500.0)",
    )
    args = parser.parse_args()

    # Hyperparameters
    # J maximization under entropy constraint

    N_STATES = 3
    K_TOT_TARGET = 1.0  # N_STATES * (1 + 0)  # fixed bwd + room for optimizing fwd
    SIGMA_TARGET = args.sigma_target

    lambda_sigma = (
        args.lambda_sigma
    )  # Entropy production penalty weight (controls tradeoff)
    lambda_k_tot = args.lambda_k_tot  # Rate regularization weight

    # Optimization settings
    learning_rate = args.lr
    n_epochs = args.epochs
    batch_size = args.batch_size
    T_sim = args.T_sim  # Simulation time per trajectory
    max_steps_per_sim = 10000  # Max SSA steps per trajectory

    # Initial log-rates (moderate rates, breaking detailed balance)
    key, subkey = rng.split(key)
    log_k_init_forward = rng.normal(subkey, (3,))
    log_k_init_backward = jnp.array([0.0, 0.0, 0.0]) - 2.0

    # Build initial model
    network = build_3state_ring(log_k_init_forward, log_k_init_backward)
    model_init = stx.StochasticModel(
        network,
        solver=stx.DifferentiableDirect(),
        T=T_sim,
        max_steps=max_steps_per_sim,
    )

    result = train_model(
        model=model_init,
        K_tot=K_TOT_TARGET,
        lambda_sigma=lambda_sigma,
        lambda_k_tot=lambda_k_tot,
        sigma_target=SIGMA_TARGET,
        learning_rate=learning_rate,
        batch_size=batch_size,
        n_epochs=n_epochs,
        T_sim=T_sim,
        key=key,
        verbose=True,
        log_interval=None,
    )

    # Extract results
    model_current = result["model"]
    history = result["history"]
    final_metrics = result["final_metrics"]

    # ---------------------------------------------------------------------------
    # Compare initial and final metrics using history

    print("\n" + "=" * 50)
    print("Training Summary (Initial vs Final):")
    print("=" * 50)

    # Extract initial and final values from history arrays where possible
    def hist1(hname):
        arr = history[hname]
        # Sometimes optimizer skips recording, so robust access
        if isinstance(arr, list) or hasattr(arr, "__getitem__"):
            return arr[0], arr[-1]
        else:
            return arr, arr

    J_init, J_final = hist1("J_hat")
    sigma_init, sigma_final = hist1("sigma_hat")
    loss_init, loss_final = hist1("loss")
    K_tot_init, K_tot_final = hist1("K_tot")

    # For rates: arrays over time (list of arrays)—show as arrays
    rates_init = history["rates"][0] if len(history["rates"]) > 0 else None
    rates_final = history["rates"][-1] if len(history["rates"]) > 0 else None

    print(f"{'':>17} {'Initial':>15} {'Final':>15}")
    print("-" * 50)
    print(f"{'J':>17}: {J_init:>15.4f} {J_final:>15.4f}")
    print(f"{'σ':>17}: {sigma_init:>15.4f} {sigma_final:>15.4f}")
    print(f"{'Loss':>17}: {loss_init:>15.4f} {loss_final:>15.4f}")
    print(
        f"{'Sum of rates':>17}: {K_tot_init:>15.4f} {K_tot_final:>15.4f}    (K_TOT_TARGET={K_TOT_TARGET:.4f})"
    )
    print(f"{'Rates':>17}:")
    print(f"{'':>19}Initial: {rates_init}")
    print(f"{'':>19}Final  : {rates_final}")
    print("=" * 50)

    # ---------------------------------------------------------------------------
    # Uncertainty quantification: resimulate with fitted parameters
    N_RESIM = 500  # Number of trajectories for uncertainty estimation

    print(f"\nRunning {N_RESIM} trajectories for uncertainty estimation...")
    key, subkey = rng.split(key)
    resim_keys = rng.split(subkey, N_RESIM)

    # Run batch of simulations with final model
    x0 = jnp.zeros(model_current.network.n_species).at[0].set(1.0)
    sim_batch_fn = eqx.filter_vmap(
        lambda k: model_current(k, x0, save_propensities=False)
    )
    sim_results_batch = sim_batch_fn(resim_keys)

    # Compute J for each trajectory
    J_per_traj = eqx.filter_vmap(compute_current)(sim_results_batch)

    # Compute sigma = J * A for each trajectory
    log_rates_forward, log_rates_backward = extract_log_rates_from_model(model_current)
    A = compute_affinity(log_rates_forward, log_rates_backward)
    sigma_per_traj = J_per_traj * A

    # Compute mean and SEM (standard error of the mean)
    J_mean = float(jnp.mean(J_per_traj))
    J_std = float(jnp.std(J_per_traj))
    J_sem = J_std / jnp.sqrt(N_RESIM)

    sigma_mean = float(jnp.mean(sigma_per_traj))
    sigma_std = float(jnp.std(sigma_per_traj))
    sigma_sem = sigma_std / jnp.sqrt(N_RESIM)

    uncertainty_stats = {
        "n_resim": N_RESIM,
        "J_mean": J_mean,
        "J_std": J_std,
        "J_sem": float(J_sem),
        "sigma_mean": sigma_mean,
        "sigma_std": sigma_std,
        "sigma_sem": float(sigma_sem),
    }

    print(f"  J:     {J_mean:.6f} ± {J_sem:.6f} (SEM)")
    print(f"  sigma: {sigma_mean:.6f} ± {sigma_sem:.6f} (SEM)")

    # ---------------------------------------------------------------------------
    # Save all optimization results for later analysis
    import pickle
    from datetime import datetime

    import numpy as np

    # Prepare results dictionary with all relevant data
    results_to_save = {
        # Hyperparameters
        "hyperparameters": {
            "N_STATES": N_STATES,
            "K_TOT_TARGET": K_TOT_TARGET,
            "SIGMA_TARGET": SIGMA_TARGET,
            "lambda_sigma": lambda_sigma,
            "lambda_k_tot": lambda_k_tot,
            "learning_rate": learning_rate,
            "n_epochs": n_epochs,
            "batch_size": batch_size,
            "T_sim": T_sim,
            "max_steps_per_sim": max_steps_per_sim,
        },
        # Initial conditions
        "initial_conditions": {
            "log_k_init_forward": np.asarray(log_k_init_forward),
            "log_k_init_backward": np.asarray(log_k_init_backward),
        },
        # Training history (convert JAX arrays to numpy)
        "history": {
            "loss": np.asarray(history["loss"]),
            "J_hat": np.asarray(history["J_hat"]),
            "J_hat_exact": np.asarray(history["J_hat_exact"]),
            "sigma_hat": np.asarray(history["sigma_hat"]),
            "rates": np.asarray(history["rates"]),
            "loss_current": np.asarray(history["loss_current"]),
            "loss_entropy": np.asarray(history["loss_entropy"]),
            "loss_k_tot": np.asarray(history["loss_k_tot"]),
            "K_tot": np.asarray(history["K_tot"]),
            "time_overflow_frac": np.asarray(history["time_overflow_frac"]),
        },
        # Final metrics
        "final_metrics": {
            "J": final_metrics["J"],
            "sigma": final_metrics["sigma"],
            "rates": np.asarray(final_metrics["rates"]),
            "K_tot": final_metrics["K_tot"],
            "loss": final_metrics["loss"],
        },
        # Metadata
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "n_iterations_completed": len(history["loss"]),
        },
        # Uncertainty quantification (SEM from resimulation)
        "uncertainty": uncertainty_stats,
    }

    # Save as pickle (preserves all data types)
    results_filename = "optimization_results.pkl"
    with open(results_filename, "wb") as f:
        pickle.dump(results_to_save, f)
    print(f"\nResults saved to: {results_filename}")

    # Also save as npz for easy numpy loading of arrays
    npz_filename = "optimization_results.npz"
    np.savez(
        npz_filename,
        # Flatten hyperparameters for npz format
        N_STATES=N_STATES,
        K_TOT_TARGET=K_TOT_TARGET,
        SIGMA_TARGET=SIGMA_TARGET,
        lambda_sigma=lambda_sigma,
        lambda_k_tot=lambda_k_tot,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        batch_size=batch_size,
        T_sim=T_sim,
        max_steps_per_sim=max_steps_per_sim,
        # Initial conditions
        log_k_init_forward=np.asarray(log_k_init_forward),
        log_k_init_backward=np.asarray(log_k_init_backward),
        # History arrays
        history_loss=np.asarray(history["loss"]),
        history_J_hat=np.asarray(history["J_hat"]),
        history_J_hat_exact=np.asarray(history["J_hat_exact"]),
        history_sigma_hat=np.asarray(history["sigma_hat"]),
        history_rates=np.asarray(history["rates"]),
        history_loss_current=np.asarray(history["loss_current"]),
        history_loss_entropy=np.asarray(history["loss_entropy"]),
        history_loss_k_tot=np.asarray(history["loss_k_tot"]),
        history_K_tot=np.asarray(history["K_tot"]),
        history_time_overflow_frac=np.asarray(history["time_overflow_frac"]),
        # Final metrics
        final_J=final_metrics["J"],
        final_sigma=final_metrics["sigma"],
        final_rates=np.asarray(final_metrics["rates"]),
        final_K_tot=final_metrics["K_tot"],
        final_loss=final_metrics["loss"],
        # Uncertainty quantification (SEM from resimulation)
        n_resim=N_RESIM,
        J_mean=J_mean,
        J_std=J_std,
        J_sem=J_sem,
        sigma_mean=sigma_mean,
        sigma_std=sigma_std,
        sigma_sem=sigma_sem,
    )
    print(f"Results also saved to: {npz_filename}")

    # ---------------------------------------------------------------------------
    # Plot optimization traces

    # --- plotting ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    iterations = jnp.arange(len(history["loss"]))

    # Total loss
    ax = axes[0]
    ax.plot(iterations, history["loss"], "k-", linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total Loss")
    ax.set_title("Total Loss")
    ax.grid(True, alpha=0.3)
    # ax.set_yscale('log')

    # Current J_hat
    ax = axes[1]
    ax.plot(
        iterations,
        history["J_hat_exact"],
        "-",
        color="gray",
        linewidth=2,
        label=r"$\hat{J}_{exact}$",
        alpha=0.7,
    )
    ax.plot(iterations, history["J_hat"], "b-", linewidth=2, label=r"$\hat{J}$")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Current (cycles/time)")
    ax.set_title("Steady-State Current (Maximized)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Entropy production σ_hat
    ax = axes[2]
    ax.plot(
        iterations, history["sigma_hat"], "g-", linewidth=2, label=r"$\hat{\sigma}$"
    )
    ax.axhline(SIGMA_TARGET, color="k", linestyle="--", linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Entropy Production")
    ax.set_title("Entropy Production Rate")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    plt.tight_layout()
    plt.savefig("training-traces.png")
    plt.close()

    # ---------------------------------------------------------------------------
    # Theoretical Pareto curve (symmetric ring) + overlay optimized point
    # Uses the same textbook convention as above:
    #   J(F)     = (K_TOT/9) * tanh(F/2)
    #   sigma(F) = J(F) * (3F)

    F_grid = jnp.linspace(0.01, 10.0, 1000)
    J_theory = (float(K_TOT_TARGET) / 9.0) * jnp.tanh(F_grid / 2.0)
    sigma_theory = J_theory * (3.0 * F_grid)

    # Optimized point from this training run
    J_opt = float(history["J_hat_exact"][-1])
    sigma_opt = float(history["sigma_hat"][-1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # LINEAR SCALE

    ax1.plot(
        sigma_theory,
        J_theory,
        color="red",
        linewidth=2.5,
        label=f"Theory (symmetric ring, $K_{{\\rm tot}}={float(K_TOT_TARGET):.3f}$)",
    )

    # Optional: show the training trajectory in (sigma, J) space
    ax1.plot(
        jnp.asarray(history["sigma_hat"]),
        jnp.asarray(history["J_hat_exact"]),
        "k-",
        alpha=0.25,
        linewidth=1.5,
        label="Training trajectory",
    )

    ax1.scatter(
        [sigma_opt],
        [J_opt],
        s=30,
        color="dodgerblue",
        edgecolor="black",
        linewidth=1.5,
        zorder=5,
        label=f"Optimized: J={J_opt:.4f}, σ={sigma_opt:.4f}",
    )

    ax1.set_xlabel(r"Entropy production $\sigma$")
    ax1.set_ylabel(r"Cycle current $J$ (cycles/time)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    # LOG-LOG SCALE

    ax2.plot(
        sigma_theory,
        J_theory,
        color="red",
        linewidth=2.5,
        label=f"Theory (symmetric ring, $K_{{\\rm tot}}={float(K_TOT_TARGET):.3f}$)",
    )

    # Optional: show the training trajectory in (sigma, J) space
    ax2.plot(
        jnp.asarray(history["sigma_hat"]),
        jnp.asarray(history["J_hat_exact"]),
        "k-",
        alpha=0.25,
        linewidth=1.5,
        label="Training trajectory",
    )

    ax2.scatter(
        [sigma_opt],
        [J_opt],
        s=30,
        color="dodgerblue",
        edgecolor="black",
        linewidth=1.5,
        zorder=5,
        label=f"Optimized: J={J_opt:.4f}, σ={sigma_opt:.4f}",
    )

    # Compare with theory at the same sigma value
    idx_closest = jnp.abs(sigma_theory - sigma_opt).argmin()
    J_theory_at_sigma = float(J_theory[idx_closest])
    rel_error = (J_opt - J_theory_at_sigma) / J_theory_at_sigma

    annotation_text = (
        f"$J_{{\\rm theory}}(\\sigma={sigma_opt:.3g})$ = {J_theory_at_sigma:.4g}\n"
        f"Relative error: {rel_error:+.2%}"
    )
    ax2.text(
        0.05,
        0.98,
        annotation_text,
        transform=ax2.transAxes,
        fontsize=12,
        verticalalignment="top",
        horizontalalignment="left",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )

    ax2.set_xlabel(r"Entropy production $\sigma$")
    ax2.set_ylabel(r"Cycle current $J$ (cycles/time)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    ax2.set_xscale("log")
    ax2.set_yscale("log")

    fig.suptitle("Theory vs optimization trajectory")

    plt.tight_layout()
    plt.savefig("theory-vs-optimization-trajectory.png")
    plt.close()

    # ---------------------------------------------------------------------------
    # Rate Evolution Plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))

    # Log-rates evolution (forward rates only)
    forward_indices = [0, 1, 2]  # Indices in the rates array for forward rates
    rate_names_log = [r"$\log k_{12}^+$", r"$\log k_{23}^+$", r"$\log k_{31}^+$"]
    colors = ["C0", "C1", "C2"]

    for idx, i in enumerate(forward_indices):
        log_rates_history = jnp.log(history["rates"][:, i])
        ax1.plot(
            iterations,
            log_rates_history,
            label=rate_names_log[idx],
            color=colors[idx],
            linewidth=2,
        )

    ax1.set_xlabel("Iteration", fontsize=12)
    ax1.set_ylabel("Log Rate", fontsize=12)
    ax1.set_title("Forward Log-Rate Evolution", fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Actual rates evolution (forward rates only)
    rate_names_exp = [r"$k_{12}^+$", r"$k_{23}^+$", r"$k_{31}^+$"]

    for idx, i in enumerate(forward_indices):
        rates = history["rates"][:, i]
        ax2.plot(
            iterations,
            rates,
            label=rate_names_exp[idx],
            color=colors[idx],
            linewidth=2,
        )

    ax2.set_xlabel("Iteration", fontsize=12)
    ax2.set_ylabel("Rate (1/time)", fontsize=12)
    ax2.set_title("Forward Rate Evolution", fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    # ax2.set_yscale('log')

    # Sum of rates evolution
    sum_of_rates = jnp.sum(history["rates"], axis=1)
    ax3.plot(iterations, sum_of_rates, color="black", linewidth=2)
    ax3.axhline(
        K_TOT_TARGET,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"K_TOT = {K_TOT_TARGET:.4f}",
    )
    ax3.set_xlabel("Iteration", fontsize=12)
    ax3.set_ylabel("Sum of Rates", fontsize=12)
    ax3.set_title("Total Rate Sum Evolution", fontsize=14)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("rate-evolution.png")
    plt.close()
