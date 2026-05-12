# ASEP Ring: Maximum Entropy Production on a Disordered Ring
#
# Problem: Given an ASEP ring with site-dependent forward rates k⁺_i
# and a fixed backward rate k⁻, find the forward rate distribution that
# maximizes steady-state current under an entropy production constraint.
#
# Theorem: For a 1D ring with hard-core exclusion, the current is strictly
# maximized when all hopping rates are identical (k_i = k).
#
# Method: Maximum Entropy Production (MEP) formulation
# - Forward reactions: P_i + H_{i+1} → H_i + P_{i+1} with rate k⁺_i (optimizable)
# - Backward reactions: H_i + P_{i+1} → P_i + H_{i+1} with rate k⁻ (fixed)
# - Affinity: A = Σlog(k⁺_i/k⁻) = Σlog(k⁺_i) - L*log(k⁻)
# - Entropy production: σ = J × A
#
# Analytic Result: The maximal current is J*(ρ) = k̄ · ρ(1-ρ) where ρ = N/L.
#
# Validation: Initialize with disordered rates, optimize, and verify that:
# 1. Rates converge to uniform
# 2. Optimized current matches the analytic parabola J = ρ(1-ρ)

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


def build_asep_ring(
    L: int, log_rates_forward: jax.Array, log_rate_backward: float
) -> ReactionNetwork:
    """
    Build a ASEP ring ReactionNetwork with L sites.

    The ASEP on a ring has:
    - L sites with periodic boundary conditions
    - Particles (P) and holes (H) as explicit species
    - Forward hopping: P_i + H_{i+1} → H_i + P_{i+1} with rate k⁺_i (optimizable)
    - Backward hopping: H_i + P_{i+1} → P_i + H_{i+1} with rate k⁻ (fixed, same for all)

    Args:
        L: Number of lattice sites
        log_rates_forward: Array of shape (L,) with log(k⁺_i) for each site
        log_rate_backward: Scalar log(k⁻), the fixed backward rate (same for all sites)

    Returns:
        ReactionNetwork with 2L reactions (forward and backward per site)

    Note:
        Species are ordered alphabetically by ReactionNetwork.
        We use zero-padded indices (H00, H01, ...) to ensure alphabetical
        order matches numerical order.

        Reaction ordering:
        - Even indices (0, 2, 4, ...): Forward hops (hop_fwd_i)
        - Odd indices (1, 3, 5, ...): Backward hops (hop_bwd_i)
    """
    # Determine number of digits needed for zero-padding
    n_digits = len(str(L - 1))

    reactions = []
    for i in range(L):
        i_next = (i + 1) % L  # Periodic boundary condition

        # Zero-pad indices to ensure alphabetical = numerical ordering
        Pi = f"P{i:0{n_digits}d}"
        Hi_next = f"H{i_next:0{n_digits}d}"
        Hi = f"H{i:0{n_digits}d}"
        Pi_next = f"P{i_next:0{n_digits}d}"

        # Forward hop: particle moves forward
        reaction_fwd = f"{Pi} + {Hi_next} -> {Hi} + {Pi_next}"
        reactions.append(
            Reaction(
                reaction_fwd,
                MassAction(log_rates_forward[i], transform=jnp.exp),
                name=f"hop_fwd_{i}",
            )
        )

        # Backward hop: particle moves backward (reverse of forward)
        reaction_bwd = f"{Hi} + {Pi_next} -> {Pi} + {Hi_next}"
        reactions.append(
            Reaction(
                reaction_bwd,
                MassAction(log_rate_backward, transform=jnp.exp),
                name=f"hop_bwd_{i}",
            )
        )

    return ReactionNetwork(reactions)


def create_initial_state(L: int, N: int, network: ReactionNetwork) -> jax.Array:
    """
    Create initial state with N particles distributed on the first N sites.

    Args:
        L: Number of lattice sites
        N: Number of particles (must be < L)
        network: ReactionNetwork to verify species ordering

    Returns:
        Initial state array matching network.species ordering

    Note:
        Species ordering (alphabetical): H00, H01, ..., H{L-1}, P00, P01, ..., P{L-1}
        (zero-padded to ensure alphabetical = numerical ordering)
        - x0[0:L] = holes (H_i)
        - x0[L:2L] = particles (P_i)

        Initial configuration: particles at sites 0, 1, ..., N-1
        - H_i = 0 for i < N (occupied sites have no hole)
        - H_i = 1 for i >= N (empty sites have a hole)
        - P_i = 1 for i < N (occupied sites have a particle)
        - P_i = 0 for i >= N (empty sites have no particle)
    """
    assert N < L, f"Number of particles N={N} must be less than sites L={L}"
    assert N > 0, f"Number of particles N={N} must be positive"

    # Determine number of digits needed for zero-padding (must match build_asep_ring)
    n_digits = len(str(L - 1))

    # Verify species ordering (zero-padded indices)
    expected_species = tuple(
        [f"H{i:0{n_digits}d}" for i in range(L)]
        + [f"P{i:0{n_digits}d}" for i in range(L)]
    )
    assert network.species == expected_species, (
        f"Species ordering mismatch.\n"
        f"Expected: {expected_species[:5]}...{expected_species[-5:]}\n"
        f"Got: {network.species[:5]}...{network.species[-5:]}"
    )

    x0 = jnp.zeros(2 * L)

    # Holes: H_i = 1 if site i is empty (i >= N)
    x0 = x0.at[N:L].set(1.0)  # H_N to H_{L-1} = 1

    # Particles: P_i = 1 if site i is occupied (i < N)
    x0 = x0.at[L : L + N].set(1.0)  # P_0 to P_{N-1} = 1

    return x0


def compute_current(sim_results, L: int):
    """
    Compute NET steady-state current from a trajectory (non-differentiable, for evaluation).

    In ASEP, current J = (forward hops - backward hops) / (L * T)
    - Forward reactions have even indices (0, 2, 4, ...)
    - Backward reactions have odd indices (1, 3, 5, ...)

    Args:
        sim_results: SimulationResults from stochastix
        L: Number of lattice sites

    Returns:
        Net current J = (forward_hops - backward_hops) / (L * T)
    """
    reactions = sim_results.reactions
    valid_mask = reactions >= 0  # Filter padding (-1 values)

    # Forward reactions: even indices (0, 2, 4, ..., 2L-2)
    # Backward reactions: odd indices (1, 3, 5, ..., 2L-1)
    forward_mask = (reactions % 2 == 0) & valid_mask
    backward_mask = (reactions % 2 == 1) & valid_mask

    forward_hops = jnp.sum(forward_mask)
    backward_hops = jnp.sum(backward_mask)
    net_hops = forward_hops - backward_hops

    T = sim_results.t[-1] - sim_results.t[0]

    # Avoid division by zero
    T = jnp.maximum(T, 1e-10)

    return net_hops / (L * T)


def compute_current_differentiable(sim_results, L: int):
    """
    Compute differentiable NET current estimate from propensities.

    Uses time-weighted propensities:
    J ≈ (1/T) × ∫(a_forward - a_backward) dt

    For ASEP with 2L reactions:
    - Forward reactions: even indices (0, 2, 4, ..., 2L-2)
    - Backward reactions: odd indices (1, 3, 5, ..., 2L-1)

    Args:
        sim_results: SimulationResults with propensities saved
        L: Number of lattice sites

    Returns:
        Differentiable net current estimate
    """
    propensities = sim_results.propensities  # (n_steps, 2L)
    t = sim_results.t

    # Compute time steps (dt between consecutive times)
    dt = jnp.diff(t)  # (n,) time steps

    # Match propensity length to dt length
    n_dt = dt.shape[0]
    a = propensities[:n_dt]  # truncate propensities to match dt

    # Forward propensities: even columns (0, 2, 4, ...)
    # Backward propensities: odd columns (1, 3, 5, ...)
    a_forward = a[:, 0::2]  # shape (n_dt, L)
    a_backward = a[:, 1::2]  # shape (n_dt, L)

    # Net propensity per time step (sum over all sites)
    net_propensity = jnp.sum(a_forward - a_backward, axis=1)  # (n_dt,)

    # Time-weighted integral - clip dt to avoid inf * 0 = nan
    dt_safe = jnp.where(jnp.isfinite(dt), dt, 0.0)
    integral = jnp.sum(net_propensity * dt_safe)
    T = jnp.sum(dt_safe)

    # Avoid division by zero
    T = jnp.maximum(T, 1e-10)

    return integral / (L * T)


def extract_log_rates_from_model(model, L: int):
    """
    Extract log-rates from a StochasticModel with ASEP.

    Returns:
        Tuple of (log_rates_forward, log_rate_backward)
        - log_rates_forward: Array of shape (L,) with log(k⁺_i)
        - log_rate_backward: Scalar log(k⁻) (same for all sites)
    """
    reactions = model.network.reactions

    # Forward reactions have even indices: 0, 2, 4, ...
    log_rates_forward = jnp.array(
        [jnp.asarray(reactions[2 * i].kinetics.k) for i in range(L)]
    )

    # Backward rate is the same for all (use first backward reaction)
    log_rate_backward = jnp.asarray(reactions[1].kinetics.k)

    return log_rates_forward, log_rate_backward


def extract_rates_from_model(model, L: int):
    """
    Extract actual rates (exponentiated log-rates) from a StochasticModel.

    Returns:
        Tuple of (rates_forward, rate_backward)
        - rates_forward: Array of shape (L,) with k⁺_i
        - rate_backward: Scalar k⁻
    """
    log_rates_forward, log_rate_backward = extract_log_rates_from_model(model, L)
    return jnp.exp(log_rates_forward), jnp.exp(log_rate_backward)


def compute_affinity(log_rates_forward: jax.Array, log_rate_backward: float, L: int):
    """
    Compute cycle affinity from log-rates.

    A = Σlog(k⁺_i/k⁻) = Σlog(k⁺_i) - L*log(k⁻)
    """
    return jnp.sum(log_rates_forward) - L * log_rate_backward


def compute_entropy_production(J_hat, log_rates_forward, log_rate_backward, L: int):
    """
    Compute entropy production rate.

    σ = J × A where A = Σlog(k⁺_i/k⁻)
    """
    A = compute_affinity(log_rates_forward, log_rate_backward, L)
    return J_hat * A


def loss_fn(
    model,
    keys,
    L: int,
    x0: jax.Array,
    lambda_rate_sum: float,
    rate_sum_target: float,
):
    """
    Compute loss for entropy production maximization (MEP formulation).

    Loss = -σ + λ_k * (log(Σk⁺) - log(Σk⁺_target))²

    where σ = J × A is the entropy production rate and A = Σlog(k⁺/k⁻) is the affinity.

    Args:
        model: StochasticModel with ASEP network
        keys: Batch of random keys
        L: Number of lattice sites
        x0: Initial state
        lambda_rate_sum: Weight for rate sum constraint
        rate_sum_target: Target for sum of forward rates (default: L for k̄⁺ = 1)

    Returns:
        (total_loss, info_dict)
    """
    # Simulate batch of trajectories (need propensities for differentiable current)
    sim_batch_fn = eqx.filter_vmap(lambda k: model(k, x0, save_propensities=True))
    sim_results_batch = sim_batch_fn(keys)

    # Check for time overflow (simulation ran out of steps)
    time_overflow_frac = jnp.mean(sim_results_batch.time_overflow.astype(jnp.float32))

    # Compute differentiable net current from propensities
    compute_current_batch = eqx.filter_vmap(
        lambda sim: compute_current_differentiable(sim, L)
    )
    J_batch = compute_current_batch(sim_results_batch)
    J_hat = jnp.mean(J_batch)

    # Compute exact current for each trajectory (for logging)
    compute_current_batch_exact = eqx.filter_vmap(lambda sim: compute_current(sim, L))
    J_batch_exact = compute_current_batch_exact(sim_results_batch)
    J_exact = jnp.mean(J_batch_exact)

    # Extract log-rates from model
    log_rates_forward, log_rate_backward = extract_log_rates_from_model(model, L)
    rates_forward = jnp.exp(log_rates_forward)

    # Compute affinity: A = Σlog(k⁺_i) - L*log(k⁻)
    A = compute_affinity(log_rates_forward, log_rate_backward, L)

    # Entropy production: σ = J × A (this couples J with rates through A!)
    sigma_hat = J_hat * A

    # MAXIMIZE entropy production σ = J × A
    loss_sigma = -sigma_hat

    # Rate sum constraint: Σk⁺_i ≈ rate_sum_target (default L for k̄⁺ = 1)
    log_rate_sum = jax.scipy.special.logsumexp(log_rates_forward)
    loss_rate_sum = lambda_rate_sum * (log_rate_sum - jnp.log(rate_sum_target)) ** 2

    total_loss = loss_sigma + loss_rate_sum

    # Rate uniformity metric: coefficient of variation of forward rates
    rate_cv = jnp.std(rates_forward) / jnp.mean(rates_forward)
    k_bar = jnp.mean(rates_forward)

    return total_loss, {
        "J_hat": J_hat,
        "J_hat_exact": J_exact,
        "sigma_hat": sigma_hat,
        "A": A,
        "k_bar": k_bar,
        "loss_sigma": loss_sigma,
        "loss_rate_sum": loss_rate_sum,
        "time_overflow_frac": time_overflow_frac,
        "rate_sum": jnp.sum(rates_forward),
        "rate_cv": rate_cv,
        "rate_min": jnp.min(rates_forward),
        "rate_max": jnp.max(rates_forward),
    }


def train_model(
    model,
    L: int,
    N: int,
    lambda_rate_sum: float = 10.0,
    rate_sum_target: float = None,
    learning_rate: float = 1e-2,
    batch_size: int = 64,
    n_epochs: int = 500,
    T_sim: float = 100.0,
    key=None,
    verbose: bool = True,
    log_interval: int = None,
):
    """
    Train a ASEP model to maximize entropy production (MEP).

    This implements the Maximum Entropy Production (MEP) approach:
    - Start with disordered (random) forward rates
    - Optimize to maximize σ = J × A (entropy production)
    - The rate sum constraint keeps average rate fixed
    - Expected result: uniform forward rates k⁺_i = k̄⁺

    Args:
        model: Initial StochasticModel (with disordered forward rates)
        L: Number of lattice sites
        N: Number of particles
        lambda_rate_sum: Weight for rate sum constraint (default: 10.0)
        rate_sum_target: Target sum of forward rates (default: L for k̄⁺ = 1)
        learning_rate: Adam learning rate
        batch_size: Number of trajectories per batch
        n_epochs: Number of training epochs
        T_sim: Simulation time per trajectory
        key: Random key
        verbose: Print progress
        log_interval: Print detailed logs every N iterations

    Returns:
        Dictionary with model, history, and final_metrics
    """
    density = N / L

    # Default rate sum target: L (so average forward rate = 1)
    if rate_sum_target is None:
        rate_sum_target = float(L)

    # Create initial state
    x0 = create_initial_state(L, N, model.network)

    # Wrap loss for gradient computation
    def loss_and_grad_train(model, keys):
        def loss_wrapper(m):
            loss_val, info = loss_fn(
                m,
                keys,
                L,
                x0,
                lambda_rate_sum,
                rate_sum_target,
            )
            return loss_val, info

        (loss_val, info), grad = eqx.filter_value_and_grad(loss_wrapper, has_aux=True)(
            model
        )
        return loss_val, grad, info

    # Initialize optimizer
    optimizer = optax.adam(learning_rate, b1=0.8, b2=0.9)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    # Initialize history storage
    history = {
        "loss": [],
        "J_hat": [],
        "J_hat_exact": [],
        "sigma_hat": [],
        "A": [],
        "k_bar": [],
        "rates": [],
        "loss_sigma": [],
        "loss_rate_sum": [],
        "rate_sum": [],
        "rate_cv": [],
        "rate_min": [],
        "rate_max": [],
        "time_overflow_frac": [],
    }

    # Theoretical maximum current for this density (with uniform rates k̄ = rate_sum_target/L)
    k_bar_expected = rate_sum_target / L
    J_theory = k_bar_expected * density * (1 - density)

    # Training loop
    if verbose:
        print("ASEP Ring: Maximum Entropy Production (MEP)")
        print("=" * 60)
        print(f"System: L={L}, N={N}, density ρ={density:.4f}")
        print("Objective: Maximize σ = J × A (entropy production)")
        print(f"Constraint: sum of forward rates Σk⁺ = {rate_sum_target:.4f}")
        print(f"Theory: J* = k̄ · ρ(1-ρ) = {J_theory:.6f} (if uniform)")
        print(f"Training: {n_epochs} epochs, batch size {batch_size}")
        print("=" * 60)
        print()

    iterator = tqdm(range(n_epochs)) if verbose else range(n_epochs)

    for iteration in iterator:
        try:
            # Generate batch of keys
            key, subkey = rng.split(key)
            batch_keys = rng.split(subkey, batch_size)

            # Compute loss and gradient
            loss_val, grad, info = loss_and_grad_train(model, batch_keys)

            # Update model parameters
            updates, opt_state = optimizer.update(
                grad, opt_state, eqx.filter(model, eqx.is_array)
            )
            model = eqx.apply_updates(model, updates)

            # Store history
            rates_current, _ = extract_rates_from_model(model, L)
            history["loss"].append(float(loss_val))
            history["J_hat"].append(float(info["J_hat"]))
            history["J_hat_exact"].append(float(info["J_hat_exact"]))
            history["sigma_hat"].append(float(info["sigma_hat"]))
            history["A"].append(float(info["A"]))
            history["k_bar"].append(float(info["k_bar"]))
            history["rates"].append(rates_current.copy())
            history["loss_sigma"].append(float(info["loss_sigma"]))
            history["loss_rate_sum"].append(float(info["loss_rate_sum"]))
            history["rate_sum"].append(float(info["rate_sum"]))
            history["rate_cv"].append(float(info["rate_cv"]))
            history["rate_min"].append(float(info["rate_min"]))
            history["rate_max"].append(float(info["rate_max"]))
            history["time_overflow_frac"].append(float(info["time_overflow_frac"]))

            # Print progress
            if (
                verbose
                and log_interval is not None
                and (iteration + 1) % log_interval == 0
            ):
                print(f"\nIteration {iteration + 1}/{n_epochs}")
                print(f"  Loss: {loss_val:.4f}")
                print(f"  J: {info['J_hat_exact']:.6f} (theory: {J_theory:.6f})")
                print(f"  σ: {info['sigma_hat']:.4f}")
                print(f"  k̄⁺: {info['k_bar']:.4f}")
                print(f"  Rate CV: {info['rate_cv']:.4f}")
                print(f"  Rates: [{info['rate_min']:.3f}, {info['rate_max']:.3f}]")

        except KeyboardInterrupt:
            if verbose:
                print("Keyboard interrupt. Saving current state...")
            break

    # Convert history lists to arrays
    for hist_key in history:
        history[hist_key] = jnp.array(history[hist_key])

    # Extract final metrics
    rates_final, rate_bwd = extract_rates_from_model(model, L)
    log_rates_final, log_rate_bwd = extract_log_rates_from_model(model, L)
    final_metrics = {
        "J": float(history["J_hat_exact"][-1]),
        "sigma": float(history["sigma_hat"][-1]),
        "A": float(history["A"][-1]),
        "k_bar": float(history["k_bar"][-1]),
        "rates_forward": rates_final,
        "rate_backward": float(rate_bwd),
        "log_rates_forward": log_rates_final,
        "log_rate_backward": float(log_rate_bwd),
        "rate_sum": float(history["rate_sum"][-1]),
        "rate_cv": float(history["rate_cv"][-1]),
        "rate_min": float(history["rate_min"][-1]),
        "rate_max": float(history["rate_max"][-1]),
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
        description="ASEP Ring: Maximize entropy production (MEP formulation)"
    )
    # System parameters
    parser.add_argument(
        "--L", type=int, default=10, help="Number of lattice sites (default: 10)"
    )
    parser.add_argument(
        "--N", type=int, default=5, help="Number of particles (default: 5)"
    )
    # MEP constraint parameters
    parser.add_argument(
        "--lambda-rate-sum",
        type=float,
        default=100,
        help="Rate sum constraint weight (default: 100)",
    )
    parser.add_argument(
        "--k-minus",
        type=float,
        default=0.01,
        help="Fixed backward rate k⁻ (default: 0.01)",
    )
    # Initial disorder
    parser.add_argument(
        "--disorder",
        type=float,
        default=0.5,
        help="Initial rate disorder: std of log-rates (default: 0.5)",
    )
    # Training parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-1, help="Learning rate (default: 0.1)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Mini-batch size (default: 8)"
    )
    parser.add_argument(
        "--T-sim",
        type=float,
        default=100.0,
        help="Simulation time per trajectory (default: 100.0)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000,
        help="Max SSA steps per trajectory (default: 10000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    args = parser.parse_args()

    # Set random seed
    key = rng.PRNGKey(args.seed)

    # System parameters
    L = args.L
    N = args.N
    density = N / L

    # MEP constraint parameters
    lambda_rate_sum = args.lambda_rate_sum
    K_MINUS = args.k_minus  # Fixed backward rate
    LOG_K_MINUS = jnp.log(K_MINUS)

    # Rate sum target: L (so average forward rate = 1)
    RATE_SUM_TARGET = float(L)
    K_BAR_TARGET = 1.0  # Expected average forward rate

    # Optimization settings
    learning_rate = args.lr
    n_epochs = args.epochs
    batch_size = args.batch_size
    T_sim = args.T_sim
    max_steps_per_sim = args.max_steps

    # Initial log-rates: DISORDERED (random) forward rates to make optimization non-trivial
    # We center around log(1) = 0 with disorder
    key, subkey = rng.split(key)
    log_k_init_forward = args.disorder * rng.normal(subkey, (L,))

    # Build initial model with ASEP
    # keep k- fixed and not trainable
    network = build_asep_ring(L, log_k_init_forward, float(LOG_K_MINUS))
    model_init = stx.StochasticModel(
        network,
        solver=stx.DifferentiableDirect(),
        T=T_sim,
        max_steps=max_steps_per_sim,
    )

    # Verify species and reactions
    print(f"Species ordering: {network.species[:3]}...{network.species[-3:]}")
    print(f"Number of species: {network.n_species} (expected: {2 * L})")
    print(f"Number of reactions: {len(network.reactions)} (expected: {2 * L})")
    print()

    # Initial rate statistics
    rates_init_forward = jnp.exp(log_k_init_forward)
    print("Initial forward rates (disordered):")
    print(f"  Mean: {jnp.mean(rates_init_forward):.4f}")
    print(f"  Std:  {jnp.std(rates_init_forward):.4f}")
    print(f"  CV:   {jnp.std(rates_init_forward) / jnp.mean(rates_init_forward):.4f}")
    print(
        f"  Range: [{jnp.min(rates_init_forward):.4f}, {jnp.max(rates_init_forward):.4f}]"
    )
    print(f"Fixed backward rate k⁻ = {K_MINUS:.4f}")
    print()

    result = train_model(
        model=model_init,
        L=L,
        N=N,
        lambda_rate_sum=lambda_rate_sum,
        rate_sum_target=RATE_SUM_TARGET,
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
    # Compare initial and final metrics

    print("\n" + "=" * 60)
    print("Training Summary (Initial vs Final):")
    print("=" * 60)

    def hist1(hname):
        arr = history[hname]
        if isinstance(arr, list) or hasattr(arr, "__getitem__"):
            return arr[0], arr[-1]
        else:
            return arr, arr

    J_init, J_final = hist1("J_hat_exact")
    sigma_init, sigma_final = hist1("sigma_hat")
    k_bar_init, k_bar_final = hist1("k_bar")
    loss_init, loss_final = hist1("loss")
    rate_cv_init, rate_cv_final = hist1("rate_cv")
    rate_min_init, rate_min_final = hist1("rate_min")
    rate_max_init, rate_max_final = hist1("rate_max")

    rates_init = history["rates"][0] if len(history["rates"]) > 0 else None
    rates_final = history["rates"][-1] if len(history["rates"]) > 0 else None

    # Theoretical values
    J_theory = K_BAR_TARGET * density * (1 - density)

    print(f"{'':>20} {'Initial':>15} {'Final':>15} {'Theory/Target':>15}")
    print("-" * 70)
    print(f"{'J':>20}: {J_init:>15.6f} {J_final:>15.6f} {J_theory:>15.6f}")
    print(
        f"{'σ (entropy prod)':>20}: {sigma_init:>15.4f} {sigma_final:>15.4f} {'(maximized)':>15}"
    )
    print(
        f"{'k̄⁺ (avg fwd rate)':>20}: {k_bar_init:>15.4f} {k_bar_final:>15.4f} {K_BAR_TARGET:>15.4f}"
    )
    print(
        f"{'Rate CV':>20}: {rate_cv_init:>15.4f} {rate_cv_final:>15.4f} {'0.0000':>15}"
    )
    print(
        f"{'Rate min':>20}: {rate_min_init:>15.4f} {rate_min_final:>15.4f} {K_BAR_TARGET:>15.4f}"
    )
    print(
        f"{'Rate max':>20}: {rate_max_init:>15.4f} {rate_max_final:>15.4f} {K_BAR_TARGET:>15.4f}"
    )
    print(f"{'Loss':>20}: {loss_init:>15.4f} {loss_final:>15.4f}")
    print("=" * 70)

    # ---------------------------------------------------------------------------
    # Uncertainty quantification: resimulate with fitted parameters
    N_RESIM = 500

    print(f"\nRunning {N_RESIM} trajectories for uncertainty estimation...")
    key, subkey = rng.split(key)
    resim_keys = rng.split(subkey, N_RESIM)

    # Run batch of simulations with final model
    x0 = create_initial_state(L, N, model_current.network)
    sim_batch_fn = eqx.filter_vmap(
        lambda k: model_current(k, x0, save_propensities=False)
    )
    sim_results_batch = sim_batch_fn(resim_keys)

    # Compute J for each trajectory
    J_per_traj = eqx.filter_vmap(lambda sim: compute_current(sim, L))(sim_results_batch)

    # Compute sigma = J * A for each trajectory
    log_rates_forward_final, log_rate_backward_final = extract_log_rates_from_model(
        model_current, L
    )
    A_final = compute_affinity(log_rates_forward_final, log_rate_backward_final, L)
    sigma_per_traj = J_per_traj * A_final

    # Compute mean and SEM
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

    print(f"  J = {J_mean:.6f} ± {J_sem:.6f} (SEM)")
    print(f"  σ = {sigma_mean:.6f} ± {sigma_sem:.6f} (SEM)")
    print(f"  J_theory = {J_theory:.6f}")
    print(f"  Relative error (J): {(J_mean - J_theory) / J_theory * 100:+.2f}%")

    # ---------------------------------------------------------------------------
    # Save all optimization results

    import pickle
    from datetime import datetime

    import numpy as np

    results_to_save = {
        # Hyperparameters
        "hyperparameters": {
            "L": L,
            "N": N,
            "density": density,
            "lambda_rate_sum": lambda_rate_sum,
            "k_minus": K_MINUS,
            "rate_sum_target": RATE_SUM_TARGET,
            "disorder": args.disorder,
            "learning_rate": learning_rate,
            "n_epochs": n_epochs,
            "batch_size": batch_size,
            "T_sim": T_sim,
            "max_steps_per_sim": max_steps_per_sim,
            "seed": args.seed,
        },
        # Initial conditions
        "initial_conditions": {
            "log_k_init_forward": np.asarray(log_k_init_forward),
            "rates_init_forward": np.asarray(jnp.exp(log_k_init_forward)),
            "log_k_minus": float(LOG_K_MINUS),
        },
        # Training history
        "history": {
            "loss": np.asarray(history["loss"]),
            "J_hat": np.asarray(history["J_hat"]),
            "J_hat_exact": np.asarray(history["J_hat_exact"]),
            "sigma_hat": np.asarray(history["sigma_hat"]),
            "A": np.asarray(history["A"]),
            "k_bar": np.asarray(history["k_bar"]),
            "rates": np.asarray(history["rates"]),
            "loss_sigma": np.asarray(history["loss_sigma"]),
            "loss_rate_sum": np.asarray(history["loss_rate_sum"]),
            "rate_sum": np.asarray(history["rate_sum"]),
            "rate_cv": np.asarray(history["rate_cv"]),
            "rate_min": np.asarray(history["rate_min"]),
            "rate_max": np.asarray(history["rate_max"]),
            "time_overflow_frac": np.asarray(history["time_overflow_frac"]),
        },
        # Final metrics
        "final_metrics": {
            "J": final_metrics["J"],
            "sigma": final_metrics["sigma"],
            "A": final_metrics["A"],
            "k_bar": final_metrics["k_bar"],
            "rates_forward": np.asarray(final_metrics["rates_forward"]),
            "rate_backward": final_metrics["rate_backward"],
            "log_rates_forward": np.asarray(final_metrics["log_rates_forward"]),
            "log_rate_backward": final_metrics["log_rate_backward"],
            "rate_sum": final_metrics["rate_sum"],
            "rate_cv": final_metrics["rate_cv"],
            "rate_min": final_metrics["rate_min"],
            "rate_max": final_metrics["rate_max"],
            "loss": final_metrics["loss"],
        },
        # Metadata
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "n_iterations_completed": len(history["loss"]),
        },
        # Uncertainty quantification
        "uncertainty": uncertainty_stats,
        # Theory comparison
        "theory": {
            "J_theory": float(J_theory),
            "k_bar_target": float(K_BAR_TARGET),
        },
    }

    # Save as pickle
    results_filename = "optimization_results.pkl"
    with open(results_filename, "wb") as f:
        pickle.dump(results_to_save, f)
    print(f"\nResults saved to: {results_filename}")

    # Also save as npz
    npz_filename = "optimization_results.npz"
    np.savez(
        npz_filename,
        # Hyperparameters
        L=L,
        N=N,
        density=density,
        lambda_rate_sum=lambda_rate_sum,
        k_minus=K_MINUS,
        rate_sum_target=RATE_SUM_TARGET,
        disorder=args.disorder,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        batch_size=batch_size,
        T_sim=T_sim,
        max_steps_per_sim=max_steps_per_sim,
        seed=args.seed,
        # Initial conditions
        log_k_init_forward=np.asarray(log_k_init_forward),
        rates_init_forward=np.asarray(jnp.exp(log_k_init_forward)),
        log_k_minus=float(LOG_K_MINUS),
        # History
        history_loss=np.asarray(history["loss"]),
        history_J_hat=np.asarray(history["J_hat"]),
        history_J_hat_exact=np.asarray(history["J_hat_exact"]),
        history_sigma_hat=np.asarray(history["sigma_hat"]),
        history_A=np.asarray(history["A"]),
        history_k_bar=np.asarray(history["k_bar"]),
        history_rates=np.asarray(history["rates"]),
        history_loss_sigma=np.asarray(history["loss_sigma"]),
        history_loss_rate_sum=np.asarray(history["loss_rate_sum"]),
        history_rate_sum=np.asarray(history["rate_sum"]),
        history_rate_cv=np.asarray(history["rate_cv"]),
        history_rate_min=np.asarray(history["rate_min"]),
        history_rate_max=np.asarray(history["rate_max"]),
        history_time_overflow_frac=np.asarray(history["time_overflow_frac"]),
        # Final metrics
        final_J=final_metrics["J"],
        final_sigma=final_metrics["sigma"],
        final_A=final_metrics["A"],
        final_k_bar=final_metrics["k_bar"],
        final_rates_forward=np.asarray(final_metrics["rates_forward"]),
        final_rate_backward=final_metrics["rate_backward"],
        final_log_rates_forward=np.asarray(final_metrics["log_rates_forward"]),
        final_log_rate_backward=final_metrics["log_rate_backward"],
        final_rate_sum=final_metrics["rate_sum"],
        final_rate_cv=final_metrics["rate_cv"],
        final_rate_min=final_metrics["rate_min"],
        final_rate_max=final_metrics["rate_max"],
        final_loss=final_metrics["loss"],
        # Uncertainty
        n_resim=N_RESIM,
        J_mean=J_mean,
        J_std=J_std,
        J_sem=J_sem,
        sigma_mean=sigma_mean,
        sigma_std=sigma_std,
        sigma_sem=sigma_sem,
        # Theory
        J_theory=J_theory,
    )
    print(f"Results also saved to: {npz_filename}")

    # ---------------------------------------------------------------------------
    # Plot optimization traces

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    iterations = jnp.arange(len(history["loss"]))

    # Total loss
    ax = axes[0, 0]
    ax.plot(iterations, history["loss"], "k-", linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total Loss")
    ax.set_title("Total Loss")
    ax.grid(True, alpha=0.3)

    # Current J_hat
    ax = axes[0, 1]
    ax.plot(
        iterations,
        history["J_hat_exact"],
        "-",
        color="gray",
        linewidth=2,
        label=r"$J_{exact}$",
        alpha=0.7,
    )
    ax.plot(iterations, history["J_hat"], "b-", linewidth=2, label=r"$\hat{J}$")
    ax.axhline(
        J_theory,
        color="red",
        linestyle="--",
        linewidth=2,
        label=r"$J^* = \bar{k}\rho(1-\rho)$",
    )
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Current J")
    ax.set_title("Steady-State Current (Maximized)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Entropy production σ
    ax = axes[0, 2]
    ax.plot(
        iterations,
        history["sigma_hat"],
        "g-",
        linewidth=2,
        label=r"$\sigma = J \times A$",
    )
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Entropy Production σ")
    ax.set_title("Entropy Production (Maximized)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Rate range (min/max)
    ax = axes[1, 0]
    ax.fill_between(
        iterations, history["rate_min"], history["rate_max"], alpha=0.3, color="blue"
    )
    ax.plot(iterations, history["k_bar"], "b-", linewidth=2, label="Mean k⁺")
    ax.axhline(
        K_BAR_TARGET,
        color="k",
        linestyle="--",
        linewidth=2,
        label=f"Target k̄⁺={K_BAR_TARGET}",
    )
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Forward Rate k⁺")
    ax.set_title("Forward Rate Range [min, max]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Rate CV (uniformity)
    ax = axes[1, 1]
    ax.plot(iterations, history["rate_cv"], "m-", linewidth=2)
    ax.axhline(0, color="k", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Coefficient of Variation")
    ax.set_title("Rate Uniformity (CV → 0 is uniform)")
    ax.grid(True, alpha=0.3)

    # Final rate profile
    ax = axes[1, 2]
    sites = jnp.arange(L)
    ax.bar(
        sites, rates_final, color="steelblue", alpha=0.7, edgecolor="black", width=0.8
    )
    ax.axhline(
        K_BAR_TARGET,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Target k̄⁺={K_BAR_TARGET:.2f}",
    )
    ax.set_xlabel("Site i")
    ax.set_ylabel("Forward Rate k⁺_i")
    ax.set_title("Final Forward Rate Profile (should be uniform)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("training-traces.png", dpi=150)
    plt.close()
    print("Saved: training-traces.png")

    # ---------------------------------------------------------------------------
    # Fundamental diagram point (for single-density run)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Theory curve: J = k_bar * rho * (1 - rho)
    rho_grid = jnp.linspace(0, 1, 100)
    J_theory_grid = K_BAR_TARGET * rho_grid * (1 - rho_grid)

    ax.plot(
        rho_grid,
        J_theory_grid,
        "k--",
        linewidth=2,
        label=r"Theory: $J = \bar{k}\rho(1-\rho)$",
    )

    # Training trajectory (J values during optimization at fixed density)
    J_history = jnp.asarray(history["J_hat_exact"])
    ax.plot(
        jnp.full_like(J_history, density),
        J_history,
        "-",
        color="gray",
        alpha=0.4,
        linewidth=1.5,
        label="Training trajectory",
        zorder=2,
    )

    # Optimized point
    ax.scatter(
        [density],
        [J_mean],
        s=80,
        color="dodgerblue",
        edgecolor="black",
        linewidth=1.5,
        zorder=5,
        label=f"Optimized: J={J_mean:.4f}",
    )
    ax.errorbar(
        [density],
        [J_mean],
        yerr=[J_sem],
        fmt="none",
        color="black",
        capsize=5,
        zorder=4,
    )

    ax.set_xlabel(r"Density $\rho = N/L$")
    ax.set_ylabel(r"Current $J$")
    ax.set_title(f"Fundamental Diagram (L={L}, k̄⁺={K_BAR_TARGET})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.3)

    plt.tight_layout()
    plt.savefig("fundamental-diagram.png", dpi=150)
    plt.close()
    print("Saved: fundamental-diagram.png")

    # ---------------------------------------------------------------------------
    # Initial vs Final rate profile comparison

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    sites = jnp.arange(L)

    # Initial (disordered)
    ax1.bar(sites, rates_init, color="coral", alpha=0.7, edgecolor="black", width=0.8)
    ax1.axhline(
        K_BAR_TARGET,
        color="black",
        linestyle="--",
        linewidth=2,
        label=f"Target k̄⁺={K_BAR_TARGET:.2f}",
    )
    ax1.set_xlabel("Site i")
    ax1.set_ylabel("Forward Rate k⁺_i")
    ax1.set_title(f"Initial Rates (Disordered, CV={rate_cv_init:.3f})")
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    # Final (should be uniform)
    ax2.bar(
        sites, rates_final, color="steelblue", alpha=0.7, edgecolor="black", width=0.8
    )
    ax2.axhline(
        K_BAR_TARGET,
        color="black",
        linestyle="--",
        linewidth=2,
        label=f"Target k̄⁺={K_BAR_TARGET:.2f}",
    )
    ax2.set_xlabel("Site i")
    ax2.set_ylabel("Forward Rate k⁺_i")
    ax2.set_title(f"Final Rates (Optimized, CV={rate_cv_final:.3f})")
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")

    # Match y-axis limits
    y_max = max(jnp.max(rates_init), jnp.max(rates_final)) * 1.1
    ax1.set_ylim(0, y_max)
    ax2.set_ylim(0, y_max)

    plt.tight_layout()
    plt.savefig("rate-profiles.png", dpi=150)
    plt.close()
    print("Saved: rate-profiles.png")
