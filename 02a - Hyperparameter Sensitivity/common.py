"""Shared setup, target generation, sweep grid, and loss utilities for exp 02a."""

from __future__ import annotations

import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as rng
import numpy as np
import pandas as pd
import stochastix as stx
from jax.scipy.linalg import expm
from stochastix import Reaction, ReactionNetwork
from stochastix.analysis import kde_triangular
from stochastix.kinetics import MassAction

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS_DIR = HERE / "results"
FITS_DIR = RESULTS_DIR / "fits"

# Defaults matching 02 - Synthetic Histograms
DEFAULT_NET = 2
N_SAMPLES = 5000
DEFAULT_N = 512
DEFAULT_M = 4488
DEFAULT_TAU = 1.0
EPOCHS = 100
LR = 1e-1
B1 = 0.8
B2 = 0.9
CRN_EPOCHS_PER_KEY = 5
MAX_STEPS = 3000
PRIOR_LO = 0.2
PRIOR_HI = 5.0

TAU_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
N_GRID = [4, 8, 16, 32, 64, 128, 256, 512]
M_GRID = [0, 64, 256, 512, 1024, 2048, 4488, 9488]


def build_config_list() -> list[dict]:
    """Return deduplicated list of (N, M, tau) sweep configurations.

    Index 0 is always the exp 02 baseline (N=512, M=4488, tau=1.0).
    """
    specs = [
        ("tau", DEFAULT_N, DEFAULT_M, float(tau)) for tau in TAU_GRID
    ] + [
        ("N", int(n), DEFAULT_M, DEFAULT_TAU) for n in N_GRID
    ] + [
        ("M_N512", DEFAULT_N, int(m), DEFAULT_TAU) for m in M_GRID
    ] + [
        ("M_N32", 32, int(m), DEFAULT_TAU) for m in M_GRID
    ] + [
        ("N_M0", int(n), 0, DEFAULT_TAU) for n in N_GRID
    ]

    by_key: dict[tuple[int, int, float], dict] = {}
    ordered_keys: list[tuple[int, int, float]] = []

    baseline_key = (DEFAULT_N, DEFAULT_M, DEFAULT_TAU)
    by_key[baseline_key] = {
        "idx": 0,
        "N": DEFAULT_N,
        "M": DEFAULT_M,
        "tau": DEFAULT_TAU,
        "sweeps": [],
    }
    ordered_keys.append(baseline_key)

    for sweep_name, n_val, m_val, tau_val in specs:
        k = (n_val, m_val, tau_val)
        if k not in by_key:
            by_key[k] = {
                "idx": len(ordered_keys),
                "N": n_val,
                "M": m_val,
                "tau": tau_val,
                "sweeps": [],
            }
            ordered_keys.append(k)
        if sweep_name not in by_key[k]["sweeps"]:
            by_key[k]["sweeps"].append(sweep_name)

    return [by_key[k] for k in ordered_keys]


def load_network_params(net_idx: int = DEFAULT_NET) -> dict:
    """Load true telegraph parameters for network `net_idx` from the shared CSV."""
    csv_path = REPO_ROOT / "data" / "telegraph_params_bioplausible_fix_koff.csv"
    row = pd.read_csv(csv_path).iloc[net_idx]
    return {
        "net_idx": int(net_idx),
        "k_on": float(row["k_on_min^-1"]),
        "k_off": float(row["k_off_min^-1"]),
        "k_tx": float(row["k_tx_min^-1"]),
        "k_mdeg": float(row["gamma_min^-1"]),
        "mean_mRNA": float(row["mean_mRNA"]),
        "Fano_exact": float(row["Fano_exact"]),
        "T_ss99": float(row["t_ss_99_min"]),
    }


def build_network(k_on, k_off: float, k_tx, k_mdeg) -> ReactionNetwork:
    """Build the 2-state telegraph ReactionNetwork with log-rate parameterization.

    Keeping `k_off` as a Python float ensures Equinox filters it out as static.
    """
    log_k_on = math.log(k_on) if isinstance(k_on, float) else jnp.log(k_on)
    log_k_off = math.log(k_off) if isinstance(k_off, float) else jnp.log(k_off)
    log_k_tx = math.log(k_tx) if isinstance(k_tx, float) else jnp.log(k_tx)
    log_k_mdeg = math.log(k_mdeg) if isinstance(k_mdeg, float) else jnp.log(k_mdeg)

    return ReactionNetwork(
        [
            Reaction("G_off -> G_on", MassAction(k=log_k_on, transform=jnp.exp)),
            Reaction("G_on -> G_off", MassAction(k=log_k_off, transform=jnp.exp)),
            Reaction("G_on -> G_on + RNA", MassAction(k=log_k_tx, transform=jnp.exp)),
            Reaction("RNA -> 0", MassAction(k=log_k_mdeg, transform=jnp.exp)),
        ]
    )


def extract_rates(network: ReactionNetwork) -> tuple[float, float, float, float]:
    """Return (k_on, k_off, k_tx, k_mdeg) as floats from a ReactionNetwork."""
    return (
        float(jnp.exp(network[0].kinetics.k)),
        float(jnp.exp(network[1].kinetics.k)),
        float(jnp.exp(network[2].kinetics.k)),
        float(jnp.exp(network[3].kinetics.k)),
    )


def generate_target_data(net_idx: int = DEFAULT_NET) -> dict:
    """Reproduce exact exp 02 (replicate_seed42) target histogram and seed-0 init."""
    csv_path = REPO_ROOT / "data" / "telegraph_params_bioplausible_fix_koff.csv"
    df_params = pd.read_csv(csv_path)
    key = rng.PRNGKey(42)

    target_info = None
    for idx, row in df_params.iterrows():
        key, subkey = rng.split(key)
        if idx == net_idx:
            true_k_on = float(row["k_on_min^-1"])
            true_k_off = float(row["k_off_min^-1"])
            true_k_tx = float(row["k_tx_min^-1"])
            true_k_mdeg = float(row["gamma_min^-1"])
            T_ss99 = float(row["t_ss_99_min"])

            true_network = build_network(true_k_on, true_k_off, true_k_tx, true_k_mdeg)
            x0 = stx.pytree_to_state(
                dict(G_off=1, G_on=0, RNA=0), true_network.species
            )
            idx_rna = true_network.species.index("RNA")

            def _sim_true(k):
                res = stx.stochsimsolve(
                    k,
                    true_network,
                    x0,
                    T=T_ss99,
                    max_steps=MAX_STEPS,
                    save_trajectory=False,
                    save_propensities=False,
                )
                return res.x[-1, idx_rna], res.time_overflow

            subkeys = jnp.array(rng.split(subkey, N_SAMPLES))
            true_rna_measurements, true_of = eqx.filter_vmap(_sim_true)(subkeys)
            if float(true_of.max()) > 0.0:
                raise RuntimeError(
                    f"Target data simulation overflowed MAX_STEPS={MAX_STEPS} for net {net_idx}"
                )
            bins, hist = kde_triangular(true_rna_measurements, density=True)

            target_info = {
                "params": load_network_params(net_idx),
                "bins": np.asarray(bins),
                "hist": np.asarray(hist),
                "true_rna_mean": float(true_rna_measurements.mean()),
                "true_rna_std": float(true_rna_measurements.std(ddof=1)),
                "true_rna_samples": np.asarray(true_rna_measurements),
            }

    # Replay the per-network key split loop from exp 02 replicate_seed42
    for idx in range(len(df_params)):
        key, key_fit = rng.split(key)
        if idx == net_idx:
            key_init, key_train, _ = rng.split(key_fit, 3)
            seed42_muls = jnp.exp(
                rng.uniform(
                    key_init, (3,), minval=jnp.log(PRIOR_LO), maxval=jnp.log(PRIOR_HI)
                )
            )
            target_info["seed42_init_muls"] = np.asarray(seed42_muls, dtype=np.float64)
            target_info["seed42_train_key"] = np.asarray(key_train)
            break

    return target_info


def get_init_multipliers(
    net_idx: int = DEFAULT_NET, n_seeds: int = 10, seed42_muls: np.ndarray | None = None
) -> np.ndarray:
    """Return (n_seeds, 3) log-uniform multipliers in [0.2, 5.0] for (k_on, k_tx, k_mdeg).

    Seed 0 matches exp 02 replicate_seed42 exactly; seeds 1..n_seeds-1 are drawn
    deterministically from PRNGKey(2026 + net_idx).
    """
    if seed42_muls is None:
        seed42_muls = generate_target_data(net_idx)["seed42_init_muls"]
    muls = [np.asarray(seed42_muls, dtype=np.float64)]
    if n_seeds > 1:
        extra = jnp.exp(
            rng.uniform(
                rng.PRNGKey(2026 + net_idx),
                (n_seeds - 1, 3),
                minval=jnp.log(PRIOR_LO),
                maxval=jnp.log(PRIOR_HI),
            )
        )
        muls.extend(np.asarray(extra, dtype=np.float64))
    return np.asarray(muls[:n_seeds], dtype=np.float64)


def make_loss_fn(
    p_target,
    bins,
    T: float,
    tau: float,
    max_steps: int = MAX_STEPS,
    checkpoint: bool = True,
):
    """Build exp 02 histogram-matching W1 loss function with optional baseline batch."""
    p = jnp.asarray(p_target)
    bins_arr = jnp.asarray(bins)
    n_bins = int(bins_arr.shape[0])
    min_max_bin_vals = (float(bins_arr[0]), float(bins_arr[-1]))
    P = jnp.cumsum(p)
    solver = stx.DifferentiableDirect(logits_scale=float(tau))

    def _loss(network: ReactionNetwork, x0, sim_keys, baseline_keys=None):
        idx_rna = network.species.index("RNA")

        def _out(k):
            res = stx.stochsimsolve(
                k,
                network,
                x0,
                T=T,
                max_steps=max_steps,
                solver=solver,
                save_trajectory=False,
                save_propensities=False,
                checkpoint=checkpoint,
            )
            return res.x[-1, idx_rna], res.time_overflow

        sim_rna, sim_of = eqx.filter_vmap(_out)(sim_keys)

        if baseline_keys is not None and int(baseline_keys.shape[0]) > 0:
            net_sg = jax.lax.stop_gradient(network)

            def _out_sg(k):
                res = stx.stochsimsolve(
                    k,
                    net_sg,
                    x0,
                    T=T,
                    max_steps=max_steps,
                    solver=solver,
                    save_trajectory=False,
                    save_propensities=False,
                    checkpoint=False,
                )
                return res.x[-1, idx_rna], res.time_overflow

            baseline_rna, base_of = eqx.filter_vmap(_out_sg)(baseline_keys)
            baseline_rna = jax.lax.stop_gradient(baseline_rna)
            samples = jnp.concatenate([sim_rna, baseline_rna])
            overflow = jnp.concatenate([sim_of, base_of]).mean()
        else:
            samples = sim_rna
            overflow = sim_of.mean()

        _, q = kde_triangular(
            samples,
            n_grid_points=n_bins,
            min_max_vals=min_max_bin_vals,
            density=True,
        )

        Q = jnp.cumsum(q)
        cdf_l1 = jnp.sum(jnp.abs(P - Q))
        kl_div = jnp.sum(p * (jnp.log(p) - jnp.log(q)))

        return cdf_l1, (kl_div, overflow)

    return _loss


def cme_pmf(log_params: jnp.ndarray, k_off: float, T: float, n_max: int = 120) -> jnp.ndarray:
    """Exact Chemical Master Equation RNA PMF at time T via matrix exponential.

    Requires float64 enabled for numerical accuracy at high copy numbers.
    """
    k_on, k_tx, k_deg = jnp.exp(log_params)
    S = n_max + 1
    A = jnp.zeros((2 * S, 2 * S), dtype=log_params.dtype)
    n = jnp.arange(S)

    # G_off -> G_on: (0, n) -> (1, n)
    A = A.at[S + n, n].add(k_on)
    A = A.at[n, n].add(-k_on)

    # G_on -> G_off: (1, n) -> (0, n)
    A = A.at[n, S + n].add(k_off)
    A = A.at[S + n, S + n].add(-k_off)

    # G_on -> G_on + RNA: (1, n) -> (1, n+1)
    n_tx = jnp.arange(S - 1)
    A = A.at[S + n_tx + 1, S + n_tx].add(k_tx)
    A = A.at[S + n_tx, S + n_tx].add(-k_tx)

    # RNA -> 0: n -> n-1 in both promoter states
    n_deg = jnp.arange(1, S)
    A = A.at[n_deg - 1, n_deg].add(n_deg * k_deg)
    A = A.at[n_deg, n_deg].add(-n_deg * k_deg)
    A = A.at[S + n_deg - 1, S + n_deg].add(n_deg * k_deg)
    A = A.at[S + n_deg, S + n_deg].add(-n_deg * k_deg)

    p0 = jnp.zeros(2 * S, dtype=log_params.dtype).at[0].set(1.0)
    pT = expm(A * T) @ p0
    return pT[:S] + pT[S:]
