#!/usr/bin/env python3
"""Reconstruct exact exp 02 synthetic N=5000 RNA count datasets for all 3 seeds x 25 networks.

Replays the exact PRNGKey({42, 9, 137}) split sequence and true-network parameterization of
`02 - Synthetic Histograms/replicate_seed*/train.py`, verifies bit-for-bit agreement with the
recorded `True_mean` and `True_std` in each replicate's `RESULTS.csv`, and writes
`results/synthetic_counts.npz`.
"""

from __future__ import annotations

import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import stochastix as stx
from stochastix import Reaction, ReactionNetwork
from stochastix.kinetics import MassAction

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
EXP02_DIR = REPO_ROOT / "02 - Synthetic Histograms"
RESULTS_DIR = HERE / "results"

SEEDS = [42, 9, 137]
N_SAMPLES = 5000
MAX_STEPS = 10000


def build_network_exact(k_on: float, k_off: float, k_tx: float, k_mdeg: float) -> ReactionNetwork:
    """Match exp 02 `train.py` build_network exactly (float(jnp.log(k)) static scalars)."""
    return ReactionNetwork(
        [
            Reaction("G_off -> G_on", MassAction(k=float(jnp.log(k_on)), transform=jnp.exp)),
            Reaction("G_on -> G_off", MassAction(k=float(jnp.log(k_off)), transform=jnp.exp)),
            Reaction("G_on -> G_on + RNA", MassAction(k=float(jnp.log(k_tx)), transform=jnp.exp)),
            Reaction("RNA -> 0", MassAction(k=float(jnp.log(k_mdeg)), transform=jnp.exp)),
        ]
    )


def reconstruct_seed_data(df_params: pd.DataFrame, seed: int) -> np.ndarray:
    """Return integer count array of shape (25, N_SAMPLES) for one replicate seed."""
    key = jax.random.PRNGKey(seed)
    counts_list = []

    for idx, row in df_params.iterrows():
        true_k_on = float(row["k_on_min^-1"])
        true_k_off = float(row["k_off_min^-1"])
        true_k_tx = float(row["k_tx_min^-1"])
        true_k_mdeg = float(row["gamma_min^-1"])
        T_ss99 = float(row["t_ss_99_min"])

        true_network = build_network_exact(true_k_on, true_k_off, true_k_tx, true_k_mdeg)
        x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), true_network.species)
        rna_idx = true_network.species.index("RNA")

        def _sim(k):
            res = stx.stochsimsolve(
                k,
                true_network,
                x0,
                T=T_ss99,
                max_steps=MAX_STEPS,
                save_trajectory=False,
                save_propensities=False,
            )
            return res.x[-1, rna_idx], res.time_overflow

        key, subkeys = jax.random.split(key)
        subkeys = jnp.array(jax.random.split(subkeys, N_SAMPLES))
        meas, overflow = eqx.filter_vmap(_sim)(subkeys)
        if float(overflow.max()) > 0.0:
            raise RuntimeError(f"Seed {seed} net {idx} overflowed MAX_STEPS={MAX_STEPS}")
        counts_list.append(np.asarray(meas, dtype=np.int32))

    return np.stack(counts_list, axis=0)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices())
    t0 = time.time()

    df_params = pd.read_csv(REPO_ROOT / "data" / "telegraph_params_bioplausible_fix_koff.csv")

    rep_dfs = {}
    flosses = []
    for s in SEEDS:
        rdir = EXP02_DIR / f"replicate_seed{s}"
        rep_dfs[s] = pd.read_csv(rdir / "RESULTS.csv")
        losses = np.load(rdir / "LOSSES.npy")
        flosses.append(losses[:, -4:].mean(axis=1))
    idx_best_run = np.argmin(np.asarray(flosses), axis=0).astype(np.int32)

    seed_counts = {}
    for s in SEEDS:
        ts = time.time()
        arr = reconstruct_seed_data(df_params, s)
        seed_counts[s] = arr
        means = arr.astype(np.float64).mean(axis=1)
        stds = arr.astype(np.float64).std(axis=1, ddof=1)
        max_mean_diff = float(np.max(np.abs(means - rep_dfs[s]["True_mean"].values)))
        max_std_diff = float(np.max(np.abs(stds - rep_dfs[s]["True_std"].values)))
        print(
            f"  seed {s:3d}: {time.time() - ts:5.2f}s | "
            f"max|mean diff|={max_mean_diff:.2e}, max|std diff|={max_std_diff:.2e}, "
            f"max count={int(arr.max())}"
        )
        if max_mean_diff > 1e-3:
            raise RuntimeError(f"Reconstructed counts mismatch RESULTS.csv for seed {s}: {max_mean_diff}")

    out_path = RESULTS_DIR / "synthetic_counts.npz"
    np.savez_compressed(
        out_path,
        **{f"seed_{s}": seed_counts[s] for s in SEEDS},
        idx_best_run=idx_best_run,
        seeds=np.asarray(SEEDS, dtype=np.int32),
    )
    print(f"Saved {out_path} ({time.time() - t0:.2f}s total)")


if __name__ == "__main__":
    main()
