#!/usr/bin/env python3
"""Part B: End-to-end optimization sweep across (N, M, tau) in exp 02a.

Runs the exact exp 02 histogram-matching optimization (Adam lr=0.1, b1=0.8,
b2=0.9, 100 epochs, CRN block size 5, DifferentiableDirect) for one or all
configurations in the 30-config (N, M, tau) sweep across multiple paired
initializations (--n-seeds, default 10, where seed 0 matches exp 02
replicate_seed42).

Writes results/fits/cfg_{idx:02d}.npz.
"""

from __future__ import annotations

import argparse
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as rng
import numpy as np
import optax
import stochastix as stx

from common import (
    B1,
    B2,
    CRN_EPOCHS_PER_KEY,
    DEFAULT_NET,
    EPOCHS,
    FITS_DIR,
    LR,
    MAX_STEPS,
    build_config_list,
    build_network,
    extract_rates,
    generate_target_data,
    get_init_multipliers,
    make_loss_fn,
)


def make_epoch_keys(key_train: jax.Array, epochs: int, crn_epochs_per_key: int) -> jax.Array:
    """Match exp 02 CRN key schedule."""
    if crn_epochs_per_key == -1:
        return jnp.tile(key_train[None, :], (epochs, 1))
    if crn_epochs_per_key in (0, 1):
        return rng.split(key_train, epochs)
    num_blocks = (epochs + crn_epochs_per_key - 1) // crn_epochs_per_key
    block_keys = rng.split(key_train, num_blocks)
    block_idx = jnp.arange(epochs) // crn_epochs_per_key
    return block_keys[block_idx]


def run_config_fit(
    cfg: dict,
    target: dict,
    init_muls: np.ndarray,
    epochs: int = EPOCHS,
    lr: float = LR,
    crn_epochs_per_key: int = CRN_EPOCHS_PER_KEY,
    max_steps: int = MAX_STEPS,
) -> dict:
    """Fit all paired seeds for one (N, M, tau) configuration."""
    p = target["params"]
    bins = target["bins"]
    hist = target["hist"]
    T = p["T_ss99"]

    n_diff = cfg["N"]
    m_base = cfg["M"]
    tau = cfg["tau"]
    n_seeds = init_muls.shape[0]

    loss_fn = make_loss_fn(hist, bins, T=T, tau=tau, max_steps=max_steps, checkpoint=True)
    loss_and_grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)
    opt = optax.adam(lr, b1=B1, b2=B2)

    @eqx.filter_jit
    def make_step(network, opt_state, x0, epoch_key):
        sim_key, base_key = rng.split(epoch_key)
        sim_keys = jnp.array(rng.split(sim_key, n_diff))
        base_keys = jnp.array(rng.split(base_key, m_base)) if m_base > 0 else None

        (loss, (kl_div, overflow)), grads = loss_and_grads(network, x0, sim_keys, base_keys)
        params = eqx.filter(network, eqx.is_array)
        updates, opt_state = opt.update(grads, opt_state, params)
        network = eqx.apply_updates(network, updates)
        return network, opt_state, loss.mean(), kl_div, overflow

    k_on_hist = np.zeros((n_seeds, epochs + 1), dtype=np.float64)
    k_tx_hist = np.zeros((n_seeds, epochs + 1), dtype=np.float64)
    k_mdeg_hist = np.zeros((n_seeds, epochs + 1), dtype=np.float64)
    losses_all = np.zeros((n_seeds, epochs), dtype=np.float64)
    aux_losses_all = np.zeros((n_seeds, epochs), dtype=np.float64)
    overflow_all = np.zeros((n_seeds, epochs), dtype=np.float64)
    wall_times = np.zeros(n_seeds, dtype=np.float64)

    compiled = False
    for s in range(n_seeds):
        k_on_0 = float(p["k_on"] * init_muls[s, 0])
        k_tx_0 = float(p["k_tx"] * init_muls[s, 1])
        k_mdeg_0 = float(p["k_mdeg"] * init_muls[s, 2])

        network = build_network(
            jnp.asarray(k_on_0, dtype=jnp.float32),
            float(p["k_off"]),
            jnp.asarray(k_tx_0, dtype=jnp.float32),
            jnp.asarray(k_mdeg_0, dtype=jnp.float32),
        )
        x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), network.species)
        opt_state = opt.init(eqx.filter(network, eqx.is_array))

        if s == 0:
            key_train = jnp.asarray(target["seed42_train_key"])
        else:
            key_train = rng.PRNGKey(3000 + p["net_idx"] * 100 + s)
        epoch_keys = make_epoch_keys(key_train, epochs, crn_epochs_per_key)

        if not compiled:
            w_net, w_opt, w_loss, _, _ = make_step(network, opt_state, x0, epoch_keys[0])
            jax.block_until_ready((w_net, w_loss))
            compiled = True

        k_on_hist[s, 0] = k_on_0
        k_tx_hist[s, 0] = k_tx_0
        k_mdeg_hist[s, 0] = k_mdeg_0

        t0 = time.perf_counter()
        for e in range(epochs):
            network, opt_state, loss_e, aux_e, of_e = make_step(
                network, opt_state, x0, epoch_keys[e]
            )
            kon_e, _, ktx_e, kdeg_e = extract_rates(network)
            k_on_hist[s, e + 1] = kon_e
            k_tx_hist[s, e + 1] = ktx_e
            k_mdeg_hist[s, e + 1] = kdeg_e
            losses_all[s, e] = float(loss_e)
            aux_losses_all[s, e] = float(aux_e)
            overflow_all[s, e] = float(of_e)
        jax.block_until_ready(network)
        wall_times[s] = time.perf_counter() - t0

        print(
            f"  [cfg {cfg['idx']:02d} seed {s}] N={n_diff:4d} M={m_base:4d} tau={tau:5.2f} | "
            f"W1_end={losses_all[s, -1]:.4f}  KL_end={aux_losses_all[s, -1]:.4f}  "
            f"of_max={overflow_all[s].max():.4f}  {wall_times[s]:.2f}s",
            flush=True,
        )

    return {
        "cfg_idx": np.int32(cfg["idx"]),
        "net_idx": np.int32(p["net_idx"]),
        "N": np.int32(n_diff),
        "M": np.int32(m_base),
        "tau": np.float64(tau),
        "sweeps": np.array(",".join(cfg["sweeps"])),
        "true_k_on": np.float64(p["k_on"]),
        "true_k_off": np.float64(p["k_off"]),
        "true_k_tx": np.float64(p["k_tx"]),
        "true_k_mdeg": np.float64(p["k_mdeg"]),
        "k_on_hist": k_on_hist,
        "k_tx_hist": k_tx_hist,
        "k_mdeg_hist": k_mdeg_hist,
        "losses": losses_all,
        "aux_losses": aux_losses_all,
        "overflow": overflow_all,
        "wall_time_s": wall_times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config-idx", type=int, help="Index in build_config_list() (0..29)")
    group.add_argument("--all", action="store_true", help="Run all 30 configurations sequentially")
    parser.add_argument("--net", type=int, default=DEFAULT_NET)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()

    FITS_DIR.mkdir(parents=True, exist_ok=True)
    configs = build_config_list()
    target = generate_target_data(args.net)
    init_muls = get_init_multipliers(args.net, n_seeds=args.n_seeds, seed42_muls=target["seed42_init_muls"])

    if args.all:
        selected = configs
    else:
        if not (0 <= args.config_idx < len(configs)):
            raise ValueError(f"--config-idx must be in 0..{len(configs) - 1}, got {args.config_idx}")
        selected = [configs[args.config_idx]]

    for cfg in selected:
        out_path = FITS_DIR / f"cfg_{cfg['idx']:02d}.npz"
        print(
            f"=== Fitting cfg {cfg['idx']:02d}: N={cfg['N']} M={cfg['M']} tau={cfg['tau']} "
            f"({','.join(cfg['sweeps'])}) ===",
            flush=True,
        )
        res = run_config_fit(
            cfg=cfg,
            target=target,
            init_muls=init_muls,
            epochs=args.epochs,
            max_steps=args.max_steps,
        )
        np.savez(out_path, **res)
        print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
