#!/usr/bin/env python3
"""Post-hoc evaluation of the per-epoch / per-generation estimates of abc_vs_gradient.py.

For every network, every stored point estimate of both methods is re-simulated with the same
fixed set of --n-eval cells (common random numbers across estimates of a network) and the
exp 01 moments are compared with the targets. The point estimates are

  - gradient: the running mean of (k_on, k_tx) over the last --avg-last-n epochs (the
    reported estimate of a differentiable fit; the raw iterate jitters by a few % per epoch)
  - ABC-SMC: the weighted posterior mean of each generation (as stored by abc_vs_gradient.py).

This gives a stopping criterion that is observable for both methods (no ground truth needed):
the predicted mean and variance of the estimate are within a tolerance of the targets.

Writes results/eval_{NN}.npz with, for each method, the evaluated estimates, the log10 errors
of the mean and the variance, and the parameter errors of the evaluated estimates.
"""

import argparse
import ast
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import stochastix as stx

from abc_vs_gradient import build_network, load_network_data

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent


def make_evaluator(d, n_cells, max_steps):
    """(n_est, 2) log rates -> (n_est, 2) [log10 mean, log10 var] of the RNA count at T, and overflow."""
    log_k_off, log_k_mdeg = float(np.log(d["k_off"])), float(np.log(d["k_mdeg"]))
    x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), build_network(0.0, 0.0, 0.0, 0.0).species)
    T = d["T"]

    def one_estimate(log_theta, keys):
        net = build_network(log_theta[0], log_k_off, log_theta[1], log_k_mdeg)
        idx = net.species.index("RNA")

        def cell(k):
            res = stx.stochsimsolve(
                k, net, x0, T=T, max_steps=max_steps, solver=stx.DifferentiableDirect(logits_scale=1.0),
                save_trajectory=False, save_propensities=False,
            )
            return res.x[-1, idx], res.time_overflow

        rna, of = jax.vmap(cell)(keys)
        return jnp.array([jnp.log10(rna.mean()), jnp.log10(jnp.maximum(rna.var(ddof=1), 1e-12))]), of.mean()

    @jax.jit
    def evaluate(log_thetas, keys):  # the same cell keys for every estimate (common random numbers)
        return jax.vmap(one_estimate, in_axes=(0, None))(log_thetas, keys)

    return evaluate


def running_mean_last(x, n):
    """x[i] averaged over the last n entries ending at i (index 0, the initialization, is kept as is)."""
    out = np.array(x, dtype=float)
    for i in range(1, len(x)):
        out[i] = np.mean(x[max(1, i - n + 1): i + 1])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nets", type=int, nargs="*", default=None, help="default: every results/net_*.npz")
    p.add_argument("--n-eval", type=int, default=50_000, help="cells simulated per evaluated estimate")
    p.add_argument("--avg-last-n", type=int, default=10, help="gradient estimate = mean over the last N epochs")
    p.add_argument("--chunk", type=int, default=10, help="estimates evaluated per GPU call")
    p.add_argument("--max-steps", type=int, default=None, help="default: the value stored in net_NN.npz")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    out_dir = HERE / args.out_dir
    nets = args.nets if args.nets is not None else sorted(int(f.stem[4:]) for f in out_dir.glob("net_*.npz"))
    print("JAX devices:", jax.devices(), flush=True)

    for i in nets:
        z = np.load(out_dir / f"net_{i:02d}.npz")
        d = load_network_data(i)
        max_steps = args.max_steps or ast.literal_eval(str(z["config"]))["max_steps"]
        target = np.array([np.log10(d["mean"]), np.log10(d["var"])])

        est = {
            "grad": np.stack([running_mean_last(z["grad_k_on"], args.avg_last_n),
                              running_mean_last(z["grad_k_tx"], args.avg_last_n)], axis=1),
            "abc": np.stack([z["abc_k_on"], z["abc_k_tx"]], axis=1),
        }
        evaluate = make_evaluator(d, args.n_eval, max_steps)
        keys = jax.random.split(jax.random.PRNGKey(args.seed + i), args.n_eval)
        t0 = time.perf_counter()
        out = {"n_eval": args.n_eval, "avg_last_n": args.avg_last_n, "seed": args.seed, "max_steps": max_steps}
        for m, e in est.items():
            log_e = np.log(e)
            stats, overflow = [], []
            for s in range(0, len(e), args.chunk):
                st, of = evaluate(jnp.asarray(log_e[s: s + args.chunk]), keys)
                stats.append(np.asarray(st))
                overflow.append(np.asarray(of))
            stats = np.concatenate(stats)
            out[f"{m}_est_k_on"], out[f"{m}_est_k_tx"] = e[:, 0], e[:, 1]
            out[f"{m}_log10_err_mean"] = stats[:, 0] - target[0]
            out[f"{m}_log10_err_var"] = stats[:, 1] - target[1]
            out[f"{m}_overflow"] = np.concatenate(overflow)
            out[f"{m}_param_err"] = np.maximum(np.abs(e[:, 0] / d["k_on"] - 1), np.abs(e[:, 1] / d["k_tx"] - 1))
            mom = np.maximum(np.abs(out[f"{m}_log10_err_mean"]), np.abs(out[f"{m}_log10_err_var"]))
            print(f"net {i:2d} {m:4s}: {len(e):3d} estimates, final max |log10 moment err| {mom[-1]:.4f}, "
                  f"final param err {out[f'{m}_param_err'][-1]:.4f}, overflow max {out[f'{m}_overflow'].max():.3g}",
                  flush=True)
        np.savez(out_dir / f"eval_{i:02d}.npz", **out)
        print(f"net {i:2d}: saved eval_{i:02d}.npz ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
