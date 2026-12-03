#!/usr/bin/env python3
"""Computational cost of differentiable fitting vs ABC-SMC on the exp 01 telegraph problem.

For one network of experiment 01 (--net), the same moment-matching problem is solved twice
on the same GPU with the same simulator:

  1. Gradient: the exp 01 fit (DifferentiableDirect, final state at T via save_trajectory=False
     which matches forward-fill interpolation bit-for-bit, Adam with cosine LR decay 0.1 -> 0.005,
     --grad-epochs (default 200) of 512 differentiable + 1000 stop-gradient trajectories = 1512/epoch,
     same initialization).
  2. ABC-SMC (Beaumont et al. 2009, adaptive tolerance = median of previous distances): each
     particle is scored by simulating --abc-cells cells with the same simulator (stochsimsolve,
     DifferentiableDirect, same max_steps; forward pass only, final state at T) and taking the distance
     sqrt(loss) between their log10 mean/variance and the targets, where loss is the exp 01
     loss. The prior is log-uniform on the same box the gradient initialization is drawn
     from (true value x [0.2, 5] for k_on and k_tx); k_off and k_mdeg are fixed, as in exp 01.

Both methods record, per epoch / generation, the cumulative number of simulated trajectories,
the cumulative wall-clock time (JIT compilation excluded, measured on a warm-up call) and the
current estimate of (k_on, k_tx): the current parameters for the gradient fit and the weighted
posterior mean for ABC. Both run the same fixed-length scan of --max-steps steps, which is far above the
number of events in [0, T] anywhere in the prior box (the fraction of capped trajectories is
recorded).

Writes results/net_{NN}.npz.
"""

import argparse
import os
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
import stochastix as stx
from scipy.stats import multivariate_normal
from stochastix import Reaction, ReactionNetwork
from stochastix.kinetics import MassAction

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
PRIOR_LO, PRIOR_HI = 0.2, 5.0  # multiplicative box around the true k_on, k_tx (as exp 01 init)


def build_network(log_k_on, log_k_off, log_k_tx, log_k_mdeg):
    return ReactionNetwork(
        [
            Reaction("G_off -> G_on", MassAction(k=log_k_on, transform=jnp.exp)),
            Reaction("G_on -> G_off", MassAction(k=log_k_off, transform=jnp.exp)),
            Reaction("G_on -> G_on + RNA", MassAction(k=log_k_tx, transform=jnp.exp)),
            Reaction("RNA -> 0", MassAction(k=log_k_mdeg, transform=jnp.exp)),
        ]
    )


def load_network_data(i):
    row = pd.read_csv(REPO_ROOT / "data" / "telegraph_params_bioplausible_fix_koff.csv").iloc[i]
    return dict(
        k_on=float(row["k_on_min^-1"]),
        k_off=float(row["k_off_min^-1"]),
        k_tx=float(row["k_tx_min^-1"]),
        k_mdeg=float(row["gamma_min^-1"]),
        mean=float(row["mean_mRNA"]),
        var=float(row["Fano_exact"] * row["mean_mRNA"]),
        T=float(row["t_ss_99_min"]),
    )


def exp01_init(i):
    """The exp 01 initialization of network i (same key derivation as train.py)."""
    key = jax.random.PRNGKey(42)
    for _ in range(i + 1):
        key, key_fit = jax.random.split(key)
    key_init, key_train = jax.random.split(key_fit)
    mul = jnp.exp(jax.random.uniform(key_init, (2,), minval=jnp.log(PRIOR_LO), maxval=jnp.log(PRIOR_HI)))
    return np.asarray(mul), key_train


def rel_err(est, d):
    return abs(est[0] / d["k_on"] - 1), abs(est[1] / d["k_tx"] - 1)


# ----------------------------------------------------------------------------- gradient
def run_gradient(d, i, max_steps, epochs=200, batch_size=513, n_baseline=1000, lr=1e-1):
    mul, key_train = exp01_init(i)
    network = build_network(
        jnp.log(d["k_on"] * mul[0]), float(np.log(d["k_off"])), jnp.log(d["k_tx"] * mul[1]), float(np.log(d["k_mdeg"]))
    )
    x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), network.species)
    idx = network.species.index("RNA")
    T = d["T"]

    def loss_fn(net, keys):
        def _sim(n, k):
            res = stx.stochsimsolve(
                k, n, x0, T=T, max_steps=max_steps, solver=stx.DifferentiableDirect(logits_scale=1.0),
                save_trajectory=False, save_propensities=False,
            )
            return res.x[-1, idx], res.time_overflow

        sim, of1 = eqx.filter_vmap(lambda k: _sim(net, k))(keys[:-1])
        base, of2 = eqx.filter_vmap(lambda k: _sim(jax.lax.stop_gradient(net), k))(
            jax.random.split(keys[-1], n_baseline)
        )
        sim = jnp.concatenate([sim, jax.lax.stop_gradient(base)])
        loss = jnp.square(jnp.log10(d["mean"]) - jnp.log10(sim.mean())) + jnp.square(
            jnp.log10(d["var"]) - jnp.log10(sim.var(ddof=1))
        )
        return loss, jnp.concatenate([of1, of2]).mean()

    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=epochs, alpha=0.05)
    opt = optax.adam(schedule, b1=0.8, b2=0.9)

    @eqx.filter_jit
    def step(net, opt_state, key):
        keys = jnp.array(jax.random.split(key, batch_size + 1)[1:])
        (loss, of), g = eqx.filter_value_and_grad(loss_fn, has_aux=True)(net, keys)
        updates, opt_state = opt.update(g, opt_state, net)
        return eqx.apply_updates(net, updates), opt_state, loss, of

    opt_state = opt.init(eqx.filter(network, eqx.is_array))
    epoch_keys = jax.random.split(key_train, epochs)
    jax.block_until_ready(step(network, opt_state, epoch_keys[0]))  # compile (not timed)

    def current(net):
        return float(jnp.exp(net[0].kinetics.k)), float(jnp.exp(net[2].kinetics.k))

    hist = dict(k_on=[d["k_on"] * mul[0]], k_tx=[d["k_tx"] * mul[1]], sims=[0], time=[0.0], loss=[np.nan], overflow=[0.0])
    t_tot = 0.0
    for e in range(epochs):
        t0 = time.perf_counter()
        network, opt_state, loss, of = step(network, opt_state, epoch_keys[e])
        jax.block_until_ready(network)
        t_tot += time.perf_counter() - t0
        kon, ktx = current(network)
        hist["k_on"].append(kon)
        hist["k_tx"].append(ktx)
        hist["sims"].append(hist["sims"][-1] + (batch_size - 1) + n_baseline)
        hist["time"].append(t_tot)
        hist["loss"].append(float(loss))
        hist["overflow"].append(float(of))
        print(f"  grad epoch {e + 1:3d}  loss {float(loss):.5f}  k_on {kon:.4g}  k_tx {ktx:.4g}  t {t_tot:.1f}s", flush=True)
    return {k: np.asarray(v) for k, v in hist.items()}


# ----------------------------------------------------------------------------- ABC-SMC
def make_abc_simulator(d, n_cells, chunk, max_steps):
    log_k_off, log_k_mdeg = float(np.log(d["k_off"])), float(np.log(d["k_mdeg"]))
    x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), build_network(0.0, 0.0, 0.0, 0.0).species)
    T = d["T"]
    target = jnp.array([np.log10(d["mean"]), np.log10(d["var"])])

    def one_particle(log_theta, key):
        net = build_network(log_theta[0], log_k_off, log_theta[1], log_k_mdeg)
        idx = net.species.index("RNA")

        def cell(k):
            res = stx.stochsimsolve(
                k, net, x0, T=T, max_steps=max_steps, solver=stx.DifferentiableDirect(logits_scale=1.0),
                save_trajectory=False, save_propensities=False,
            )
            return res.x[-1, idx], res.time_overflow

        rna, of = jax.vmap(cell)(jax.random.split(key, n_cells))
        mean, var = rna.mean(), rna.var(ddof=1)
        s = jnp.array([jnp.log10(mean), jnp.log10(jnp.maximum(var, 1e-12))])
        return jnp.sqrt(jnp.sum((s - target) ** 2)), of.mean()

    @jax.jit
    def simulate(log_thetas, key):  # (chunk, 2) -> distances (chunk,)
        return jax.vmap(one_particle)(log_thetas, jax.random.split(key, chunk))

    return simulate


def run_abc(d, max_steps, n_particles, n_cells, chunk, max_gens, min_accept, seed):
    rs = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    lo = np.log(np.array([d["k_on"], d["k_tx"]]) * PRIOR_LO)
    hi = np.log(np.array([d["k_on"], d["k_tx"]]) * PRIOR_HI)
    simulate = make_abc_simulator(d, n_cells, chunk, max_steps)
    jax.block_until_ready(simulate(jnp.asarray(rs.uniform(lo, hi, (chunk, 2))), key))  # compile (not timed)

    hist = dict(gen=[], eps=[], k_on=[], k_tx=[], sims=[], time=[], accept=[], overflow=[], n_particles=[])
    sims, t_tot = 0, 0.0
    theta = w = dist = cov = None
    for g in range(max_gens):
        eps = np.inf if g == 0 else float(np.median(dist))
        acc_theta, acc_dist, n_prop, of_sum = [], [], 0, 0.0
        t0 = time.perf_counter()
        while sum(len(a) for a in acc_theta) < n_particles:
            if g == 0:
                prop = rs.uniform(lo, hi, (chunk, 2))
            else:  # perturb particles drawn from the previous population; reject outside the prior
                prop = np.empty((0, 2))
                while len(prop) < chunk:
                    c = theta[rs.choice(len(theta), 4 * chunk, p=w)] + rs.multivariate_normal(np.zeros(2), cov, 4 * chunk)
                    prop = np.vstack([prop, c[np.all((c >= lo) & (c <= hi), axis=1)]])
                prop = prop[:chunk]
            key, sk = jax.random.split(key)
            dd, of = jax.device_get(simulate(jnp.asarray(prop), sk))
            sims += chunk * n_cells
            n_prop += chunk
            of_sum += float(of.sum())
            keep = dd <= eps
            acc_theta.append(prop[keep])
            acc_dist.append(dd[keep])
        new_theta = np.vstack(acc_theta)[:n_particles]
        new_dist = np.concatenate(acc_dist)[:n_particles]
        if g == 0:
            new_w = np.full(n_particles, 1.0 / n_particles)
        else:  # uniform prior: w_i ∝ 1 / sum_j w_j K(theta_i | theta_j)
            kern = multivariate_normal(np.zeros(2), cov)
            denom = np.array([np.sum(w * kern.pdf(th - theta)) for th in new_theta])
            new_w = 1.0 / denom
            new_w /= new_w.sum()
        t_tot += time.perf_counter() - t0
        theta, w, dist = new_theta, new_w, new_dist
        mu = np.average(theta, axis=0, weights=w)
        cov = 2.0 * np.cov(theta.T, aweights=w)
        est = np.average(np.exp(theta), axis=0, weights=w)
        acc_rate = n_particles / n_prop
        for k, v in dict(gen=g, eps=eps, k_on=est[0], k_tx=est[1], sims=sims, time=t_tot, accept=acc_rate,
                         overflow=of_sum / n_prop, n_particles=n_particles).items():
            hist[k].append(v)
        e_on, e_tx = rel_err(est, d)
        print(f"  abc gen {g:2d}  eps {eps:.4f}  accept {acc_rate:.3f}  sims {sims:.3g}  t {t_tot:.1f}s  "
              f"err k_on {e_on:.3f} k_tx {e_tx:.3f}", flush=True)
        if g > 0 and acc_rate < min_accept:
            break
    out = {k: np.asarray(v) for k, v in hist.items()}
    out["final_theta"], out["final_w"] = np.exp(theta), w
    return out


# ----------------------------------------------------------------------------- batched gradient
def run_gradient_batched(max_steps, n_nets=25, epochs=200, batch_size=513, n_baseline=1000, lr=1e-1):
    """Fit all n_nets telegraph networks simultaneously on one GPU via jax.vmap.

    Uses the exact same initializations, per-network RNG keys, and Adam updates as run_gradient,
    measuring the amortized wall-clock cost when the GPU is saturated across networks.
    """
    ds = [load_network_data(i) for i in range(n_nets)]
    inits = [exp01_init(i) for i in range(n_nets)]
    thetas = jnp.asarray([[np.log(d["k_on"] * mul[0]), np.log(d["k_tx"] * mul[1])] for d, (mul, _) in zip(ds, inits)])
    fixed = jnp.asarray([[np.log(d["k_off"]), np.log(d["k_mdeg"])] for d in ds])
    Ts = jnp.asarray([d["T"] for d in ds])
    targets = jnp.asarray([[np.log10(d["mean"]), np.log10(d["var"])] for d in ds])
    epoch_keys = jnp.stack([jax.random.split(kt, epochs) for _, kt in inits], axis=1)  # (epochs, n_nets, ...)

    tmpl = build_network(0.0, 0.0, 0.0, 0.0)
    x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), tmpl.species)
    idx = tmpl.species.index("RNA")

    def loss_one(theta, fx, T, target, key):
        keys = jax.random.split(key, batch_size + 1)[1:]

        def _sim(th, k, ckpt=False):
            net = build_network(th[0], fx[0], th[1], fx[1])
            res = stx.stochsimsolve(
                k, net, x0, T=T, max_steps=max_steps, solver=stx.DifferentiableDirect(logits_scale=1.0),
                save_trajectory=False, save_propensities=False, checkpoint=ckpt,
            )
            return res.x[-1, idx], res.time_overflow

        sim, of1 = jax.vmap(lambda k: _sim(theta, k, ckpt=True))(keys[:-1])
        base, of2 = jax.vmap(lambda k: _sim(jax.lax.stop_gradient(theta), k, ckpt=False))(
            jax.random.split(keys[-1], n_baseline)
        )
        sim = jnp.concatenate([sim, jax.lax.stop_gradient(base)])
        loss = jnp.square(target[0] - jnp.log10(sim.mean())) + jnp.square(
            target[1] - jnp.log10(sim.var(ddof=1))
        )
        return loss, jnp.concatenate([of1, of2]).mean()

    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=epochs, alpha=0.05)
    opt = optax.adam(schedule, b1=0.8, b2=0.9)

    @jax.jit
    def step(th, opt_state, keys_e):
        (losses, ofs), grads = jax.vmap(jax.value_and_grad(loss_one, has_aux=True))(th, fixed, Ts, targets, keys_e)
        updates, opt_state = opt.update(grads, opt_state, th)
        return optax.apply_updates(th, updates), opt_state, losses, ofs

    opt_state = opt.init(thetas)
    jax.block_until_ready(step(thetas, opt_state, epoch_keys[0]))  # compile (not timed)

    init_rates = np.exp(np.asarray(thetas))
    hist_k_on = [init_rates[:, 0]]
    hist_k_tx = [init_rates[:, 1]]
    hist_loss = [np.full(n_nets, np.nan)]
    hist_of = [np.zeros(n_nets)]
    hist_sims = [0]
    hist_time = [0.0]

    t_tot = 0.0
    for e in range(epochs):
        t0 = time.perf_counter()
        thetas, opt_state, losses, ofs = step(thetas, opt_state, epoch_keys[e])
        jax.block_until_ready(thetas)
        t_tot += time.perf_counter() - t0
        rates = np.exp(np.asarray(thetas))
        hist_k_on.append(rates[:, 0])
        hist_k_tx.append(rates[:, 1])
        hist_loss.append(np.asarray(losses))
        hist_of.append(np.asarray(ofs))
        hist_sims.append(hist_sims[-1] + (batch_size - 1) + n_baseline)
        hist_time.append(t_tot)
        if (e + 1) % 10 == 0 or e == 0:
            print(f"  batched epoch {e + 1:3d}  med loss {np.median(losses):.5f}  t_total {t_tot:.2f}s  "
                  f"t/net {t_tot / n_nets:.2f}s", flush=True)

    t_arr = np.asarray(hist_time)
    return dict(
        k_on=np.stack(hist_k_on, axis=1),        # (n_nets, epochs + 1)
        k_tx=np.stack(hist_k_tx, axis=1),        # (n_nets, epochs + 1)
        loss=np.stack(hist_loss, axis=1),        # (n_nets, epochs + 1)
        overflow=np.stack(hist_of, axis=1),      # (n_nets, epochs + 1)
        sims=np.asarray(hist_sims),              # (epochs + 1,) per network
        time=t_arr,                              # (epochs + 1,) total across all n_nets
        time_per_net=t_arr / n_nets,             # (epochs + 1,) amortized per network
        n_nets=np.array(n_nets),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--net", type=int, default=None, help="network index (0..24) for per-network grad + ABC-SMC")
    p.add_argument("--batched-grad", action="store_true", help="fit all 25 networks batched on 1 GPU via vmap")
    p.add_argument("--grad-only", action="store_true", help="update only grad_* in existing results/net_NN.npz")
    p.add_argument("--grad-epochs", type=int, default=200, help="number of Adam epochs for gradient fitting")
    p.add_argument("--n-nets", type=int, default=25, help="number of networks for --batched-grad")
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--abc-particles", type=int, default=500)
    p.add_argument("--abc-cells", type=int, default=1000, help="cells simulated per particle")
    p.add_argument("--abc-chunk", type=int, default=250, help="particles simulated per GPU call")
    p.add_argument("--abc-max-gens", type=int, default=15)
    p.add_argument("--abc-min-accept", type=float, default=0.01, help="stop when acceptance rate drops below")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    if not args.batched_grad and args.net is None:
        p.error("specify --net N or --batched-grad")

    print("JAX devices:", jax.devices(), flush=True)
    out = HERE / args.out_dir
    out.mkdir(exist_ok=True)

    if args.batched_grad:
        batched = run_gradient_batched(args.max_steps, n_nets=args.n_nets, epochs=args.grad_epochs)
        np.savez(
            out / "batched_grad.npz",
            **batched,
            config=np.array(str(vars(args))),
            device=np.array(str(jax.devices()[0].device_kind)),
        )
        print("saved", out / "batched_grad.npz")
        return

    d = load_network_data(args.net)
    print(f"network {args.net}: {d}", flush=True)
    grad = run_gradient(d, args.net, args.max_steps, epochs=args.grad_epochs)
    net_path = out / f"net_{args.net:02d}.npz"
    if args.grad_only:
        prev = np.load(net_path)
        assert str(prev["device"]) == str(jax.devices()[0].device_kind), (
            f"device mismatch: existing {prev['device']} vs current {jax.devices()[0].device_kind}"
        )
        abc = {k[4:]: prev[k] for k in prev.files if k.startswith("abc_")}
    else:
        abc = run_abc(d, args.max_steps, args.abc_particles, args.abc_cells, args.abc_chunk,
                      args.abc_max_gens, args.abc_min_accept, args.seed + args.net)
    np.savez(
        net_path,
        **{f"grad_{k}": v for k, v in grad.items()},
        **{f"abc_{k}": v for k, v in abc.items()},
        **{f"true_{k}": v for k, v in d.items()},
        config=np.array(str(vars(args))),
        device=np.array(str(jax.devices()[0].device_kind)),
    )
    print("saved", net_path)


if __name__ == "__main__":
    main()
