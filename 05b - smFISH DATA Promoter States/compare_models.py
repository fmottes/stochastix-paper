"""Compare the N-state promoter fits (N = 2..6) across optimization seeds in experiment 05b.

Reads results/n{N}_states/seed_*/results.pkl (or results/n{N}_states/results.pkl for a
single-seed layout) written by fit_nstate_promoter_KL_tri.py. For each (N, seed) run, the
fitted rates are averaged in log-rate space (geometric mean) over the last --avg-last-n
training epochs (default 20), and n_sim_samples (10,000) cells are re-simulated at those
averaged rates. KL(data || model) is computed with the same KDE grid and training bandwidth
as the loss, scaling dirichlet_alpha = 0.1 * (N_sim / n_cells) so the empty-bin floor
matches the observed PDF's sample size.

Writes, to results/:
    model_comparison.csv                  per-N KL summary across seeds (median, IQR, min, max)
    model_comparison_seeds.csv            per-(N, seed) KL values for all runs
    averaged_rates.csv                    log-space averaged rates of every (N, seed) run
    model_comparison_kl.{png,pdf}         KL vs number of promoter states (median + IQR)
    model_comparison_kl_per_time.png      median-seed KL per time point, per model
    model_comparison_losses.png           median-seed training KL curves, per model
    model_comparison_distributions.{png,pdf}         median-seed fitted RNA distributions vs data (log)
    model_comparison_distributions_linear.{png,pdf}  same on a linear y-axis

The re-simulation runs on a GPU; on CPU it is slow.

This is a demonstration, not a rigorous model selection: no held-out data and no
complexity penalty.
"""

import argparse
import importlib.util
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as rng
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import stochastix as stx
from stochastix.analysis import kde_triangular

N_STATES = [2, 3, 4, 5, 6]
HERE = Path(__file__).parent


def _fit_module():
    spec = importlib.util.spec_from_file_location("fit_nstate", HERE / "fit_nstate_promoter_KL_tri.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model_colors(ns):
    """Single-hue sequential ramp: more promoter states -> darker blue."""
    cmap = plt.get_cmap("Blues")
    vals = np.linspace(0.45, 0.95, len(ns))
    return {n: cmap(v) for n, v in zip(ns, vals)}


def model_label(n):
    return f"N = {n} (telegraph)" if n == 2 else f"N = {n}"


def averaged_rates(res, n_avg):
    """Geometric mean of each rate (mean in log-rate space) over the last n_avg epochs."""
    return {
        name: float(np.exp(np.mean(np.log(np.asarray(v)[-n_avg:]))))
        for name, v in res["history"]["rates"].items()
    }


def simulate_at_rates(fit, n_states, rates, res, seed):
    """Simulate n_sim_samples cells at the given rates; RNA samples per time point."""
    cfg = res["config"]
    names = fit.rate_names(n_states)
    log_r = {k: jnp.log(rates[k]) for k in names}
    network = fit.build_nstate_network(
        n_states,
        log_switch_rates=[log_r[k] for k in names[:-2]],
        log_k_tx=log_r["k_tx"],
        log_k_deg=log_r["k_deg"],
    )
    tps = res["target_data"]["time_points"]
    model = stx.StochasticModel(
        network, solver=stx.DifferentiableDirect(), T=float(max(tps)), max_steps=cfg["max_steps"]
    )
    x0 = fit.create_initial_state(network)
    dists = fit.simulate_distributions(
        model, x0, jnp.array(tps), n_samples=cfg["n_sim_samples"], key=rng.PRNGKey(seed)
    )
    return {t: np.asarray(v) for t, v in dists.items()}


def eval_kl_per_time(res, dists):
    """KL(data || model) per time point, from simulated RNA samples.

    Scales dirichlet_alpha = 0.1 * (N_sim / n_cells) to match the effective per-bin prior
    weight (0.1 / n_cells) of target_pdfs, eliminating the empty-bin sample-size floor bias.
    """
    td = res["target_data"]
    bw = res["config"]["kde_kernel_bw"]
    kls = []
    for t_idx, t in enumerate(td["time_points"]):
        _, p = td["target_pdfs"][t_idx]
        p = np.asarray(p)
        samples = dists[float(t)]
        n_cells = td["n_cells"][t_idx]
        alpha_q = 0.1 * (len(samples) / n_cells)
        _, q = kde_triangular(
            jnp.asarray(samples),
            n_grid_points=td["n_grid_points"][t_idx],
            min_max_vals=tuple(td["min_max_vals"][t_idx]),
            density=True,
            bw_multiplier=bw,
            dirichlet_alpha=alpha_q,
        )
        q = np.asarray(q)
        mask = p > 0
        kls.append(float(np.sum(p[mask] * np.log(p[mask] / (q[mask] + 1e-10)))))
    return np.array(kls)


def load_pooled_counts(res):
    """Load raw pooled smFISH RNA counts per time point (for exact alpha=0 PMF plotting)."""
    cfg = res["config"]
    data_dir = HERE / cfg["data_dir"]
    rep_files = [
        "Result_Exp2_rep1_RNA_TMR_nuclear.csv",
        "Result_Exp2_rep2_RNA_TMR_nuclear.csv",
        "Result_Exp2_rep3_RNA_TMR_nuclear.csv",
    ]
    dfs = []
    for rf in rep_files:
        df_r = pd.read_csv(data_dir / rf)
        df_r = df_r.loc[:, ~df_r.columns.str.contains("NaN", na=False)]
        df_r.columns = [int(c.replace("min", "")) for c in df_r.columns]
        dfs.append(df_r)
    comb = pd.concat(dfs, axis=0, ignore_index=True)
    return {float(t): comb[int(t)].dropna().values for t in res["target_data"]["time_points"]}


def plot_distributions_comparison(
    results_dir, ns, tps, colors, pooled_counts, sim_dists_by_n, td, log_scale=True, y_floor=1e-4
):
    """Plot fitted RNA distributions vs observed data across all time points."""
    ncols = 4
    nrows = int(np.ceil(len(tps) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.7 * nrows), sharey=log_scale)
    axes = np.atleast_1d(axes).ravel()
    for t_idx, t in enumerate(tps):
        ax = axes[t_idx]
        lo, hi = td["min_max_vals_full"][t_idx]
        n_grid = td["n_grid_points_full"][t_idx]

        for n in ns:
            g, q = kde_triangular(
                jnp.asarray(sim_dists_by_n[n][float(t)]),
                n_grid_points=n_grid,
                min_max_vals=(lo, hi),
                density=True,
                bw_multiplier=1.0,
                dirichlet_alpha=0.0,
            )
            g, q = np.asarray(g), np.asarray(q)
            if log_scale:
                m = q > y_floor
                ax.plot(g[m], q[m], marker="o", ms=3.5, lw=1.6, color=colors[n], label=model_label(n))
            else:
                ax.plot(g, q, marker="o", ms=3.5, lw=1.6, color=colors[n], label=model_label(n))

        g_obs, p_obs = kde_triangular(
            jnp.asarray(pooled_counts[float(t)]),
            n_grid_points=n_grid,
            min_max_vals=(lo, hi),
            density=True,
            bw_multiplier=1.0,
            dirichlet_alpha=0.0,
        )
        g_obs, p_obs = np.asarray(g_obs), np.asarray(p_obs)
        if log_scale:
            m_obs = p_obs > y_floor
            gx, py = g_obs[m_obs], p_obs[m_obs]
        else:
            gx, py = g_obs, p_obs
        ax.plot(
            gx,
            py,
            color="crimson",
            marker="o",
            ms=4.8,
            ls="--",
            lw=1.4,
            alpha=0.9,
            zorder=10,
            label="data",
        )

        ax.set_title(f"t = {t:g} min", fontsize=10)
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(y_floor, 1.8)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xlim(lo - 0.4, hi + 0.4)
        ax.set_xticks(np.arange(int(lo), int(hi) + 1, 2))
        ax.grid(True, alpha=0.25, which="major")
        if t_idx % ncols == 0:
            ax.set_ylabel("Probability")
        if t_idx >= len(tps) - ncols:
            ax.set_xlabel("RNA count")
    for ax in axes[len(tps):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    # Put "data" first in the legend
    order = [len(labels) - 1] + list(range(len(labels) - 1))
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    stem = "model_comparison_distributions" if log_scale else "model_comparison_distributions_linear"
    for ext in ("png", "pdf"):
        fig.savefig(results_dir / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def load_runs(results_dir):
    """Discover per-(N, seed) results.pkl files under results_dir."""
    runs = {}
    for n in N_STATES:
        ndir = results_dir / f"n{n}_states"
        seed_files = sorted(
            ndir.glob("seed_*/results.pkl"),
            key=lambda p: int(p.parent.name.split("_", 1)[1]),
        )
        if seed_files:
            runs[n] = {}
            for sf in seed_files:
                seed = int(sf.parent.name.split("_", 1)[1])
                with open(sf, "rb") as fh:
                    runs[n][seed] = pickle.load(fh)
        elif (ndir / "results.pkl").exists():
            with open(ndir / "results.pkl", "rb") as fh:
                res = pickle.load(fh)
            seed = int(res["config"].get("seed", 0))
            runs[n] = {seed: res}
        else:
            print(f"  missing: {ndir} (skipped)")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Directory containing n{N}_states/ subdirectories (default: <script_dir>/results)",
    )
    parser.add_argument(
        "--avg-last-n",
        type=int,
        default=20,
        help="Average log-rates per run over the last N epochs (default: 20)",
    )
    parser.add_argument(
        "--sim-seed",
        type=int,
        default=1000,
        help="Base seed for the 10,000-cell re-simulation at averaged rates (default: 1000)",
    )
    args = parser.parse_args()

    print("JAX devices:", jax.devices())
    fit = _fit_module()
    results_dir = HERE / "results" if args.results_dir is None else Path(args.results_dir)
    runs = load_runs(results_dir)
    if not runs:
        raise SystemExit("no results found")
    ns = sorted(runs)
    colors = model_colors(ns)
    k = args.avg_last_n

    # ---------------------------------------------------------------- averaged rates + resimulation
    avg_rates, dists, per_time, best_seed, median_seed = {}, {}, {}, {}, {}
    for n in ns:
        seeds = sorted(runs[n])
        for s in seeds:
            res = runs[n][s]
            n_epochs = len(res["history"]["kl_loss"])
            assert n_epochs >= k, f"N={n} seed={s}: only {n_epochs} epochs < avg-last-n={k}"
            avg_rates[(n, s)] = averaged_rates(res, k)
            dists[(n, s)] = simulate_at_rates(fit, n, avg_rates[(n, s)], res, args.sim_seed + 100 * n + s)
            per_time[(n, s)] = eval_kl_per_time(res, dists[(n, s)])
            print(
                f"  N={n} seed={s}: KL = {per_time[(n, s)].sum():.5f} "
                f"(avg. log-rates over epochs {n_epochs - k + 1}-{n_epochs})"
            )
        ordered = sorted(seeds, key=lambda s: float(per_time[(n, s)].sum()))
        best_seed[n] = ordered[0]
        median_seed[n] = ordered[len(ordered) // 2]

    # ---------------------------------------------------------------- CSV tables
    rate_rows = [
        {
            "n_states": n,
            "seed": s,
            "is_median": s == median_seed[n],
            "is_best": s == best_seed[n],
            "parameter": name,
            "rate_avg (1/min)": v,
            "rate_final_epoch (1/min)": runs[n][s]["final_metrics"]["rates"][name],
        }
        for n in ns
        for s in sorted(runs[n])
        for name, v in avg_rates[(n, s)].items()
    ]
    pd.DataFrame(rate_rows).to_csv(results_dir / "averaged_rates.csv", index=False)

    seed_rows = []
    summary_rows = []
    for n in ns:
        seeds = sorted(runs[n])
        tps = runs[n][seeds[0]]["target_data"]["time_points"]
        totals = np.array([float(per_time[(n, s)].sum()) for s in seeds])
        for s, tot in zip(seeds, totals):
            kl_hist = np.asarray(runs[n][s]["history"]["kl_loss"])
            seed_rows.append(
                {
                    "n_states": n,
                    "n_params": 2 * n,
                    "seed": s,
                    "avg_last_n": k,
                    "is_median": s == median_seed[n],
                    "is_best": s == best_seed[n],
                    "train_kl_mean": float(kl_hist[-k:].mean()),
                    "train_kl_std": float(kl_hist[-k:].std()),
                    "kl": tot,
                    **{f"kl_t{int(t)}": float(v) for t, v in zip(tps, per_time[(n, s)])},
                }
            )
        q25, q50, q75 = np.percentile(totals, [25, 50, 75])
        med_pt = per_time[(n, median_seed[n])]
        summary_rows.append(
            {
                "n_states": n,
                "n_params": 2 * n,
                "n_seeds": len(seeds),
                "avg_last_n": k,
                "median_seed": median_seed[n],
                "kl_median": float(q50),
                "kl_q25": float(q25),
                "kl_q75": float(q75),
                "kl_min": float(totals.min()),
                "kl_max": float(totals.max()),
                "best_seed": best_seed[n],
                **{f"kl_median_t{int(t)}": float(v) for t, v in zip(tps, med_pt)},
            }
        )

    first_res = runs[ns[0]][median_seed[ns[0]]]

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(results_dir / "model_comparison_seeds.csv", index=False)

    df = pd.DataFrame(summary_rows)
    df.to_csv(results_dir / "model_comparison.csv", index=False)
    print()
    print(df[["n_states", "n_params", "n_seeds", "median_seed", "kl_median", "kl_q25", "kl_q75", "kl_min", "kl_max"]].to_string(index=False))

    # ---------------------------------------------------------------- KL vs N (median + IQR)
    blue = plt.get_cmap("Blues")(0.85)
    n_seeds_label = df["n_seeds"].iloc[0]
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    yerr = np.vstack([df["kl_median"] - df["kl_q25"], df["kl_q75"] - df["kl_median"]])
    ax.errorbar(
        df["n_states"],
        df["kl_median"],
        yerr=yerr,
        color=blue,
        marker="s",
        ms=5.5,
        lw=2,
        capsize=3,
        zorder=3,
        label=f"median & IQR ({n_seeds_label} seeds)" if n_seeds_label > 1 else "fitted model",
    )
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n}\n({2 * n} params)" for n in ns], fontsize=9)
    ax.set_xlabel("Number of promoter states")
    ax.set_ylabel("KL divergence")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(results_dir / f"model_comparison_kl.{ext}", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- KL per time point (median seed)
    tps = first_res["target_data"]["time_points"]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for n in ns:
        ax.plot(
            tps,
            per_time[(n, median_seed[n])],
            marker="o",
            ms=5.5,
            lw=2,
            color=colors[n],
            label=model_label(n),
        )
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("KL divergence")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison_kl_per_time.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- training curves (median seed)
    fig, ax = plt.subplots(figsize=(4.8, 3.6))  # same size as the KL plot, so the text matches
    epoch_counts = []
    for n in ns:
        c = np.asarray(runs[n][median_seed[n]]["history"]["kl_loss"])
        epoch_counts.append(len(c))
        ax.plot(c, lw=1.6, color=colors[n], label=model_label(n))
    if len(set(epoch_counts)) == 1:
        n_ep = epoch_counts[0]
        ax.axvspan(n_ep - k, n_ep - 1, color="0.93", lw=0, zorder=0)  # epochs averaged over
    ax.set_xlabel("Epoch")
    ax.set_ylabel("KL divergence")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison_losses.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- distributions (median seed per N, log & linear)
    td = first_res["target_data"]
    pooled_counts = load_pooled_counts(first_res)
    sim_dists_by_n = {n: dists[(n, median_seed[n])] for n in ns}
    plot_distributions_comparison(results_dir, ns, tps, colors, pooled_counts, sim_dists_by_n, td, log_scale=True)
    plot_distributions_comparison(results_dir, ns, tps, colors, pooled_counts, sim_dists_by_n, td, log_scale=False)

    print(f"Saved comparison outputs to {results_dir}")


if __name__ == "__main__":
    main()
