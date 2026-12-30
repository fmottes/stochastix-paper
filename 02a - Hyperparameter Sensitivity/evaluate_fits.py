#!/usr/bin/env python3
"""Post-hoc 50,000-cell GPU evaluation of all exp 02a optimization fits.

Reads results/fits/cfg_*.npz, re-simulates every (config, seed) fit at both
final-epoch rates and last-10-epoch geometric-mean rates with common random
numbers, and writes:
  - results/eval_fits.npz
  - results/fit_summary_seeds.csv
  - results/fit_summary.csv
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import stochastix as stx
from stochastix.analysis import kde_triangular

from common import (
    DEFAULT_NET,
    FITS_DIR,
    N_SAMPLES,
    RESULTS_DIR,
    build_config_list,
    build_network,
    generate_target_data,
)


def make_evaluator(p_target: np.ndarray, bins: np.ndarray, k_off: float, T: float, n_eval: int, max_steps: int):
    """Build chunked GPU evaluator mapping (B, 3) log-rates -> metrics."""
    p_arr = jnp.asarray(p_target, dtype=jnp.float32)
    P_arr = jnp.cumsum(p_arr)
    bins_arr = jnp.asarray(bins, dtype=jnp.float32)
    n_bins = int(bins_arr.shape[0])
    min_max = (float(bins_arr[0]), float(bins_arr[-1]))
    # Match empty-bin prior floor 0.1 / N_SAMPLES of p_target
    alpha_scaled = 0.1 * (float(n_eval) / float(N_SAMPLES))

    dummy_net = build_network(0.1, float(k_off), 1.0, 0.1)
    x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), dummy_net.species)
    idx_rna = dummy_net.species.index("RNA")
    solver = stx.DifferentiableDirect(logits_scale=1.0)

    def _eval_one(log_rates, keys):
        net = build_network(
            jnp.exp(log_rates[0]),
            float(k_off),
            jnp.exp(log_rates[1]),
            jnp.exp(log_rates[2]),
        )

        def _cell(k):
            res = stx.stochsimsolve(
                k,
                net,
                x0,
                T=T,
                max_steps=max_steps,
                solver=solver,
                save_trajectory=False,
                save_propensities=False,
            )
            return res.x[-1, idx_rna], res.time_overflow

        rna, of = jax.vmap(_cell)(keys)
        _, q = kde_triangular(
            rna,
            n_grid_points=n_bins,
            min_max_vals=min_max,
            density=True,
            dirichlet_alpha=alpha_scaled,
        )
        Q = jnp.cumsum(q)
        w1_target = jnp.sum(jnp.abs(P_arr - Q))
        kl_target = jnp.sum(p_arr * (jnp.log(p_arr) - jnp.log(q)))
        return q, w1_target, kl_target, rna.mean(), rna.std(ddof=1), of.mean()

    @jax.jit
    def _eval_batch(log_rates_batch, keys):
        return jax.vmap(_eval_one, in_axes=(0, None))(log_rates_batch, keys)

    return _eval_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=int, default=DEFAULT_NET)
    parser.add_argument("--n-eval", type=int, default=50_000)
    parser.add_argument("--avg-last-n", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse cached evaluations from existing eval_fits.npz and fit_summary_seeds.csv; only evaluate missing configs.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configs = build_config_list()
    target = generate_target_data(args.net)
    p = target["params"]
    bins = target["bins"]
    p_target = target["hist"]
    P_target = np.cumsum(p_target)

    print("JAX devices:", jax.devices(), flush=True)
    eval_keys = jax.random.split(jax.random.PRNGKey(args.seed + args.net), args.n_eval)

    cached_rows: dict[tuple[int, int, float, int, str], tuple[dict, np.ndarray]] = {}
    prev_eval: dict[str, np.ndarray] | None = None
    if (
        args.reuse_existing
        and (RESULTS_DIR / "eval_fits.npz").exists()
        and (RESULTS_DIR / "fit_summary_seeds.csv").exists()
    ):
        with np.load(RESULTS_DIR / "eval_fits.npz", allow_pickle=False) as z_prev:
            prev_eval = {k: np.array(z_prev[k]) for k in z_prev.files}
        prev_seeds = pd.read_csv(RESULTS_DIR / "fit_summary_seeds.csv")
        if (
            int(prev_eval["net_idx"]) != args.net
            or int(prev_eval["n_eval"]) != args.n_eval
            or len(prev_seeds) != prev_eval["q_all"].shape[0]
        ):
            raise ValueError("Existing eval_fits.npz/fit_summary_seeds.csv does not match current args")
        q_prev_all = np.asarray(prev_eval["q_all"], dtype=np.float64)
        for row_i, row_dict in enumerate(prev_seeds.to_dict(orient="records")):
            k = (int(row_dict["N"]), int(row_dict["M"]), float(row_dict["tau"]), int(row_dict["seed"]), str(row_dict["mode"]))
            cached_rows[k] = (row_dict, q_prev_all[row_i])

    eval_fn = None

    def _get_eval_fn():
        nonlocal eval_fn
        if eval_fn is None:
            eval_fn = make_evaluator(p_target, bins, p["k_off"], p["T_ss99"], args.n_eval, args.max_steps)
        return eval_fn

    if prev_eval is not None:
        q_true_50k = np.asarray(prev_eval["q_true_50k"], dtype=np.float64)
        P_true_50k = np.cumsum(q_true_50k)
        floor_w1 = float(prev_eval["floor_w1"])
        floor_kl = float(prev_eval["floor_kl"])
        true_mean_50k = float(prev_eval["true_mean_50k"])
        true_std_50k = float(prev_eval["true_std_50k"])
        print(
            f"Reusing cached 50k floor: W1={floor_w1:.5f}, KL={floor_kl:.5f}, "
            f"mean={true_mean_50k:.4f}, std={true_std_50k:.4f}",
            flush=True,
        )
    else:
        # True 50k-cell reference distribution & finite-sample floor
        true_log_rates = jnp.array(np.log([[p["k_on"], p["k_tx"], p["k_mdeg"]]]), dtype=jnp.float32)
        q_true_50k, floor_w1, floor_kl, true_mean_50k, true_std_50k, true_of = _get_eval_fn()(true_log_rates, eval_keys)
        q_true_50k = np.asarray(q_true_50k[0], dtype=np.float64)
        P_true_50k = np.cumsum(q_true_50k)
        floor_w1 = float(floor_w1[0])
        floor_kl = float(floor_kl[0])
        true_mean_50k = float(true_mean_50k[0])
        true_std_50k = float(true_std_50k[0])
        print(
            f"True 50k floor: W1={floor_w1:.5f}, KL={floor_kl:.5f}, "
            f"mean={true_mean_50k:.4f}, std={true_std_50k:.4f}, of={float(true_of[0]):.6f}",
            flush=True,
        )

    # Collect all estimates across all saved cfg_*.npz files
    records: list[dict] = []
    q_rows: list[np.ndarray | None] = []
    missing_indices: list[int] = []
    missing_log_rates: list[np.ndarray] = []

    for cfg in configs:
        fit_path = FITS_DIR / f"cfg_{cfg['idx']:02d}.npz"
        if not fit_path.exists():
            raise FileNotFoundError(f"Missing fit file: {fit_path}")
        z = np.load(fit_path, allow_pickle=False)
        n_seeds = z["k_on_hist"].shape[0]
        for s in range(n_seeds):
            kon_h = z["k_on_hist"][s]
            ktx_h = z["k_tx_hist"][s]
            kdeg_h = z["k_mdeg_hist"][s]
            for mode in ("final", "avg10"):
                if mode == "final":
                    kon_e = float(kon_h[-1])
                    ktx_e = float(ktx_h[-1])
                    kdeg_e = float(kdeg_h[-1])
                else:
                    n_avg = min(args.avg_last_n, len(kon_h) - 1)
                    kon_e = float(np.exp(np.mean(np.log(kon_h[-n_avg:]))))
                    ktx_e = float(np.exp(np.mean(np.log(ktx_h[-n_avg:]))))
                    kdeg_e = float(np.exp(np.mean(np.log(kdeg_h[-n_avg:]))))

                cache_key = (int(cfg["N"]), int(cfg["M"]), float(cfg["tau"]), int(s), mode)
                if cache_key in cached_rows:
                    prev_rec, prev_q = cached_rows[cache_key]
                    if (
                        np.isclose(prev_rec["est_k_on"], kon_e, rtol=1e-11, atol=1e-14)
                        and np.isclose(prev_rec["est_k_tx"], ktx_e, rtol=1e-11, atol=1e-14)
                        and np.isclose(prev_rec["est_k_mdeg"], kdeg_e, rtol=1e-11, atol=1e-14)
                    ):
                        rec = dict(prev_rec)
                        rec["cfg_idx"] = int(cfg["idx"])
                        rec["sweeps"] = ",".join(cfg["sweeps"])
                        records.append(rec)
                        q_rows.append(prev_q)
                        continue

                rec = {
                    "cfg_idx": int(cfg["idx"]),
                    "N": int(cfg["N"]),
                    "M": int(cfg["M"]),
                    "tau": float(cfg["tau"]),
                    "sweeps": ",".join(cfg["sweeps"]),
                    "seed": int(s),
                    "mode": mode,
                    "est_k_on": kon_e,
                    "est_k_tx": ktx_e,
                    "est_k_mdeg": kdeg_e,
                    "train_w1_last": float(z["losses"][s, -1]),
                    "train_w1_last5": float(np.mean(z["losses"][s, -5:])),
                    "train_kl_last5": float(np.mean(z["aux_losses"][s, -5:])),
                    "train_max_overflow": float(np.max(z["overflow"][s])),
                    "wall_time_s": float(z["wall_time_s"][s]),
                }
                missing_indices.append(len(records))
                missing_log_rates.append(np.log([kon_e, ktx_e, kdeg_e]))
                records.append(rec)
                q_rows.append(None)

    n_reused = len(records) - len(missing_indices)
    n_missing = len(missing_indices)
    print(
        f"Evaluating {n_missing} new estimates (reusing {n_reused}/{len(records)} across {len(configs)} configs) "
        f"with {args.n_eval} cells each...",
        flush=True,
    )

    if n_missing > 0:
        log_rates_arr = np.asarray(missing_log_rates, dtype=np.float32)
        t0 = time.perf_counter()
        q_new_list, w1_t_all, kl_t_all, mean_all, std_all, of_all = [], [], [], [], [], []
        fn = _get_eval_fn()
        for start in range(0, n_missing, args.chunk):
            batch = jnp.asarray(log_rates_arr[start : start + args.chunk])
            q_b, w1_b, kl_b, m_b, s_b, of_b = fn(batch, eval_keys)
            q_new_list.append(np.asarray(q_b, dtype=np.float64))
            w1_t_all.append(np.asarray(w1_b, dtype=np.float64))
            kl_t_all.append(np.asarray(kl_b, dtype=np.float64))
            mean_all.append(np.asarray(m_b, dtype=np.float64))
            std_all.append(np.asarray(s_b, dtype=np.float64))
            of_all.append(np.asarray(of_b, dtype=np.float64))

        q_new = np.concatenate(q_new_list, axis=0)
        w1_t_all = np.concatenate(w1_t_all)
        kl_t_all = np.concatenate(kl_t_all)
        mean_all = np.concatenate(mean_all)
        std_all = np.concatenate(std_all)
        of_all = np.concatenate(of_all)
        print(f"Done evaluating {n_missing} estimates in {time.perf_counter() - t0:.1f}s", flush=True)

        true_bf = p["k_on"] / p["k_mdeg"]
        for local_i, idx_r in enumerate(missing_indices):
            rec = records[idx_r]
            q_i = q_new[local_i]
            q_rows[idx_r] = q_i
            w1_true_i = float(np.sum(np.abs(P_true_50k - np.cumsum(q_i))))
            kon_e, ktx_e, kdeg_e = rec["est_k_on"], rec["est_k_tx"], rec["est_k_mdeg"]

            rel_errs = [
                abs(kon_e / p["k_on"] - 1.0),
                abs(ktx_e / p["k_tx"] - 1.0),
                abs(kdeg_e / p["k_mdeg"] - 1.0),
            ]
            log10_errs = [
                abs(np.log10(kon_e / p["k_on"])),
                abs(np.log10(ktx_e / p["k_tx"])),
                abs(np.log10(kdeg_e / p["k_mdeg"])),
            ]
            rec["eval_w1_target"] = float(w1_t_all[local_i])
            rec["eval_kl_target"] = float(kl_t_all[local_i])
            rec["eval_w1_true"] = w1_true_i
            rec["eval_mean"] = float(mean_all[local_i])
            rec["eval_std"] = float(std_all[local_i])
            rec["mean_rel_err"] = abs(float(mean_all[local_i]) / target["true_rna_mean"] - 1.0)
            rec["std_rel_err"] = abs(float(std_all[local_i]) / target["true_rna_std"] - 1.0)
            rec["mean_log10_param_err"] = float(np.mean(log10_errs))
            rec["max_rel_param_err"] = float(np.max(rel_errs))
            rec["burst_freq_err"] = abs((kon_e / kdeg_e) / true_bf - 1.0)
            rec["burst_size_err"] = abs(ktx_e / p["k_tx"] - 1.0)
            rec["eval_overflow"] = float(of_all[local_i])

    q_all = np.stack(q_rows, axis=0)

    df_seeds = pd.DataFrame(records)
    df_seeds.to_csv(RESULTS_DIR / "fit_summary_seeds.csv", index=False)

    # Aggregate median / Q25 / Q75 per (cfg_idx, mode)
    metrics = [
        "eval_w1_target",
        "eval_kl_target",
        "eval_w1_true",
        "mean_rel_err",
        "std_rel_err",
        "mean_log10_param_err",
        "max_rel_param_err",
        "burst_freq_err",
        "burst_size_err",
        "wall_time_s",
    ]
    agg_rows = []
    for (cfg_idx, mode), grp in df_seeds.groupby(["cfg_idx", "mode"], sort=True):
        first = grp.iloc[0]
        row = {
            "cfg_idx": int(cfg_idx),
            "N": int(first["N"]),
            "M": int(first["M"]),
            "tau": float(first["tau"]),
            "sweeps": first["sweeps"],
            "mode": mode,
            "n_seeds": len(grp),
            "max_train_overflow": float(grp["train_max_overflow"].max()),
            "max_eval_overflow": float(grp["eval_overflow"].max()),
        }
        for m in metrics:
            vals = grp[m].to_numpy(dtype=np.float64)
            row[f"{m}_med"] = float(np.median(vals))
            row[f"{m}_q25"] = float(np.percentile(vals, 25))
            row[f"{m}_q75"] = float(np.percentile(vals, 75))
        agg_rows.append(row)

    df_summary = pd.DataFrame(agg_rows)
    df_summary.to_csv(RESULTS_DIR / "fit_summary.csv", index=False)

    np.savez(
        RESULTS_DIR / "eval_fits.npz",
        net_idx=np.int32(args.net),
        n_eval=np.int32(args.n_eval),
        floor_w1=np.float64(floor_w1),
        floor_kl=np.float64(floor_kl),
        true_mean_50k=np.float64(true_mean_50k),
        true_std_50k=np.float64(true_std_50k),
        bins=bins,
        p_target=p_target,
        q_true_50k=q_true_50k,
        q_all=q_all,
    )
    print(f"Saved {RESULTS_DIR / 'fit_summary.csv'}, {RESULTS_DIR / 'fit_summary_seeds.csv'}, and {RESULTS_DIR / 'eval_fits.npz'}", flush=True)


if __name__ == "__main__":
    main()
