#!/usr/bin/env python3
"""Exact analytical steady-state MLE for the telegraph model on exp 02 synthetic histograms.

Fits (k_on, k_tx, k_mdeg) with k_off = 5.0 min^-1 fixed by maximizing the exact steady-state
Poisson-Beta (Peccoud & Ycart 1995) log-likelihood across all 3 seeds x 25 networks = 75
datasets stored in `results/synthetic_counts.npz`.

The steady-state PMF is evaluated to float64 machine precision (~1e-15) via Miller's backward
recurrence on the exact 3-term steady-state CME recurrence, cross-checked against Kummer's
confluent hypergeometric function `scipy.special.hyp1f1`.

Both bounded MLE ([0.2, 5]x true, matching the exp 02 initialization / exp 06 prior box) and
unconstrained MLE (wide physical box) are computed and saved.

Writes (to results/):
  - mle_results_all75.csv
  - mle_results_best.csv
  - summary_table.csv
"""

from __future__ import annotations

import os

# Scalar 1D recurrence + SciPy L-BFGS-B callback is ~100x faster on CPU LLVM than CUDA scan launches.
os.environ["JAX_PLATFORMS"] = "cpu"

import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax.scipy.special import logsumexp
import numpy as np
import pandas as pd
import scipy.optimize as sopt
import scipy.special as sps
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
EXP02_DIR = REPO_ROOT / "02 - Synthetic Histograms"
RESULTS_DIR = HERE / "results"

SEEDS = [42, 9, 137]
PRIOR_LO = 0.2
PRIOR_HI = 5.0
N_BINS_DATA = 250   # Fixed histogram length -> single XLA compilation across all 75 fits
N_RECURRENCE = 600  # Max observed RNA across all 75 datasets is < 120; tail < 1e-16


@jax.jit
def log_telegraph_pmf_all(k_on: float, k_off: float, k_tx: float, k_mdeg: float) -> jnp.ndarray:
    """Exact steady-state telegraph log P_ss(0..N_RECURRENCE) via Miller backward recurrence.

    Exact 3-term steady-state CME recurrence:
      (n+1)(n+2) P(n+2) - (n+1)(n + alpha + beta + lam) P(n+1) + lam*(n + alpha) P(n) = 0
    where alpha = k_on/k_mdeg, beta = k_off/k_mdeg, lam = k_tx/k_mdeg.
    Backward ratio r_n = P(n+1)/P(n) is strictly positive and backward-stable to ~1e-15.
    """
    alpha = k_on / k_mdeg
    beta = k_off / k_mdeg
    lam = k_tx / k_mdeg

    ns = jnp.arange(N_RECURRENCE - 1, -1, -1, dtype=jnp.float64)

    def step(r_next, n):
        denom = (n + 1.0) * ((n + alpha + beta + lam) - (n + 2.0) * r_next)
        r_n = lam * (n + alpha) / denom
        return r_n, r_n

    _, r_rev = jax.lax.scan(step, jnp.float64(0.0), ns)
    r = r_rev[::-1]
    log_r = jnp.log(jnp.maximum(r, 1e-300))
    unnorm_log_p = jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), jnp.cumsum(log_r)])
    return unnorm_log_p - logsumexp(unnorm_log_p)


@jax.jit
def _nll_and_grad(log_theta: jnp.ndarray, k_off: float, freq_fixed: jnp.ndarray, n_cells: float):
    def _nll(lt):
        k_on, k_tx, k_mdeg = jnp.exp(lt[0]), jnp.exp(lt[1]), jnp.exp(lt[2])
        lp = log_telegraph_pmf_all(k_on, k_off, k_tx, k_mdeg)[:N_BINS_DATA]
        return -jnp.sum(freq_fixed * lp) / n_cells

    return jax.value_and_grad(_nll)(log_theta)


def validate_pmf(df_params: pd.DataFrame) -> None:
    """Cross-check backward recurrence against Kummer's closed-form hyp1f1 across all 25 sets."""
    n_test = np.arange(0, 300)
    max_err = 0.0
    max_norm_err = 0.0
    for _, row in df_params.iterrows():
        k_on = float(row["k_on_min^-1"])
        k_off = float(row["k_off_min^-1"])
        k_tx = float(row["k_tx_min^-1"])
        k_mdeg = float(row["gamma_min^-1"])
        lp_all = np.asarray(log_telegraph_pmf_all(k_on, k_off, k_tx, k_mdeg))
        p_rec = np.exp(lp_all[:300])

        alpha, beta, lam = k_on / k_mdeg, k_off / k_mdeg, k_tx / k_mdeg
        log_ref = (
            sps.gammaln(alpha + n_test)
            - sps.gammaln(alpha)
            + sps.gammaln(alpha + beta)
            - sps.gammaln(alpha + beta + n_test)
            + n_test * np.log(lam)
            - lam
            - sps.gammaln(n_test + 1.0)
            + np.log(sps.hyp1f1(beta, alpha + beta + n_test, lam))
        )
        p_ref = np.exp(log_ref)
        max_err = max(max_err, float(np.max(np.abs(p_rec - p_ref))))
        max_norm_err = max(max_norm_err, abs(float(np.sum(np.exp(lp_all))) - 1.0))

    print(
        f"PMF validation (25 sets): max |P_rec - P_hyp1f1| = {max_err:.2e}, "
        f"max |sum(P) - 1| = {max_norm_err:.2e}"
    )
    if max_err > 1e-12 or max_norm_err > 1e-12:
        raise RuntimeError(f"PMF validation failed: err={max_err}, norm={max_norm_err}")


def fit_nb_boundary_ll(counts: np.ndarray, k_on_init: float, k_tx_init: float, k_mdeg_init: float, k_off: float) -> float:
    """Exact log-likelihood of the Negative Binomial limit (k_on, k_mdeg -> 0+ at fixed k_on/k_mdeg)."""
    uniq_n, freq = np.unique(counts, return_counts=True)

    def nll_nb(x):
        alpha = np.exp(x[0])
        b = np.exp(x[1])
        p = 1.0 / (1.0 + b)
        lp = (
            sps.gammaln(uniq_n + alpha)
            - sps.gammaln(alpha)
            - sps.gammaln(uniq_n + 1.0)
            + alpha * np.log(p)
            + uniq_n * np.log(1.0 - p)
        )
        return -float(np.sum(freq * lp))

    x0 = np.log([k_on_init / k_mdeg_init, k_tx_init / k_off])
    res = sopt.minimize(nll_nb, x0, method="BFGS")
    return -float(res.fun)


def fit_mle_counts(
    counts: np.ndarray,
    k_off: float,
    true_params: tuple[float, float, float],
    extra_inits: list[tuple[float, float, float]],
    bounds_log: list[tuple[float, float]],
    rng_seed: int,
) -> tuple[np.ndarray, float]:
    """Multi-start L-BFGS-B maximization of exact steady-state log-likelihood."""
    counts_int = np.asarray(counts, dtype=np.int64)
    if int(counts_int.max()) >= N_BINS_DATA:
        raise ValueError(f"Observed count {int(counts_int.max())} >= N_BINS_DATA={N_BINS_DATA}")
    freq_fixed = jnp.asarray(np.bincount(counts_int, minlength=N_BINS_DATA), dtype=jnp.float64)
    n_cells = float(counts_int.shape[0])
    k_off_f = float(k_off)

    def obj(x):
        v, g = _nll_and_grad(jnp.asarray(x, dtype=jnp.float64), k_off_f, freq_fixed, n_cells)
        return float(v), np.asarray(g, dtype=np.float64)

    log_true = np.log(np.array(true_params, dtype=np.float64))
    starts = [log_true] + [np.log(np.array(p, dtype=np.float64)) for p in extra_inits]
    rng = np.random.default_rng(rng_seed)
    for _ in range(12):
        starts.append(log_true + rng.uniform(np.log(0.1), np.log(10.0), size=3))

    lo_vec = np.array([b[0] for b in bounds_log])
    hi_vec = np.array([b[1] for b in bounds_log])

    best_res = None
    for x0 in starts:
        res = sopt.minimize(
            obj,
            np.clip(x0, lo_vec, hi_vec),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_log,
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 400},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    return np.exp(best_res.x), -float(best_res.fun) * n_cells


def dist_metrics_vs_true(lp_true: np.ndarray, lp_est: np.ndarray) -> tuple[float, float]:
    """Return exact steady-state W1 (CDF L1) and KL(P_true || P_est)."""
    pt = np.exp(lp_true)
    pe = np.exp(lp_est)
    w1 = float(np.sum(np.abs(np.cumsum(pt) - np.cumsum(pe))))
    mask = pt > 1e-15
    kl = float(np.sum(pt[mask] * (lp_true[mask] - lp_est[mask])))
    return w1, kl


def summarize_block(df: pd.DataFrame, method_label: str, pfx: str, n_cells: float = 5000.0) -> list[dict]:
    """Build summary statistics rows for a given method prefix ('Stx', 'MLE_box', 'MLE_unc')."""
    rows = []
    pairs = [
        ("k_tx", df["True_k_tx"].values, df[f"{pfx}_k_tx"].values),
        (
            "k_on/k_mdeg",
            df["True_k_on"].values / df["True_k_mdeg"].values,
            df[f"{pfx}_k_on"].values / df[f"{pfx}_k_mdeg"].values,
        ),
        ("k_on", df["True_k_on"].values, df[f"{pfx}_k_on"].values),
        ("k_mdeg", df["True_k_mdeg"].values, df[f"{pfx}_k_mdeg"].values),
    ]
    for param, tv, ev in pairs:
        rel = np.abs(ev / tv - 1.0)
        q25, med, q75 = np.percentile(rel, [25, 50, 75])
        rows.append(
            {
                "method": method_label,
                "n_fits": len(df),
                "quantity": param,
                "pearson_r": float(np.corrcoef(tv, ev)[0, 1]),
                "log10_pearson_r": float(np.corrcoef(np.log10(tv), np.log10(ev))[0, 1]),
                "spearman_rho": float(spearmanr(tv, ev).statistic),
                "median_rel_err": float(med),
                "iqr_lo_rel_err": float(q25),
                "iqr_hi_rel_err": float(q75),
                "median_W1_to_true": float(np.median(df[f"W1_true_{pfx}"].values)),
                "median_KL_to_true": float(np.median(df[f"KL_true_{pfx}"].values)),
                "median_NLL_gap_vs_MLEbox": float(
                    np.median((df["LL_MLE_box"].values - df[f"LL_{pfx}"].values) / n_cells)
                ),
            }
        )
    return rows


def main() -> None:
    t0 = time.time()
    df_params = pd.read_csv(REPO_ROOT / "data" / "telegraph_params_bioplausible_fix_koff.csv")
    validate_pmf(df_params)

    npz = np.load(RESULTS_DIR / "synthetic_counts.npz")
    idx_best_run = npz["idx_best_run"]
    rep_dfs = {s: pd.read_csv(EXP02_DIR / f"replicate_seed{s}" / "RESULTS.csv") for s in SEEDS}
    rep_losses = {s: np.load(EXP02_DIR / f"replicate_seed{s}" / "LOSSES.npy") for s in SEEDS}

    wide_bounds = [
        (np.log(1e-4), np.log(1e2)),  # k_on
        (np.log(1e-2), np.log(2e2)),  # k_tx
        (np.log(1e-3), np.log(5e1)),  # k_mdeg
    ]

    all_rows = []
    for s_idx, seed in enumerate(SEEDS):
        ts = time.time()
        counts_seed = npz[f"seed_{seed}"]
        rdf = rep_dfs[seed]
        losses_seed = rep_losses[seed]

        for i in range(len(df_params)):
            counts = counts_seed[i]
            r = rdf.iloc[i]
            k_on_t = float(r["True_k_on"])
            k_off_t = float(r["True_k_off"])
            k_tx_t = float(r["True_k_tx"])
            k_mdeg_t = float(r["True_k_mdeg"])
            T_ss99 = float(df_params.iloc[i]["t_ss_99_min"])

            k_on_s = float(r["Opt_k_on"])
            k_tx_s = float(r["Opt_k_tx"])
            k_mdeg_s = float(r["Opt_k_mdeg"])

            inits_3 = [
                (
                    float(rep_dfs[s_j].iloc[i]["Init_k_on"]),
                    float(rep_dfs[s_j].iloc[i]["Init_k_tx"]),
                    float(rep_dfs[s_j].iloc[i]["Init_k_mdeg"]),
                )
                for s_j in SEEDS
            ]

            box_bounds = [
                (np.log(PRIOR_LO * k), np.log(PRIOR_HI * k)) for k in (k_on_t, k_tx_t, k_mdeg_t)
            ]

            hat_box, ll_box = fit_mle_counts(
                counts, k_off_t, (k_on_t, k_tx_t, k_mdeg_t), inits_3, box_bounds, rng_seed=100 * s_idx + i
            )
            hat_unc, ll_unc = fit_mle_counts(
                counts, k_off_t, (k_on_t, k_tx_t, k_mdeg_t), inits_3, wide_bounds, rng_seed=100 * s_idx + i
            )
            ll_nb = fit_nb_boundary_ll(counts, k_on_t, k_tx_t, k_mdeg_t, k_off_t)

            freq_fixed = np.bincount(counts, minlength=N_BINS_DATA)
            lp_true = np.asarray(log_telegraph_pmf_all(k_on_t, k_off_t, k_tx_t, k_mdeg_t))
            lp_stx = np.asarray(log_telegraph_pmf_all(k_on_s, k_off_t, k_tx_s, k_mdeg_s))
            lp_box = np.asarray(log_telegraph_pmf_all(hat_box[0], k_off_t, hat_box[1], hat_box[2]))
            lp_unc = np.asarray(log_telegraph_pmf_all(hat_unc[0], k_off_t, hat_unc[1], hat_unc[2]))

            ll_true = float(np.sum(freq_fixed * lp_true[:N_BINS_DATA]))
            ll_stx = float(np.sum(freq_fixed * lp_stx[:N_BINS_DATA]))

            w1_stx, kl_stx = dist_metrics_vs_true(lp_true, lp_stx)
            w1_box, kl_box = dist_metrics_vs_true(lp_true, lp_box)
            w1_unc, kl_unc = dist_metrics_vs_true(lp_true, lp_unc)

            box_hits = []
            for kname, est_v, true_v in [
                ("k_on", hat_box[0], k_on_t),
                ("k_tx", hat_box[1], k_tx_t),
                ("k_mdeg", hat_box[2], k_mdeg_t),
            ]:
                rat = est_v / true_v
                if rat <= PRIOR_LO * 1.001:
                    box_hits.append(f"{kname}@0.2x")
                elif rat >= PRIOR_HI * 0.999:
                    box_hits.append(f"{kname}@5.0x")

            all_rows.append(
                {
                    "idx": i,
                    "seed": seed,
                    "is_fig3_best_seed": bool(int(idx_best_run[i]) == s_idx),
                    "T_ss99": T_ss99,
                    "True_k_on": k_on_t,
                    "True_k_off": k_off_t,
                    "True_k_tx": k_tx_t,
                    "True_k_mdeg": k_mdeg_t,
                    "Init_k_on": float(r["Init_k_on"]),
                    "Init_k_tx": float(r["Init_k_tx"]),
                    "Init_k_mdeg": float(r["Init_k_mdeg"]),
                    "Stx_k_on": k_on_s,
                    "Stx_k_tx": k_tx_s,
                    "Stx_k_mdeg": k_mdeg_s,
                    "Stx_final_loss10": float(losses_seed[i, -10:].mean()),
                    "Stx_kmdeg_T": k_mdeg_s * T_ss99,
                    "MLE_box_k_on": float(hat_box[0]),
                    "MLE_box_k_tx": float(hat_box[1]),
                    "MLE_box_k_mdeg": float(hat_box[2]),
                    "MLE_box_hits": ";".join(box_hits),
                    "MLE_unc_k_on": float(hat_unc[0]),
                    "MLE_unc_k_tx": float(hat_unc[1]),
                    "MLE_unc_k_mdeg": float(hat_unc[2]),
                    "MLE_unc_at_NB_boundary": bool(ll_nb >= ll_unc - 0.05),
                    "LL_true": ll_true,
                    "LL_Stx": ll_stx,
                    "LL_MLE_box": ll_box,
                    "LL_MLE_unc": ll_unc,
                    "LL_NB": ll_nb,
                    "W1_true_Stx": w1_stx,
                    "KL_true_Stx": kl_stx,
                    "W1_true_MLE_box": w1_box,
                    "KL_true_MLE_box": kl_box,
                    "W1_true_MLE_unc": w1_unc,
                    "KL_true_MLE_unc": kl_unc,
                }
            )
        print(f"  Completed seed {seed:3d} (25 networks, bounded + unconstrained MLE) in {time.time() - ts:.2f}s")

    df_all = pd.DataFrame(all_rows)
    df_best = df_all[df_all["is_fig3_best_seed"]].sort_values("idx").reset_index(drop=True)
    assert len(df_best) == len(df_params)

    df_all.to_csv(RESULTS_DIR / "mle_results_all75.csv", index=False)
    df_best.to_csv(RESULTS_DIR / "mle_results_best.csv", index=False)

    summary_rows = []
    summary_rows += summarize_block(df_best, "Stochastix (Fig. 3, best of 3)", "Stx")
    summary_rows += summarize_block(df_best, "Analytical MLE ([0.2, 5]x, best-seed n=25)", "MLE_box")
    summary_rows += summarize_block(df_all, "Analytical MLE ([0.2, 5]x, all 3 seeds n=75)", "MLE_box")
    summary_rows += summarize_block(df_best, "Analytical MLE (unconstrained, best-seed n=25)", "MLE_unc")
    summary_rows += summarize_block(df_all, "Analytical MLE (unconstrained, all 3 seeds n=75)", "MLE_unc")

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(RESULTS_DIR / "summary_table.csv", index=False)

    print(f"\nFinished all 75 datasets in {time.time() - t0:.2f}s.\n")
    print(df_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nBox hits on best-seed 25:", df_best[df_best["MLE_box_hits"] != ""][["idx", "MLE_box_hits"]].to_dict("records"))
    print(
        "NB boundary hits (best-seed 25):",
        df_best[df_best["MLE_unc_at_NB_boundary"]]["idx"].tolist(),
        "| (all 75):",
        int(df_all["MLE_unc_at_NB_boundary"].sum()),
        "/ 75",
    )


if __name__ == "__main__":
    main()
