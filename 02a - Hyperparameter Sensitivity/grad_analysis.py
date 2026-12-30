#!/usr/bin/env python3
"""Part A: Fixed-parameter gradient quality across (N, M, tau) in exp 02a.

Evaluates ST-GS gradients across all 36 deduplicated (N, M, tau) configurations
at three fixed parameter points on Network 2:
  - "init": exact exp 02 replicate_seed42 initial rates (early-training regime)
  - "near": intermediate perturbed rates [1.25*k_on, 0.80*k_tx, 0.85*k_mdeg]
  - "close": near-optimum perturbed rates [0.98*k_on, 0.97*k_tx, 1.01*k_mdeg] (W_1 ~ 0.07)

Compares R_grad independent ST-GS gradient draws against a high-sampling
unbiased score-function (REINFORCE) reference gradient (split-sample K_q + K_sf
exact SSA trajectories in float64), cross-checked against the exact CME
matrix-exponential gradient.

Writes results/grad_analysis.npz and results/grad_summary.csv.
"""

from __future__ import annotations

import argparse
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as rng
import numpy as np
import pandas as pd
import stochastix as stx

from common import (
    DEFAULT_NET,
    MAX_STEPS,
    RESULTS_DIR,
    build_config_list,
    build_network,
    cme_pmf,
    generate_target_data,
    make_loss_fn,
)


def _extract_grad_vec(grad_net) -> np.ndarray:
    """Extract (dL/d log k_on, dL/d log k_tx, dL/d log k_mdeg) from gradient pytree."""
    return np.array(
        [
            float(grad_net[0].kinetics.k),
            float(grad_net[2].kinetics.k),
            float(grad_net[3].kinetics.k),
        ],
        dtype=np.float64,
    )


def evaluate_stgs_grads(
    theta: np.ndarray,
    k_off: float,
    p_target: np.ndarray,
    bins: np.ndarray,
    T: float,
    configs: list[dict],
    r_grad: int,
    max_steps: int,
    seed_offset: int,
) -> dict[int, dict]:
    """Run ST-GS gradient draws in float32 (matching exp 02) for all configs."""
    k_on, k_tx, k_mdeg = np.exp(theta)
    network = build_network(
        jnp.asarray(k_on, dtype=jnp.float32),
        float(k_off),
        jnp.asarray(k_tx, dtype=jnp.float32),
        jnp.asarray(k_mdeg, dtype=jnp.float32),
    )
    x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), network.species)

    out: dict[int, dict] = {}
    base_key = rng.PRNGKey(seed_offset)

    for cfg in configs:
        idx = cfg["idx"]
        n_diff = cfg["N"]
        m_base = cfg["M"]
        tau = cfg["tau"]
        loss_fn = make_loss_fn(p_target, bins, T=T, tau=tau, max_steps=max_steps, checkpoint=True)
        val_and_grad = eqx.filter_value_and_grad(loss_fn, has_aux=True)

        @eqx.filter_jit
        def _grad_draw(net, key):
            k_sim, k_base = rng.split(key)
            sim_keys = rng.split(k_sim, n_diff)
            base_keys = rng.split(k_base, m_base) if m_base > 0 else None
            (loss, (kl, of)), g = val_and_grad(net, x0, sim_keys, base_keys)
            return loss, kl, of, g

        draw_keys = rng.split(rng.fold_in(base_key, idx), r_grad)
        # Warm-up JIT compilation
        _ = _grad_draw(network, draw_keys[0])

        t0 = time.perf_counter()
        draws = np.zeros((r_grad, 3), dtype=np.float64)
        losses = np.zeros(r_grad, dtype=np.float64)
        overflows = np.zeros(r_grad, dtype=np.float64)
        for r in range(r_grad):
            loss_r, _, of_r, g_r = _grad_draw(network, draw_keys[r])
            draws[r] = _extract_grad_vec(g_r)
            losses[r] = float(loss_r)
            overflows[r] = float(of_r)
        elapsed = time.perf_counter() - t0

        out[idx] = {
            "grads": draws,
            "losses": losses,
            "overflow": overflows,
            "wall_time_s": elapsed,
        }
        print(
            f"  [ST-GS cfg {idx:02d}] N={n_diff:4d} M={m_base:4d} tau={tau:5.2f} | "
            f"mean_g={np.round(draws.mean(axis=0), 4)}  of={overflows.max():.4f}  {elapsed:.2f}s",
            flush=True,
        )

    return out


def compute_score_function_grad(
    theta: np.ndarray,
    k_off: float,
    p_target: np.ndarray,
    bins: np.ndarray,
    T: float,
    k_q: int = 500_000,
    k_sf: int = 500_000,
    chunk_size: int = 50_000,
    max_steps: int = 4000,
    seed: int = 999,
) -> dict:
    """Compute unbiased split-sample score-function (REINFORCE) gradient in float64.

    Also computes the exact CME matrix-exponential gradient as an independent check.
    """
    k_on, k_tx, k_mdeg = np.exp(theta)
    rates_4 = jnp.array([k_on, k_off, k_tx, k_mdeg], dtype=jnp.float64)
    n_bins = int(len(bins))
    T_f = jnp.float64(T)
    P_target = np.cumsum(np.asarray(p_target, dtype=np.float64))

    def _sim_ssa_score(key):
        # State: (t, g_on, rna, N0, N1, N2, N3, int_a0, int_a1, int_a2, int_a3, key)
        def _step(carry, _):
            t, g_on, rna, n_cnt, int_a, k_cur = carry
            k_step, k_next = rng.split(k_cur)
            k_dt, k_rxn = rng.split(k_step)

            a0_r = rates_4[0] * (1.0 - g_on)
            a1_r = rates_4[1] * g_on
            a2_r = rates_4[2] * g_on
            a3_r = rates_4[3] * rna
            a_vec = jnp.array([a0_r, a1_r, a2_r, a3_r], dtype=jnp.float64)
            a_tot = jnp.sum(a_vec)

            active = jnp.logical_and(t < T_f, a_tot > 0.0)
            u = rng.uniform(k_dt, dtype=jnp.float64, minval=jnp.finfo(jnp.float64).tiny)
            safe_a_tot = jnp.where(a_tot > 0.0, a_tot, 1.0)
            dt_cand = jnp.where(active, -jnp.log(u) / safe_a_tot, 0.0)

            would_exceed = jnp.logical_and(active, t + dt_cand > T_f)
            dt_eff = jnp.where(would_exceed, T_f - t, dt_cand)
            do_fire = jnp.logical_and(active, jnp.logical_not(would_exceed))

            # Integrated propensity over [t, t + dt_eff]
            int_a_new = int_a + a_vec * dt_eff
            t_new = jnp.where(would_exceed, T_f, t + dt_eff)

            # Choose reaction via cumulative sum
            u_r = rng.uniform(k_rxn, dtype=jnp.float64) * safe_a_tot
            cum_a = jnp.cumsum(a_vec)
            rxn = jnp.sum(u_r > cum_a)  # 0, 1, 2, or 3
            rxn = jnp.clip(rxn, 0, 3)

            g_on_cand = jnp.where(rxn == 0, 1.0, jnp.where(rxn == 1, 0.0, g_on))
            rna_cand = jnp.where(rxn == 2, rna + 1.0, jnp.where(rxn == 3, rna - 1.0, rna))
            n_cand = n_cnt.at[rxn].add(1.0)

            g_on_new = jnp.where(do_fire, g_on_cand, g_on)
            rna_new = jnp.where(do_fire, rna_cand, rna)
            n_new = jnp.where(do_fire, n_cand, n_cnt)

            return (t_new, g_on_new, rna_new, n_new, int_a_new, k_next), None

        init_carry = (
            jnp.float64(0.0),
            jnp.float64(0.0),
            jnp.float64(0.0),
            jnp.zeros(4, dtype=jnp.float64),
            jnp.zeros(4, dtype=jnp.float64),
            key,
        )
        (t_fin, g_fin, rna_fin, n_fin, int_a_fin, _), _ = jax.lax.scan(
            _step, init_carry, None, length=max_steps
        )
        a_fin = rates_4[0] * (1.0 - g_fin) + (rates_4[1] + rates_4[2]) * g_fin + rates_4[3] * rna_fin
        overflow = jnp.logical_and(t_fin < T_f, a_fin > 0.0)
        # Score for trainable parameters (k_on=0, k_tx=2, k_mdeg=3)
        score = n_fin[jnp.array([0, 2, 3])] - int_a_fin[jnp.array([0, 2, 3])]
        return rna_fin, score, overflow

    sim_batch = jax.jit(jax.vmap(_sim_ssa_score))

    base_key = rng.PRNGKey(seed)
    key_q_root, key_sf_root = rng.split(base_key)

    # Phase 1: Split-sample estimation of Q_ref on [0, ..., n_bins - 1]
    n_q_chunks = max(1, (k_q + chunk_size - 1) // chunk_size)
    actual_k_q = n_q_chunks * chunk_size
    counts_q = np.zeros(n_bins, dtype=np.float64)
    in_bounds_q = 0
    overflow_q = 0.0

    for c in range(n_q_chunks):
        keys_c = rng.split(rng.fold_in(key_q_root, c), chunk_size)
        rna_c, _, of_c = sim_batch(keys_c)
        rna_np = np.asarray(rna_c, dtype=np.int64)
        valid = (rna_np >= 0) & (rna_np < n_bins)
        counts_q += np.bincount(rna_np[valid], minlength=n_bins)
        in_bounds_q += int(np.sum(valid))
        overflow_q += float(np.mean(of_c))
    overflow_q /= n_q_chunks

    q_ref = counts_q / in_bounds_q
    Q_ref = np.cumsum(q_ref)
    sgn = np.sign(Q_ref - P_target)

    # Phase 2: Independent score-function gradient chunks
    n_sf_chunks = max(1, (k_sf + chunk_size - 1) // chunk_size)
    actual_k_sf = n_sf_chunks * chunk_size
    chunk_grads = np.zeros((n_sf_chunks, 3), dtype=np.float64)
    chunk_scores = np.zeros((n_sf_chunks, 3), dtype=np.float64)
    overflow_sf = 0.0

    # Precompute cumulative sign weights: for integer x in [0, n_bins-1],
    # sum_{b >= x} sgn[b] - sum_{b=0}^{n_bins-1} sgn[b]*Q_ref[b]
    rev_cum_sgn = np.cumsum(sgn[::-1])[::-1]
    baseline_const = float(np.sum(sgn * Q_ref))
    psi_table = rev_cum_sgn - baseline_const

    for c in range(n_sf_chunks):
        keys_c = rng.split(rng.fold_in(key_sf_root, c), chunk_size)
        rna_c, score_c, of_c = sim_batch(keys_c)
        rna_np = np.asarray(rna_c, dtype=np.int64)
        score_np = np.asarray(score_c, dtype=np.float64)
        overflow_sf += float(np.mean(of_c))

        valid = (rna_np >= 0) & (rna_np < n_bins)
        p_in_c = np.mean(valid)
        psi = np.zeros(chunk_size, dtype=np.float64)
        psi[valid] = psi_table[rna_np[valid]]

        chunk_grads[c] = np.mean(psi[:, None] * score_np, axis=0) / p_in_c
        chunk_scores[c] = np.mean(score_np, axis=0)
    overflow_sf /= n_sf_chunks

    g_sf = np.mean(chunk_grads, axis=0)
    g_sf_se = np.std(chunk_grads, axis=0, ddof=1) / np.sqrt(n_sf_chunks)

    mean_score = np.mean(chunk_scores, axis=0)
    score_se = np.std(chunk_scores, axis=0, ddof=1) / np.sqrt(n_sf_chunks)
    score_z = np.abs(mean_score) / np.maximum(score_se, 1e-12)

    # Exact CME gradient cross-check (float64)
    theta_jnp = jnp.asarray(theta, dtype=jnp.float64)
    p_target_jnp = jnp.asarray(p_target, dtype=jnp.float64)
    P_target_jnp = jnp.cumsum(p_target_jnp)

    def _cme_loss(th):
        pmf = cme_pmf(th, k_off=k_off, T=T, n_max=max(150, n_bins + 40))
        q_cme = pmf[:n_bins]
        q_cme = q_cme / jnp.sum(q_cme)
        return jnp.sum(jnp.abs(P_target_jnp - jnp.cumsum(q_cme)))

    g_cme = np.asarray(jax.grad(_cme_loss)(theta_jnp), dtype=np.float64)
    rel_diff_cme = float(np.linalg.norm(g_sf - g_cme) / np.linalg.norm(g_cme))
    cos_cme = float(np.dot(g_sf, g_cme) / (np.linalg.norm(g_sf) * np.linalg.norm(g_cme)))

    return {
        "g_sf": g_sf,
        "g_sf_se": g_sf_se,
        "g_cme": g_cme,
        "rel_diff_cme": rel_diff_cme,
        "cos_cme": cos_cme,
        "mean_score": mean_score,
        "score_z": score_z,
        "overflow_q": overflow_q,
        "overflow_sf": overflow_sf,
        "k_q": actual_k_q,
        "k_sf": actual_k_sf,
    }


def summarize_point(
    point_name: str,
    stgs_results: dict[int, dict],
    ref_info: dict,
    configs: list[dict],
) -> pd.DataFrame:
    """Compute directional alignment, magnitude ratio, and dispersion metrics."""
    g_ref = ref_info["g_sf"]
    norm_ref = float(np.linalg.norm(g_ref))
    rows = []

    for cfg in configs:
        idx = cfg["idx"]
        n_diff = cfg["N"]
        m_base = cfg["M"]
        tau = cfg["tau"]
        draws = stgs_results[idx]["grads"]
        overflow = float(np.max(stgs_results[idx]["overflow"]))

        norms = np.linalg.norm(draws, axis=1)
        safe_norms = np.maximum(norms, 1e-12)
        cos_draws = (draws @ g_ref) / (safe_norms * norm_ref)

        mean_g = np.mean(draws, axis=0)
        norm_mean_g = float(np.linalg.norm(mean_g))
        cos_mean = float(np.dot(mean_g, g_ref) / (max(norm_mean_g, 1e-12) * norm_ref))

        mag_ratio_draws = norms / norm_ref
        shrink_factor = (n_diff + m_base) / float(n_diff)
        rescaled_mag_draws = shrink_factor * mag_ratio_draws

        # Relative gradient dispersion (CV = sqrt(sum_j var(g_j)) / ||mean(g)||)
        total_var = float(np.sum(np.var(draws, axis=0, ddof=1)))
        grad_rms_std = np.sqrt(total_var)
        grad_cv = grad_rms_std / max(norm_mean_g, 1e-12)

        rows.append(
            {
                "point": point_name,
                "cfg_idx": idx,
                "N": n_diff,
                "M": m_base,
                "tau": tau,
                "sweeps": ",".join(cfg["sweeps"]),
                "cos_med": float(np.median(cos_draws)),
                "cos_q25": float(np.percentile(cos_draws, 25)),
                "cos_q75": float(np.percentile(cos_draws, 75)),
                "cos_mean_draw": float(np.mean(cos_draws)),
                "cos_expected_grad": cos_mean,
                "mag_ratio_med": float(np.median(mag_ratio_draws)),
                "mag_ratio_q25": float(np.percentile(mag_ratio_draws, 25)),
                "mag_ratio_q75": float(np.percentile(mag_ratio_draws, 75)),
                "rescaled_mag_med": float(np.median(rescaled_mag_draws)),
                "rescaled_mag_q25": float(np.percentile(rescaled_mag_draws, 25)),
                "rescaled_mag_q75": float(np.percentile(rescaled_mag_draws, 75)),
                "grad_cv": float(grad_cv),
                "grad_snr": float(1.0 / max(grad_cv, 1e-12)),
                "grad_rms_std": float(grad_rms_std),
                "mean_grad_norm": norm_mean_g,
                "ref_grad_norm": norm_ref,
                "max_overflow": overflow,
                "wall_time_s": float(stgs_results[idx]["wall_time_s"]),
            }
        )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=int, default=DEFAULT_NET)
    parser.add_argument("--r-grad", type=int, default=64)
    parser.add_argument("--k-q", type=int, default=2_000_000)
    parser.add_argument("--k-sf", type=int, default=1_000_000)
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--points", type=str, default="init,near,close", help="Comma-separated points to evaluate.")
    parser.add_argument("--merge", action="store_true", help="Merge new points into existing grad_analysis.npz/csv.")
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse cached config draws and reference gradients from existing grad_analysis.npz/csv; only run missing configs/points.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configs = build_config_list()
    target = generate_target_data(args.net)
    p = target["params"]
    bins = target["bins"]
    hist = target["hist"]
    T = p["T_ss99"]

    theta_true = np.log([p["k_on"], p["k_tx"], p["k_mdeg"]])
    theta_init = theta_true + np.log(target["seed42_init_muls"])
    theta_near = theta_true + np.log([1.25, 0.80, 0.85])
    theta_close = theta_true + np.log([0.98, 0.97, 1.01])

    all_points = {
        "init": (theta_init, 0),
        "near": (theta_near, 1),
        "close": (theta_close, 2),
    }
    req_names = [s.strip() for s in args.points.split(",") if s.strip()]
    eval_points = {k: all_points[k] for k in req_names}

    prev_npz: dict[str, np.ndarray] = {}
    prev_cfg_pos: dict[tuple[int, int, float], int] = {}
    prev_wall_time: dict[tuple[str, int, int, float], float] = {}
    if (args.merge or args.reuse_existing) and (RESULTS_DIR / "grad_analysis.npz").exists():
        with np.load(RESULTS_DIR / "grad_analysis.npz") as prev:
            for k in prev.files:
                prev_npz[k] = np.array(prev[k])
        if args.reuse_existing:
            if int(prev_npz["net_idx"]) != args.net or int(prev_npz["r_grad"]) != args.r_grad:
                raise ValueError(
                    f"Existing grad_analysis.npz has net_idx={int(prev_npz['net_idx'])}, "
                    f"r_grad={int(prev_npz['r_grad'])}; expected net_idx={args.net}, r_grad={args.r_grad}"
                )
            prev_cfg_pos = {
                (int(n), int(m), float(t)): i
                for i, (n, m, t) in enumerate(zip(prev_npz["cfg_N"], prev_npz["cfg_M"], prev_npz["cfg_tau"]))
            }
            if (RESULTS_DIR / "grad_summary.csv").exists():
                prev_csv = pd.read_csv(RESULTS_DIR / "grad_summary.csv")
                for row in prev_csv.itertuples(index=False):
                    prev_wall_time[(str(row.point), int(row.N), int(row.M), float(row.tau))] = float(row.wall_time_s)

    # Phase 1: ST-GS draws in float32 (exact exp 02 precision)
    stgs_all = {}
    for pt_name, (theta_pt, pt_idx) in eval_points.items():
        pt_has_cache = (
            args.reuse_existing
            and f"{pt_name}_grads" in prev_npz
            and f"{pt_name}_theta" in prev_npz
            and np.allclose(prev_npz[f"{pt_name}_theta"], theta_pt, atol=1e-12, rtol=1e-9)
        )
        reused: dict[int, dict] = {}
        missing_cfgs: list[dict] = []
        if pt_has_cache:
            for cfg in configs:
                key = (int(cfg["N"]), int(cfg["M"]), float(cfg["tau"]))
                if key in prev_cfg_pos:
                    pos = prev_cfg_pos[key]
                    reused[cfg["idx"]] = {
                        "grads": np.array(prev_npz[f"{pt_name}_grads"][pos], dtype=np.float64),
                        "losses": np.array(prev_npz[f"{pt_name}_losses"][pos], dtype=np.float64),
                        "overflow": np.array(prev_npz[f"{pt_name}_overflow"][pos], dtype=np.float64),
                        "wall_time_s": prev_wall_time.get((pt_name, *key), float("nan")),
                    }
                else:
                    missing_cfgs.append(cfg)
        else:
            missing_cfgs = list(configs)

        if missing_cfgs:
            print(
                f"=== ST-GS gradient sweep at '{pt_name}' "
                f"(running {len(missing_cfgs)}/{len(configs)} configs, reusing {len(reused)}; "
                f"rates={np.round(np.exp(theta_pt), 4)}) ===",
                flush=True,
            )
            computed = evaluate_stgs_grads(
                theta=theta_pt,
                k_off=p["k_off"],
                p_target=hist,
                bins=bins,
                T=T,
                configs=missing_cfgs,
                r_grad=args.r_grad,
                max_steps=args.max_steps,
                seed_offset=10000 + 1000 * pt_idx,
            )
            reused.update(computed)
        else:
            print(f"=== ST-GS gradient sweep at '{pt_name}': reusing all {len(reused)} cached configs ===", flush=True)

        stgs_all[pt_name] = reused

    # Phase 2: Switch to float64 only if any reference gradient needs computing
    ref_keys = ("g_sf", "g_sf_se", "g_cme", "rel_diff_cme", "score_z")
    points_needing_ref = []
    for pt_name, (theta_pt, _) in eval_points.items():
        has_ref = (
            args.reuse_existing
            and f"{pt_name}_theta" in prev_npz
            and np.allclose(prev_npz[f"{pt_name}_theta"], theta_pt, atol=1e-12, rtol=1e-9)
            and all(f"{pt_name}_{rk}" in prev_npz for rk in ref_keys)
        )
        if not has_ref:
            points_needing_ref.append(pt_name)

    if points_needing_ref:
        jax.config.update("jax_enable_x64", True)
        jax.clear_caches()

    ref_all = {}
    summary_dfs = []
    npz_payload = dict(prev_npz) if args.merge else {}
    if args.merge and (RESULTS_DIR / "grad_summary.csv").exists():
        prev_df = pd.read_csv(RESULTS_DIR / "grad_summary.csv")
        prev_df = prev_df[~prev_df["point"].isin(req_names)]
        if len(prev_df):
            summary_dfs.append(prev_df)

    npz_payload.update(
        {
            "net_idx": np.int32(args.net),
            "r_grad": np.int32(args.r_grad),
            "cfg_N": np.array([c["N"] for c in configs], dtype=np.int32),
            "cfg_M": np.array([c["M"] for c in configs], dtype=np.int32),
            "cfg_tau": np.array([c["tau"] for c in configs], dtype=np.float64),
            "theta_true": theta_true,
        }
    )

    for pt_name, (theta_pt, pt_idx) in eval_points.items():
        if pt_name not in points_needing_ref:
            ref = {
                "g_sf": np.array(prev_npz[f"{pt_name}_g_sf"], dtype=np.float64),
                "g_sf_se": np.array(prev_npz[f"{pt_name}_g_sf_se"], dtype=np.float64),
                "g_cme": np.array(prev_npz[f"{pt_name}_g_cme"], dtype=np.float64),
                "rel_diff_cme": float(prev_npz[f"{pt_name}_rel_diff_cme"]),
                "score_z": np.array(prev_npz[f"{pt_name}_score_z"], dtype=np.float64),
            }
            print(
                f"\n=== Reusing cached reference gradient at '{pt_name}' ===\n"
                f"  g_sf  = {np.round(ref['g_sf'], 5)} +/- {np.round(ref['g_sf_se'], 5)}\n"
                f"  g_cme = {np.round(ref['g_cme'], 5)} | rel_diff={ref['rel_diff_cme']:.4f}",
                flush=True,
            )
        else:
            print(f"\n=== Unbiased score-function reference at '{pt_name}' ===", flush=True)
            ref = compute_score_function_grad(
                theta=theta_pt,
                k_off=p["k_off"],
                p_target=hist,
                bins=bins,
                T=T,
                k_q=args.k_q,
                k_sf=args.k_sf,
                chunk_size=args.chunk_size,
                max_steps=max(4000, args.max_steps),
                seed=5000 + pt_idx,
            )
            print(
                f"  g_sf  = {np.round(ref['g_sf'], 5)} +/- {np.round(ref['g_sf_se'], 5)}\n"
                f"  g_cme = {np.round(ref['g_cme'], 5)} | rel_diff={ref['rel_diff_cme']:.4f}, cos={ref['cos_cme']:.6f}\n"
                f"  mean_score_z = {np.round(ref['score_z'], 2)} | overflow_q={ref['overflow_q']:.6f}, overflow_sf={ref['overflow_sf']:.6f}",
                flush=True,
            )
        ref_all[pt_name] = ref

        df_pt = summarize_point(pt_name, stgs_all[pt_name], ref, configs)
        summary_dfs.append(df_pt)

        grads_stack = np.stack([stgs_all[pt_name][c["idx"]]["grads"] for c in configs], axis=0)
        losses_stack = np.stack([stgs_all[pt_name][c["idx"]]["losses"] for c in configs], axis=0)
        of_stack = np.stack([stgs_all[pt_name][c["idx"]]["overflow"] for c in configs], axis=0)

        npz_payload[f"{pt_name}_theta"] = theta_pt
        npz_payload[f"{pt_name}_grads"] = grads_stack
        npz_payload[f"{pt_name}_losses"] = losses_stack
        npz_payload[f"{pt_name}_overflow"] = of_stack
        npz_payload[f"{pt_name}_g_sf"] = ref["g_sf"]
        npz_payload[f"{pt_name}_g_sf_se"] = ref["g_sf_se"]
        npz_payload[f"{pt_name}_g_cme"] = ref["g_cme"]
        npz_payload[f"{pt_name}_rel_diff_cme"] = np.float64(ref["rel_diff_cme"])
        npz_payload[f"{pt_name}_score_z"] = ref["score_z"]

    df_summary = pd.concat(summary_dfs, ignore_index=True)
    df_summary.to_csv(RESULTS_DIR / "grad_summary.csv", index=False)
    np.savez(RESULTS_DIR / "grad_analysis.npz", **npz_payload)
    print(f"\nSaved {RESULTS_DIR / 'grad_analysis.npz'} and {RESULTS_DIR / 'grad_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
