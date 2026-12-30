#!/usr/bin/env python3
"""Generate all publication-quality Figure 3 and Figs. S2-S6 PDFs for Experiment 02.

Combines the three replicate runs (`replicate_seed{42,9,137}`, stochastix 0.3.1) with the
analytical steady-state MLE fits from `../02b - MLE Comparison/results/mle_results_best.csv`
and exact target counts from `../02b - MLE Comparison/results/synthetic_counts.npz`.

Usage:
    python generate_figures.py                # GPU recommended: re-simulate init/opt 5k cells -> DATA-measurements.parquet + all PDFs
    python generate_figures.py --from-parquet # CPU (~4s): re-render all PDFs from existing DATA-measurements.parquet

Writes (into this directory):
    DATA-measurements.parquet
    telegraph-promoter-losses.pdf
    telegraph-promoter-mean-std.pdf
    telegraph-promoter-kon.pdf
    telegraph-promoter-ktx.pdf
    telegraph-promoter-ktx-fig3b.pdf
    telegraph-promoter-kmdeg.pdf
    telegraph-promoter-kon-kmdeg-losses.pdf
    telegraph-promoter-kon-ktx-losses.pdf
    telegraph-promoter-kmdeg-ktx-losses.pdf
    telegraph-promoter-hist-detail-set2.pdf
    telegraph-promoter-hist-detail-set12.pdf
    telegraph-promoter-hist-comparison-grid.pdf
    telegraph-promoter-hist-comparison-grid-nolog.pdf
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP02_DIR = HERE.parent
REPO_ROOT = EXP02_DIR.parent
EXP02B_RESULTS = REPO_ROOT / "02b - MLE Comparison" / "results"

SEEDS = [42, 9, 137]
N_SAMPLES = 5000
MAX_STEPS = 10000

OPT_RED = "#E34234"
MLE_TEAL = "#1B7F79"
SPINE_GRAY = "#444444"


def analytical_telegraph_pmf(n_max: int, k_on: float, k_off: float, k_tx: float, k_mdeg: float) -> np.ndarray:
    """Exact steady-state telegraph PMF P_ss(0..n_max) via Miller backward recurrence (float64)."""
    alpha = k_on / k_mdeg
    beta = k_off / k_mdeg
    lam = k_tx / k_mdeg
    n_rec = max(600, n_max + 200)
    r = np.zeros(n_rec, dtype=np.float64)
    r_next = 0.0
    for n in range(n_rec - 1, -1, -1):
        denom = (n + 1.0) * ((n + alpha + beta + lam) - (n + 2.0) * r_next)
        r_next = lam * (n + alpha) / denom
        r[n] = r_next
    log_p = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(r, 1e-300)))])
    log_p -= np.max(log_p)
    p = np.exp(log_p)
    p /= np.sum(p)
    return p[: n_max + 1]


def kde_triangular_eval(samples: np.ndarray, n_grid_points: int | None = None, min_max_vals=None):
    """Evaluate histogram density directly via stochastix.analysis.kde_triangular."""
    import jax.numpy as jnp
    from stochastix.analysis import kde_triangular

    bins, hist = kde_triangular(
        jnp.asarray(samples, dtype=jnp.float32),
        n_grid_points=n_grid_points,
        min_max_vals=min_max_vals,
        density=True,
    )
    return np.asarray(bins, dtype=np.float64), np.asarray(hist, dtype=np.float64)


def simulate_measurements(df_best: pd.DataFrame) -> pd.DataFrame:
    """Simulate 5,000-cell Init and Opt trajectories on GPU/CPU and pair with exact True counts."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import stochastix as stx
    from stochastix import Reaction, ReactionNetwork
    from stochastix.kinetics import MassAction

    print("Simulating 5,000-cell Init/Opt histograms on:", jax.devices())
    t0 = time.time()
    npz = np.load(EXP02B_RESULTS / "synthetic_counts.npz")

    def build_network(k_on, k_off, k_tx, k_mdeg):
        return ReactionNetwork(
            [
                Reaction("G_off -> G_on", MassAction(k=jnp.log(jnp.asarray(k_on, dtype=jnp.float32)), transform=jnp.exp)),
                Reaction("G_on -> G_off", MassAction(k=jnp.log(jnp.asarray(k_off, dtype=jnp.float32)), transform=jnp.exp)),
                Reaction("G_on -> G_on + RNA", MassAction(k=jnp.log(jnp.asarray(k_tx, dtype=jnp.float32)), transform=jnp.exp)),
                Reaction("RNA -> 0", MassAction(k=jnp.log(jnp.asarray(k_mdeg, dtype=jnp.float32)), transform=jnp.exp)),
            ]
        )

    @eqx.filter_jit
    def sim_5k(subkeys, network, x0, T):
        rna_idx = network.species.index("RNA")

        def _one(k):
            res = stx.stochsimsolve(
                k, network, x0, T=T, max_steps=MAX_STEPS, save_trajectory=False, save_propensities=False
            )
            return res.x[-1, rna_idx], res.time_overflow

        return eqx.filter_vmap(_one)(subkeys)

    key = jax.random.PRNGKey(0)
    records = []
    cols = [f"sample_{j}" for j in range(N_SAMPLES)]

    for i, row in df_best.iterrows():
        idx = int(row["idx"])
        seed = int(row["seed"])
        T = jnp.asarray(float(row["T_ss99"]), dtype=jnp.float32)

        true_meas = np.asarray(npz[f"seed_{seed}"][idx], dtype=np.float64)
        net_init = build_network(row["Init_k_on"], row["True_k_off"], row["Init_k_tx"], row["Init_k_mdeg"])
        net_opt = build_network(row["Stx_k_on"], row["True_k_off"], row["Stx_k_tx"], row["Stx_k_mdeg"])
        x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), net_init.species)

        key, sk = jax.random.split(key)
        subkeys = jnp.array(jax.random.split(sk, N_SAMPLES))
        init_meas, of_i = sim_5k(subkeys, net_init, x0, T)
        opt_meas, of_o = sim_5k(subkeys, net_opt, x0, T)
        if float(of_i.max()) > 0.0 or float(of_o.max()) > 0.0:
            raise RuntimeError(f"Network {idx} overflowed MAX_STEPS={MAX_STEPS}")

        for mtype, arr in (
            ("true", true_meas),
            ("init", np.asarray(init_meas, dtype=np.float64)),
            ("opt", np.asarray(opt_meas, dtype=np.float64)),
        ):
            rec = {"param_set": idx, "type": mtype}
            rec.update(zip(cols, arr.tolist()))
            records.append(rec)

    rna_meas_df = pd.DataFrame(records).set_index(["param_set", "type"])
    out_pq = HERE / "DATA-measurements.parquet"
    rna_meas_df.to_parquet(out_pq)
    print(f"Saved {out_pq} ({time.time() - t0:.2f}s)")
    return rna_meas_df


def _style_spines(ax, lw: float = 0.9) -> None:
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_GRAY)
        sp.set_linewidth(lw)
    ax.tick_params(which="both", color=SPINE_GRAY, width=lw, direction="out")


def _draw_aligned_r_box(ax, r_stx: float, r_mle: float, *, fontsize: float = 15.5) -> None:
    """Draw column-aligned ST-GS W1 / Analytic MLE correlation box straddling upper spine."""
    box_x0, box_y1 = 0.035, 1.045
    box_w, box_h = 0.77, 0.175
    rect = Rectangle(
        (box_x0, box_y1 - box_h),
        box_w,
        box_h,
        transform=ax.transAxes,
        facecolor="white",
        edgecolor=SPINE_GRAY,
        linewidth=0.9,
        alpha=0.98,
        clip_on=False,
        zorder=7,
    )
    ax.add_patch(rect)
    tx_l = box_x0 + 0.025
    tx_r = box_x0 + 0.465
    ty_1 = box_y1 - 0.070
    ty_2 = box_y1 - 0.145
    kw = dict(transform=ax.transAxes, ha="left", va="baseline", fontsize=fontsize, color="black", clip_on=False, zorder=8)
    ax.text(tx_l, ty_1, r"ST-GS $W_1$:", **kw)
    ax.text(tx_r, ty_1, f"r = {r_stx:.3f}", **kw)
    ax.text(tx_l, ty_2, "Analytic MLE:", **kw)
    ax.text(tx_r, ty_2, f"r = {r_mle:.3f}", **kw)


def load_best_losses() -> np.ndarray:
    all_losses = np.array([np.load(EXP02_DIR / f"replicate_seed{s}" / "LOSSES.npy") for s in SEEDS])
    flosses = all_losses[:, :, -4:].mean(axis=2)
    idx_best = np.argmin(flosses, axis=0)
    return all_losses[idx_best, np.arange(all_losses.shape[1])]


def render_all_pdfs(df: pd.DataFrame, opt_losses: np.ndarray, rna_meas_df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 24,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    log_loss = np.log10(df["Stx_final_loss10"].values)
    vmin, vmax = float(log_loss.min()), float(log_loss.max())

    # ------------------------------------------------------------------
    # 1. Fig. S2 (Left): Loss trajectories
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    ax.plot(opt_losses.mean(axis=0), color=OPT_RED, lw=2.2, label="Mean Loss")
    ax.plot(opt_losses.T, color=OPT_RED, alpha=0.2, lw=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    _style_spines(ax)
    plt.tight_layout()
    fig.savefig(HERE / "telegraph-promoter-losses.pdf", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Fig. S2 (Right): Mean & Std recovery
    # ------------------------------------------------------------------
    n_sets = len(df)
    true_means, true_stds, init_means, init_stds, opt_means, opt_stds = [], [], [], [], [], []
    for i in range(n_sets):
        ts = rna_meas_df.loc[(i, "true")].values
        ins = rna_meas_df.loc[(i, "init")].values
        os_ = rna_meas_df.loc[(i, "opt")].values
        true_means.append(np.mean(ts))
        true_stds.append(np.std(ts))
        init_means.append(np.mean(ins))
        init_stds.append(np.std(ins))
        opt_means.append(np.mean(os_))
        opt_stds.append(np.std(os_))
    true_means, true_stds = np.array(true_means), np.array(true_stds)
    init_means, init_stds = np.array(init_means), np.array(init_stds)
    opt_means, opt_stds = np.array(opt_means), np.array(opt_stds)

    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    ax.scatter(true_means, init_means, marker="s", color="gray", alpha=0.2, s=90)
    ax.scatter(true_stds, init_stds, marker="^", color="gray", alpha=0.2, s=90)
    ax.scatter(true_means, opt_means, marker="s", color="#3355cc", alpha=0.55, s=100, edgecolor="k", label="Mean")
    ax.scatter(true_stds, opt_stds, marker="^", color=OPT_RED, alpha=0.65, s=100, edgecolor="k", label="Std")
    all_ms = np.concatenate([true_means, true_stds, opt_means, opt_stds, init_means, init_stds])
    lims = (np.min(all_ms) / 3.0, np.max(all_ms) * 3.0)
    ax.plot(lims, lims, "k--", alpha=0.5)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("True")
    ax.set_ylabel("Estimated")
    ax.legend(fontsize=18, loc="upper left", frameon=True, edgecolor=SPINE_GRAY)
    _style_spines(ax)
    plt.tight_layout()
    fig.savefig(HERE / "telegraph-promoter-mean-std.pdf", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Fig. S3 (kon, ktx, kmdeg) + Fig. 3b (ktx without colorbar)
    # ------------------------------------------------------------------
    def plot_single_k(k: str, xl: str, yl: str, out_name: str, *, with_cbar: bool, with_legend: bool) -> None:
        t_v = df[f"True_{k}"].values
        i_v = df[f"Init_{k}"].values
        s_v = df[f"Stx_{k}"].values
        m_v = df[f"MLE_box_{k}"].values

        fig_w = 8.0 if with_cbar else 6.2
        fig, ax = plt.subplots(figsize=(fig_w, 5.6))

        if k == "k_tx":
            lims = (0.45, 220.0)
        else:
            all_k = np.concatenate([t_v, i_v, s_v, m_v])
            lims = (np.min(all_k) / 2.2, np.max(all_k) * 3.0)

        ax.plot(lims, lims, "k--", alpha=0.45, lw=1.4, zorder=0)
        ax.scatter(t_v, i_v, c="gray", s=80, alpha=0.18, edgecolors="none", zorder=1)
        ax.scatter(
            t_v,
            m_v,
            marker="D",
            facecolors="none",
            edgecolors=MLE_TEAL,
            linewidths=2.0,
            s=95,
            alpha=0.90,
            zorder=3,
        )
        sc = ax.scatter(
            t_v,
            s_v,
            c=log_loss,
            cmap="Reds",
            vmin=vmin,
            vmax=vmax,
            edgecolor="k",
            linewidths=1.1,
            s=95,
            zorder=4,
        )

        r_stx = float(np.corrcoef(t_v, s_v)[0, 1])
        r_mle = float(np.corrcoef(t_v, m_v)[0, 1])
        _draw_aligned_r_box(ax, r_stx, r_mle, fontsize=15.5)

        if with_legend:
            handles = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor="gray", alpha=0.35, markersize=9, label="Initial"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor=OPT_RED, markeredgecolor="k",
                       markeredgewidth=1.1, markersize=9.5, label=r"ST-GS $W_1$"),
                Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor=MLE_TEAL,
                       markeredgewidth=2.0, markersize=9, label="Analytic MLE"),
            ]
            ax.legend(
                handles=handles,
                loc="lower right",
                fontsize=14.5,
                frameon=True,
                edgecolor=SPINE_GRAY,
                framealpha=0.95,
                handletextpad=0.35,
                borderpad=0.35,
            )

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        _style_spines(ax)

        if with_cbar:
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label("Log10 Final Loss", fontsize=20)
            cbar.ax.tick_params(labelsize=19, color=SPINE_GRAY)
            cbar.outline.set_edgecolor(SPINE_GRAY)

        plt.tight_layout()
        fig.savefig(HERE / out_name, dpi=300, bbox_inches="tight")
        plt.close(fig)

    plot_single_k("k_on", r"True $k_{on}$", r"Est. $k_{on}$", "telegraph-promoter-kon.pdf", with_cbar=True, with_legend=True)
    plot_single_k("k_tx", r"True $k_{tx}$", r"Est. $k_{tx}$", "telegraph-promoter-ktx.pdf", with_cbar=True, with_legend=False)
    plot_single_k("k_tx", r"True $k_{tx}$", r"Est. $k_{tx}$", "telegraph-promoter-ktx-fig3b.pdf", with_cbar=False, with_legend=True)
    plot_single_k("k_mdeg", r"True $k_{mdeg}$", r"Est. $k_{mdeg}$", "telegraph-promoter-kmdeg.pdf", with_cbar=True, with_legend=False)

    # ------------------------------------------------------------------
    # 4. Fig. S4 & Fig. 3c: Pairwise Est./True ratio panels
    # ------------------------------------------------------------------
    ratio_specs = [
        ("k_on", "k_tx", r"Est. / True $k_{on}$", r"Est. / True $k_{tx}$", "telegraph-promoter-kon-ktx-losses.pdf"),
        ("k_on", "k_mdeg", r"Est. / True $k_{on}$", r"Est. / True $k_{mdeg}$", "telegraph-promoter-kon-kmdeg-losses.pdf"),
        ("k_mdeg", "k_tx", r"Est. / True $k_{mdeg}$", r"Est. / True $k_{tx}$", "telegraph-promoter-kmdeg-ktx-losses.pdf"),
    ]
    for kx, ky, xl, yl, fname in ratio_specs:
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        rx_i = df[f"Init_{kx}"].values / df[f"True_{kx}"].values
        ry_i = df[f"Init_{ky}"].values / df[f"True_{ky}"].values
        rx_s = df[f"Stx_{kx}"].values / df[f"True_{kx}"].values
        ry_s = df[f"Stx_{ky}"].values / df[f"True_{ky}"].values
        rx_m = df[f"MLE_box_{kx}"].values / df[f"True_{kx}"].values
        ry_m = df[f"MLE_box_{ky}"].values / df[f"True_{ky}"].values

        lims = (3.5e-2, 2.0e1)
        ax.scatter(rx_i, ry_i, c="gray", s=80, alpha=0.16, edgecolors="none", zorder=1)
        ax.scatter(
            rx_m,
            ry_m,
            marker="D",
            facecolors="none",
            edgecolors=MLE_TEAL,
            linewidths=2.0,
            s=95,
            alpha=0.90,
            zorder=3,
        )
        sc = ax.scatter(
            rx_s,
            ry_s,
            c=log_loss,
            cmap="Reds",
            vmin=vmin,
            vmax=vmax,
            edgecolor="k",
            linewidths=1.1,
            s=95,
            zorder=4,
        )

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        _style_spines(ax)

        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Log10 Final Loss", fontsize=20)
        cbar.ax.tick_params(labelsize=19, color=SPINE_GRAY)
        cbar.outline.set_edgecolor(SPINE_GRAY)

        plt.tight_layout()
        fig.savefig(HERE / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Precompute histograms + analytical MLE PMF for all 25 sets
    # ------------------------------------------------------------------
    hist_items = []
    for i in range(n_sets):
        row = df.iloc[i]
        ts = rna_meas_df.loc[(i, "true")].values
        ins = rna_meas_df.loc[(i, "init")].values
        os_ = rna_meas_df.loc[(i, "opt")].values
        bins, h_true = kde_triangular_eval(ts)
        _, h_init = kde_triangular_eval(ins, len(bins), (float(bins.min()), float(bins.max())))
        _, h_opt = kde_triangular_eval(os_, len(bins), (float(bins.min()), float(bins.max())))
        pmf_mle = analytical_telegraph_pmf(
            int(round(float(bins.max()))),
            float(row["MLE_box_k_on"]),
            float(row["True_k_off"]),
            float(row["MLE_box_k_tx"]),
            float(row["MLE_box_k_mdeg"]),
        )
        hist_items.append(
            dict(idx=i, bins=bins, h_true=h_true, h_init=h_init, h_opt=h_opt, pmf_mle=pmf_mle, T=float(row["T_ss99"]))
        )

    # ------------------------------------------------------------------
    # 6. Fig. 3d: Detail histograms (Parameter Set #2 and #12)
    # ------------------------------------------------------------------
    for idx, show_leg in ((2, True), (12, False)):
        d = hist_items[idx]
        bins = d["bins"]
        n_grid = np.arange(len(d["pmf_mle"]))
        y_floor = float(min(d["h_true"].min(), d["h_opt"].min())) * 0.65

        fig, ax = plt.subplots(figsize=(3.375 * 2.3, 2.5 * 2.3))
        ax.plot(
            bins, d["h_true"], "k:s", label="True",
            markersize=11, alpha=0.92, markeredgewidth=1.5, markerfacecolor="none", zorder=3,
        )
        ax.plot(
            bins, d["h_init"], ":o", c="gray", label="Initial",
            markersize=9.5, alpha=0.65, markeredgewidth=1.0, markerfacecolor="none", zorder=1,
        )
        ax.plot(
            bins, d["h_opt"], ":o", c=OPT_RED, label=r"ST-GS $W_1$",
            markersize=9.5, alpha=0.92, zorder=4,
        )
        mask_mle = d["pmf_mle"] >= y_floor
        ax.plot(
            n_grid[mask_mle], d["pmf_mle"][mask_mle], "-", c=MLE_TEAL, label="Analytic MLE",
            lw=2.6, alpha=0.92, zorder=2,
        )

        ax.set_xlabel("RNA molecules, $n$", labelpad=8)
        ax.set_ylabel("Probability, $P(n)$", labelpad=8)
        ax.set_title(f"Parameter Set #{idx}", fontsize=23, pad=10)
        ax.text(
            0.03, 0.05, f"T = {d['T']:.2f} min",
            transform=ax.transAxes, fontsize=19, va="bottom", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, boxstyle="round,pad=0.2"),
        )
        ax.set_yscale("log")
        ax.set_ylim(y_floor, 1.8)
        ax.grid(alpha=0.2)
        ax.tick_params(axis="both", which="major", labelsize=22)
        ax.tick_params(axis="both", which="minor", labelsize=8)
        _style_spines(ax)
        if show_leg:
            ax.legend(fontsize=16, loc="upper right", frameon=True, edgecolor=SPINE_GRAY)
        plt.tight_layout()
        fig.savefig(HERE / f"telegraph-promoter-hist-detail-set{idx}.pdf", dpi=300)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 7. Figs. S5 & S6: 5x5 histogram grids (log & linear)
    # ------------------------------------------------------------------
    for use_log, fname in (
        (True, "telegraph-promoter-hist-comparison-grid.pdf"),
        (False, "telegraph-promoter-hist-comparison-grid-nolog.pdf"),
    ):
        fig, axes = plt.subplots(5, 5, figsize=(25, 20))
        axes = axes.flatten()
        for i, d in enumerate(hist_items):
            ax = axes[i]
            n_grid = np.arange(len(d["pmf_mle"]))
            ax.plot(d["bins"], d["h_true"], "k", lw=2.0, label="True" if i == 0 else "")
            ax.plot(d["bins"], d["h_init"], ":", color="gray", lw=1.6, label="Initial" if i == 0 else "")
            ax.plot(d["bins"], d["h_opt"], color=OPT_RED, lw=2.0, label=r"ST-GS $W_1$" if i == 0 else "")
            if use_log:
                y_floor = float(min(d["h_true"].min(), d["h_opt"].min())) * 0.65
                mask = d["pmf_mle"] >= y_floor
                ax.plot(n_grid[mask], d["pmf_mle"][mask], "--", color=MLE_TEAL, lw=2.0, label="Analytic MLE" if i == 0 else "")
                ax.set_yscale("log")
                ax.set_ylim(y_floor, 1.8)
            else:
                ax.plot(n_grid, d["pmf_mle"], "--", color=MLE_TEAL, lw=2.0, label="Analytic MLE" if i == 0 else "")
            ax.set_xlabel("RNA", fontsize=18)
            ax.set_ylabel("Probability", fontsize=18)
            ax.set_title(f"Param Set {i}", fontsize=20)
            ax.grid(alpha=0.2)
            ax.legend(title=f"T = {d['T']:.2f} min", fontsize=14, title_fontsize=16)
            _style_spines(ax)
        plt.tight_layout()
        fig.savefig(HERE / fname, dpi=220)
        plt.close(fig)

    print(f"Generated all 13 publication PDFs in {HERE}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate exp 02 publication figures (stochastix 0.3.1 + Analytic MLE).")
    parser.add_argument("--from-parquet", action="store_true", help="Reuse existing DATA-measurements.parquet (CPU only).")
    args = parser.parse_args()

    if args.from_parquet:
        os.environ["JAX_PLATFORMS"] = "cpu"

    df = pd.read_csv(EXP02B_RESULTS / "mle_results_best.csv")
    opt_losses = load_best_losses()

    pq_path = HERE / "DATA-measurements.parquet"
    if args.from_parquet and pq_path.exists():
        rna_meas_df = pd.read_parquet(pq_path)
    else:
        rna_meas_df = simulate_measurements(df)

    render_all_pdfs(df, opt_losses, rna_meas_df)


if __name__ == "__main__":
    main()
