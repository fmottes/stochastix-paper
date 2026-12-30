#!/usr/bin/env python3
"""Generate all publication-quality Figure 2 and Fig. S1 PDFs for Experiment 01 (Moment Matching).

Reads `../main_experiment/RESULTS.csv` and `../main_experiment/LOSSES.npy` (`stochastix 0.3.1`).

Usage:
    python generate_figures.py                # GPU recommended: simulates 5k True/Init/Opt cells -> DATA-measurements.parquet + all 6 PDFs
    python generate_figures.py --from-parquet # CPU (~2s): re-renders all 6 PDFs from existing DATA-measurements.parquet

Writes (into this directory):
    DATA-measurements.parquet
    telegraph-promoter-losses.pdf
    telegraph-promoter-mean-std.pdf
    telegraph-promoter-kon.pdf
    telegraph-promoter-ktx.pdf
    telegraph-promoter-kon-ktx-losses.pdf
    telegraph-promoter-kon-ktx-simtime.pdf
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP01_DIR = HERE.parent
REPO_ROOT = EXP01_DIR.parent
MAIN_DIR = EXP01_DIR / "main_experiment"

N_SAMPLES = 5000
MAX_STEPS = 10000

OPT_RED = "#E34234"
SPINE_GRAY = "#444444"


def _style_spines(ax, lw: float = 0.9) -> None:
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_GRAY)
        sp.set_linewidth(lw)
    ax.tick_params(which="both", color=SPINE_GRAY, width=lw, direction="out")


def simulate_measurements(df: pd.DataFrame) -> pd.DataFrame:
    """Simulate 5,000-cell True, Init, and Opt RNA counts for all 25 networks on GPU/CPU."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import stochastix as stx
    from stochastix import Reaction, ReactionNetwork
    from stochastix.kinetics import MassAction

    print("Simulating 5,000-cell True/Init/Opt counts on:", jax.devices())
    t0 = time.time()
    df_params = pd.read_csv(REPO_ROOT / "data" / "telegraph_params_bioplausible_fix_koff.csv")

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

    key = jax.random.PRNGKey(42)
    records = []
    cols = [f"sample_{j}" for j in range(N_SAMPLES)]

    for idx, row in df.iterrows():
        k_off = float(df_params.iloc[idx]["k_off_min^-1"])
        k_mdeg = float(row["True_k_mdeg"])
        T = jnp.asarray(float(row["T_simulation"]), dtype=jnp.float32)

        net_true = build_network(row["True_k_on"], k_off, row["True_k_tx"], k_mdeg)
        net_init = build_network(row["Init_k_on"], k_off, row["Init_k_tx"], k_mdeg)
        net_opt = build_network(row["Opt_k_on"], k_off, row["Opt_k_tx"], k_mdeg)
        x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), net_true.species)

        key, sk = jax.random.split(key)
        subkeys = jnp.array(jax.random.split(sk, N_SAMPLES))
        true_meas, of_t = sim_5k(subkeys, net_true, x0, T)
        init_meas, of_i = sim_5k(subkeys, net_init, x0, T)
        opt_meas, of_o = sim_5k(subkeys, net_opt, x0, T)
        if float(of_t.max()) > 0.0 or float(of_i.max()) > 0.0 or float(of_o.max()) > 0.0:
            raise RuntimeError(f"Network {idx} overflowed MAX_STEPS={MAX_STEPS}")

        for mtype, arr in (
            ("true", np.asarray(true_meas, dtype=np.float64)),
            ("init", np.asarray(init_meas, dtype=np.float64)),
            ("opt", np.asarray(opt_meas, dtype=np.float64)),
        ):
            rec = {"param_set": int(idx), "type": mtype}
            rec.update(zip(cols, arr.tolist()))
            records.append(rec)

    rna_meas_df = pd.DataFrame(records).set_index(["param_set", "type"])
    out_pq = HERE / "DATA-measurements.parquet"
    rna_meas_df.to_parquet(out_pq)
    print(f"Saved {out_pq} ({time.time() - t0:.2f}s)")
    return rna_meas_df


def render_all_pdfs(df: pd.DataFrame, opt_losses: np.ndarray, rna_meas_df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 24,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    log_loss = np.log10(opt_losses[:, -10:].mean(axis=1))
    vmin, vmax = float(log_loss.min()), float(log_loss.max())

    # 1. Fig. S1 (Left): Loss trajectories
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

    # 2. Fig. 2b: Mean & Std recovery (5k-cell evaluated)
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

    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    lims_ms = (5e-2, 3e1)
    ax.plot(lims_ms, lims_ms, "k--", alpha=0.5)
    ax.scatter(true_means, init_means, marker="s", color="gray", alpha=0.2, s=90)
    ax.scatter(true_stds, init_stds, marker="^", color="gray", alpha=0.2, s=90)
    ax.scatter(true_means, opt_means, marker="s", color="#3b5bdb", alpha=0.55, s=100, edgecolor="k", label="Mean")
    ax.scatter(true_stds, opt_stds, marker="^", color=OPT_RED, alpha=0.65, s=100, edgecolor="k", label="Std")
    ax.set_xlim(lims_ms)
    ax.set_ylim(lims_ms)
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

    # 3. Fig. 2c: Individual k_on and k_tx recovery
    for k, xl, yl, fname in (
        ("k_on", r"True $k_{on}$", r"Est. $k_{on}$", "telegraph-promoter-kon.pdf"),
        ("k_tx", r"True $k_{tx}$", r"Est. $k_{tx}$", "telegraph-promoter-ktx.pdf"),
    ):
        tv = df[f"True_{k}"].values
        iv = df[f"Init_{k}"].values
        ov = df[f"Opt_{k}"].values
        all_v = np.concatenate([tv, iv, ov])
        lims = (np.min(all_v) / 2.0, np.max(all_v) * 2.0)

        fig, ax = plt.subplots(figsize=(8.0, 5.5))
        ax.plot(lims, lims, "k--", alpha=0.5, zorder=0)
        ax.scatter(tv, iv, c="gray", s=95, alpha=0.2, edgecolors="none", zorder=1)
        sc = ax.scatter(tv, ov, c=log_loss, cmap="Reds", vmin=vmin, vmax=vmax, edgecolor="k", s=135, zorder=3)
        r_val = float(np.corrcoef(tv, ov)[0, 1])
        ax.text(
            0.04, 1.02, f"Pearson: {r_val:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=19,
            bbox=dict(facecolor="white", edgecolor=SPINE_GRAY, alpha=0.95),
            clip_on=False, zorder=6,
        )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        _style_spines(ax)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Log10 Final Loss", fontsize=20)
        cbar.ax.tick_params(labelsize=19, color=SPINE_GRAY)
        cbar.outline.set_edgecolor(SPINE_GRAY)
        plt.tight_layout()
        fig.savefig(HERE / fname, dpi=300)
        plt.close(fig)

    # 4. Fig. S1 (Center & Right): Est./True k_on vs k_tx colored by Loss and Simulated Time
    rx_o = df["Opt_k_on"].values / df["True_k_on"].values
    ry_o = df["Opt_k_tx"].values / df["True_k_tx"].values
    rx_i = df["Init_k_on"].values / df["True_k_on"].values
    ry_i = df["Init_k_tx"].values / df["True_k_tx"].values

    for cvals, cmap, clabel, fname in (
        (log_loss, "Reds", "Log10 Final Loss", "telegraph-promoter-kon-ktx-losses.pdf"),
        (df["T_simulation"].values, "Blues", "Simulated Time [min]", "telegraph-promoter-kon-ktx-simtime.pdf"),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 4.75))
        ax.scatter(rx_i, ry_i, c="gray", s=90, alpha=0.16, edgecolors="none", zorder=1)
        sc = ax.scatter(rx_o, ry_o, c=cvals, cmap=cmap, edgecolor="k", s=100, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-1, 1e1)
        ax.set_ylim(1e-1, 1e1)
        ax.set_xticks([1e-1, 1e0, 1e1])
        ax.set_yticks([1e-1, 1e0, 1e1])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        ax.set_xlabel(r"Est. / True $k_{on}$")
        ax.set_ylabel(r"Est. / True $k_{tx}$")
        _style_spines(ax)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.solids.set_clip_path(cbar.ax.patch)
        cbar.set_label(clabel, fontsize=20)
        cbar.ax.tick_params(labelsize=19, color=SPINE_GRAY)
        cbar.outline.set_edgecolor(SPINE_GRAY)
        plt.tight_layout()
        fig.savefig(HERE / fname, dpi=300)
        plt.close(fig)

    print(f"Generated all 6 publication PDFs in {HERE}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate exp 01 publication figures (stochastix 0.3.1).")
    parser.add_argument("--from-parquet", action="store_true", help="Reuse existing DATA-measurements.parquet (CPU only).")
    args = parser.parse_args()

    if args.from_parquet:
        os.environ["JAX_PLATFORMS"] = "cpu"

    df = pd.read_csv(MAIN_DIR / "RESULTS.csv")
    opt_losses = np.load(MAIN_DIR / "LOSSES.npy")

    pq_path = HERE / "DATA-measurements.parquet"
    if args.from_parquet and pq_path.exists():
        rna_meas_df = pd.read_parquet(pq_path)
    else:
        rna_meas_df = simulate_measurements(df)

    render_all_pdfs(df, opt_losses, rna_meas_df)


if __name__ == "__main__":
    main()
