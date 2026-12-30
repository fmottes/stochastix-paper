#!/usr/bin/env python3
"""Summarize results/net_*.npz + results/eval_*.npz: cost of gradient fitting vs ABC-SMC.

Writes results/summary.csv (per network), results/summary_table.csv (medians),
results/cost_vs_error.{png,pdf}, and results/summary_comparison.{png,pdf}.

Point estimates (from evaluate_estimates.py): the gradient estimate at epoch e is the mean of
(k_on, k_tx) over the last --avg-last-n epochs; the ABC estimate at generation g is the weighted
posterior mean. Both are re-simulated with the same 50k cells.

Two errors are reported for every estimate:
  - moment error (observable, the stopping criterion): max relative deviation of the predicted
    mean and variance of the RNA count from the targets, max(|m_hat/m - 1|, |v_hat/v - 1|);
  - parameter error (needs the ground truth): max(|k_on/k_on_true - 1|, |k_tx/k_tx_true - 1|).

The cost to reach a threshold is the cumulative number of simulated trajectories (or wall-clock
time) at the first epoch / generation from which the error stays below the threshold until the
end of the run (NaN if never reached). Costs count only the fit itself (evaluation excluded).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RES = HERE / "results"
THRESHOLDS = (0.10, 0.05)
C_GRAD, C_ABC = "#1f5fa8", "#c45a12"
SPINE_GRAY = "#444444"


def style_axes(ax, hide_top_right: bool = False) -> None:
    for side, sp in ax.spines.items():
        if hide_top_right and side in ("top", "right"):
            sp.set_visible(False)
        else:
            sp.set_edgecolor(SPINE_GRAY)
            sp.set_linewidth(0.75)
    ax.tick_params(which="both", color=SPINE_GRAY, width=0.75, direction="out")


def cost_to_reach(e, cost, thr):
    below = e <= thr
    if not below[-1]:
        return np.nan
    above = np.where(~below)[0]  # first index after the last index above the threshold
    i = 0 if len(above) == 0 else above[-1] + 1
    return float(cost[i])


def load(f):
    z = np.load(f)
    net = int(f.stem.split("_")[1])
    ev = np.load(RES / f"eval_{net:02d}.npz")
    r = {"net": net, "true": {k[5:]: float(z[k]) for k in z if k.startswith("true_")}}
    for m in ("grad", "abc"):
        r[m] = dict(
            sims=z[f"{m}_sims"], time=z[f"{m}_time"],
            moment_err=np.maximum(np.abs(10 ** ev[f"{m}_log10_err_mean"] - 1),
                                  np.abs(10 ** ev[f"{m}_log10_err_var"] - 1)),
            param_err=ev[f"{m}_param_err"],
        )
    r["abc"]["eps"], r["abc"]["accept"] = z["abc_eps"], z["abc_accept"]
    r["grad_overflow"], r["abc_overflow"] = float(z["grad_overflow"].max()), float(z["abc_overflow"].max())
    return r


def median_curve(curves, x_grid):
    """Median and IQR over networks of error vs cost, each curve interpolated (log-log) onto x_grid."""
    ys = []
    for x, y in curves:
        ok = x > 0
        yi = np.interp(np.log(x_grid), np.log(x[ok]), np.log(np.maximum(y[ok], 1e-6)), left=np.nan, right=np.nan)
        ys.append(np.exp(yi))
    ys = np.array(ys)
    return np.nanmedian(ys, 0), np.nanpercentile(ys, 25, 0), np.nanpercentile(ys, 75, 0), np.sum(~np.isnan(ys), 0)


def main():
    runs = [load(f) for f in sorted(RES.glob("net_*.npz"))]
    batched_path = RES / "batched_grad.npz"
    batched = np.load(batched_path) if batched_path.exists() else None
    if batched is not None:
        max_rel_diff = 0.0
        for r in runs:
            i = r["net"]
            z = np.load(RES / f"net_{i:02d}.npz")
            for k in ("k_on", "k_tx"):
                max_rel_diff = max(max_rel_diff, float(np.max(np.abs(batched[k][i] / z[f"grad_{k}"] - 1))))
            r["grad_batched"] = dict(
                sims=r["grad"]["sims"],
                time=batched["time_per_net"],
                moment_err=r["grad"]["moment_err"],
                param_err=r["grad"]["param_err"],
            )
        print(f"batched_grad.npz loaded: total {float(batched['time'][-1]):.2f}s for {int(batched['n_nets'])} networks "
              f"({float(batched['time_per_net'][-1]):.2f}s/net); max rel param diff vs single-net = {max_rel_diff:.2e}")

    methods = ("grad", "grad_batched", "abc") if batched is not None else ("grad", "abc")
    rows = []
    for r in runs:
        row = dict(net=r["net"], grad_overflow=r["grad_overflow"], abc_overflow=r["abc_overflow"],
                   abc_gens=len(r["abc"]["sims"]), abc_final_eps=float(r["abc"]["eps"][-1]))
        for m in methods:
            row[f"{m}_sims"] = int(r[m]["sims"][-1])
            row[f"{m}_time_s"] = float(r[m]["time"][-1])
            for kind in ("moment", "param"):
                row[f"{m}_final_{kind}_err"] = float(r[m][f"{kind}_err"][-1])
                for thr in THRESHOLDS:
                    tag = f"{kind}{int(thr * 100)}"
                    row[f"{m}_sims_to_{tag}"] = cost_to_reach(r[m][f"{kind}_err"], r[m]["sims"], thr)
                    row[f"{m}_time_to_{tag}"] = cost_to_reach(r[m][f"{kind}_err"], r[m]["time"], thr)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "summary.csv", index=False)

    summ = {"networks": len(df)}
    for m in methods:
        summ[f"{m}: median total trajectories"] = df[f"{m}_sims"].median()
        summ[f"{m}: median total time (s)"] = df[f"{m}_time_s"].median()
        summ[f"{m}: median final moment error"] = df[f"{m}_final_moment_err"].median()
        summ[f"{m}: median final parameter error"] = df[f"{m}_final_param_err"].median()
    for kind in ("moment", "param"):
        for thr in THRESHOLDS:
            tag = f"{kind}{int(thr * 100)}"
            for m in methods:
                summ[f"{m}: networks reaching {tag}"] = int(df[f"{m}_sims_to_{tag}"].notna().sum())
                summ[f"{m}: median trajectories to {tag}"] = df[f"{m}_sims_to_{tag}"].median()
                summ[f"{m}: median time (s) to {tag}"] = df[f"{m}_time_to_{tag}"].median()
            both = df[f"grad_sims_to_{tag}"].notna() & df[f"abc_sims_to_{tag}"].notna()
            summ[f"median ratio ABC/grad trajectories to {tag} ({int(both.sum())} networks where both reach)"] = (
                df.loc[both, f"abc_sims_to_{tag}"] / df.loc[both, f"grad_sims_to_{tag}"]).median()
            summ[f"median ratio ABC/grad time to {tag} ({int(both.sum())} networks where both reach)"] = (
                df.loc[both, f"abc_time_to_{tag}"] / df.loc[both, f"grad_time_to_{tag}"]).median()
            if batched is not None:
                summ[f"median ratio ABC/grad_batched time to {tag} ({int(both.sum())} networks where both reach)"] = (
                    df.loc[both, f"abc_time_to_{tag}"] / df.loc[both, f"grad_batched_time_to_{tag}"]).median()
    s = pd.Series(summ)
    s.to_csv(RES / "summary_table.csv", header=["value"])
    print(s.to_string())

    # ------------------------------------------------------------------ unified typography
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # ------------------------------------------------------------------ figure: error vs cost
    grad_time_key = "grad_batched" if batched is not None else "grad"
    n_batch = int(batched["n_nets"]) if batched is not None else 1
    time_label = f"Wall-clock time for {n_batch} networks (s)" if n_batch > 1 else "Wall-clock time per network (s)"
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.3), sharex="col", sharey="row")
    panels = (("time", time_label), ("sims", "Simulated trajectories per network"))
    panel_letters = (("a", "b"), ("c", "d"))
    panel_titles = (
        ("Mean & variance — wall-clock", "Mean & variance — trajectories"),
        (r"$k_{\mathrm{on}}$ & $k_{\mathrm{tx}}$ — wall-clock", r"$k_{\mathrm{on}}$ & $k_{\mathrm{tx}}$ — trajectories"),
    )
    for row_i, (kind, ylabel) in enumerate((("moment", "Moment error"), ("param", "Parameter error"))):
        for col_i, (xkey, xlabel) in enumerate(panels):
            ax = axes[row_i, col_i]
            gkey = grad_time_key if xkey == "time" else "grad"
            scale = n_batch if xkey == "time" else 1
            series = (
                (gkey, C_GRAD, "Gradient (ST-GS)"),
                ("abc", C_ABC, "ABC-SMC"),
            )
            for m, color, label in series:
                curves = [(r[m][xkey][1:] * scale, r[m][f"{kind}_err"][1:]) if m.startswith("grad")
                          else (r[m][xkey] * scale, r[m][f"{kind}_err"])
                          for r in runs]
                for x, y in curves:
                    ax.plot(x, y, color=color, lw=0.55, alpha=0.16)
                x_lo = min(x[x > 0].min() for x, _ in curves)
                x_hi = max(x.max() for x, _ in curves)
                x_grid = np.geomspace(x_lo, x_hi, 300)
                med, q1, q3, n = median_curve(curves, x_grid)
                ok = n >= len(curves) // 2  # show the median only where at least half the networks have data
                ax.fill_between(x_grid[ok], q1[ok], q3[ok], color=color, alpha=0.22, lw=0)
                ax.plot(x_grid[ok], med[ok], color=color, lw=2.0, label=label)
            for thr in THRESHOLDS:
                ax.axhline(thr, color="0.45", lw=0.75, ls="--")
                if col_i == 1:
                    ax.text(1.015, thr, f"{int(thr * 100)}%", color="0.35", fontsize=7.8, va="center", ha="left",
                            transform=ax.get_yaxis_transform(), clip_on=False)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(5e-3, 5)
            ax.grid(True, alpha=0.22, lw=0.5)
            style_axes(ax)
            ax.set_title(panel_titles[row_i][col_i], fontsize=9.0, pad=5, loc="center")
            ax.text(
                -0.02, 1.045, panel_letters[row_i][col_i],
                transform=ax.transAxes, fontsize=11.5, fontweight="bold", ha="left", va="bottom",
            )
            if row_i == 1:
                ax.set_xlabel(xlabel, labelpad=3)
            if col_i == 0:
                ax.set_ylabel(ylabel, labelpad=3)
    leg = axes[0, 0].legend(
        frameon=True, edgecolor=SPINE_GRAY, framealpha=0.94, fontsize=7.8, loc="upper right",
        borderpad=0.35, labelspacing=0.25,
    )
    leg.get_frame().set_linewidth(0.6)
    fig.subplots_adjust(left=0.095, right=0.945, bottom=0.10, top=0.92, wspace=0.09, hspace=0.26)
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"cost_vs_error.{ext}", dpi=240)
    plt.close(fig)

    # ------------------------------------------------------------------ figure: summary table comparison
    criteria = [
        ("moment10", "Moment\n≤ 10%"),
        ("moment5", "Moment\n≤ 5%"),
        ("param10", "Param\n≤ 10%"),
        ("param5", "Param\n≤ 5%"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.35))
    rng = np.random.default_rng(0)
    x_pos = np.arange(len(criteria), dtype=float)

    panel_specs = [
        (
            axes[0],
            "a",
            "time",
            grad_time_key,
            n_batch,
            time_label,
            "Wall-clock time to threshold",
        ),
        (
            axes[1],
            "b",
            "sims",
            "grad",
            1,
            "Simulated trajectories per network",
            "Simulated trajectories to threshold",
        ),
    ]

    for ax, letter, metric, gkey, scale, ylabel, title in panel_specs:
        spec = [
            (gkey, C_GRAD, "Gradient (ST-GS)", -0.16),
            ("abc", C_ABC, "ABC-SMC", 0.16),
        ]
        y_vals_all = []
        for idx_c, (tag, _) in enumerate(criteria):
            for m, color, label, dx in spec:
                vals = df[f"{m}_{metric}_to_{tag}"].dropna().to_numpy() * scale
                if len(vals) == 0:
                    continue
                y_vals_all.append(vals)
                xj = x_pos[idx_c] + dx + rng.uniform(-0.045, 0.045, size=len(vals))
                ax.scatter(xj, vals, color=color, s=14, alpha=0.35, edgecolors="none", zorder=3)
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                ax.plot([x_pos[idx_c] + dx, x_pos[idx_c] + dx], [q25, q75], color=color, lw=2.3, zorder=4)
                ax.scatter(
                    [x_pos[idx_c] + dx],
                    [med],
                    color=color,
                    s=46,
                    edgecolors="white",
                    linewidths=0.85,
                    zorder=5,
                    label=label if idx_c == 0 else None,
                )

            # Paired ratio annotation aligned across the top of the panel
            both = df[f"{gkey}_{metric}_to_{tag}"].notna() & df[f"abc_{metric}_to_{tag}"].notna()
            ratio = (df.loc[both, f"abc_{metric}_to_{tag}"] / df.loc[both, f"{gkey}_{metric}_to_{tag}"]).median()
            ax.text(
                x_pos[idx_c],
                0.955,
                f"{ratio:.0f}×",
                ha="center",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
                transform=ax.get_xaxis_transform(),
            )

        y_flat = np.concatenate(y_vals_all)
        ax.set_yscale("log")
        ax.set_ylim(y_flat.min() * 0.55, y_flat.max() * 3.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl for _, lbl in criteria], fontsize=8.3)
        ax.set_ylabel(ylabel, labelpad=3)
        ax.set_title(title, fontsize=9.2, pad=6, loc="center")
        ax.text(
            -0.02, 1.045, letter,
            transform=ax.transAxes, fontsize=11.5, fontweight="bold", ha="left", va="bottom",
        )
        ax.grid(True, axis="y", alpha=0.22, lw=0.5)
        style_axes(ax, hide_top_right=True)

    leg_s = axes[1].legend(
        frameon=True, edgecolor=SPINE_GRAY, framealpha=0.94, fontsize=7.8, loc="lower right",
        borderpad=0.35, labelspacing=0.25,
    )
    leg_s.get_frame().set_linewidth(0.6)

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.145, top=0.88, wspace=0.27)
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"summary_comparison.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
