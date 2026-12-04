# Hyperparameter Sensitivity on the Telegraph Histogram Fit

Companion to [`02 - Synthetic Histograms`](../02%20-%20Synthetic%20Histograms/README.md): explores the effect of the three main optimization hyperparameters — differentiable batch size $N$, stop-gradient baseline batch size $M$, and Straight-Through Gumbel-Softmax (ST-GS) temperature $\tau$ (`logits_scale`) — on a single telegraph network (Network 2 from [`data/telegraph_params_bioplausible_fix_koff.csv`](../data/telegraph_params_bioplausible_fix_koff.csv), featured as Parameter Set #2 in exp 02).

The study is split into two parts:
1. **Part A (`grad_analysis.py`) — Fixed-parameter gradient quality**: compares 64 draws of the ST-GS gradient estimator against an unbiased high-sampling score-function (REINFORCE) reference gradient (cross-checked against the exact Chemical Master Equation matrix-exponential gradient) at two fixed points (`init` and `near`), isolating directional bias, magnitude shrinkage, and gradient dispersion.
2. **Part B (`fit_sweep.py`, `evaluate_fits.py`) — End-to-end fit quality**: runs the full 100-epoch exp 02 histogram-matching optimization across 10 paired initializations per configuration and evaluates all resulting models with 50,000 common-random-number exact SSA trajectories.

## Setup (identical to Experiment 02)

- **Network**: 2-state telegraph model (`G_off ↔ G_on`, `G_on → G_on + RNA`, `RNA → ∅`) for Network 2 (`k_on = 0.06586`, `k_off = 5.0` fixed, `k_tx = 20.0`, `k_mdeg = 0.26262` $\text{min}^{-1}$, `T_ss99 = 17.53549` min).
- **Target**: 5,000-cell synthetic steady-state RNA histogram generated with exp 02's `PRNGKey(42)` sequence (`bins = 0..23`, `kde_triangular(..., density=True)`).
- **Loss**: Wasserstein-1 (CDF $L_1$) distance between target and simulated histograms from `N + M` trajectories (`M` detached via `jax.lax.stop_gradient`), with KL divergence tracked as auxiliary metric.
- **Optimizer**: Adam (`lr = 0.1`, `b1 = 0.8`, `b2 = 0.9`), 100 epochs, CRN block size 5, `DifferentiableDirect(logits_scale=tau)` in float32 with `save_trajectory=False, save_propensities=False, max_steps=3000, checkpoint=True` (0% step overflow across all runs).
- **Baseline configuration (exp 02 default)**: `N = 512`, `M = 4488` (`N + M = 5000`), `tau = 1.0`.

## Hyperparameter Sweeps (30 Unique Configurations)

1. **Temperature $\tau$** (`N = 512, M = 4488`): `0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0`
2. **Differentiable batch $N$** (`M = 4488, tau = 1.0`): `4, 8, 16, 32, 64, 128, 256, 512`
3. **Baseline batch $M$ at $N = 512$** (`tau = 1.0`): `0, 64, 256, 512, 1024, 2048, 4488, 9488`
4. **Baseline batch $M$ at $N = 32$** (`tau = 1.0`, memory-constrained regime): `0, 64, 256, 512, 1024, 2048, 4488, 9488`

## Usage

```bash
python grad_analysis.py                 # GPU: Part A gradient analysis -> results/grad_analysis.npz, grad_summary.csv
python fit_sweep.py --config-idx 0      # GPU: run one config (0..29) across 10 seeds -> results/fits/cfg_NN.npz
python fit_sweep.py --all               # GPU: run all 30 configs sequentially
python evaluate_fits.py                 # GPU: 50k-cell post-hoc evaluation -> results/eval_fits.npz, fit_summary*.csv
python summarize.py                     # CPU: generate plots & summary tables -> results/*.{png,pdf}
```

## Outputs

- `results/grad_analysis.npz`, `results/grad_summary.csv`: 64 ST-GS gradient draws per config at `init` and `near`, plus split-sample score-function (`K_q = 2M`, `K_sf = 1M`, matching exact CME gradients within 1.26% at `init` and 0.87% at `near`) and exact CME references.
- `results/fits/cfg_{00..29}.npz`: per-epoch rate, loss, KL, overflow, and wall-time histories across 10 paired seeds (`seed 0` matches exp 02 `replicate_seed42`).
- `results/eval_fits.npz`, `results/fit_summary.csv`, `results/fit_summary_seeds.csv`: 50,000-cell evaluated $W_1$, KL (floor-matched `dirichlet_alpha = 1.0`), and parameter errors for both final-epoch and last-10-epoch geometric-mean rates (50k finite-sample target floor: $W_1 = 0.01897$, $\text{KL} = 0.00319$).
- `results/grad_sensitivity.{png,pdf}`, `results/grad_sensitivity_near.{png,pdf}`: cosine alignment, raw and $(N+M)/N$-rescaled magnitude ratios, and gradient dispersion (CV).
- `results/fit_sensitivity.{png,pdf}`, `results/fit_sensitivity_avg10.{png,pdf}`: evaluated $W_1$, KL, and log10 parameter error across all sweeps.
- `results/training_curves.{png,pdf}`: median training $W_1$ trajectories across all four sweeps.

## Summary of Results (NVIDIA A100-SXM4-80GB)

### Key Takeaways

- **Temperature $\tau$**: Sharp temperatures ($\tau \le 0.05$) cause severe ST-GS gradient variance (`CV = 2.89` at `init` / `4.35` at `near` for $\tau = 0.01$ vs `0.16` / `0.18` at $\tau = 1.0$) and poor fits ($W_1 = 0.384$ at $\tau = 0.01$, `0.260` at $\tau = 0.05$). Across $\tau \in [0.25, 10.0]$, cosine alignment stays high ($0.86$–$0.88$ at `init`, $0.84$–$0.91$ at `near`) and Adam normalizes the mild magnitude attenuation at larger $\tau$, yielding flat, near-optimal fit quality ($W_1 \approx 0.044$–$0.054$, $\text{KL} \approx 0.0029$–$0.0031$).
- **Differentiable batch $N$** (with $M = 4488, \tau = 1$): Gradient dispersion scales cleanly as $N^{-1/2}$ (`0.81` at $N=4$ to `0.16` at $N=512$), directional alignment $\cos(\mathbb{E}[g], g_{\text{ref}}) \approx 0.86$ is independent of $N$, and raw gradient magnitude scales linearly as $N/(N+M)$ (rescaled magnitude $(N+M)/N \cdot \|g\|/\|g_{\text{ref}}\| \approx 0.43$–$0.51$ everywhere). With Adam and large $M$, fit quality reaches its plateau by $N \ge 32$ ($W_1 \approx 0.038$–$0.048$), while $N = 4, 8$ degrade ($W_1 = 0.158, 0.089$).
- **Stop-gradient baseline $M$**: Varying $M$ leaves directional alignment unchanged ($\cos \approx 0.86$) while scaling gradient magnitude strictly by $N/(N+M)$. When backpropagation memory restricts $N$ (e.g. $N = 32$), pooling $M$ forward-only trajectories drops evaluated $W_1$ by **8×** (`0.380` at $M=0$ to `0.048` at $M=9488$) and KL by **19×** (`0.0554` to `0.0029`), matching $N = 512$ accuracy at 16× lower gradient memory.

### Selected Metrics (Medians; Part A at `init`, Part B at final-epoch rates)

| Sweep | `N` | `M` | `tau` | `cos_med` | `rescaled_mag` | `grad_cv` | `eval_W1` | `eval_KL` | `mean |log10 err|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`*`) | 512 | 4488 | 1.00 | 0.860 | 0.448 | 0.157 | 0.0481 | 0.00293 | 0.117 |
| $\tau$ | 512 | 4488 | 0.01 | 0.774 | 0.480 | 2.889 | 0.3840 | 0.06716 | 0.402 |
| $\tau$ | 512 | 4488 | 0.05 | 0.861 | 0.422 | 0.486 | 0.2597 | 0.02639 | 0.288 |
| $\tau$ | 512 | 4488 | 0.10 | 0.876 | 0.363 | 0.301 | 0.0780 | 0.00396 | 0.102 |
| $\tau$ | 512 | 4488 | 5.00 | 0.882 | 0.211 | 0.134 | 0.0436 | 0.00307 | 0.116 |
| $\tau$ | 512 | 4488 | 10.00 | 0.882 | 0.117 | 0.095 | 0.0468 | 0.00297 | 0.111 |
| $N$ | 4 | 4488 | 1.00 | 0.867 | 0.427 | 0.809 | 0.1579 | 0.01087 | 0.154 |
| $N$ | 32 | 4488 | 1.00 | 0.859 | 0.478 | 0.637 | 0.0378 | 0.00328 | 0.131 |
| $M$ ($N=512$) | 512 | 0 | 1.00 | 0.860 | 0.422 | 0.184 | 0.0829 | 0.00409 | 0.172 |
| $M$ ($N=512$) | 512 | 9488 | 1.00 | 0.861 | 0.441 | 0.138 | 0.0411 | 0.00289 | 0.115 |
| $M$ ($N=32$) | 32 | 0 | 1.00 | 0.855 | 0.457 | 0.480 | 0.3803 | 0.05544 | 0.209 |
| $M$ ($N=32$) | 32 | 512 | 1.00 | 0.857 | 0.495 | 0.906 | 0.1227 | 0.00563 | 0.149 |
| $M$ ($N=32$) | 32 | 9488 | 1.00 | 0.854 | 0.485 | 0.634 | 0.0479 | 0.00292 | 0.137 |
