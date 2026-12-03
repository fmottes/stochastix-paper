# ABC Comparison - Cost of Differentiable Fitting vs ABC-SMC

The moment-matching problem of [`01 - Moment matching`](../01%20-%20Moment%20matching/) (25 telegraph networks, fit `k_on` and `k_tx` to the exact mean and variance of the mRNA count at steady state; `k_off` and `k_mdeg` fixed) is solved twice with the same simulator on the same GPU: with the exp 01 differentiable fit and with ABC-SMC. Both record, per epoch / generation, the cumulative number of simulated trajectories, the cumulative wall-clock time and the current point estimate, so that the cost to reach a given accuracy can be compared.

This is a comparison of **inference strategies, not of simulators**: both methods use `stochsimsolve` with `DifferentiableDirect` and the same fixed-length scan (`--max-steps 4000`, far above the number of events anywhere in the prior box; the fraction of capped trajectories is recorded and is 0 everywhere). ABC runs the simulator forward only, with `save_trajectory=False`.

## Methods

**Gradient** (`run_gradient` in `abc_vs_gradient.py`): the exp 01 fit, extended from 100 to 200 epochs with cosine learning-rate decay (`0.1 → 0.005`, `optax.cosine_decay_schedule(..., alpha=0.05)`) so the convergence plateau is smoothly reached without late-epoch Adam jitter. Adam (β = 0.8, 0.9), 200 epochs of 512 differentiable + 1000 stop-gradient trajectories (1512 per epoch), final state at `T` via `save_trajectory=False, save_propensities=False` (bit-for-bit identical in value and gradient to exp 01's forward-fill `interpolate(T, time_kernel_bw=0)`), loss = squared log10 errors of the mean and the variance, initialization drawn log-uniformly from `[0.2, 5] × true` with the exp 01 keys.

**Batched gradient** (`run_gradient_batched`, `--batched-grad`): the exact same 25 gradient fits vmapped simultaneously onto a single GPU (`jax.vmap` over networks, with `checkpoint=True` on the differentiable trajectories to keep VRAM bounded). Matches the single-network fits to machine precision (max relative difference `4.2e-14`), measuring the amortized per-network wall-clock cost when the GPU is saturated across networks (as in multi-gene inference).

**ABC-SMC** (`run_abc`): Beaumont et al. (2009) with the adaptive tolerance of Del Moral et al. (ε = median of the previous generation's distances). 500 particles; each particle is scored by simulating 1000 cells and taking the distance `sqrt(loss)` between their log10 mean / variance and the targets. Prior: log-uniform on the same box the gradient initialization is drawn from. Perturbation kernel: Gaussian with twice the weighted covariance of the previous population; proposals outside the prior are rejected; importance weights `w_i ∝ 1 / Σ_j w_j K(θ_i | θ_j)`. Stops after 15 generations or when the acceptance rate drops below 1%. The point estimate of a generation is the weighted posterior mean.

**Evaluation** (`evaluate_estimates.py`): every stored estimate of both methods is re-simulated post hoc with the same 50,000 cells (common random numbers within a network). The gradient estimate at epoch *e* is the mean of the rates over the last 10 epochs (the raw Adam iterate jitters by a few % per epoch at this learning rate; the averaged iterate is what one would report, as in exp 05b). Two errors are computed for every estimate:

- **moment error** (observable, the stopping criterion): `max(|m_hat/m − 1|, |v_hat/v − 1|)` of the predicted mean and variance relative to the targets;
- **parameter error** (needs the ground truth): `max(|k_on/k_on_true − 1|, |k_tx/k_tx_true − 1|)`.

The cost to reach a threshold (10%, 5%) is the number of trajectories (or wall-clock time, JIT compilation excluded) of the fit itself at the first epoch / generation from which the error stays below the threshold. Running ABC-SMC further than that (ε below the Monte-Carlo noise of the 1000-cell summary statistic) only increases its cost without improving the estimate, so the totals at the end of the runs are reported for completeness only.

## Usage

```bash
python abc_vs_gradient.py --net 0       # repeat for --net 0..24 (GPU): gradient fit + ABC-SMC -> results/net_NN.npz
python abc_vs_gradient.py --batched-grad # one GPU: fit all 25 networks simultaneously -> results/batched_grad.npz
python evaluate_estimates.py            # GPU: re-simulate every stored estimate with 50k cells -> results/eval_NN.npz
python summarize.py                     # CPU, seconds -> results/summary*.csv, results/cost_vs_error.{png,pdf}
```

`python abc_vs_gradient.py --net 3` runs a single network; `--abc-cells`, `--abc-particles`, `--abc-chunk`, `--abc-max-gens`, `--abc-min-accept` set the ABC-SMC configuration.

## Outputs

- `results/net_NN.npz`: per-epoch / per-generation histories of both methods (rates, cumulative trajectories and time, loss / ε / acceptance rate, overflow fraction), the final ABC population with weights, the network parameters and the run configuration.
- `results/batched_grad.npz`: all 25 gradient fits run simultaneously on 1 GPU (`time`, `time_per_net`, and per-network rate histories).
- `results/eval_NN.npz`: the evaluated estimates and their log10 moment errors and parameter errors.
- `results/summary.csv`: per network, the final errors and the cost (trajectories, seconds) to reach each threshold for all modes.
- `results/summary_table.csv`: medians over networks, and the median per-network ratio ABC / gradient of the cost to each threshold.
- `results/cost_vs_error.{png,pdf}`: error vs cumulative wall-clock time for 25 networks on 1 GPU and vs cumulative simulated trajectories per network, for both errors; individual networks in the background, median and interquartile range in front.
- `results/summary_comparison.{png,pdf}`: per-network distributions (median, IQR, individual points) and paired ABC / gradient speedup ratios for 25-network GPU wall-clock time and simulated trajectories per network across the 10% and 5% moment/parameter error thresholds.

## Summary of Results (NVIDIA A100-SXM4-80GB)

All 25 per-network runs, the batched gradient run, and the 50k-cell evaluation ran on homogeneous `NVIDIA A100-SXM4-80GB` GPUs (0% step overflow everywhere). Fitting all 25 networks simultaneously for 200 epochs takes **143.7 s total** (**5.75 s/network** amortized) and reaches a median final moment error of **1.47%** (vs **1.37%** for ABC-SMC at 580× more total trajectories).

| Criterion | Gradient (1 net / GPU) | Gradient (25 nets batched, amortized) | ABC-SMC | Ratio ABC / grad (trajectories) | Ratio ABC / grad (1-net time) | Ratio ABC / grad (batched time) |
|---|---:|---:|---:|---:|---:|---:|
| Moment error ≤ 10% | 60.5k sims / 21.1 s (25/25) | 60.5k sims / 1.15 s (25/25) | 11.0M sims / 35.9 s (25/25) | **156×** | **1.5×** | **27×** |
| Moment error ≤ 5% | 207k sims / 72.0 s (25/25) | 207k sims / 3.94 s (25/25) | 14.3M sims / 46.6 s (23/25) | **92×** | **0.9×** | **16×** |
| Param error ≤ 10% | 92.2k sims / 32.1 s (21/25) | 92.2k sims / 1.75 s (21/25) | 11.0M sims / 35.9 s (25/25) | **128×** | **1.2×** | **22×** |
| Param error ≤ 5% | 130k sims / 45.2 s (19/25) | 130k sims / 2.47 s (19/25) | 14.8M sims / 48.2 s (23/25) | **111×** | **1.0×** | **19×** |

Ratios are medians of per-network ratios over networks where both methods reach the threshold.

## Notes

- **GPU utilization:** The two methods do not saturate a GPU equally on a single network: the gradient fit launches only 1,512 trajectories per epoch (latency-bound on an A100 80GB), whereas ABC simulates 250,000 forward-only trajectories per call. Batching the 25 networks on one GPU (`--batched-grad`) saturates the GPU and increases gradient throughput by **18.3×** (5.75 s vs 105.0 s per network for 200 epochs).
- **Point estimate vs. posterior & dimensionality:** ABC-SMC produces a full 2D posterior whereas a single gradient run produces a point estimate (at 92–156× fewer trajectories). Furthermore, this 2D telegraph benchmark on a `[0.2, 5]×` box is a favorable regime for ABC-SMC; in higher-dimensional parameter spaces (e.g., exps 03–05b), likelihood-free sampling scales exponentially with parameter dimension while reverse-mode AD scales as O(1) per backward pass.
- **Gradient configuration:** Aside from extending to 200 epochs with cosine LR decay (`0.1 → 0.005`), the gradient hyperparameters (`batch_size`, `n_baseline`, `b1`, `b2`, initialization) are unchanged from exp 01 and were not tuned for this comparison.
