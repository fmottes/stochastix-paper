# smFISH DATA - Number of Promoter States

Companion to [`05 - smFISH DATA`](../05%20-%20smFISH%20DATA/README.md) (4-state promoter) and [`05a - smFISH DATA Telegraph`](../05a%20-%20smFISH%20DATA%20Telegraph/README.md) (2-state promoter). The same Li & Neuert (2019) smFISH data are fit with linear-chain promoter models of N = 2, 3, 4, 5 and 6 states, and the fit quality (KL divergence) is compared across N.

This is a demonstration of fitting a family of models of increasing complexity with the same differentiable pipeline. It is **not** a rigorous model selection: there is no held-out data and no complexity penalty, so the KL is expected to decrease (or plateau) with N.

## Models

```
S1 ↔ S2 ↔ ... ↔ SN        (k12, k21, k23, k32, ..., k_{N-1,N}, k_{N,N-1})
SN → SN + RNA             (k_tx)
RNA → ∅                   (k_deg)
```

Rates are in 1/min and time is in minutes. All cells start in `S1` with `RNA = 0`. A model with N states has 2N fitted parameters: 2(N−1) switching rates, `k_tx` and `k_deg`. The switching rates and `k_tx` start at `e^-2 ≈ 0.135` /min, and `k_deg` starts at `--k-deg` (default 0.3 /min).

N = 2 is the telegraph model of experiment 05a and N = 4 is the 4-state model of experiment 05, with the same reaction order and fixed initialization. Here every model is trained for 250 epochs with a cosine learning-rate schedule (`--lr-schedule cosine`, decaying from 0.05 to 1% of its initial value) across 10 optimization RNG seeds (`--seed 0..9`), and fit quality is summarized across seeds by median and interquartile range (IQR). Running with `--seed 0 --lr-schedule constant --epochs 100` reproduces the training losses of experiments 05a (N = 2) and 05 (N = 4).

## Usage

```bash
python fit_nstate_promoter_KL_tri.py --n-states 4 --seed 0 --epochs 250  # one run -> results/n4_states/seed_0/
python compare_models.py                                                 # comparison across all N & seeds -> results/ (GPU)
```

Most defaults match experiment 05 (including `--epochs 100` and `--lr 0.05`), except `--lr-schedule` defaults to `cosine`. The results here run `--epochs 250 --lr-schedule cosine` for each `N` in 2..6 and `--seed` in 0..9 (50 runs total), followed by `compare_models.py` (GPU recommended).

## Outputs

- `results/n{N}_states/seed_{s}/`: per-run outputs (`results.pkl`, `final_rates.csv`, `config.json`; a fresh run also writes a `results.npz` mirror and per-seed diagnostic PNGs, which are omitted from the committed repo to keep it lightweight).
- `results/averaged_rates.csv`: the log-space averaged rates (geometric mean over the last 20 epochs) of every `(N, seed)` run, with `is_median` and `is_best` flags and the final-epoch rates for reference.
- `results/model_comparison.csv`: per model, the KL summary across seeds (median, IQR, min, max, median/best seed index) and the median seed's per-time-point KL.
- `results/model_comparison_seeds.csv`: per `(N, seed)` KL summary across all 10 seeds per model.
- `results/model_comparison_kl.{png,pdf}`: KL divergence vs number of promoter states (median and IQR across 10 seeds).
- `results/model_comparison_kl_per_time.png`: median-seed KL per time point for each model.
- `results/model_comparison_losses.png`: median-seed training KL curves for all models, with the last-20-epoch averaging window shaded.
- `results/model_comparison_distributions.{png,pdf}` and `results/model_comparison_distributions_linear.{png,pdf}`: median-seed fitted RNA distributions of all models against the data at each time point (log and linear y-axes, exact empirical PMFs).

For each `(N, seed)` run, the **fitted KL** is computed by re-simulating 10,000 cells at the log-space averaged rates over the last 20 epochs (`--avg-last-n 20`), using the same KDE grid and training bandwidth (`--kde-kernel-bw`, default 1.01) as the loss, with `dirichlet_alpha` scaled by `N_sim / n_cells` to match the empty-bin prior weight of the observed PDFs. All presentation distribution plots (comparison and per-run) use exact `bw = 1.0` for both observed and simulated histograms; the companion comparison plots show each model's median seed at its averaged rates, while the per-run plots in `results/n{N}_states/seed_{s}/` show final-epoch rates.

## Method

As in experiment 05:
- **Data:** the `STL1_04M_nuclear` replicates are merged, and the time points 0, 2, 4, 6, 8, 10, 15 and 20 min (rising phase) are fit.
- **Loss:** the sum over time points of the KL divergence between the triangular-kernel-smoothed observed and simulated RNA histograms, using a stop-gradient baseline batch.
- **Gradients:** stochastix's adaptive time kernel. Training trajectories are simulated to `T_SIM_FACTOR × 20` min (1.5×) so that the kernel sees events on both sides of the last observation.
