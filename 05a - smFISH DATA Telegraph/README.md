# smFISH DATA - Telegraph Model Fitting

Baseline companion to [`05 - smFISH DATA`](../05%20-%20smFISH%20DATA/README.md): the same Li & Neuert (2019) smFISH data are fit with the standard **telegraph (2-state promoter) model** instead of the 4-state promoter model. Data, time points, loss, optimizer, hyperparameters and outputs are identical to experiment 05; only the model differs.

## Model

```
S_off ↔ S_on         (k_on, k_off)
S_on  → S_on + RNA   (k_tx)
RNA   → ∅            (k_deg)
```

Rates are in 1/min and time is in minutes. All cells start in `S_off` with `RNA = 0`. All four rates are fitted: `k_on`, `k_off` and `k_tx` start at `e^-2 ≈ 0.135` /min, and `k_deg` starts at `--k-deg` (default 0.3 /min).

## Usage

```bash
python fit_telegraph_KL_tri.py \
    --k-deg 0.3 \
    --epochs 100 \
    --lr 0.05 \
    --batch-size 1024 \
    --n-baseline 4000 \
    --kde-kernel-bw 1.01
```

These are the defaults.

Results go to `results/`, with the same files as experiment 05 (`results.pkl`, `results.npz`, `final_rates.csv`, `config.json` and diagnostic plots).

## Method

As in experiment 05:
- **Data:** the `STL1_04M_nuclear` replicates are merged, and the time points 0, 2, 4, 6, 8, 10, 15 and 20 min (rising phase) are fit.
- **Loss:** the sum over time points of the KL divergence between the triangular-kernel-smoothed observed and simulated RNA histograms, using a stop-gradient baseline batch.
- **Gradients:** stochastix's adaptive time kernel. Training trajectories are simulated to `T_SIM_FACTOR × 20` min (1.5×) so that the kernel sees events on both sides of the last observation.
