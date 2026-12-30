# smFISH DATA — Multi-State Promoter Model Fitting ($N = 2\text{–}6$)

This experiment fits linear-chain promoter models of $N = 2$ (telegraph), $3$, $4$, $5$, and $6$ states to single-molecule FISH (smFISH) nuclear RNA count distributions from Li & Neuert (2019) (`STL1_04M_nuclear`, rising phase `0–20 min`) by differentiable histogram matching (KL divergence).

Every model is trained with the same unified protocol (`250` epochs, cosine learning-rate schedule `0.05 → 0.0005`, `10` optimization RNG seeds per $N$; `50` runs total) so that all panels of Figure 6 and the supplementary smFISH figures come from one consistent experiment.

## Models

```
S1 ↔ S2 ↔ ... ↔ SN        (k12, k21, ..., k_{N-1,N}, k_{N,N-1})
SN → SN + RNA             (k_tx)
RNA → ∅                   (k_deg)
```

Rates are in `1/min` and time is in minutes. All cells start in `S1` with `RNA = 0`. A model with $N$ states has $2N$ fitted parameters: $2(N-1)$ promoter switching rates, `k_tx`, and `k_deg` (`k_mdeg`). Switching rates and `k_tx` start at $e^{-2} \approx 0.135\,\text{min}^{-1}$; `k_deg` starts at `--k-deg` (default `0.3` $\text{min}^{-1}$).

*(Note: comparing $N = 2\text{–}6$ demonstrates fitting a family of stochastic models of increasing complexity with the same differentiable pipeline; it is not a formal held-out model selection with complexity penalties.)*

## Structure

```
05 - smFISH DATA/
├── README.md                          # This file
├── fit_nstate_promoter_KL_tri.py      # Fits an N-state promoter model for one (N, seed)
├── compare_models.py                  # Re-simulates averaged rates (10k cells) & compares N = 2..6
├── publication_figures/               # Publication-ready Figure 6 panels
│   ├── generate_figures.py            # Reproduces all Figure 6 PDFs (& optional N=4 diagnostics)
│   └── *.pdf                          # Generated vector PDFs
└── results/                           # All N = 2..6 (10 seeds each) outputs & summary tables
    ├── model_comparison.csv           # Per-N KL summary across seeds (median, IQR, median_seed)
    ├── model_comparison_seeds.csv     # Per-(N, seed) KL values
    ├── averaged_rates.csv             # Last-20-epoch geometric-mean rates for every run
    ├── model_comparison_*.{png,pdf}   # Cross-model comparison plots
    └── n{2..6}_states/seed_{0..9}/    # Per-run config.json, final_rates.csv, results.pkl
```

## Usage

### 1. Fitting Models (GPU recommended)

```bash
# Fit all N in 2..6 and seeds 0..9 (50 runs total)
python fit_nstate_promoter_KL_tri.py --n-states 4 --seed 0 --epochs 250 --lr-schedule cosine

# Evaluate log-space averaged rates (last 20 epochs, 10k cells) & compare across N = 2..6
python compare_models.py
```

### 2. Generating Publication Figures (CPU, ~3s)

```bash
cd publication_figures
python generate_figures.py
# Optional: also write the 7 median-seed N=4 diagnostic PNGs to a directory:
python generate_figures.py --diagnostics-dir /path/to/out
```

## Summary of Results (Median & IQR across 10 Seeds)

| Promoter states $N$ | Parameters | Median seed | KL median | KL IQR (`Q25–Q75`) |
|---:|---:|---:|---:|---:|
| `2` (telegraph) | 4 | 7 | `0.306` | `0.296–0.312` |
| `3` | 6 | 5 | `0.162` | `0.161–0.166` |
| `4` | 8 | 3 | `0.135` | `0.129–0.138` |
| `5` | 10 | 2 | `0.127` | `0.116–0.131` |
| `6` | 12 | 1 | `0.113` | `0.110–0.123` |

## Methodology

- **Data:** `../data/data_Li_Neuert_2019/STL1_04M_nuclear` (three replicates merged; rising phase `t = 0, 2, 4, 6, 8, 10, 15, 20 min`).
- **Loss:** Sum over time points of the KL divergence between triangular-kernel-smoothed observed and simulated RNA count histograms (`batch_size = 1024`, `n_baseline = 4000` stop-gradient trajectories, `--kde-kernel-bw 1.01`).
- **Gradients:** `stochastix` adaptive time kernel with trajectories simulated to `1.5 × 20 = 30 min`.
- **Evaluation:** For each `(N, seed)`, rates are averaged in log-space over the last 20 epochs and re-simulated with 10,000 cells; presentation histograms use exact `bw = 1.0` empirical PMFs.

## Reference

Li, G., & Neuert, G. (2019). Multiplex RNA single molecule FISH of inducible mRNAs in single yeast cells. *Scientific Data* 6(1), 94.
