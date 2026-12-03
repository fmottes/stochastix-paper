# smFISH DATA - 4-State Promoter Model Fitting

This experiment fits a 4-state promoter model to single-molecule FISH (smFISH) data from Li & Neuert (2019). The rising phase (0-25 min) of the STL1 response to osmotic stress is fit at constant rates using differentiable stochastic simulation with histogram matching.

## Purpose

Real smFISH measurements provide noisy, finite-sample distributions of nuclear RNA counts across a population of cells at several time points. This experiment fits the 4-state promoter model `S1 ↔ S2 ↔ S3 ↔ S4 → S4 + RNA`, `RNA → ∅` to the observed distributions by minimizing KL divergence between simulated and measured RNA count histograms.

## Structure

```
05 - smFISH DATA/
├── README.md                       # This file
├── fit_4state_promoter_KL_tri.py   # Main fitting script
├── publication_figures/            # Publication-ready figures
│   ├── generate_figures.ipynb      # Notebook to generate all figures
│   └── *.pdf                       # Generated figures
└── results/                        # Fitting results
    ├── config.json                 # Run configuration
    ├── final_rates.csv             # Fitted rates (1/min)
    ├── results.pkl                 # Full results (history, distributions, target data)
    └── *.png                       # Diagnostic plots
```

The smFISH data lives in the shared `../data/data_Li_Neuert_2019/` directory at the repository root. Two subfolders are provided (`STL1_02M_nuclear` and `STL1_04M_nuclear`); the current script fits only `STL1_04M_nuclear`.

## Usage

### Fitting the Model

To fit the 4-state promoter model with default hyperparameters:

```bash
python fit_4state_promoter_KL_tri.py \
    --k-deg 0.3 \
    --epochs 100 \
    --lr 0.05 \
    --batch-size 1024 \
    --n-baseline 4000 \
    --kde-kernel-bw 1.01
```

This will:
- Load the three STL1_04M_nuclear replicates and merge them
- Fit time points 0, 2, 4, 6, 8, 10, 15, 20 min (rising phase)
- Optimize all 8 log-rates (including `k_deg`, initialized at `--k-deg`) by KL-divergence histogram matching
- Save full results (`results.pkl`, `results.npz`, `final_rates.csv`, `config.json`)
- Generate diagnostic plots (`training_losses.png`, `fitted_distributions*.png`, `fitted_vs_replicates*.png`, `parameter_convergence*.png`)

### Generate Publication Figures

Open and run the notebook:

```bash
jupyter notebook publication_figures/generate_figures.ipynb
```

## Outputs

### Fitting Results

The `results/` directory contains:
- **results.pkl**: Full optimization history (loss, KL, CDF L1, rate evolution), final rates, simulated fitted/initial distributions, and target data (full and filtered) for plot reconstruction. A fresh run of `fit_4state_promoter_KL_tri.py` also writes a `results.npz` mirror of most arrays; the committed repo ships only the pickle.
- **final_rates.csv**: Fitted forward rates in 1/min
- **config.json**: Configuration of the run
- **training_losses.png**: KL and CDF L1 loss curves
- **fitted_distributions.png / fitted_distributions_linear.png**: Observed vs fitted RNA distributions at each time point
- **fitted_vs_replicates.png / fitted_vs_replicates_linear.png**: Fitted distribution against each of the three replicates
- **parameter_convergence.png / parameter_convergence_linear.png**: Rate trajectories during training

### Publication Figures

The `publication_figures/` directory contains:
- **fig_distributions.pdf**: Observed vs fitted RNA distributions across time points
- **fig_loss.pdf**: Training loss curve
- **fig_params.pdf**: Parameter convergence

## Methodology

### 4-State Promoter Model

The model has 4 promoter states plus a single RNA species:
- `S1 ↔ S2` with rates `k12`, `k21`
- `S2 ↔ S3` with rates `k23`, `k32`
- `S3 ↔ S4` with rates `k34`, `k43`
- `S4 → S4 + RNA` with rate `k_tx`
- `RNA → ∅` with rate `k_deg` (fitted; `--k-deg` sets its initial value)

Rates have units of 1/min; time is in minutes. All cells start in `S1` with `RNA = 0`.

### Loss Function

For each observed time point `t`, an empirical RNA-count PDF is built by triangular-kernel smoothing of the cell counts; the same smoothing is applied to a batch of simulated trajectories on a matched grid. The loss is the sum of KL divergences across time points:

```
L = Σ_t Σ_x p_t(x) log( p_t(x) / q_t(x) )
```

where `p_t` is the observed (smoothed) distribution and `q_t` is the model's distribution at time `t`. To reduce variance from the small differentiable batch, a larger `stop_gradient` baseline of trajectories is concatenated with the differentiable batch when forming `q_t`.

### Data

Li & Neuert (2019) STL1_04M_nuclear: nuclear STL1 RNA counts across three replicates (Exp2 rep1-3) at 16 time points (0-55 min). Only the rising phase (0-25 min) is fit. The right tail of each empirical distribution can optionally be truncated below a probability threshold (`--filter-min-count`) to limit fitting noise from sparsely populated bins; full distributions are retained for plotting.

## Reference

Li, G., & Neuert, G. (2019). Multiplex RNA single molecule FISH of inducible mRNAs in single yeast cells. *Scientific Data* 6(1), 94.
