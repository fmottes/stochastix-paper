# Three State Ring - Pareto Front Optimization

This experiment demonstrates inverse design of a 3-state ring reaction network to maximize cycle current under entropy production constraints. The results show how optimization approaches the theoretical Pareto front for symmetric reaction networks.

## Purpose

This experiment explores the trade-off between cycle current (J) and entropy production rate (σ) in a 3-state ring network. By optimizing reaction rates under different entropy constraints, we generate a Pareto front that can be compared to theoretical predictions for symmetric networks.

## Structure

```
03 - Three State Ring/
├── README.md                          # This file
├── single-3-states-loop.py            # Main optimization script for a single sigma value
├── submit-pareto-front.py             # Script to submit parallel optimization jobs
├── collect-pareto-results.py          # Script to collect and visualize results
├── publication_figures/               # Publication-ready figures
│   ├── generate_figures.py            # Script to generate df_pareto.csv and all 9 PDFs
│   ├── df_pareto.csv                  # Processed Pareto front data
│   └── *.pdf                          # Generated figures
└── pareto_results/                    # Optimization results
    ├── config.txt                     # Run configuration
    ├── pareto-front.pdf               # Quick-look Pareto front from collect script
    ├── pareto_summary.txt             # Summary statistics
    ├── pareto_results.pkl             # Collected results (pickle)
    ├── sigma_values.npy               # Array of sigma values tested
    └── sigma_*/                       # Results for each sigma value
        ├── optimization_results.pkl   # Full optimization history
        ├── optimization_results.npz   # Arrays for easy loading
        ├── rate-evolution.png         # Rate evolution during optimization
        ├── training-traces.png        # Loss and metrics over time
        └── theory-vs-optimization-trajectory.png  # Comparison with theory
```

## Usage

### Single Optimization Run

To optimize for a single entropy production target:

```bash
python single-3-states-loop.py \
    --sigma-target 0.1 \
    --lambda-sigma 100.0 \
    --lambda-k-tot 100.0 \
    --epochs 1000 \
    --lr 0.05 \
    --batch-size 32 \
    --T-sim 500.0
```

This will:
- Optimize reaction rates to maximize current J under entropy constraint σ
- Save results to `optimization_results.pkl` and `optimization_results.npz`
- Generate visualization plots

### Pareto Front Computation

To compute the full Pareto front across multiple sigma values:

1. **Submit parallel jobs** (if using SLURM):
   ```bash
   python submit-pareto-front.py \
       --sigma-min 0.01 \
       --sigma-max 2.5 \
       --n-points 10 \
       --log-scale-sigmas \
       --epochs 1000
   ```

2. **Collect results** after all jobs complete (averaging fitted rates over the last 100 epochs and re-simulating 500 trajectories per point):
   ```bash
   python collect-pareto-results.py \
       --output-dir pareto_results \
       --avg-last-n 100 \
       --n-resim 500 \
       --resim-seed 0
   ```

   This generates:
   - `pareto-front.pdf` - Pareto front plot
   - `pareto_summary.txt` - Detailed statistics
   - `pareto_results.pkl` - Collected results

### Generate Publication Figures

```bash
cd publication_figures
python generate_figures.py
```

## Outputs

### Optimization Results

Each `sigma_*/` directory contains:
- **optimization_results.pkl**: Full optimization history including:
  - Hyperparameters and initial conditions
  - Training history (loss, J, σ, rates over iterations)
  - Final metrics and uncertainty quantification
- **optimization_results.npz**: Same data in NumPy format for easy loading
- **rate-evolution.png**: Evolution of forward rates during optimization
- **training-traces.png**: Loss, current, and entropy production over iterations
- **theory-vs-optimization-trajectory.png**: Comparison with theoretical Pareto curve

### Publication Figures

The `publication_figures/` directory contains:
- **pareto-front-*.pdf**: Pareto front plots (linear, log-log, combined)
- **relative-errors.pdf**: Relative errors vs theory
- **absolute-errors.pdf**: Absolute errors vs theory
- **forward-rates.pdf**: Forward rate comparisons
- **backward-rates.pdf**: Backward rate comparisons
- **forward-backward-rates.pdf**, **forward-backward-rates-combined.pdf**: Stacked and single-axis rate plots
- **df_pareto.csv**: Processed data for further analysis

## Methodology

### 3-State Ring Network

The network consists of three states (S1, S2, S3) forming a cycle:
- Forward reactions: S1→S2, S2→S3, S3→S1
- Backward reactions: S2→S1, S3→S2, S1→S3

### Optimization Objective

Maximize cycle current J (estimated via the differentiable propensity integral along simulated trajectories) subject to:
1. **Entropy constraint**: σ ≈ σ_target (log-penalty)
2. **Rate constraint**: Sum of all rates ≈ K_tot (log-penalty)

Backward-rate gradients are averaged across the three reverse edges at each step (`k12- = k23- = k31-`), while forward rates are optimized independently.

Loss function:
```
L = -J + λ_σ * (log(σ) - log(σ_target))² + λ_K * (log(K_tot) - log(K_tot_target))²
```

### Theoretical Predictions

For a symmetric 3-state ring:
- **Current**: J(F) = (K_tot/9) * tanh(F/2)
- **Entropy**: σ(F) = J(F) * 3F
- **Forward rates**: k+ = K_tot / (3*(1 + exp(-F)))
- **Backward rates**: k- = K_tot / (3*(1 + exp(F)))

where F is the cycle affinity per edge (total affinity A = 3F).
