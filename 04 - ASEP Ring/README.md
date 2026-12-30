# ASEP Ring - Fundamental Diagram via Maximum Entropy Production

This experiment demonstrates inverse design of an Asymmetric Simple Exclusion Process (ASEP) on a periodic ring with site-dependent forward rates. The results show how maximizing entropy production at fixed average rate restores rate uniformity and reconstructs the parabolic fundamental diagram across densities.

## Purpose

Starting from disordered forward rates `k⁺_i` and a fixed backward rate `k⁻`, we optimize the rates to maximize entropy production `σ = J × A`. Sweeping over particle densities for two system sizes (L=10, L=30) reconstructs the fundamental diagram `J(ρ)`, which is compared against the mean-field prediction `J = k̄ ρ (1-ρ)`.

## Structure

```
04 - ASEP Ring/
├── README.md                       # This file
├── asep_ring.py                    # Main optimization script for a single (L, N)
├── submit_pareto_front.py          # Script to submit parallel optimization jobs
├── collect_pareto_results.py       # Script to collect and visualize results
├── publication_figures/            # Publication-ready figures
│   ├── generate_figures.py         # Script to generate df_pareto_combined.csv and all 7 PDFs
│   ├── df_pareto_combined.csv      # Combined L=10 and L=30 results
│   └── *.pdf                       # Generated figures
├── pareto_L10/                     # Optimization results for L=10
│   ├── config.txt                  # Run configuration
│   ├── fundamental_diagram_summary.txt
│   ├── collected_results.pkl       # Aggregated results
│   ├── df_fundamental_diagram.csv  # Tabular results
│   ├── N_values.npy, densities.npy
│   └── N_*/                        # Results for each particle count
│       └── optimization_results.npz
└── pareto_L30/                     # Same layout, for L=30
```

## Usage

### Single Optimization Run

To optimize for a single density `(L, N)`:

```bash
python asep_ring.py \
    --L 30 \
    --N 15 \
    --lambda-rate-sum 100 \
    --k-minus 0.01 \
    --disorder 0.5 \
    --epochs 100 \
    --lr 0.05 \
    --batch-size 16 \
    --T-sim 100.0
```
*(Use `--batch-size 8` for `L = 10` and `--batch-size 16` for `L = 30` to match the committed `pareto_L10` and `pareto_L30` runs.)*

This will:
- Optimize forward rates to maximize entropy production at fixed sum `Σk⁺ = L`
- Save results to `optimization_results.pkl` and `optimization_results.npz`
- Generate diagnostic plots

### Fundamental Diagram Computation

To sweep over densities and reconstruct the fundamental diagram:

1. **Submit parallel jobs** (if using SLURM):
   ```bash
   python submit_pareto_front.py \
       --L 30 \
       --N-min 3 --N-max 27 --n-points 9 \
       --epochs 100 \
       --batch-size 16 \
       --output-dir pareto_L30
   ```

2. **Collect results** after all jobs complete (reads `.pkl` or falls back to `.npz` directly):
   ```bash
   python collect_pareto_results.py --output-dir pareto_L30
   ```

   This generates:
   - `fundamental-diagram.pdf` - `J` vs `ρ` with theory overlay
   - `rate-profiles.pdf`, `rate-uniformity.pdf` - rate diagnostics
   - `fundamental_diagram_summary.txt` - Summary statistics
   - `collected_results.pkl`, `df_fundamental_diagram.csv` - Aggregated results

### Generate Publication Figures

```bash
cd publication_figures
python generate_figures.py
```

## Outputs

### Optimization Results

Each `N_*/` directory contains:
- **optimization_results.npz**: Full optimization history including hyperparameters, initial conditions (`rates_init_forward`), training history (loss, J, σ, rates over iterations), final metrics, and uncertainty quantification. A fresh single run of `asep_ring.py` also writes a pickled `optimization_results.pkl` mirror; the committed repo ships only the `.npz`, which `collect_pareto_results.py` reads directly.

### Publication Figures

The `publication_figures/` directory contains:
- **pareto-front-combined.pdf**: Fundamental diagram with L=10 and L=30 points
- **relative-errors.pdf**, **absolute-errors.pdf**: Errors vs theory
- **rate-uniformity.pdf**, **rate-cv-evolution.pdf**: Rate-uniformity diagnostics
- **rate-histogram-before-after.pdf**: Rate distributions before/after optimization
- **k-bar-values.pdf**: Average forward rate per density
- **df_pareto_combined.csv**: Combined L=10 / L=30 data for further analysis

## Methodology

### ASEP on a Ring

`L` sites with periodic boundary conditions, `N` particles, and explicit particle (`P_i`) and hole (`H_i`) species so exclusion is enforced by mass-action kinetics:
- Forward hop: `P_i + H_{i+1} → H_i + P_{i+1}` with rate `k⁺_i` (optimizable per site)
- Backward hop: `H_i + P_{i+1} → P_i + H_{i+1}` with rate `k⁻` (fixed, same for all sites)

### Optimization Objective

Maximize entropy production `σ = J × A` subject to:
1. **Rate sum constraint**: `Σk⁺_i ≈ L` (log-penalty), fixing `k̄⁺ = 1`

Loss function:
```
L = -σ + λ_k * (log(Σk⁺) - log(L))²
```

where `A = Σ log(k⁺_i) - L log(k⁻)` is the cycle affinity.

### Theoretical Prediction

For uniform rates `k⁺_i = k̄⁺` and `k⁻ ≪ k̄⁺`:
- **Current (mean-field)**: `J = k̄⁺ · ρ (1-ρ)` where `ρ = N/L`
- **Finite-size correction (L=10)**: `J = k̄⁺ · ρ (1-ρ) · L / (L-1)`
