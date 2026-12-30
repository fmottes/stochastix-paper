# Synthetic Histogram Matching for Telegraph Promoter Model

This folder contains code to fit a two-state promoter model using histogram matching with differentiable stochastic simulation (`ST-GS W1`, 1-Wasserstein CDF loss). Unlike moment matching (`01 - Moment matching/`), this approach optimizes three rates (`k_on`, `k_tx`, `k_mdeg`, with `k_off = 5.0 min^-1` fixed) to match the full steady-state RNA copy-number distribution.

## Structure

- **`replicate_seed42/`**, **`replicate_seed9/`**, **`replicate_seed137/`**: Three replicate runs with different random seeds (`stochastix 0.3.1`, forward-fill gradients)
  - `train.py`: Main training script that fits the model using 1-Wasserstein histogram matching
  - `RESULTS.csv`: Fitted parameters for all 25 test cases
  - `LOSSES.npy`: Training Wasserstein-1 loss history `(25, 100)`
  - `AUX_LOSSES.npy`: Auxiliary KL divergence history `(25, 100)`
  - PDF files: Per-replicate diagnostic figures written by `train.py`

- **`publication_figures/`**: Final publication-quality Figure 3 and Figs. S2–S6 panels combining all three replicates (best-of-3 final loss per parameter set, averaged over the last 4 epochs) with the analytical steady-state MLE comparison from [`../02b - MLE Comparison/`](../02b%20-%20MLE%20Comparison/README.md)
  - `generate_figures.py`: Reproducible CLI script to regenerate `DATA-measurements.parquet` and all 13 PDF panels
  - `DATA-measurements.parquet`: 5,000-cell RNA counts (`true`, `init`, `opt`) for all 25 parameter sets
  - PDF files: Final Figure 3 (`telegraph-promoter-ktx-fig3b.pdf`, `telegraph-promoter-kon-kmdeg-losses.pdf`, `telegraph-promoter-hist-detail-set{2,12}.pdf`) and SI Figs. S2–S6 panels

## Data

The experiment uses 25 biologically plausible parameter sets from `../data/telegraph_params_bioplausible_fix_koff.csv`, containing:
- Promoter switching rates (`k_on`, `k_off = 5.0`)
- Transcription and degradation rates (`k_tx`, `gamma` = `k_mdeg`)
- Target RNA statistics (mean, Fano factor) and 99% steady-state time (`t_ss_99_min`)

## Running the Code

### 1. Training the Model

To train all 25 parameter sets for a single replicate:

```bash
cd replicate_seed42  # or replicate_seed9, replicate_seed137
python train.py
```

GPU acceleration is strongly recommended (`train.py` also supports Slurm array mode via `STX_NETWORK_INDEX=0..24` followed by `STX_COLLECT=1`).

### 2. Analytical MLE Companion

Before regenerating the publication figures with the `Analytic MLE` overlay, run [`../02b - MLE Comparison/`](../02b%20-%20MLE%20Comparison/README.md) (`reconstruct_counts.py` and `fit_mle.py`) to populate `../02b - MLE Comparison/results/{synthetic_counts.npz,mle_results_best.csv}`.

### 3. Generating Publication Figures

```bash
cd publication_figures
python generate_figures.py                # GPU recommended: simulates 5k Init/Opt counts -> DATA-measurements.parquet + all 13 PDFs
python generate_figures.py --from-parquet # CPU (~4s): re-renders all 13 PDFs from existing DATA-measurements.parquet
```

## Outputs (`publication_figures/`)

- **Fig. 3 panels**: `telegraph-promoter-ktx-fig3b.pdf`, `telegraph-promoter-kon-kmdeg-losses.pdf`, `telegraph-promoter-hist-detail-set2.pdf`, `telegraph-promoter-hist-detail-set12.pdf`
- **Fig. S2**: `telegraph-promoter-losses.pdf`, `telegraph-promoter-mean-std.pdf`
- **Fig. S3**: `telegraph-promoter-kon.pdf`, `telegraph-promoter-ktx.pdf`, `telegraph-promoter-kmdeg.pdf`
- **Fig. S4**: `telegraph-promoter-kon-ktx-losses.pdf`, `telegraph-promoter-kon-kmdeg-losses.pdf`, `telegraph-promoter-kmdeg-ktx-losses.pdf`
- **Figs. S5–S6**: `telegraph-promoter-hist-comparison-grid.pdf`, `telegraph-promoter-hist-comparison-grid-nolog.pdf`
