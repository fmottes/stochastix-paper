# Synthetic Histogram Matching for Telegraph Promoter Model

This folder contains code to fit a two-state promoter model using histogram matching with differentiable stochastic simulation. Unlike moment matching, this approach optimizes parameters to match the full RNA distribution histogram rather than just mean and variance.

## Structure

- **`replicate_seed42/`**, **`replicate_seed9/`**, **`replicate_seed137/`**: Three replicate runs with different random seeds
  - `train.py`: Main training script that fits the model using histogram matching
  - `figures.ipynb`: Notebook to generate intermediate figures for this replicate
  - `RESULTS.csv`: Fitted parameters for all test cases
  - `LOSSES.npy`: Training loss history
  - `AUX_LOSSES.npy`: Auxiliary loss history
  - `figures/`: Directory containing generated figure PDFs
  - PDF files: Additional output figures

- **`publication_figures/`**: Contains code to generate final publication-quality figures combining all replicates
  - `generate_figures.ipynb`: Notebook to create all publication figures
  - `DATA-measurements.parquet`: Processed RNA measurement data
  - PDF files: Final figures used in the paper

## Data

The experiment uses biologically plausible parameters from `../data/telegraph_params_bioplausible_fix_koff.csv`, which contains:
- Promoter switching rates (`k_on`, `k_off`)
- Transcription and degradation rates (`k_tx`, `gamma`)
- Target RNA statistics (mean, variance, Fano factor)
- Steady-state time (`t_ss_99`)

## Running the Code

### Training the Model

To train the model on all parameter sets for a single replicate:

```bash
cd replicate_seed42  # or replicate_seed9, replicate_seed137
python train.py
```

This will:
1. Load parameter sets from `../data/telegraph_params_bioplausible_fix_koff.csv`
2. Generate synthetic RNA histograms for each parameter set
3. Initialize networks with random perturbations
4. Optimize parameters using differentiable stochastic simulation with histogram matching loss
5. Save results to `RESULTS.csv`, `LOSSES.npy`, and `AUX_LOSSES.npy`

**Note**: Training can take several hours depending on hardware. GPU acceleration is highly recommended.

### Generating Figures

#### Individual Replicate Figures
Open and run `replicate_seed42/figures.ipynb` (or corresponding notebook for other replicates) to generate intermediate analysis figures.

#### Publication Figures (Combining All Replicates)
Open and run `publication_figures/generate_figures.ipynb` to generate all publication-quality figures that combine results from all three replicates.

## Outputs

- **`RESULTS.csv`**: Contains true parameters, initial estimates, optimized parameters, and final losses for each test case
- **`LOSSES.npy`**: NumPy array of shape `(n_cases, n_epochs)` containing training loss history
- **`AUX_LOSSES.npy`**: NumPy array containing auxiliary loss history
- **PDF figures**: Various plots showing parameter recovery, loss landscapes, histogram comparisons, and model fits

## Differences from Moment Matching

This experiment differs from `01 - Moment matching/` in that it:
- Matches full histogram distributions rather than just mean/variance
- Uses histogram-based loss functions
- Includes auxiliary losses for additional regularization
- Runs multiple replicates to assess variability

