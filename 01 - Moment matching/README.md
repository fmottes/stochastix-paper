# Moment Matching for Telegraph Promoter Model

This folder contains code to fit a two-state promoter model using moment matching with differentiable stochastic simulation. The experiment optimizes promoter switching rates (`k_on`, `k_off`) and transcription rate (`k_tx`) to match observed RNA mean and variance.

## Structure

- **`main_experiment/`**: Contains the training script and intermediate results
  - `train.py`: Main training script that fits the model to data
  - `figures.ipynb`: Notebook to generate intermediate figures
  - `RESULTS.csv`: Fitted parameters for all test cases
  - `LOSSES.npy`: Training loss history
  - `figures/`: Directory containing generated figure PDFs

- **`publication_figures/`**: Contains code to generate final publication-quality figures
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

To train the model on all parameter sets:

```bash
cd main_experiment
python train.py
```

This will:
1. Load parameter sets from `../data/telegraph_params_bioplausible_fix_koff.csv`
2. Initialize networks with random perturbations
3. Optimize parameters using differentiable stochastic simulation
4. Save results to `RESULTS.csv` and `LOSSES.npy`

**Note**: Training can take several hours depending on hardware. GPU acceleration is highly recommended.

### Generating Figures

#### Intermediate Figures
Open and run `main_experiment/figures.ipynb` to generate intermediate analysis figures.

#### Publication Figures
Open and run `publication_figures/generate_figures.ipynb` to generate all publication-quality figures.

## Outputs

- **`RESULTS.csv`**: Contains true parameters, initial estimates, optimized parameters, and final losses for each test case
- **`LOSSES.npy`**: NumPy array of shape `(n_cases, n_epochs)` containing training loss history
- **PDF figures**: Various plots showing parameter recovery, loss landscapes, and model fits