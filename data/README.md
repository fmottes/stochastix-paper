# Shared data

Inputs used by the experiments in this repository.

- **`telegraph_params_bioplausible_fix_koff.csv`** — 25 biologically plausible parameter sets for the two-state (telegraph) promoter model with fixed $k_{\text{off}} = 5.0\text{ min}^{-1}$. Used by `01 - Moment matching/`, `02 - Synthetic Histograms/`, `02a - Hyperparameter Sensitivity/`, `02b - MLE Comparison/`, and `06 - ABC Comparison/`. Columns: `k_on_min^-1`, `k_off_min^-1`, `gamma_min^-1`, `k_tx_min^-1`, `burst_size_b`, `mean_mRNA`, `Fano_exact`, `t_ss_99_min`.

- **`data_Li_Neuert_2019/`** — single-molecule FISH measurements of nuclear STL1 RNA counts across cells and time points (0–60 min; 0–55 min in most replicates, up to 60 min in `Exp2_rep2`), from Li & Neuert (2019). Two osmotic-stress conditions are provided:
  - `STL1_02M_nuclear/` — 0.2 M NaCl (Exp1, 2 replicates)
  - `STL1_04M_nuclear/` — 0.4 M NaCl (Exp2, 3 replicates)

  Used by `05 - smFISH DATA/` (which fits `STL1_04M_nuclear`, rising phase `0–20 min`).

  Reference: Li, G., & Neuert, G. (2019). Multiplex RNA single molecule FISH of inducible mRNAs in single yeast cells. *Scientific Data* 6(1), 94.
