# Shared data

Inputs used by the experiments in this repository.

- **`telegraph_params_bioplausible_fix_koff.csv`** — biologically plausible parameter sets for the two-state (telegraph) promoter model. Used by `01 - Moment matching/` and `02 - Synthetic Histograms/`. Columns: `k_on`, `k_off`, `gamma`, `k_tx` (rates in 1/min), `burst_size_b`, `mean_mRNA`, `Fano_exact`, `t_ss_99_min`.

- **`data_Li_Neuert_2019/`** — single-molecule FISH measurements of nuclear STL1 RNA counts across cells and time points (0–55 min), from Li & Neuert (2019). Two osmotic-stress conditions are provided:
  - `STL1_02M_nuclear/` — 0.2 M NaCl (Exp1, 2 replicates)
  - `STL1_04M_nuclear/` — 0.4 M NaCl (Exp2, 3 replicates)

  Used by `05 - smFISH DATA/` (currently fits only `STL1_04M_nuclear`).

  Reference: Li, G., & Neuert, G. (2019). Multiplex RNA single molecule FISH of inducible mRNAs in single yeast cells. *Scientific Data* 6(1), 94.
