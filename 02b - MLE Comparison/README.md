# Analytical Steady-State MLE Comparison (Experiment 02)

Companion to [`02 - Synthetic Histograms`](../02%20-%20Synthetic%20Histograms/README.md): compares differentiable histogram matching (`ST-GS W1`, Figure 3 of the paper) against exact analytical steady-state maximum likelihood estimation (`Analytic MLE`) on the **exact same $N = 5000$-cell synthetic RNA count datasets** across all 25 biologically plausible telegraph models in [`data/telegraph_params_bioplausible_fix_koff.csv`](../data/telegraph_params_bioplausible_fix_koff.csv).

## Model & Likelihood

In experiment 02, $k_{\text{off}} = 5.0\text{ min}^{-1}$ is held fixed and $(k_{\text{on}}, k_{\text{tx}}, k_{\text{mdeg}})$ are fitted to $N = 5000$ synthetic mRNA counts sampled at $T = t_{\text{ss},99} = \ln(100)/k_{\text{mdeg,true}}$.

Assuming $t_{\text{ss},99}$ is equivalent to steady state, the exact steady-state mRNA PMF of the two-state telegraph model (Peccoud & Ycart 1995; Raj et al. 2006) is the Poisson–Beta distribution:

$$P_{\text{ss}}(n \mid \alpha, \beta, \lambda) = \frac{(\alpha)_n}{(\alpha + \beta)_n} \frac{\lambda^n}{n!}\, {}_1F_1(\alpha + n;\, \alpha + \beta + n;\, -\lambda), \qquad \alpha = \frac{k_{\text{on}}}{k_{\text{mdeg}}},\; \beta = \frac{k_{\text{off}}}{k_{\text{mdeg}}},\; \lambda = \frac{k_{\text{tx}}}{k_{\text{mdeg}}}.$$

To evaluate $\log P_{\text{ss}}(n)$ and its exact gradients in `float64` without alternating-sign cancellation or overflow at large $\lambda$, `fit_mle.py` solves the exact 3-term steady-state CME recurrence via Miller's backward ratio recurrence (`log_telegraph_pmf_all`), cross-checked against Kummer's positive transformation of `scipy.special.hyp1f1` across all 25 parameter sets (`max |P_rec - P_hyp1f1| = 8.60e-15`, `max |sum(P) - 1| = 6.66e-16`).

## Methods

1. **Exact count reconstruction (`reconstruct_counts.py`)**: replays the `PRNGKey({42, 9, 137})` split sequence of `02 - Synthetic Histograms/replicate_seed*/train.py` for all 3 seeds $\times$ 25 networks = 75 datasets (`max_steps = 10000`, 0% overflow), verified against `True_mean` and `True_std` in each replicate's `RESULTS.csv` (`max |mean diff| <= 2.0e-4`; `2.0e-7` / `3.4e-7` on seeds 42 and 137).
2. **Analytical MLE (`fit_mle.py`)**: maximizes $\sum_{i=1}^{5000} \log P_{\text{ss}}(n_i \mid k_{\text{on}}, k_{\text{off}}=5, k_{\text{tx}}, k_{\text{mdeg}})$ in log-rate space via multi-start `L-BFGS-B` (`ftol = 1e-14`, `gtol = 1e-10`; 16 starts per dataset including true parameters, all 3 exp 02 initializations, and 12 random perturbations in `[0.1, 10]x true`) across all 75 datasets. Both variants are computed:
   - **Bounded `Analytic MLE` (`[0.2, 5]x true`)** (primary benchmark, matching the initialization box of exp 02 and the prior box of exp 06): prevents boundary divergence along the flat Negative Binomial ridge while giving MLE a favorable search range relative to unconstrained `ST-GS W1`. On the 25 Figure 3 winning-seed datasets, only 4/25 networks touch a box boundary (`idx = 0` at `k_on = 0.2x`, `idx = 7` at `k_mdeg = 0.2x`, and `idx = 1, 23` at `k_mdeg = 5.0x`); the other 21/25 are strict interior global optima.
   - **Unconstrained `Analytic MLE`** (wide box `k_on in [1e-4, 1e2]`, `k_tx in [1e-2, 2e2]`, `k_mdeg in [1e-3, 5e1]`): reported alongside for completeness. On 2/25 winning-seed datasets (`idx = 0, 7`) and 11/75 datasets overall, the unconstrained steady-state likelihood increases monotonically toward the Negative Binomial boundary ($k_{\text{on}}, k_{\text{mdeg}} \to 0^+$ at fixed $k_{\text{on}}/k_{\text{mdeg}}$).
3. **Summary figure (`summarize.py`)**: generates the standalone 2×2 SI comparison figure `results/mle_comparison.{png,pdf}`. The MLE-overlaid Figure 3 and Figs. S3–S6 panels live directly in [`02 - Synthetic Histograms/publication_figures/`](../02%20-%20Synthetic%20Histograms/publication_figures/), which reads `results/mle_results_best.csv` and `results/synthetic_counts.npz` from this folder.

## Usage

```bash
python reconstruct_counts.py   # GPU (~50s on A100): exact exp 02 counts -> results/synthetic_counts.npz
python fit_mle.py              # CPU (~25s): all 75 bounded & unconstrained MLE fits -> results/*.csv
python summarize.py            # CPU (~2s): standalone 2x2 SI comparison figure -> results/mle_comparison.{png,pdf}
```

## Outputs

- `results/synthetic_counts.npz`: reconstructed integer mRNA counts `(25, 5000)` for seeds `42`, `9`, and `137`, plus `idx_best_run` matching exp 02.
- `results/mle_results_best.csv`: per-network comparison on the 25 Figure 3 (best-of-3) datasets (`True`, `Init`, `ST-GS W1`, bounded MLE, unconstrained MLE, exact steady-state log-likelihoods, and exact steady-state $W_1$/KL distances to $P_{\text{ss}}(\theta_{\text{true}})$).
- `results/mle_results_all75.csv`: same table across all 3 seeds $\times$ 25 networks = 75 datasets.
- `results/summary_table.csv`: aggregate correlations (`pearson_r`, `log10_pearson_r`, `spearman_rho`), median & IQR relative errors, distribution distances, and per-cell NLL gaps.
- `results/mle_comparison.{png,pdf}`: standalone 2×2 SI comparison figure (`k_tx`, `k_on/k_mdeg`, collinear ridge, and relative error stripplot with median/IQR).

## Summary of Results

All 25 parameter sets lie in the bursty regime ($k_{\text{off}} = 5 \gg k_{\text{mdeg}}, k_{\text{on}}$), where the steady-state Poisson–Beta distribution is close to its Negative Binomial limit parameterized only by $k_{\text{tx}}/k_{\text{off}}$ and $k_{\text{on}}/k_{\text{mdeg}}$. Consequently, **exact `Analytic MLE` exhibits the exact same collinear $(k_{\text{on}}, k_{\text{mdeg}})$ degeneracy as `ST-GS W1`**, while `ST-GS W1` closely matches `Analytic MLE` along the well-identified directions and in exact steady-state log-likelihood:

| Method | Quantity | Pearson $r$ | Spearman $\rho$ | Med. rel. err. (IQR) | Med. $W_1$ to $P_{\text{ss}}(\theta_{\text{true}})$ | Med. $\Delta$NLL/cell vs. MLE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`ST-GS W1` (Fig. 3, $n=25$)** | $k_{\text{tx}}$ | `0.979` | `0.971` | **10.0%** (`5.1–20.2%`) | `0.053` | `0.0012` |
| | $k_{\text{on}}/k_{\text{mdeg}}$ | `0.463`\* | `0.952` | **11.7%** (`4.3–22.3%`) | | |
| | $k_{\text{on}}$ | `0.678` | `0.769` | **33.8%** (`27.0–54.4%`) | | |
| | $k_{\text{mdeg}}$ | `0.645` | `0.676` | **55.0%** (`33.6–94.5%`) | | |
| **`Analytic MLE` (`[0.2, 5]x`, best-seed $n=25$)** | $k_{\text{tx}}$ | `0.994` | `0.980` | **8.2%** (`2.4–15.5%`) | `0.021` | `0.0000` |
| | $k_{\text{on}}/k_{\text{mdeg}}$ | `0.982` | `0.981` | **5.3%** (`2.3–9.6%`) | | |
| | $k_{\text{on}}$ | `0.606` | `0.658` | **54.1%** (`37.4–83.5%`) | | |
| | $k_{\text{mdeg}}$ | `0.535` | `0.625` | **71.4%** (`38.9–98.5%`) | | |
| **`Analytic MLE` (`[0.2, 5]x`, all 3 seeds $n=75$)** | $k_{\text{tx}}$ | `0.996` | `0.981` | **7.3%** (`4.4–14.9%`) | `0.025` | `0.0000` |
| | $k_{\text{on}}/k_{\text{mdeg}}$ | `0.982` | `0.986` | **6.2%** (`3.6–9.9%`) | | |
| | $k_{\text{on}}$ | `0.520` | `0.551` | **64.9%** (`25.8–110.9%`) | | |
| | $k_{\text{mdeg}}$ | `0.584` | `0.636` | **73.5%** (`30.8–139.6%`) | | |
| **`Analytic MLE` (unconstrained, best-seed $n=25$)** | $k_{\text{tx}}$ | `0.993` | `0.970` | **9.0%** (`2.4–15.5%`) | `0.025` | `0.0000` |
| | $k_{\text{on}}/k_{\text{mdeg}}$ | `0.968` | `0.981` | **5.3%** (`1.9–10.0%`) | | |
| | $k_{\text{on}}$ | `0.535` | `0.634` | **54.1%** (`37.4–96.5%`) | | |
| | $k_{\text{mdeg}}$ | `0.414` | `0.559` | **71.4%** (`38.9–99.4%`) | | |

*\*Linear Pearson $r$ for `ST-GS W1` $k_{\text{on}}/k_{\text{mdeg}}$ is lowered by a single network (`idx = 10`) that settled into a finite-$T$ transient at $T = t_{\text{ss},99}$ (`Opt_k_mdeg = 0.008`, `k_mdeg * T = 0.25`); Spearman $\rho = 0.952$ and median relative error $11.7\%$ reflect performance across the full set.*

### Key Takeaways

- **Shared ridge degeneracy:** Even with a favorable `[0.2, 5]x` box bound, exact steady-state `Analytic MLE` shows slightly *larger* scatter on individual $k_{\text{on}}$ (`54.1%` vs. `33.8%`) and $k_{\text{mdeg}}$ (`71.4%` vs. `55.0%`) than unconstrained `ST-GS W1`, tracing the exact same $k_{\text{on}}/k_{\text{mdeg}} = \text{const}$ line. Across all 75 datasets, MLE behaves identically (`64.9%` / `73.5%` median error, with 11/75 unconstrained fits hitting the Negative Binomial $k_{\text{on}}, k_{\text{mdeg}} \to 0^+$ boundary).
- **Tight match on identifiable quantities:** On $k_{\text{tx}}$ (`10.0%` vs. `8.2%`, $\rho = 0.971$ vs. `0.980`) and $k_{\text{on}}/k_{\text{mdeg}}$ (`11.7%` vs. `5.3%`, $\rho = 0.952$ vs. `0.981`), differentiable histogram matching approaches `Analytic MLE`.
- **Near-identical steady-state likelihoods:** Evaluated under the exact steady-state analytical likelihood, `ST-GS W1`'s fitted parameters lie within a median of **`0.0012` nats/cell** of `Analytic MLE` (`0.00088` nats/cell across the 16 well-equilibrated networks with $k_{\text{mdeg}} T_{\text{ss},99} \ge 3$).
