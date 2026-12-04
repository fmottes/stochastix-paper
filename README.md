# stochastix-paper

Code to reproduce results from the paper:

> **Gradient-based optimization of exact stochastic kinetic models**  
> Francesco Mottes, Qian-Ze Zhu, Michael P. Brenner  
> arXiv:2601.14183 (2026)  
> [https://arxiv.org/abs/2601.14183](https://arxiv.org/abs/2601.14183)

This repository accompanies the [stochastix package](https://github.com/fmottes/stochastix).

## Overview

This repository contains code and data to reproduce the experiments and figures from the paper. Each folder corresponds to a different experiment or analysis.

## Structure

- **`01 - Moment matching/`**: Fitting two-state promoter models using moment matching with differentiable stochastic simulation
  - See `01 - Moment matching/README.md` for detailed instructions

- **`02 - Synthetic Histograms/`**: Fitting two-state promoter models using histogram matching with differentiable stochastic simulation
  - See `02 - Synthetic Histograms/README.md` for detailed instructions

- **`02a - Hyperparameter Sensitivity/`**: Sensitivity of gradient quality and histogram fit quality to $N$, $M$, and temperature $\tau$ on a single telegraph network
  - See `02a - Hyperparameter Sensitivity/README.md` for detailed instructions

- **`03 - Three State Ring/`**: Inverse design of 3-state ring networks to maximize cycle current under entropy production constraints, generating a Pareto front
  - See `03 - Three State Ring/README.md` for detailed instructions

- **`04 - ASEP Ring/`**: Inverse design of an ASEP ring with disordered forward rates, maximizing entropy production at fixed average rate.
  - See `04 - ASEP Ring/README.md` for detailed instructions

- **`05 - smFISH DATA/`**: Fitting a 4-state promoter model to single-molecule FISH data (Li & Neuert 2019) by differentiable histogram matching
  - See `05 - smFISH DATA/README.md` for detailed instructions

- **`05a - smFISH DATA Telegraph/`**: Baseline 2-state telegraph model fit to the same Li & Neuert (2019) smFISH data
  - See `05a - smFISH DATA Telegraph/README.md` for detailed instructions

- **`05b - smFISH DATA Promoter States/`**: Comparison of linear-chain promoter models with 2–6 states fit to the smFISH data across 10 optimization seeds
  - See `05b - smFISH DATA Promoter States/README.md` for detailed instructions

- **`06 - ABC Comparison/`**: Computational cost comparison between differentiable gradient fitting and ABC-SMC on the 25 telegraph models from experiment 01
  - See `06 - ABC Comparison/README.md` for detailed instructions

- **`data/`**: Shared data files used across experiments

## Installation

**Requirements**: Python 3.12 or higher (tested with Python 3.14.10). See `requirements.txt` for full dependency list.

1. Clone this repository:
   ```bash
   git clone https://github.com/fmottes/stochastix-paper.git
   cd stochastix-paper
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. For GPU support (recommended), install JAX with CUDA:
   ```bash
   pip install "jax[cuda12]"  # For CUDA 12
   # or
   pip install "jax[cuda11]"  # For CUDA 11
   ```


## Citation

If you use this code, please cite the paper:

```bibtex
@article{mottes2026gradient,
  title={Gradient-based optimization of exact stochastic kinetic models},
  author={Mottes, Francesco and Zhu, Qian-Ze and Brenner, Michael P.},
  journal={arXiv preprint arXiv:2601.14183},
  year={2026}
}
```

## Documentation

For more information about the stochastix package, see the [stochastix documentation](https://fmottes.github.io/stochastix/).
