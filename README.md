# stochastix-paper

Code to reproduce results from the paper associated with the [stochastix package](https://github.com/fmottes/stochastix).

## Overview

This repository contains code and data to reproduce the experiments and figures from the paper. Each folder corresponds to a different experiment or analysis.

## Structure

- **`01 - Moment matching/`**: Fitting two-state promoter models using moment matching with differentiable stochastic simulation
  - See `01 - Moment matching/README.md` for detailed instructions

- **`02 - Synthetic Histograms/`**: Fitting two-state promoter models using histogram matching with differentiable stochastic simulation
  - See `02 - Synthetic Histograms/README.md` for detailed instructions

- **`03 - Three State Ring/`**: Inverse design of 3-state ring networks to maximize cycle current under entropy production constraints, generating a Pareto front
  - See `03 - Three State Ring/README.md` for detailed instructions

- **`data/`**: Shared data files used across experiments

## Installation

**Requirements**: Python 3.10 or higher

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

## Quick Start

Each experiment folder contains its own README with specific instructions. Start with:

```bash
cd "01 - Moment matching"
python main_experiment/train.py
```

## Requirements
See `requirements.txt` for full dependency list

## Citation

If you use this code, please cite the associated paper and the [stochastix package](https://github.com/fmottes/stochastix).

## Documentation

For more information about the stochastix package, see the [stochastix documentation](https://fmottes.github.io/stochastix/).