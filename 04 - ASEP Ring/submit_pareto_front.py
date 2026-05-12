#!/usr/bin/env python
"""
Submit SLURM job array to compute Fundamental Diagram for ASEP in parallel.
Each density value (N) gets its own job with its own GPU.

The "Restoring Symmetry in Disordered Transport" problem:
- Method: Maximum Entropy Production (MEP) formulation
- Objective: Maximize σ = J × A (entropy production)
- Constraint: Fixed sum of forward rates Σk⁺ = L (average rate = 1)
- Expected: Uniform rates, J = k̄ * rho * (1 - rho)

Usage:
    uv run submit_pareto_front.py --L 30 --N-min 1 --N-max 29 --n-points 15

This will submit n-points jobs, each optimizing ASEP current at a different
density, allowing construction of the fundamental diagram J vs rho.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).parent.resolve()
SINGLE_SCRIPT = SCRIPT_DIR / "asep_ring.py"


def main():
    parser = argparse.ArgumentParser(
        description="Submit SLURM job array for ASEP Fundamental Diagram computation"
    )
    # Density sweep parameters
    parser.add_argument(
        "--L",
        type=int,
        default=30,
        help="Number of lattice sites (default: 30)",
    )
    parser.add_argument(
        "--N-min",
        type=int,
        default=1,
        help="Minimum number of particles (default: 1)",
    )
    parser.add_argument(
        "--N-max",
        type=int,
        default=None,
        help="Maximum number of particles (default: L-1)",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=15,
        help="Number of density values to sample (default: 15)",
    )
    # MEP constraint parameters
    parser.add_argument(
        "--lambda-rate-sum",
        type=float,
        default=100,
        help="Rate sum constraint penalty weight (default: 100)",
    )
    parser.add_argument(
        "--k-minus",
        type=float,
        default=0.01,
        help="Fixed backward rate k⁻ (default: 0.01)",
    )
    parser.add_argument(
        "--disorder",
        type=float,
        default=0.5,
        help="Initial rate disorder (std of log-rates) (default: 0.5)",
    )
    # Optimization parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs per point (default: 100)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-2,
        help="Learning rate (default: 0.05)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Mini-batch size (default: 8)",
    )
    parser.add_argument(
        "--T-sim",
        type=float,
        default=100.0,
        help="Simulation time per trajectory (default: 100.0)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000,
        help="Max SSA steps per trajectory (default: 10000)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="fundamental_diagram_results",
        help="Output directory for results (default: fundamental_diagram_results)",
    )
    # SLURM options
    parser.add_argument(
        "--partition",
        type=str,
        default="gpu",
        help="SLURM partition (default: gpu)",
    )
    parser.add_argument(
        "--time",
        type=str,
        default="00:10:00",
        help="Time limit per job (default: 00:10:00)",
    )
    parser.add_argument(
        "--mem",
        type=str,
        default="16G",
        help="Memory per job (default: 16G)",
    )
    parser.add_argument(
        "--gres",
        type=str,
        default="gpu:1",
        help="GPU resources (default: gpu:1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without submitting",
    )
    args = parser.parse_args()

    L = args.L
    N_min = args.N_min
    N_max = args.N_max if args.N_max is not None else L - 1

    # Validate N range
    if N_min < 1:
        N_min = 1
        print(f"Warning: N_min must be >= 1, setting to {N_min}")
    if N_max >= L:
        N_max = L - 1
        print(f"Warning: N_max must be < L, setting to {N_max}")
    if N_min > N_max:
        print(f"ERROR: N_min ({N_min}) > N_max ({N_max})")
        return

    # Generate N values (particle counts)
    if args.n_points >= (N_max - N_min + 1):
        # Use all integer values
        N_values = np.arange(N_min, N_max + 1)
    else:
        # Sample evenly spaced values, ensuring integers
        N_values = np.linspace(N_min, N_max, args.n_points)
        N_values = np.unique(np.round(N_values).astype(int))

    # Compute corresponding densities
    densities = N_values / L

    # Create output directory (append index if exists)
    base_output_dir = Path(args.output_dir).resolve()
    output_dir = base_output_dir
    idx = 1
    while output_dir.exists():
        output_dir = base_output_dir.parent / f"{base_output_dir.name}_{idx}"
        idx += 1
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save N values and densities for later collection
    np.save(output_dir / "N_values.npy", N_values)
    np.save(output_dir / "densities.npy", densities)

    # Save run configuration
    config_file = output_dir / "config.txt"
    with open(config_file, "w") as f:
        for key, val in vars(args).items():
            f.write(f"{key}={val}\n")
        f.write(f"N_values={list(N_values)}\n")
        f.write(f"densities={list(densities)}\n")

    print(f"Submitting {len(N_values)} jobs for ASEP Fundamental Diagram computation")
    print(f"System: L={L}, k⁻={args.k_minus}")
    print(f"N values: {list(N_values)}")
    print(f"Densities: {[f'{d:.4f}' for d in densities]}")
    print(f"Output directory: {output_dir}")
    print()

    job_ids = []

    for i, N in enumerate(N_values):
        N = int(N)
        density = N / L
        run_dir = output_dir / f"N_{N:03d}_rho_{density:.4f}"
        run_dir.mkdir(parents=True, exist_ok=True)

        job_name = f"asep_N{N:03d}"
        log_file = run_dir / "slurm-%j.out"

        # Build the command to run
        run_cmd = (
            f'cd "{run_dir}" && '
            f'uv run "{SINGLE_SCRIPT}" '
            f"--L {L} "
            f"--N {N} "
            f"--lambda-rate-sum {args.lambda_rate_sum} "
            f"--k-minus {args.k_minus} "
            f"--disorder {args.disorder} "
            f"--epochs {args.epochs} "
            f"--lr {args.lr} "
            f"--batch-size {args.batch_size} "
            f"--T-sim {args.T_sim} "
            f"--max-steps {args.max_steps} "
            f"--seed {42 + i}"  # Different seed for each run
        )

        # Build sbatch command
        sbatch_cmd = [
            "sbatch",
            f"--job-name={job_name}",
            f"--partition={args.partition}",
            f"--time={args.time}",
            f"--mem={args.mem}",
            f"--gres={args.gres}",
            f"--output={log_file}",
            "--wrap",
            run_cmd,
        ]

        if args.dry_run:
            print(f"[{i + 1}/{len(N_values)}] Would submit: {' '.join(sbatch_cmd)}")
        else:
            result = subprocess.run(sbatch_cmd, capture_output=True, text=True)
            if result.returncode == 0:
                # Extract job ID from "Submitted batch job 12345"
                job_id = result.stdout.strip().split()[-1]
                job_ids.append(job_id)
                print(
                    f"[{i + 1}/{len(N_values)}] Submitted job {job_id} for N={N}, rho={density:.4f}"
                )
            else:
                print(f"[{i + 1}/{len(N_values)}] FAILED to submit for N={N}")
                print(f"  Error: {result.stderr}")

    if not args.dry_run and job_ids:
        print(f"\nSubmitted {len(job_ids)} jobs")
        print(f"Job IDs: {', '.join(job_ids)}")
        print("\nMonitor with: squeue -u $USER")
        print("After completion, collect results with:")
        print(f"  uv run collect_pareto_results.py --output-dir {output_dir}")


if __name__ == "__main__":
    main()
