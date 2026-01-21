#!/usr/bin/env python
"""
Submit SLURM job array to compute Pareto front in parallel.
Each sigma value gets its own job with its own GPU.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).parent.resolve()
SINGLE_SCRIPT = SCRIPT_DIR / "single-3-states-loop.py"


def main():
    parser = argparse.ArgumentParser(
        description="Submit SLURM job array for Pareto front computation"
    )
    parser.add_argument(
        "--sigma-min",
        type=float,
        default=0.01,
        help="Minimum sigma target (default: 0.01)",
    )
    parser.add_argument(
        "--sigma-max",
        type=float,
        default=2.5,
        help="Maximum sigma target (default: 2.0)",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=10,
        help="Number of sigma values to sample (default: 10)",
    )
    parser.add_argument(
        "--log-scale-sigmas",
        action="store_true",
        help="Use log-spaced sigma values (default: linear)",
    )
    parser.add_argument(
        "--lambda-sigma",
        type=float,
        default=100.0,
        help="Entropy production penalty weight (default: 100.0)",
    )
    parser.add_argument(
        "--lambda-k-tot",
        type=float,
        default=100.0,
        help="Rate regularization weight (default: 100.0)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Number of training epochs per point (default: 500)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-2,
        help="Learning rate (default: 5e-2)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size (default: 32)",
    )
    parser.add_argument(
        "--T-sim",
        type=float,
        default=500.0,
        help="Simulation time per trajectory (default: 500.0)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="pareto_results",
        help="Output directory for results (default: pareto_results)",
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
        default="00:30:00",
        help="Time limit per job (default: 00:30:00)",
    )
    parser.add_argument(
        "--mem",
        type=str,
        default="8G",
        help="Memory per job (default: 8G)",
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

    # Generate sigma values
    if args.log_scale_sigmas:
        sigma_targets = np.logspace(
            np.log10(args.sigma_min), np.log10(args.sigma_max), args.n_points
        )
    else:
        sigma_targets = np.linspace(args.sigma_min, args.sigma_max, args.n_points)

    # Create output directory (append index if exists)
    base_output_dir = Path(args.output_dir).resolve()
    output_dir = base_output_dir
    idx = 1
    while output_dir.exists():
        output_dir = base_output_dir.parent / f"{base_output_dir.name}_{idx}"
        idx += 1
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save sigma values for later collection
    sigma_file = output_dir / "sigma_values.npy"
    np.save(sigma_file, sigma_targets)

    # Save run configuration
    config_file = output_dir / "config.txt"
    with open(config_file, "w") as f:
        for key, val in vars(args).items():
            f.write(f"{key}={val}\n")

    print(f"Submitting {args.n_points} jobs for Pareto front computation")
    print(f"Sigma range: [{args.sigma_min}, {args.sigma_max}]")
    print(f"Sigma values: {sigma_targets}")
    print(f"Output directory: {output_dir}")
    print()

    job_ids = []

    for i, sigma in enumerate(sigma_targets):
        run_dir = output_dir / f"sigma_{sigma:.6f}"
        run_dir.mkdir(parents=True, exist_ok=True)

        job_name = f"pareto_{i:03d}"
        log_file = run_dir / "slurm-%j.out"

        # Build the command to run
        run_cmd = (
            f"cd {run_dir} && "
            f"uv run {SINGLE_SCRIPT} "
            f"--sigma-target {sigma} "
            f"--lambda-sigma {args.lambda_sigma} "
            f"--lambda-k-tot {args.lambda_k_tot} "
            f"--epochs {args.epochs} "
            f"--lr {args.lr} "
            f"--batch-size {args.batch_size} "
            f"--T-sim {args.T_sim}"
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
            print(f"[{i + 1}/{args.n_points}] Would submit: {' '.join(sbatch_cmd)}")
        else:
            result = subprocess.run(sbatch_cmd, capture_output=True, text=True)
            if result.returncode == 0:
                # Extract job ID from "Submitted batch job 12345"
                job_id = result.stdout.strip().split()[-1]
                job_ids.append(job_id)
                print(
                    f"[{i + 1}/{args.n_points}] Submitted job {job_id} for sigma={sigma:.6f}"
                )
            else:
                print(
                    f"[{i + 1}/{args.n_points}] FAILED to submit for sigma={sigma:.6f}"
                )
                print(f"  Error: {result.stderr}")

    if not args.dry_run and job_ids:
        print(f"\nSubmitted {len(job_ids)} jobs")
        print(f"Job IDs: {', '.join(job_ids)}")
        print("\nMonitor with: squeue -u $USER")
        print("After completion, collect results with:")
        print(f"  uv run collect-pareto-results.py --output-dir {args.output_dir}")


if __name__ == "__main__":
    main()
