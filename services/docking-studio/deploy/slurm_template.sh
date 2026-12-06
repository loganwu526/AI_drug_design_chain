#!/bin/bash
#SBATCH --job-name=bionemo_drug_discovery
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/bionemo_%j.out
#SBATCH --error=logs/bionemo_%j.err

set -euo pipefail
mkdir -p logs

eval "$(micromamba shell hook --shell bash)"
micromamba activate bionemo-drug-discovery

export OPENMM_DEFAULT_PLATFORM=CUDA
python cli.py run-workflow workflows/kras_g12c_covalent_discovery.yaml --mode local --out results/report_${SLURM_JOB_ID}.json
