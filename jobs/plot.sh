#!/bin/bash
#SBATCH --partition bosch_gpu-rtx2080
#SBATCH --job-name IQL-FC
#SBATCH --time=3-00:00:00
#SBATCH --output /home/hasana/IQL/logs/%x_%A_%a.out
#SBATCH --error /home/hasana/IQL/logs/%x_%A_%a.err
#SBATCH --mem 32GB
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1


# Change to project directory
cd /home/hasana/IQL
echo "Working directory: $PWD"

# Activate conda environment
source ~/miniconda3/bin/activate
conda activate autoiql

# Thread settings
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONUNBUFFERED=1


python -u diagnostic_sigma_hat.py

EXIT_CODE=$?

echo ""
echo "=============================================="
echo "Job completed at $(date)"
echo "Exit code: $EXIT_CODE"
echo "=============================================="

exit $EXIT_CODE
