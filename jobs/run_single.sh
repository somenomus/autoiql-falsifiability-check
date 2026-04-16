#!/bin/bash
#SBATCH --partition bosch_gpu-rtx2080
#SBATCH --job-name IQL-FC
#SBATCH --time=3-00:00:00
#SBATCH --output /home/hasana/IQL/logs/%x_%A_%a.out
#SBATCH --error /home/hasana/IQL/logs/%x_%A_%a.err
#SBATCH --mem 32GB
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

# ──────────────────────────────────────────────────────────────
# AutoIQL Falsifiability Check — Single (env, tau, beta) run
# 
# Arguments passed via environment variables:
#   ENV_NAME  — e.g., hopper-medium-v2
#   TAU       — expectile value (e.g., 0.7)
#   BETA      — weight_temp value (e.g., 3.0)
#   SEED      — random seed (default: 0)
#   N_STEPS   — training steps (default: 1000000)
# ──────────────────────────────────────────────────────────────

echo "=============================================="
echo "AutoIQL Falsifiability Check"
echo "  Node:      $(hostname)"
echo "  Date:      $(date)"
echo "  Job ID:    $SLURM_JOB_ID"
echo "  Partition:  $SLURM_JOB_PARTITION"
echo "  ENV_NAME:  ${ENV_NAME}"
echo "  TAU:       ${TAU}"
echo "  BETA:      ${BETA}"
echo "  SEED:      ${SEED:-0}"
echo "  N_STEPS:   ${N_STEPS:-1000000}"
echo "=============================================="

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

# Verify environment
python -c "import d3rlpy; import gymnasium; import torch; print(f'd3rlpy={d3rlpy.__version__}, gymnasium={gymnasium.__version__}, torch={torch.__version__}, cuda={torch.cuda.is_available()}')"

echo ""
echo "Starting training..."
echo "  python falsifiability_check.py --env ${ENV_NAME} --tau ${TAU} --beta ${BETA} --seed ${SEED:-0} --n_steps ${N_STEPS:-1000000}"
echo ""

python -u falsifiability_check.py \
    --env "${ENV_NAME}" \
    --tau "${TAU}" \
    --beta "${BETA}" \
    --seed "${SEED:-0}" \
    --n_steps "${N_STEPS:-1000000}" \
    --eval_interval 50000 \
    --data_dir data \
    --output_dir results

EXIT_CODE=$?

echo ""
echo "=============================================="
echo "Job completed at $(date)"
echo "Exit code: $EXIT_CODE"
echo "=============================================="

exit $EXIT_CODE
