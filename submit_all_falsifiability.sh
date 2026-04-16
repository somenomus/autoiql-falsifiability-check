#!/bin/bash
# ──────────────────────────────────────────────────────────────
# AutoIQL Falsifiability Check — Submit All Grid Jobs
#
# Submits 60 jobs total:
#   2 environments × 6 tau values × 5 beta values
#
# Usage:
#   bash submit_all_falsifiability.sh          # submit all 60 jobs
#   bash submit_all_falsifiability.sh --dry-run  # print commands only
# ──────────────────────────────────────────────────────────────

set -e

DRY_RUN=false
if [[ "$1" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "=== DRY RUN MODE — No jobs will be submitted ==="
fi

cd /home/hasana/IQL

# Create log directory
mkdir -p logs

# Grid definition (from plan Section 6)
ENVS=("hopper-medium-v2" "walker2d-medium-v2")
TAUS=(0.5 0.6 0.7 0.8 0.9 0.95)
BETAS=(0.5 1.0 3.0 5.0 10.0)
SEED=0
N_STEPS=1000000

echo "AutoIQL Falsifiability Check — Job Submission"
echo "=============================================="
echo "Environments: ${ENVS[*]}"
echo "Tau grid:     ${TAUS[*]}"
echo "Beta grid:    ${BETAS[*]}"
echo "Seed:         ${SEED}"
echo "N_steps:      ${N_STEPS}"
echo "Total jobs:   $((${#ENVS[@]} * ${#TAUS[@]} * ${#BETAS[@]}))"
echo "=============================================="
echo ""

JOB_COUNT=0
JOB_IDS=()

for ENV_NAME in "${ENVS[@]}"; do
    for TAU in "${TAUS[@]}"; do
        for BETA in "${BETAS[@]}"; do
            JOB_COUNT=$((JOB_COUNT + 1))
            JOB_NAME="IQL-FC_${ENV_NAME}_t${TAU}_b${BETA}"
            
            # Check if result already exists
            RESULT_FILE="results/${ENV_NAME}/${ENV_NAME}_tau${TAU}_beta${BETA}_seed${SEED}/results.json"
            if [[ -f "$RESULT_FILE" ]]; then
                echo "[$JOB_COUNT/60] SKIP (exists): ${ENV_NAME} tau=${TAU} beta=${BETA}"
                continue
            fi
            
            CMD="sbatch --job-name=${JOB_NAME} \
                --export=ENV_NAME=${ENV_NAME},TAU=${TAU},BETA=${BETA},SEED=${SEED},N_STEPS=${N_STEPS} \
                jobs/run_single.sh"
            
            if $DRY_RUN; then
                echo "[$JOB_COUNT/60] WOULD SUBMIT: ${ENV_NAME} tau=${TAU} beta=${BETA}"
                echo "  $CMD"
            else
                echo -n "[$JOB_COUNT/60] Submitting: ${ENV_NAME} tau=${TAU} beta=${BETA} ... "
                OUTPUT=$(eval $CMD)
                JOB_ID=$(echo "$OUTPUT" | grep -oP '\d+')
                JOB_IDS+=("$JOB_ID")
                echo "JOB_ID=$JOB_ID"
            fi
        done
    done
done

echo ""
echo "=============================================="
echo "Submission complete!"
echo "  Total submitted: ${#JOB_IDS[@]} jobs"
echo "  Skipped (existing results): $((JOB_COUNT - ${#JOB_IDS[@]}))"
echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
echo "  watch -n 30 'squeue -u \$USER | wc -l'"
echo ""
echo "After all jobs complete, generate plots:"
echo "  conda activate autoiql"
echo "  python plot_falsifiability.py --results_dir results --output_dir plots"
echo "=============================================="

# Save job IDs for tracking
if [ ${#JOB_IDS[@]} -gt 0 ]; then
    echo "${JOB_IDS[@]}" > logs/submitted_job_ids.txt
    echo "Job IDs saved to logs/submitted_job_ids.txt"
fi
