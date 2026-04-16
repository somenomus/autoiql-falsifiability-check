#!/bin/bash
# ──────────────────────────────────────────────────────────────
# Check progress of the falsifiability check grid
# ──────────────────────────────────────────────────────────────

cd /home/hasana/IQL

ENVS=("hopper-medium-v2" "walker2d-medium-v2")
TAUS=(0.5 0.6 0.7 0.8 0.9 0.95)
BETAS=(0.5 1.0 3.0 5.0 10.0)

TOTAL=0
DONE=0
MISSING=()

for ENV in "${ENVS[@]}"; do
    ENV_DONE=0
    ENV_TOTAL=0
    for TAU in "${TAUS[@]}"; do
        for BETA in "${BETAS[@]}"; do
            TOTAL=$((TOTAL + 1))
            ENV_TOTAL=$((ENV_TOTAL + 1))
            RESULT="results/${ENV}/${ENV}_tau${TAU}_beta${BETA}_seed0/results.json"
            if [[ -f "$RESULT" ]]; then
                DONE=$((DONE + 1))
                ENV_DONE=$((ENV_DONE + 1))
            else
                MISSING+=("${ENV} tau=${TAU} beta=${BETA}")
            fi
        done
    done
    echo "${ENV}: ${ENV_DONE}/${ENV_TOTAL} complete"
done

echo ""
echo "Overall: ${DONE}/${TOTAL} complete ($(( (DONE * 100) / TOTAL ))%)"

if [ ${#MISSING[@]} -gt 0 ] && [ ${#MISSING[@]} -le 10 ]; then
    echo ""
    echo "Missing:"
    for m in "${MISSING[@]}"; do
        echo "  - $m"
    done
fi

# Show running jobs
echo ""
echo "Running SLURM jobs:"
squeue -u hasana -o "%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R" | grep IQL-FC || echo "  (none)"

# If all done, suggest plotting
if [ $DONE -eq $TOTAL ]; then
    echo ""
    echo "ALL RUNS COMPLETE! Generate plots with:"
    echo "  conda activate autoiql && python plot_falsifiability.py"
fi
