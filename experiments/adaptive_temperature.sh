#!/usr/bin/env bash
#
# Adaptive-temperature sweep: every registered network, across CIFAR-10 and CIFAR-100, 3-seed
# replication. No metric/rank axis - difficulty comes entirely from the model's own live EL2N
# signal, not an external heuristic. Directly comparable against the plain/shuffled baselines
# (baseline.sh), the static curriculum sweep (monotonic.sh), the pacing sweep (pacing.sh), and the
# self-paced sweep (self_paced.sh) already in results/leaderboard.csv.

set -uo pipefail

# NETWORKS=(resnet-18 resnet-34 resnet-50 resnet-101 resnet-152 vgg-11 vgg-13 vgg-16 vgg-19)
NETWORKS=(resnet-18 resnet-34 resnet-50)
DATASETS=(cifar-10 cifar-100)
EPOCHS=100
INITIAL_TAU=2.0
TAU_STEP=1.5
TAU_CEILING=50.0
GRAD_VAR_THRESHOLD=0.85
GRAD_VAR_SMOOTH_WINDOW=3
REFRESH_EPOCHS=1
SEEDS=(1 2 3)

FAILED=()

for network in "${NETWORKS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for seed in "${SEEDS[@]}"; do

            label="${network} / ${dataset} / adaptive-temperature / seed=${seed}"
            echo "=== Running: ${label} ==="

            gradus train --epochs "${EPOCHS}" --seed "${seed}" "${network}" "${dataset}" \
                adaptive-temperature \
                --initial-tau "${INITIAL_TAU}" \
                --tau-step "${TAU_STEP}" \
                --tau-ceiling "${TAU_CEILING}" \
                --grad-var-threshold "${GRAD_VAR_THRESHOLD}" \
                --grad-var-smooth-window "${GRAD_VAR_SMOOTH_WINDOW}" \
                --refresh-epochs "${REFRESH_EPOCHS}"

            if [ $? -ne 0 ]; then
                echo "!!! FAILED: ${label}"
                FAILED+=("${label}")
            fi

        done
    done
done

echo
echo "=== Adaptive-temperature sweep complete ==="
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed runs (${#FAILED[@]}):"
    printf '  - %s\n' "${FAILED[@]}"
else
    echo "All runs completed successfully."
fi