#!/usr/bin/env bash
#
# Curriculum baseline sweep: every registered network, across CIFAR-10 and CIFAR-100, using every
# registered metric with both monotonic ranks (ascending, descending). 100 epochs each - directly
# comparable against the plain/shuffled baselines already in results/leaderboard.csv.

set -uo pipefail

NETWORKS=(resnet-18 resnet-34 resnet-50 resnet-101 resnet-152 vgg-11 vgg-13 vgg-16 vgg-19)
DATASETS=(cifar-10 cifar-100)
METRICS=(color-variance compression-ratio edge-density spatial-frequency wavelet-energy wavelet-entropy)
RANKS=(ascending descending)
SCOPE=(sample-wise batch-wise)
EPOCHS=100

FAILED=()

for network in "${NETWORKS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for metric in "${METRICS[@]}"; do
            for rank in "${RANKS[@]}"; do

                label="${network} / ${dataset} / ${metric} / ${rank}"
                echo "=== Running: ${label} ==="

                gradus train --epochs "${EPOCHS}" --seed 2 "${network}" "${dataset}" static "${metric}" "${rank}"

                if [ $? -ne 0 ]; then
                    echo "!!! FAILED: ${label}"
                    FAILED+=("${label}")
                fi

            done
        done
    done
done

echo
echo "=== Curriculum baseline sweep complete ==="
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed runs (${#FAILED[@]}):"
    printf '  - %s\n' "${FAILED[@]}"
else
    echo "All runs completed successfully."
fi