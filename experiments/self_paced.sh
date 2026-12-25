#!/usr/bin/env bash
#
# Self-paced learning sweep: every registered network, across CIFAR-10 and CIFAR-100, 3-seed
# replication. No metric/rank axis - self-paced learning computes its own difficulty signal from
# the model's loss, not an external heuristic. Directly comparable against the plain/shuffled
# baselines (baseline.sh), the static curriculum sweep (monotonic.sh), and the pacing sweep
# (pacing.sh) already in results/leaderboard.csv.

set -uo pipefail

NETWORKS=(resnet-18 resnet-34 resnet-50 resnet-101 resnet-152 vgg-11 vgg-13 vgg-16 vgg-19)
DATASETS=(cifar-10 cifar-100)
EPOCHS=100
WARMUP_EPOCHS=2
MU=1.3
SEEDS=(1 2 3)

FAILED=()

for network in "${NETWORKS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for seed in "${SEEDS[@]}"; do

            label="${network} / ${dataset} / self-paced / seed=${seed}"
            echo "=== Running: ${label} ==="

            gradus train --epochs "${EPOCHS}" --seed "${seed}" "${network}" "${dataset}" \
                self-paced --warmup-epochs "${WARMUP_EPOCHS}" --mu "${MU}"

            if [ $? -ne 0 ]; then
                echo "!!! FAILED: ${label}"
                FAILED+=("${label}")
            fi

        done
    done
done

echo
echo "=== Self-paced sweep complete ==="
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed runs (${#FAILED[@]}):"
    printf '  - %s\n' "${FAILED[@]}"
else
    echo "All runs completed successfully."
fi
