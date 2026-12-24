#!/usr/bin/env bash
#
# Pacing sweep: root-p competence pacing over a ranked curriculum, every registered network,
# across CIFAR-10 and CIFAR-100, using every registered metric with both monotonic ranks
# (ascending, descending), 3-seed replication. Directly comparable against the static curriculum
# sweep (monotonic.sh) and the plain/shuffled baselines (baseline.sh) already in
# results/leaderboard.csv.

set -uo pipefail

NETWORKS=(resnet-18 resnet-34 resnet-50 resnet-101 resnet-152 vgg-11 vgg-13 vgg-16 vgg-19)
DATASETS=(cifar-10 cifar-100)
METRICS=(color-variance compression-ratio edge-density spatial-frequency wavelet-energy wavelet-entropy)
RANKS=(ascending descending)
SCHEDULE="root-p"
EPOCHS=100
SEEDS=(1 2 3)

FAILED=()

for network in "${NETWORKS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for metric in "${METRICS[@]}"; do
            for rank in "${RANKS[@]}"; do
                for seed in "${SEEDS[@]}"; do

                    label="${network} / ${dataset} / pacing / ${SCHEDULE} / ${metric} / ${rank} / seed=${seed}"
                    echo "=== Running: ${label} ==="

                    gradus train --epochs "${EPOCHS}" --seed "${seed}" "${network}" "${dataset}" \
                        pacing "${SCHEDULE}" "${metric}" "${rank}"

                    if [ $? -ne 0 ]; then
                        echo "!!! FAILED: ${label}"
                        FAILED+=("${label}")
                    fi

                done
            done
        done
    done
done

echo
echo "=== Pacing sweep complete ==="
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed runs (${#FAILED[@]}):"
    printf '  - %s\n' "${FAILED[@]}"
else
    echo "All runs completed successfully."
fi
