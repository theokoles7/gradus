#!/usr/bin/env bash
#
# Baseline sweep: every registered network, across CIFAR-10, CIFAR-100, and ImageNet-1k, in both
# the default (no shuffle) and shuffled configurations. 100 epochs each. No curriculum/policy
# arguments - these are the two baselines everything else gets compared against. True ImageNet is
# excluded for now.

set -uo pipefail

# NETWORKS=(resnet-18 resnet-34 resnet-50 resnet-101 resnet-152 vgg-11 vgg-13 vgg-16 vgg-19)
NETWORKS=(vgg-11 vgg-13 vgg-16 vgg-19)
# DATASETS=(cifar-10 cifar-100 imagenet-1k)
DATASETS=(cifar-10 cifar-100)
EPOCHS=100

FAILED=()

for network in "${NETWORKS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for shuffle in "" "--shuffle"; do

            # Only ImageNet-1k's real JPEG decode/resize cost justifies worker overhead - CIFAR
            # is small/fast enough that spawning workers each epoch costs more than it saves.
            max_workers=0
            [ "${dataset}" = "imagenet-1k" ] && max_workers=12

            label="${network} / ${dataset} / $( [ -n "${shuffle}" ] && echo shuffled || echo default )"
            echo "=== Running: ${label} ==="

            gradus train --epochs "${EPOCHS}" "${network}" "${dataset}" --max-workers "${max_workers}" ${shuffle}

            if [ $? -ne 0 ]; then
                echo "!!! FAILED: ${label}"
                FAILED+=("${label}")
            fi

        done
    done
done

echo
echo "=== Baseline sweep complete ==="
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed runs (${#FAILED[@]}):"
    printf '  - %s\n' "${FAILED[@]}"
else
    echo "All runs completed successfully."
fi
