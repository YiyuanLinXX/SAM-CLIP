#!/bin/bash

# Evaluate saved predictions: docker compose run --rm sam-clip bash eval_all.bash
# This script does not need a GPU.
task_id="foliage_pm"
dataset_dir="./datasets/foliage_pm"
prediction_dir="./inference_results/${task_id}"
split="test"  # train, val or test
output_file="${prediction_dir}/metrics.json"

python utils/eval_all.py \
    --task-id "$task_id" \
    --task-config "./configs/tasks.json" \
    --manifest "${dataset_dir}/manifest.json" \
    --predictions "$prediction_dir" \
    --split "$split" \
    --output "$output_file"
