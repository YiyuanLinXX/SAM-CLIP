#!/bin/bash

# Run with: docker compose run --rm sam-clip bash train_demo.sh
export CUDA_VISIBLE_DEVICES="0"  # Select the host GPU in compose.yaml.

# Dataset and task
# Tasks: canopy, berry_cluster, foliage_dm, foliage_pm
# The task name must match an entry in configs/tasks.json.
task_id="foliage_pm"
dataset_dir="./datasets/foliage_pm"
checkpoint_dir="./runs/${task_id}"

# Foundation weights
sam3_weights="./weights/sam3.pt"
clip_weights="./weights/ViT-L-14.pt"
rgb_weights="./weights/convnext_tiny.pth"

# Training settings
batch_size=12
accumulate=1      # Effective batch size = batch_size * accumulate.
epochs=1000
patience=60       # Stop after this many epochs without validation improvement.
validate_every=5

# train: train/resume; smoke: quick training check; export: evaluate after training.
stage="train"

python train.py "$stage" \
    --task-id "$task_id" \
    --task-config "./configs/tasks.json" \
    --manifest "${dataset_dir}/manifest.json" \
    --weights "$sam3_weights" \
    --clip-weights "$clip_weights" \
    --rgb-weights "$rgb_weights" \
    --output "$checkpoint_dir" \
    --batch "$batch_size" \
    --accumulate "$accumulate" \
    --epochs "$epochs" \
    --patience "$patience" \
    --validate-every "$validate_every"
