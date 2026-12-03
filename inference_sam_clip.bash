#!/bin/bash

# Run with: docker compose run --rm sam-clip bash inference_sam_clip.bash
export CUDA_VISIBLE_DEVICES="0"  # Select the host GPU in compose.yaml.

# Model and input/output folders
# best.pth can be loaded directly; a converted portable checkpoint also works.
task_id="foliage_pm"
checkpoint="./runs/${task_id}/best.pth"
image_dir="./datasets/foliage_pm/images"
output_dir="./inference_results/${task_id}"  # Choose a new folder for each run.
batch_size=12

# Use the same foundation weights as training.
sam3_weights="./weights/sam3.pt"
clip_weights="./weights/ViT-L-14.pt"
rgb_weights="./weights/convnext_tiny.pth"

python inference_sam_clip.py \
    --checkpoint "$checkpoint" \
    --weights "$sam3_weights" \
    --clip-weights "$clip_weights" \
    --rgb-weights "$rgb_weights" \
    --input "$image_dir" \
    --output "$output_dir" \
    --batch "$batch_size"

# To also save probability maps, add --save-probabilities to the command above.
