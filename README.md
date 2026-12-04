# SAM-CLIP
[Yiyuan Lin](https://yiyuanlinxx.github.io/), Zachary Dashner, Ana Jimenez, Dustin Wilkerson, [Lance Cadle-Davidson](https://cals.cornell.edu/people/lance-cadle-davidson), [Summaira Riaz](https://vitisgen3.umn.edu/summaira-riaz), [Yu Jiang](https://cals.cornell.edu/people/yu-jiang)

[[**`Paper`**](https://doi.org/10.1016/j.aiia.2026.09.006)] [[**`Dataset`**](https://cornell.app.box.com/folder/359649298815?s=qkofzu5b24hqkev6y9raga9t9ihoc5l1)] [[**`BibTex`**](#citation)] [[**`Docker`**](https://github.com/YiyuanLinXX/SAM-CLIP/tree/docker-release#readme)]

---

This is the official implementation of **SAM-CLIP**, introduced in our paper [Integrating Large Multi-Modal Models for Automated Powdery Mildew Phenotyping in Grapevines](https://doi.org/10.1016/j.aiia.2026.09.006). SAM-CLIP combines segmentation and vision-language models for grapevine phenotyping under field conditions.

> [!IMPORTANT]
>
> The current version extends the method with **SAM3 encoder and decoder adapters, dense CLIP feature fusion, an RGB detail decoder, and Wiener–Bayes feedback**. It supports task-specific binary segmentation and combines full-image context with local image detail. SAM3 and CLIP foundation weights remain frozen, while their adapters, the RGB encoder/decoder, fusion layers, and feedback modules are trained.
>

<p align="center">
  <img src="assets/model_arch.png" width="80%" />
  <br />
  <em>SAM-CLIP architecture presented in the original paper.</em>
</p>

The imagery datasets were collected by our autonomous phenotyping robot [PPBv2](https://yiyuanlinxx.github.io/robots/ppbv2), which is designed for high-throughput phenotyping in field environments and optimized for tasks such as disease phenotyping, supporting precise spatiotemporal mapping of phenotypic traits.

## Docker deployment

The [**`docker-release` branch**](https://github.com/YiyuanLinXX/SAM-CLIP/tree/docker-release) provides the Docker workflow for the original SAM-CLIP implementation. Follow that branch's [README](https://github.com/YiyuanLinXX/SAM-CLIP/blob/docker-release/README.md) when using it. For the updated SAM3-based version, use the environment and commands below.

## Pre-requisites

**Environment Setup**

Use Python 3.12 and a CUDA-capable NVIDIA GPU. Dependencies are listed in `requirements.txt`.

We recommend using **Conda**:

```bash
conda env create -f environment.yml
conda activate wb_sam_clip
```

You can also install the dependencies in an existing Python 3.12 environment:

```bash
python -m pip install -r requirements.txt
```

PyTorch and torchvision must use matching CUDA builds. The current configuration uses PyTorch 2.10.0 and torchvision 0.25.0. Each training or inference process uses one GPU, selected in the corresponding shell script.

## Pretrained foliage PM inference

After setting up the environment, download `foliage_pm.pth` from the foliage PM entry on the [Releases page](https://github.com/YiyuanLinXX/SAM-CLIP/releases) and place it in `ckpt/`. This checkpoint segments **powdery mildew lesions on grapevine leaves**. It is not a berry disease or general disease model.

Download the three matching [foundation weights](#foundation-weights) separately. The task checkpoint contains trained adapters, RGB/fusion/feedback parameters, prompts, and the selected threshold; it does not include the frozen SAM3 and CLIP parameters.

```text
ckpt/foliage_pm.pth
weights/sam3.pt
weights/ViT-L-14.pt
weights/convnext_tiny.pth
```

Run from the repository root, replacing the input path and GPU as needed:

```bash
CUDA_VISIBLE_DEVICES=0 python inference_sam_clip.py \
    --checkpoint ./ckpt/foliage_pm.pth \
    --weights ./weights/sam3.pt \
    --clip-weights ./weights/ViT-L-14.pt \
    --rgb-weights ./weights/convnext_tiny.pth \
    --input ./images \
    --output ./inference_results/foliage_pm \
    --batch 4
```

`--input` accepts one image or a directory. No masks, dataset manifest, or training step are needed for inference. Outputs are original-resolution binary masks named `<image_filename>.mask.png`, with `255` indicating a lesion. Add `--save-probabilities` for probability maps, or reduce `--batch` if GPU memory is insufficient. The batch size controls how many local views are processed together. Use a new output directory for each run.

Alternatively, set `checkpoint="./ckpt/foliage_pm.pth"` and your input/output paths in `inference_sam_clip.bash`, then run `bash inference_sam_clip.bash`.

The released foliage PM model was trained on 137 images, including the former test split, and selected using a separate 35-image validation split. It has no independent test score for this training run. Prompts and the validation-selected threshold are loaded automatically. Foundation checksums are verified when loading; use the exact versions recorded in the Release metadata.

## Getting Started

### Step 1: Dataset and Model Weights Preparation

Prepare your image-mask pairs under the following structure:

```text
datasets/
└── foliage_pm/
    ├── images/
    │   ├── sample_001.png
    │   └── sample_002.png
    ├── masks/
    │   ├── sample_001_mask.png
    │   └── sample_002_mask.png
    ├── train.csv
    ├── val.csv
    ├── test.csv
    └── groups.json
```

Image and mask filenames may differ. Each CSV file has **no header** and contains paths relative to the dataset directory:

```csv
images/sample_001.png,masks/sample_001_mask.png
images/sample_002.png,masks/sample_002_mask.png
```

Masks are single-channel images: `0` for background and `1` or `255` for foreground. The current training interface supports binary masks without an ignore label.

Keep crops from the same source image in the same split. In `groups.json`, assign every image listed in the three CSV files to its source group. For example, two crops from one frame share a group:

```json
{
  "images/sample_001.png": "frame_001",
  "images/sample_002.png": "frame_001"
}
```

Create the dataset manifest once before training:

```bash
python datasets/prepare_manifest.py \
    --dataset-root ./datasets/foliage_pm \
    --train-csv ./datasets/foliage_pm/train.csv \
    --val-csv ./datasets/foliage_pm/val.csv \
    --test-csv ./datasets/foliage_pm/test.csv \
    --groups ./datasets/foliage_pm/groups.json \
    --task-id foliage_pm \
    --output ./datasets/foliage_pm/manifest.json
```

This checks image/mask alignment, binary labels, and source-group/image-duplicate separation while preserving the supplied splits. When preparing several tasks with shared images, use consistent source-group IDs and split assignments across tasks. Check the combined manifests with:

```bash
python datasets/audit_manifests.py datasets/foliage_pm/manifest.json datasets/foliage_dm/manifest.json
```

#### Foundation weights

Place the following foundation weights in `weights/`:

| File | Model | Source |
| --- | --- | --- |
| `sam3.pt` | SAM3 | [Official SAM3 repository](https://github.com/facebookresearch/sam3) |
| `ViT-L-14.pt` | OpenAI CLIP ViT-L/14 | [Official CLIP repository](https://github.com/openai/CLIP) |
| `convnext_tiny.pth` | ConvNeXt Tiny, ImageNet-1K V1 | torchvision |

Obtain SAM3 weights through the official project's checkpoint access procedure. CLIP and RGB weights can be downloaded using their official loaders:

```python
import clip
import torch
from torchvision.models import ConvNeXt_Tiny_Weights

clip.load("ViT-L/14", device="cpu", download_root="weights")
torch.hub.download_url_to_file(
    ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url,
    "weights/convnext_tiny.pth",
)
```

Use CLIP **ViT-L/14**, not the separately trained ViT-L/14@336px checkpoint. Inference requires the same foundation files used during training. Checkpoints from the original SAM-based implementation are not interchangeable with this version.

### Step 2: Training

1. Edit `train_demo.sh` to set the GPU, task, dataset directory, weight paths, and training parameters. Run scripts from the repository root with the Python environment activated. All command-line options are listed in `cfg.py`.

| Configuration | Script variable | Default | Note |
| --- | --- | --- | --- |
| GPU | `CUDA_VISIBLE_DEVICES` | `0` | Select one GPU |
| Task | `task_id` | `foliage_pm` | Must match an entry in `configs/tasks.json` |
| Dataset directory | `dataset_dir` | `./datasets/foliage_pm` | Contains `manifest.json` |
| Checkpoint directory | `checkpoint_dir` | `./runs/foliage_pm` | Saves best/latest checkpoints and training progress |
| Batch size | `batch_size` | `12` | Reduce for GPUs with less memory |
| Gradient accumulation | `accumulate` | `1` | Effective batch size is `batch_size × accumulate` |
| Maximum epochs | `epochs` | `1000` | Maximum training budget |
| Early stopping | `patience` | `60` | Epochs without a better validation score |
| Validation interval | `validate_every` | `5` | Also validates at initialization, epoch 1, and stopping boundaries |
| Action | `stage` | `train` | `train`, `smoke`, or `export` |

Task prompts are configured in `configs/tasks.json`. Examples are included for `canopy`, `berry_cluster`, `foliage_dm`, and `foliage_pm`; additional binary tasks can use the same model structure. Leaf disease prompts explicitly identify lesions on grapevine leaves.

Training includes random flips, quarter-turn rotations, brightness/contrast/saturation changes, and a 50/50 mixture of full-image and local-tile views. Geometric transforms are synchronized with the masks.

2. Run the training script:

```bash
bash train_demo.sh
```

To check the setup before a long run, set `stage="smoke"` and run the same script, then change it back to `stage="train"`. Repeating the training command with the same configuration and output directory resumes from the latest saved checkpoint.

The selected model is saved as `best.pth`; `latest.pth` stores the state for resuming training. Checkpoint and foreground-threshold selection use the validation set.

### Step 3: Inference & Evaluation

1. Edit `inference_sam_clip.bash` to set `checkpoint`, `image_dir`, `output_dir`, GPU, and the three foundation-weight paths. The default checkpoint is `./runs/foliage_pm/best.pth`.

```bash
bash inference_sam_clip.bash
```

The input can be a single image or a directory of images. The task prompts and foreground threshold are loaded from the checkpoint. Masks are saved at the original image size as `<image_filename>.mask.png` with values `0` and `255`. Choose a new output directory for each run. Add `--save-probabilities` to the Python command to also save probability maps.

2. Edit `eval_all.bash` to set `task_id`, `dataset_dir`, `prediction_dir`, and `split`, then run:

```bash
bash eval_all.bash
```

The evaluator reports image-mean foreground IoU, pooled foreground IoU, foreground Dice, and foreground/background mIoU. Results are printed and saved to `output_file`. The prediction directory must contain the images required by the chosen split. Folder inference is non-recursive; image basenames must be unique for evaluation.

After training has finished, the selected model can also be evaluated directly on its validation and test splits: set `stage="export"` in `train_demo.sh`, keep the other settings unchanged, and run the script. This saves predictions and metrics using the validation-selected checkpoint and threshold.

To prepare a compact task checkpoint for sharing, optionally run:

```bash
python tools/export_checkpoint.py \
    --checkpoint ./runs/foliage_pm/best.pth \
    --output ./ckpt/foliage_pm.pth
```

Both the training checkpoint and the exported task checkpoint can be used for inference. The exported checkpoint still requires the three matching foundation-weight files.

## Acknowledgement

The original SAM-CLIP implementation was developed on top of the [finetuneSAM](https://github.com/mazurowski-lab/finetune-SAM) codebase, with major modifications to support:

- Multi-modal input
- CLIP-based image and text embeddings
- Unified backbone with parameter-efficient finetuning
- Specialized datasets in high-throughput plant phenotyping

Other foundations for this codebase:

1. [SAM](https://github.com/facebookresearch/segment-anything)
2. [MobileSAM](https://github.com/ChaoningZhang/MobileSAM)
3. [MedSAM](https://github.com/bowang-lab/MedSAM)
4. [Medical SAM Adapter](https://github.com/KidsWithTokens/Medical-SAM-Adapter)
5. [LoRA for SAM](https://github.com/JamesQFreeman/Sam_LoRA)
6. [SAM3](https://github.com/facebookresearch/sam3)
7. [CLIP](https://github.com/openai/CLIP)
8. [torchvision](https://github.com/pytorch/vision)



## **Citation**

Please cite our paper if you find our codes or paper helpful

```bibtex
@article{LIN2026,
  title = {Integrating large multi-modal models for automated powdery mildew phenotyping in grapevines},
  journal = {Artificial Intelligence in Agriculture},
  year = {2026},
  issn = {2589-7217},
  doi = {https://doi.org/10.1016/j.aiia.2026.09.006},
  url = {https://www.sciencedirect.com/science/article/pii/S2589721726001157},
  author = {Yiyuan Lin and Zachary Dashner and Ana Jimenez and Dustin Wilkerson and Lance Cadle-Davidson and Summaira Riaz and Yu Jiang},
  keywords = {Large multi-modal model, Foundation model, Grape powdery mildew, High-throughput phenotyping, Semantic segmentation, SAM, CLIP, QTL analysis, Precision viticulture, Vineyard management}
}

@inproceedings{linEffectiveIntegrationVision2024,
  title = {Effective Integration of Vision Foundational Models for Semantic Segmentation to Quantify Grape Foliage Powdery Mildew Infection},
  booktitle = {2024 ASABE Annual International Meeting},
  author = {Lin, Yiyuan and Underhill, Anna and Cadle-Davidson, Lance and Jimenez, Ana and Riaz, Summaira and Jiang, Yu},
  year = 2024,
  series = {ASABE Paper No. 2401108},
  pages = {1-12},
  publisher = {ASABE},
  address = {St. Joseph, MI},
  doi = {10.13031/aim.202401108},
  keywords = {CLIP,Computer Vision,Powdery Mildew,SAM,Semantic Segmentation,Vineyard Management.}
}
```

