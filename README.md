# 🚗💥 CrashGen

> **Synthetic Crash Video Generation for Autonomous Vehicle Data Augmentation**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20%2F%20In%20Progress-orange)]()

CrashGen is a research project for generating **photorealistic synthetic crash videos** using Stable Diffusion XL (SDXL) and Stable Video Diffusion (SVD-XT), fine-tuned with LoRA adapters on real-world crash footage. The goal is to augment autonomous vehicle (AV) training datasets with rare, high-risk edge cases that are difficult and dangerous to collect in the real world.

---

## 📋 Table of Contents

- [Motivation](#motivation)
- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Training Pipeline](#training-pipeline)
- [Evaluation](#evaluation)
- [Known Limitations](#known-limitations)
- [Related Work](#related-work)
- [Roadmap](#roadmap)
- [Citation](#citation)

---

## Motivation

Crash scenarios represent a critical long-tail distribution problem in autonomous driving. Real-world crash data is:

- **Scarce** — large-scale labeled crash datasets are extremely limited
- **Imbalanced** — crash events account for < 0.01% of typical AV driving data
- **Ethically constrained** — intentionally staging crashes for data collection is unsafe

Synthetic data generation offers a scalable alternative. CrashGen leverages state-of-the-art generative video models to produce diverse crash scenarios (rear-end, side-impact, pedestrian near-miss, intersection collisions) that can be used to:

1. Augment perception model training data
2. Stress-test AV safety systems
3. Support simulation-to-real (Sim2Real) transfer research

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        CrashGen Pipeline                        │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌───────────────────┐  │
│  │  Text Prompt  │───▶│  SDXL + LoRA │───▶│  Keyframe Image   │  │
│  │  (scenario)   │    │  (fine-tuned)│    │  (crash scene)    │  │
│  └──────────────┘    └──────────────┘    └────────┬──────────┘  │
│                                                   │             │
│                                          ┌────────▼──────────┐  │
│                                          │   SVD-XT + LoRA   │  │
│                                          │ (video generation) │  │
│                                          └────────┬──────────┘  │
│                                                   │             │
│  ┌────────────────────────────────────────────────▼──────────┐  │
│  │           Synthetic Crash Video (14–25 frames @ 6 fps)    │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### Core Components

| Component | Model | Role |
|-----------|-------|------|
| Image Generator | Stable Diffusion XL (SDXL) | Generates crash scene keyframes from text prompts |
| Video Generator | Stable Video Diffusion XT (SVD-XT) | Animates keyframes into temporally coherent video clips |
| Fine-tuning Method | LoRA (Low-Rank Adaptation) | Domain adaptation to crash footage distribution |
| Compute Target | NVIDIA A100 / HPC Cluster | Training & inference |

---

## Project Structure

```
CrashGen/
├── configs/
│   ├── sdxl_lora.yaml          # SDXL LoRA training config
│   └── svd_lora.yaml           # SVD-XT LoRA training config
├── data/
│   ├── raw/                    # Raw crash video clips
│   ├── frames/                 # Extracted keyframes
│   └── processed/              # Preprocessed training data
├── models/
│   ├── checkpoints/            # Saved LoRA weights
│   └── base/                   # Base model symlinks (not tracked)
├── scripts/
│   ├── preprocess.py           # Video-to-frame extraction pipeline
│   ├── train_sdxl_lora.py      # SDXL LoRA fine-tuning
│   ├── train_svd_lora.py       # SVD-XT LoRA fine-tuning
│   ├── generate.py             # Inference pipeline (text → video)
│   └── evaluate.py             # FVD, FID, CLIP-score evaluation
├── notebooks/
│   ├── data_exploration.ipynb
│   └── generation_demo.ipynb
├── outputs/
│   └── videos/                 # Generated crash video samples
├── requirements.txt
├── environment.yml
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (NVIDIA GPU with ≥ 24 GB VRAM recommended)
- `git-lfs` for model weight management

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/CrashGen.git
cd CrashGen

# 2. Create conda environment
conda env create -f environment.yml
conda activate crashgen

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download base models (requires ~30 GB disk space)
python scripts/download_models.py \
    --sdxl stabilityai/stable-diffusion-xl-base-1.0 \
    --svd stabilityai/stable-video-diffusion-img2vid-xt
```

### Key Dependencies

```
torch>=2.1.0
diffusers>=0.25.0
transformers>=4.36.0
peft>=0.7.0          # LoRA support
accelerate>=0.25.0
xformers             # Memory-efficient attention
opencv-python
decord               # Fast video loading
einops
```

---

## Usage

### Generate a Crash Video (Inference)

```bash
python scripts/generate.py \
    --prompt "A sedan runs a red light and collides with an SUV at an urban intersection, dashcam perspective" \
    --sdxl_lora models/checkpoints/sdxl_crash_lora.safetensors \
    --svd_lora  models/checkpoints/svd_crash_lora.safetensors \
    --num_frames 25 \
    --fps 6 \
    --output outputs/videos/sample_001.mp4
```

### Batch Generation

```bash
python scripts/generate.py \
    --prompt_file configs/prompts/intersection_scenarios.txt \
    --output_dir outputs/videos/batch_001/ \
    --num_videos 50
```

### Scenario Prompt Examples

```
"Rear-end collision on a highway, forward-facing dashcam, rain conditions"
"Pedestrian stepping into crosswalk, vehicle fails to brake, urban setting, daytime"
"Side-swipe collision during lane change on a multi-lane road, overcast weather"
"T-bone collision at a suburban intersection, from a bird's-eye perspective"
```

---

## Training Pipeline

### Step 1: Data Preprocessing

```bash
# Extract frames from crash video clips
python scripts/preprocess.py \
    --input_dir data/raw/ \
    --output_dir data/frames/ \
    --fps 6 \
    --resolution 1024x576
```

### Step 2: Fine-tune SDXL on Crash Keyframes

```bash
accelerate launch scripts/train_sdxl_lora.py \
    --model_name_or_path stabilityai/stable-diffusion-xl-base-1.0 \
    --train_data_dir data/frames/ \
    --output_dir models/checkpoints/sdxl_lora/ \
    --resolution 1024 \
    --rank 16 \
    --learning_rate 1e-4 \
    --num_train_epochs 50 \
    --train_batch_size 2 \
    --mixed_precision fp16
```

### Step 3: Fine-tune SVD-XT on Crash Video Clips

```bash
accelerate launch scripts/train_svd_lora.py \
    --model_name_or_path stabilityai/stable-video-diffusion-img2vid-xt \
    --train_data_dir data/processed/ \
    --output_dir models/checkpoints/svd_lora/ \
    --num_frames 25 \
    --rank 8 \
    --learning_rate 5e-5 \
    --num_train_epochs 30 \
    --mixed_precision bf16
```

### HPC / SLURM Example

```bash
sbatch scripts/slurm/train_svd.sh
```

```bash
# scripts/slurm/train_svd.sh
#!/bin/bash
#SBATCH --job-name=crashgen_svd
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=80G
#SBATCH --time=24:00:00

conda activate crashgen
accelerate launch --multi_gpu scripts/train_svd_lora.py ...
```

---

## Evaluation

CrashGen is evaluated using standard generative video metrics:

| Metric | Description | Tool |
|--------|-------------|------|
| **FVD** | Fréchet Video Distance — temporal realism vs. real crash clips | `scripts/evaluate.py` |
| **FID** | Fréchet Inception Distance — keyframe visual quality | `scripts/evaluate.py` |
| **CLIP Score** | Prompt-to-video semantic alignment | `scripts/evaluate.py` |
| **Temporal Coherence** | Frame-to-frame optical flow consistency | `scripts/evaluate.py` |

```bash
python scripts/evaluate.py \
    --real_dir data/raw/ \
    --generated_dir outputs/videos/batch_001/ \
    --metrics fvd fid clip_score temporal
```

---

## Known Limitations

> This project is active research. The following limitations are known and under investigation:

- **Temporal incoherence**: SVD-XT sometimes produces flickering artifacts or object discontinuities across frames, especially during high-motion crash events. Addressed by increasing LoRA rank and motion conditioning strength.
- **OOM on constrained hardware**: SVD-XT inference at 25 frames requires ~22 GB VRAM. Enable `xformers` and `--enable_cpu_offload` as fallback.
- **Domain gap**: Generated videos may not fully capture post-impact physics (deformation, debris). Physics-based compositing is a planned enhancement.
- **Dataset size**: Fine-tuning quality is limited by the relatively small size of available labeled crash footage.

---

## Related Work

- [Ctrl-Crash](https://github.com/...) — Controllable crash video generation with layout conditioning (explored as potential integration path)
- [Stable Video Diffusion](https://stability.ai/news/stable-video-diffusion-open-ai-video-model) — Base video generation model
- [DriveDreamer](https://drivedreamer.github.io/) — World model for autonomous driving scenarios
- [MagicDrive](https://gaoruiyuan.com/magicdrive/) — Street-view generation with 3D geometry control
- [DALL-E for AV](https://arxiv.org/...) — Synthetic scene generation for perception training

---

## Roadmap

- [x] SDXL LoRA fine-tuning on crash keyframes
- [x] SVD-XT baseline inference pipeline
- [ ] SVD-XT LoRA fine-tuning (in progress)
- [ ] Ctrl-Crash integration for layout-guided generation
- [ ] Temporal consistency post-processing
- [ ] Automated YOLO-based crash verification filter
- [ ] Public dataset release (curated synthetic clips)
- [ ] Integration with AV simulation environments (CARLA, nuScenes)

---

## Citation

If you use CrashGen in your research, please cite:

```bibtex
@misc{crashgen2025,
  author       = {Nida, [Last Name]},
  title        = {CrashGen: Synthetic Crash Video Generation for Autonomous Vehicle Data Augmentation},
  year         = {2025},
  howpublished = {\url{https://github.com/<your-username>/CrashGen}},
  note         = {MS Research Project, Northeastern University}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

> **Note:** Base models (SDXL, SVD-XT) are subject to their respective licenses from Stability AI. This repository contains only fine-tuning code and does not redistribute base model weights.

---

<p align="center">
  Built for autonomous vehicle safety research · Northeastern University · Silicon Valley Campus
</p>
