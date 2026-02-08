# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

VFMF (World Modeling by Forecasting Vision Foundation Model Features) is a research codebase for generative world models that forecast future states by predicting vision foundation model (VFM) features rather than RGB pixels. The method uses autoregressive flow matching in DINO feature space with a learned VAE for compact latent representations.

Key insight: The codebase comprises two main components working together:
1. **VAE training** (`vae/`) - Learns to compress DINO features into a compact latent space
2. **World model training** (`world-model/`) - Learns to forecast future latent representations autoregressively

## Architecture

### Two-Stage Pipeline

**Stage 1: VAE Training (vae/)**
- Trains a VAE to compress high-dimensional DINO features (e.g., 1536D) into compact latents
- DINO features are extracted from pretrained DINOv2 models (frozen)
- The VAE encoder/decoder operates on DINO feature space, not RGB
- Supports both ConvNeXt and Vision Transformer architectures

**Stage 2: World Model Training (world-model/)**
- Uses the frozen VAE from Stage 1 to encode context and future frames
- Trains a masked transformer (DiT) to predict velocity fields via conditional flow matching
- Autoregressive: predicts one future latent at a time, sliding window context
- Three model variants:
  - `AutoregressiveDINOForesight` - operates directly on DINO features
  - `AutoregressiveDINOForesightPCA` - operates on PCA-reduced features
  - `AutoregressiveDINOForesightLatent` - operates on VAE latents (main approach)

### Key Components

**Feature Extraction Pipeline:**
```
RGB frames → DINOv2 (frozen) → DINO features [B,T,H,W,C] → VAE encoder → Latents [B,T,H,W,D]
```

**World Model Forward Pass:**
```
Latent context [B,T-1,H,W,D] + Noisy latent [B,1,H,W,D] + time t → Transformer → Velocity field
```

**Conditional Flow Matching (CFM):**
- Samples time t ~ Uniform(0,1)
- Constructs noisy latent: x_t = (1-t)*x_0 + t*x_1 (linear interpolation)
- Regresses velocity: v = x_1 - x_0
- Loss: MSE(predicted_velocity, true_velocity)

**Inference (sampling):**
- Integrates ODE using torchdiffeq (Euler or other methods)
- Slides window autoregressively to generate multiple future frames

## Environment Setup

```bash
conda env create -f environment.yml
conda activate dino_foresight
```

The environment includes:
- PyTorch 2.8.0 with CUDA 12.6
- PyTorch Lightning 2.5.3
- Hydra for configuration management
- DINOv2 loaded via torch.hub
- torchdiffeq for ODE integration

## Training

### VAE Training (Stage 1)

VAE training code is not included in this release but checkpoints are provided. The VAE learns to compress DINO features channel-wise.

### World Model Training (Stage 2)

Training uses Hydra for configuration. Configs are in `world-model/configs/`.

**Launch training:**
```bash
# Set environment variables for config
export CONFIG_PATH="/path/to/vfmf/world-model/configs/cityscapes"
export CONFIG_NAME="dino_foresight_cfm_4x_accum_4x_wandb_latent_variable_length_large_vae.yaml"

# Single GPU
python world-model/train.py

# Multi-GPU with DDP (automatically detected)
torchrun --nproc_per_node=<num_gpus> world-model/train.py
```

**Key training parameters:**
- `training.effective_batch_size`: Total batch size across all GPUs and accumulation steps
- `training.accumulation_steps`: Gradient accumulation steps
- `training.mixed_precision`: Enable bfloat16 mixed precision
- `model.sequence_length`: Number of frames in the sequence
- `recipe.name`: "dino_foresight" (fixed length) or "dino_foresight_variable_length"
- `recipe.min_sequence_length` / `recipe.max_sequence_length`: For variable-length training

**Configuration structure:**
- `world-model/configs/<dataset>/` - Dataset-specific configs
- `world-model/configs/<dataset>/data/` - Dataset configs
- `world-model/configs/<dataset>/model/` - Model architecture configs
- `world-model/configs/<dataset>/training/` - Training hyperparameters
- `world-model/configs/<dataset>/transforms/` - Data augmentation
- `world-model/configs/<dataset>/vae/` - VAE checkpoint and config references

**Checkpoints and logging:**
- Checkpoints saved to `cfg.experiment_path / cfg.name / checkpoints/`
- Samples saved to `cfg.experiment_path / cfg.name / samples/`
- WandB logging controlled by `cfg.training.wandb`

**Resuming training:**
Add a `resume` section to the config:
```yaml
resume:
  ckpt: /path/to/checkpoint.pt
  wandb: true  # Resume WandB run
  reset_lr: 0.0001  # Optional: reset learning rate
```

## Inference

Use the demo notebooks for inference:

1. **Download checkpoints** from [HuggingFace](https://huggingface.co/Gabrijel/vfmf)
2. **Open demo notebook:**
   - `world-model/cityscapes_demo.ipynb` - Cityscapes dataset demo
   - `world-model/kubric_demo.ipynb` - Kubric dataset demo
3. **Configure paths** in the first cell:
   ```python
   REPO_PATH = "/absolute/path/to/vfmf"
   CKPTS_PATH = "/absolute/path/to/checkpoints"
   ```
4. Run all cells to generate forecasts

The notebooks demonstrate:
- Loading pretrained world models
- Running autoregressive forecasting
- Decoding latents back to DINO features
- Routing features to task-specific decoders (segmentation, depth, normals, RGB)

## Datasets

**Cityscapes** (`world-model/datasets/cityscapes.py`):
- Video sequences from Cityscapes driving dataset
- Expects `leftImg8bit_sequence` directory structure
- Organized by city and sequence

**Kubric** (`world-model/datasets/kubric.py`):
- Synthetic dataset with known ground truth
- MOVi-A variant commonly used

**Data loading:**
- `recipe.py` defines sampling strategies (frame skip, sequence length)
- Training: random temporal sampling with variable frame skip (1-3)
- Validation: fixed temporal sampling for reproducibility

## Code Organization

- `world-model/train.py` - Main training script with DDP support
- `world-model/models/` - Model implementations
  - `autoregressive_dino_foresight*.py` - World model variants
  - `dino_foresight_dit.py` - Masked transformer backbone
  - `vae/` - VAE architectures
  - `dino_rgb_decoder.py` - Decode features to RGB
  - `dpt.py`, `dpt_head.py` - Dense Prediction Transformer for depth/normals
- `world-model/datasets/` - Dataset implementations
- `world-model/recipe.py` - Data sampling strategies
- `world-model/transforms.py` - Data augmentation
- `world-model/visualization.py` - PCA visualization utilities
- `world-model/ddp.py` - Distributed training utilities
- `world-model/scheduler.py` - Learning rate schedulers
- `world-model/notebook_utils.py` - Helper functions for notebooks

## Important Implementation Details

**VAE latent normalization:**
- VAE outputs are normalized using dataset statistics (mean/std per channel)
- Statistics stored in `.npy` files referenced in configs (`vae.latent_dist_stats_path`)
- Normalization critical for stable training

**Autoregressive forecasting:**
- Fixed-length sliding window (e.g., 5 frames context → predict 1 future)
- Old context popped, new prediction appended for next step
- Window size: `model.sequence_length - 1` context frames

**Mixed precision training:**
- Feature extraction runs in fp32 (frozen DINOv2)
- Autocast context wraps transformer forward pass in bfloat16
- VAE encoding runs with `torch.inference_mode()` and `no_grad`

**Gradient accumulation:**
- Loss scaled by `1 / accumulation_steps`
- Optimizer step only on `step % accumulation_steps == 0`

**EMA model:**
- Exponential moving average with decay 0.9999
- Updated every optimizer step
- Saved alongside main model in checkpoints

## Acknowledgements

This codebase builds on:
- **DINO-Foresight**: Feature forecasting baseline
- **VGGT**: Video generation architecture patterns
