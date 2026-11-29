# ml-Inbetweener

3D character motion in-betweening using a **Factorized Skeletal-Temporal Conditional Flow Matching Transformer** (`KeyframeInbetweener`) trained on 100STYLE BVH data, with native continuous per-bone constraint weights, analytic 2-bone leg IK foot locking, and an interactive Blender N-panel UI.

## Key Features
- **Skeletal-Temporal Transformer (`[B, N, J, 10]`)**: Alternating **Spatial Attention** (across joints with learnable skeleton tree hop-distance bias) and **Temporal Attention** (across frames with learnable signed relative time-distance bias), modulated by style and denoising progress via AdaLN-Zero.
- **Native Continuous Per-Bone Weights (`w ∈ [0, 1]`)**: Supports `0` (free), `0 < w < 1` (soft guide trained with calibrated guide noise), and `1.0` (exact hard lock) independently per bone and root position.
- **Smooth Pose & Boundary Learning**: Curriculum keyframe-gated upper-body pose augmentation, `t`-scaled kinematic velocity/acceleration/foot-skating losses, and explicit undiluted boundary-snap losses.
- **Interactive Blender UI**: Assign Start, End, and any number of In-Between armatures with per-group or per-bone weight sliders, waypoint-aware auto duration, and optional 2-bone leg IK foot locking.

## Requirements & Installation

- **Python**: 3.10+
- **PyTorch**: 2.3+ (CUDA recommended for training and fast inference)
- **Libraries**: `torch`, `numpy`, `scipy`, `tqdm`
- **Blender**: 3.6+ *(optional, for the interactive 3D Viewport UI)*

```powershell
# 1. Install PyTorch with CUDA (pick the CUDA version matching your NVIDIA driver from https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Install remaining Python dependencies
pip install numpy scipy tqdm
```

## Dataset (100STYLE)
Download the **100STYLE** locomotion dataset (BVH files + `Frame_Cuts.csv`) from the official project page:
- **Official 100STYLE Page & Downloads**: https://www.ianxmason.com/100style/ *(Mason, Starke, & Komura, ACM I3D / PACMCGIT 2022)*

Extract the archive into a `100STYLE/` directory at the repository root so it contains the per-style BVH folders (e.g., `100STYLE/Neutral/Neutral_FW.bvh`) alongside `100STYLE/Frame_Cuts.csv`.

## Project Structure

```text
ml-Inbetweener/
├── core/                         # Core library modules
│   ├── bvh_io.py                 # BVH I/O, 6D rotations, differentiable FK
│   ├── foot_ik.py                # Post-process analytic 2-bone leg IK foot locking
│   └── model.py                  # Skeletal-Temporal KeyframeInbetweener, Spatial/Temporal Attention
├── scripts/                      # Runnable ML pipeline entrypoints
│   ├── preprocess_100style.py    # Trim, downsample (30 fps), canonicalize, compute style stride stats
│   ├── train.py                  # Skeletal-Temporal Flow Matching training, curriculum aug & snap losses
│   ├── sample.py                 # Shared ODE sampler & CLI inference (eval / custom 2-pose & 3-pose)
│   └── infer_from_blender.py     # Native continuous-weight inference backend called by Blender UI
├── blender/                      # Blender scripts & UI addon
│   ├── blender_inbetweener_ui.py # Interactive 3D Viewport N-panel UI (Start, End, N In-Betweens + weights)
│   └── blender_load_result.py    # Quick loader for CLI outputs/meta.json
├── data/                         # Preprocessed .pt datasets
├── checkpoints/                  # Saved model checkpoints
└── outputs/                      # Exported BVHs & Blender request/response metadata
```

## Quickstart

```powershell
# 1. Preprocess dataset
# Single-style Neutral (fast validation):
python scripts/preprocess_100style.py --data_dir 100STYLE --out_pt data/neutral_poc.pt --styles Neutral --movements FW SW TR1 --stride 10

# Multistyle (default 11 styles, FW/SW/TR1 locomotion clips):
python scripts/preprocess_100style.py --data_dir 100STYLE --out_pt data/multistyle_poc.pt --movements FW SW TR1 --stride 10

# 2. Train on GPU
# Fast Neutral validation (compact 4-layer model, ~1.6M params, ~4.7 GB VRAM):
python scripts/train.py --data_pt data/neutral_poc.pt --out_dir checkpoints/neutral_poc --epochs 250 --batch_size 32 --d_model 128 --n_layers 4 --n_heads 4 --val_every 10

# Full Multistyle model (5-layer model, ~4.4M params, ~8.6 GB VRAM):
python scripts/train.py --data_pt data/multistyle_poc.pt --out_dir checkpoints/multistyle_poc --epochs 250 --batch_size 32 --val_every 10

# 3. Sample from CLI
python scripts/sample.py --data_pt data/multistyle_poc.pt --ckpt checkpoints/multistyle_poc/best.pt --mode custom --style Angry --distance_m 3.0

# 4. Interactive Blender UI
# Open blender/blender_inbetweener_ui.py in Blender's Scripting tab and click Run Script (or install as Add-on).
# Then open View3D -> Sidebar (N) -> "Inbetweener", configure Dataset (.pt) & Checkpoint (.pt), and click Generate.
```
