# ml-Inbetweener

3D character motion in-betweening using a **Temporal Conditional Flow Matching Transformer** (`KeyframeInbetweener`, `flat_temporal_v2`) trained on 100STYLE BVH data, with native continuous per-bone constraint weights, signed relative temporal attention, smooth boundary easing, anatomical-pole 2-bone leg IK foot locking, and an interactive Blender N-panel UI.

## Key Features
- **Full-Body Temporal Transformer (`[B, N, D]`, `16.48M` params)**: Fuses all 23 joints per frame for coherent whole-body locomotion rhythm, with signed **relative temporal distance bias** (`Δt ∈ [-16, +16]`) and AdaLN-Zero style + progress conditioning.
- **Native Continuous Per-Bone Weights (`w ∈ [0, 1]`)**: Supports `0` (free), `0 < w < 1` (soft guide trained with calibrated guide noise), and `1.0` (exact hard lock) independently per bone and root position across interior keyframes and optional **End Pose Weights** (25% of training clips use soft/free-leg or partial End Poses).
- **Modular Losses & Curriculum Augmentation**: Individual weighted loss functions (`core/losses.py`) covering normalized reconstruction, FK position, `t`-scaled velocity/acceleration/rotation-velocity, planted foot skating, and undiluted boundary-snap seam losses, paired with keyframe-gated upper-body pose augmentation (`core/synthetic_data.py`).
- **Clean Post-Processing**: Raised-cosine **Smooth Boundary Easing** (inertialization) at hard-locked seams plus **velocity-gated 2-bone Foot-Lock IK** with an anatomical knee hinge pole and pull/reach safety clamps.
- **Interactive Blender UI**: Assign Start, End (with optional body-group weights), and any number of In-Between armatures with per-group or per-bone weight sliders, waypoint-aware Auto Duration + **Timing Scale**, Smooth Boundary Easing, and Foot-Lock IK.

## Architecture & Training Pipeline

### Model Architecture (`KeyframeInbetweener`)
![KeyframeInbetweener Architecture](docs/architecture.jpg)

### Flow Matching Training Loop & Modular Losses
![Flow Matching Training Loop](docs/training_loop.jpg)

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

Movement codes in 100STYLE: `FW` (Forward Walk), `FR` (Forward Run), `BW` (Backward Walk), `BR` (Backward Run), `SW` (Sidestep Walk), `SR` (Sidestep Run), `ID` (Idle), `TR1` (Transitions / Turns / Start-Stop).

## Project Structure

```text
ml-Inbetweener/
├── core/                         # Core DCC-agnostic library modules
│   ├── bvh_io.py                 # BVH I/O, 6D rotations, differentiable FK
│   ├── chaining.py               # Sliding-window chaining, PCHIP path spline & overlap stitching
│   ├── foot_ik.py                # Velocity-gated analytic 2-bone leg IK with anatomical knee pole
│   ├── inference.py              # DCC-agnostic inference engine (single-window, chaining, easing, BVH/JSON export)
│   ├── losses.py                 # Modular weighted reconstruction, kinematic, foot & seam losses
│   ├── model.py                  # KeyframeInbetweener, StyledTemporalBlock, TemporalSelfAttention
│   └── synthetic_data.py         # Body groups, continuous mask/weight sampling, pose augmentation
├── scripts/                      # Runnable ML pipeline entrypoints
│   ├── preprocess_100style.py    # Trim, downsample (30 fps), canonicalize, compute style stride stats
│   ├── train.py                  # Flow Matching training, validation & checkpointing loop
│   ├── sample.py                 # Shared ODE sampler & CLI inference (eval / custom 2-pose & 3-pose)
│   └── infer_dcc.py              # Thin DCC CLI wrapper (--request / --list_styles) for Blender, Maya, etc.
├── blender/                      # Blender scripts & UI addon
│   ├── blender_inbetweener_ui.py # Interactive 3D Viewport N-panel UI (Start, End, N In-Betweens + weights)
│   └── blender_load_result.py    # Quick loader for CLI outputs/meta.json
├── docs/                         # Architecture and training pipeline diagrams
├── data/                         # Preprocessed .pt datasets
├── checkpoints/                  # Saved model checkpoints
└── outputs/                      # Exported BVHs & Blender request/response metadata
```

## Quickstart

```powershell
# 1. Preprocess dataset
# Fast single-style Neutral test:
python scripts/preprocess_100style.py --data_dir 100STYLE --out_pt data/neutral_poc.pt --styles Neutral --movements FW SW TR1 --stride 10

# Multistyle subset (default 11 styles):
python scripts/preprocess_100style.py --data_dir 100STYLE --out_pt data/multistyle_poc.pt --stride 10

# Full 100STYLE (all 100 styles, all 8 movements: FW, FR, BW, BR, SW, SR, ID, TR1):
python scripts/preprocess_100style.py --data_dir 100STYLE --out_pt data/full_100style.pt --styles ALL --window 120 --stride 30

# 2. Train on GPU (~16.48M params; auto-streams datasets > 1 GB from CPU RAM)
# Multistyle subset:
python scripts/train.py --data_pt data/multistyle_poc.pt --out_dir checkpoints/multistyle_poc --epochs 300 --batch_size 128 --val_every 10

# Full 100STYLE (~1.5h on RTX 3080 Ti at --stride 30):
python scripts/train.py --data_pt data/full_100style.pt --out_dir checkpoints/full_100style --epochs 150 --batch_size 128 --val_every 5

# 3. Sample from CLI
python scripts/sample.py --data_pt data/full_100style.pt --ckpt checkpoints/full_100style/best.pt --mode custom --style Angry --distance_m 3.0

# 4. Interactive Blender UI
# Open blender/blender_inbetweener_ui.py in Blender's Scripting tab and click Run Script (or install as Add-on).
# Then open View3D -> Sidebar (N) -> "Inbetweener", configure Dataset (.pt) & Checkpoint (.pt), click Refresh Styles, and Generate.
```
