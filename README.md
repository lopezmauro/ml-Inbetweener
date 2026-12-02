# ml-Inbetweener

3D character motion in-betweening using a **Temporal Conditional Flow Matching Transformer** (`KeyframeInbetweener`, `flat_temporal_v3_fourier`) trained on **100STYLE** (and optional **LAFAN1** retargeted) BVH data, with a continuous 11D Motion Feel style space, native continuous body-group constraint weights, lookahead multi-window chaining, 3-pass Foot-Lock IK, and an interactive Blender N-panel UI.

## Key Features
- **Full-Body Temporal Transformer (`[B, N, D]`, `16.67M` params)**: Fuses all 23 joints per frame with signed **relative temporal distance bias** (`Δt ∈ [-16, +16]`) and AdaLN-Zero **Fourier-encoded continuous style** + progress conditioning.
- **Continuous 11D Motion Feel Style Space (`core/motion_style.py`)**: Extracts speed-residualized kinematic style axes (pelvis height, spine pitch/lean/sway, head pitch, stride width/size, arm swing/spread, bounce, asymmetry) that can be freely mixed, partially pinned, or left on **Auto** via Classifier-Free Guidance.
- **Native Continuous Body-Group Weights (`w ∈ [0, 1]`)**: Supports `0` (free), `0 < w < 1` (soft guide trained with calibrated noise), and `1.0` (exact hard lock) across root and body groups on both interior In-Betweens and optional **End Pose Weights**.
- **Anti-Skating Losses & High-`t` Refinement (`training/losses.py`, `training/synthetic_data.py`)**: Combines normalized reconstruction, leg-weighted FK, `t`-scaled velocity/acceleration/rotation-velocity, Charbonnier+L2 planted-foot skating, floor-height, dedicated contact, and boundary-snap losses, plus high-`t` refinement sampling.
- **Lookahead Chaining & Clean Post-Processing (`inference/`)**: Multi-window lookahead chaining with early-ODE cross-track XZ corridor and along-path pacing guidance, raised-cosine **Smooth Boundary Easing**, and **3-pass 2-bone Foot-Lock IK** (planted + toe-off locking with smooth pelvis-Y lowering).
- **Interactive Blender UI (`blender/blender_inbetweener_ui.py`)**: Assign Start, End (with optional body-group weights), and any number of In-Between armatures, pick a style preset or tweak individual Motion Feel sliders / Auto All, and generate directly into the viewport.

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

## Datasets (100STYLE + Optional LAFAN1)
Download the **100STYLE** locomotion dataset (BVH files + `Frame_Cuts.csv`) from the official project page:
- **Official 100STYLE Page & Downloads**: https://www.ianxmason.com/100style/ *(Mason, Starke, & Komura, ACM I3D / PACMCGIT 2022)*

Extract the archive into a `100STYLE/` directory at the repository root so it contains the per-style BVH folders (e.g., `100STYLE/Neutral/Neutral_FW.bvh`) alongside `100STYLE/Frame_Cuts.csv`. Optionally place **LAFAN1** BVH files under `lafan1/` and pass `--lafan_dir lafan1` during preprocessing to automatically retarget locomotion clips onto the 100STYLE skeleton.

Movement codes in 100STYLE: `FW` (Forward Walk), `FR` (Forward Run), `BW` (Backward Walk), `BR` (Backward Run), `SW` (Sidestep Walk), `SR` (Sidestep Run), `ID` (Idle), `TR1` (Transitions / Turns / Start-Stop).

## Project Structure

```text
ml-Inbetweener/
├── core/                         # Shared foundation imported across all stages
│   ├── bvh_io.py                 # BVH I/O, 6D rotations, FK, canonicalization, foot contacts, yaw/SLERP
│   ├── motion_style.py           # 11D continuous style feature extraction, normalization & presets
│   └── model.py                  # KeyframeInbetweener, Fourier style encoder, temporal attention
│
├── dataset/                      # Offline dataset creation & diagnostics
│   ├── retarget_lafan.py         # LAFAN1 -> 100STYLE skeleton retargeting
│   ├── preprocess_100style.py    # Trim, downsample (30 fps), canonicalize, compute style stats (CLI)
│   └── audit_style_space.py      # Continuous style-space distribution & preset diagnostics (CLI)
│
├── training/                     # Model training & objectives
│   ├── synthetic_data.py         # Body groups, continuous mask/weight sampling, pose augmentation
│   ├── losses.py                 # Reconstruction, FK, foot-skating, floor-height, contact & snap losses
│   └── train.py                  # Flow Matching training, validation & checkpointing loop (CLI)
│
├── inference/                    # Generation, post-processing & DCC integration
│   ├── sampler.py                # Heun ODE sampler, CFG, XZ corridor/pacing guidance, auto-duration
│   ├── chaining.py               # Multi-window lookahead chaining, PCHIP trajectory & overlap stitching
│   ├── foot_ik.py                # 3-pass analytic 2-bone Foot-Lock IK + pelvis lowering
│   ├── pipeline.py               # DCC-agnostic inference engine & CLI (--request / --list_styles)
│   └── eval_val.py               # Quick validation-clip reconstruction CLI
│
├── blender/                      # Blender UI addon
│   └── blender_inbetweener_ui.py # Interactive 3D Viewport N-panel UI (Start, End, N In-Betweens, Motion Feel)
│
├── docs/                         # Architecture and training pipeline diagrams
├── data/                         # Preprocessed .pt datasets
├── checkpoints/                  # Saved model checkpoints
└── outputs/                      # Exported BVHs & Blender request/response metadata
```

## Quickstart

All CLI entrypoints work either directly (`python <folder>/<file>.py`) or as modules (`python -m <folder>.<file>`).

```powershell
# 1. Preprocess dataset
# Forward-style locomotion subset (default 33 styles):
python -m dataset.preprocess_100style --data_dir 100STYLE --out_pt data/forward_style_v2.pt --stride 10

# Full 100STYLE + optional LAFAN1 retargeting:
python -m dataset.preprocess_100style --data_dir 100STYLE --lafan_dir lafan1 --out_pt data/full_100style_lafan.pt --styles ALL --window 120 --stride 30

# Audit style space & presets in a built dataset:
python -m dataset.audit_style_space --data_pt data/forward_style_v2.pt

# 2. Train on GPU (16.67M params; auto-streams datasets > 1 GB from CPU RAM)
python -m training.train --data_pt data/forward_style_v2.pt --out_dir checkpoints/forward_style_v2 --epochs 150 --batch_size 128 --val_every 5

# 3. Quick validation-clip eval from CLI
python -m inference.eval_val --data_pt data/forward_style_v2.pt --ckpt checkpoints/forward_style_v2/best.pt --val_index 0

# 4. Interactive Blender UI
# Open blender/blender_inbetweener_ui.py in Blender's Scripting tab and click Run Script (or install as Add-on).
# Then open View3D -> Sidebar (N) -> "Inbetweener", configure Dataset (.pt) & Checkpoint (.pt), click Refresh Styles, and Generate.
```
