# ml-Inbetweener

3D character motion in-betweening using a **Temporal Conditional Flow Matching Transformer** (`KeyframeInbetweener`) trained on **100STYLE** and retargeted **LAFAN1** BVH locomotion data. Features a continuous 12D time-varying **Motion Feel** style space, native continuous body-group constraint weights, 3D end-effector handles, floor path curves, multi-window lookahead chaining, 3-pass Foot-Lock IK, and an interactive Blender N-panel UI.

## Key Features

- **Full-Body Temporal Transformer (`[B, N, D]`, `16.68M` params)**: Fuses all 23 joints per frame with signed **relative temporal distance bias** (`Δt ∈ [-16, +16]`) and AdaLN-Zero **Fourier-encoded continuous style** + flow-progress conditioning.
- **Continuous 12D Motion Feel Style Space (`core/motion_style.py`)**: Extracts speed-residualized, outlier-robust kinematic axes directly from 3D motion—no discrete style IDs:
  - **Primary (7)**: `body_energy`, `arm_energy`, `bounce`, `stiffness`, `sway`, `crouch`, `step_size` *(Auto, relative Step Size, or explicit Target Steps)*
  - **Advanced (5)**: `torso_lean`, `foot_lift`, `stance_width`, `asymmetry`, `arm_spread`
  - Supports curated Feel presets, partial single-slider pinning via Classifier-Free Guidance, and **per-frame keyframed style curves** for mid-clip transitions (e.g., walk → crouch → sprint).
- **Native Continuous Body-Group Weights (`w ∈ [0, 1]`)**: Supports `0` (free), `0 < w < 1` (soft guide trained with calibrated noise), and `1.0` (exact hard lock) across root and 6 body groups on both interior In-Betweens and optional **End Pose Weights**.
- **3D Effector Handles & Floor Path Curves (`inference/sampler.py`, `inference/chaining.py`)**:
  - **3D Handles**: Pin or guide `Head`, `Left/Right Hand`, and `Left/Right Foot` toward static or animated Empty targets over any frame range with configurable ease-in/ease-out curves via Masked ODE FK Guidance.
  - **Floor Path Curve**: Follow an editable Bézier curve with per-point corridor width, facing-yaw tilt, keyframeable pacing, native Path-XZ conditioning, and pelvis-yaw guidance.
- **Anti-Skating Losses & Decoupled Augmentation (`training/losses.py`, `training/synthetic_data.py`)**: Combines normalized reconstruction, leg-weighted FK, `t`-scaled velocity/acceleration/rotation-velocity, Charbonnier+L2 planted-foot skating, floor-height, dedicated contact, and boundary-snap losses, paired with multi-regime `t` sampling and GPU upper-body style recomputation on augmented clips.
- **Lookahead Chaining & Clean Post-Processing (`inference/`)**: Multi-window lookahead chaining for clips longer than 120 frames, local sub-range regeneration, raised-cosine **Smooth Boundary Easing**, **3-pass analytic 2-bone Foot-Lock IK**, and a persistent **warm inference worker** (`inference/worker.py`) that keeps weights hot in VRAM across Blender requests.
- **Interactive Blender Addon (`blender/blender_inbetweener_ui.py`)**: 5-tab 3D Viewport N-panel (`Poses`, `Guides`, `Feel`, `Mapping`, `Settings`) with interactive viewport gizmos, keyframeable Feel sliders, local range regeneration, and direct armature keyframe baking.

## Architecture, Training & Inference Pipelines

### Model Architecture (`KeyframeInbetweener`)
![KeyframeInbetweener Architecture](docs/architecture.jpg)

### Flow Matching Training Loop & Modular Losses
![Flow Matching Training Loop](docs/training_loop.jpg)

### DCC-Agnostic Inference & Guided Sampling
![DCC-Agnostic Inference Pipeline](docs/inference_pipeline.jpg)

## Requirements & Installation

- **Python**: 3.10+
- **PyTorch**: 2.3+ (CUDA recommended for training and fast inference)
- **Libraries**: `torch`, `numpy`, `scipy`, `tqdm`
- **Blender**: 3.6+ *(optional, for the interactive 3D Viewport UI)*

```powershell
# 1. Install PyTorch with CUDA (match your NVIDIA driver at https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Install remaining Python dependencies
pip install numpy scipy tqdm
```

## Datasets (100STYLE + LAFAN1)

Download the **100STYLE** locomotion dataset (BVH files + `Frame_Cuts.csv`) from the official project page:
- **Official 100STYLE Page & Downloads**: https://www.ianxmason.com/100style/ *(Mason, Starke, & Komura, ACM I3D / PACMCGIT 2022)*

Extract the archive into a `100STYLE/` directory at the repository root so it contains the per-style BVH folders (e.g., `100STYLE/Neutral/Neutral_FW.bvh`) alongside `100STYLE/Frame_Cuts.csv`.

To include **LAFAN1** (for dynamic locomotion, sprints, obstacles, and deep crouch-walks), place the LAFAN1 BVH files under `100STYLE/LAFAN1/` (auto-detected during preprocessing) or pass `--lafan_dir <path>`. `dataset/retarget_lafan.py` automatically retargets LAFAN1 onto the 23-joint 100STYLE skeleton and aligns flat-ground foot heights.

Movement codes: `FW` (Forward Walk), `FR` (Forward Run), `BW` (Backward Walk), `BR` (Backward Run), `SW` (Sidestep Walk), `SR` (Sidestep Run), `ID` (Idle), `TR1`/`TR2`/`TR3` (Transitions / Turns / Start-Stop), plus `LAFAN_LOCO` and `LAFAN_RUN`.

## Project Structure

```text
ml-Inbetweener/
├── core/                         # Shared foundation imported across all stages
│   ├── bvh_io.py                 # BVH I/O, 6D rotations, FK, canonicalization, foot contacts, effectors
│   ├── motion_style.py           # 12D continuous style extraction, robust normalization, GPU recompute & presets
│   └── model.py                  # KeyframeInbetweener, FourierMotionStyleEncoder, temporal self-attention
│
├── dataset/                      # Offline dataset creation & diagnostics
│   ├── retarget_lafan.py         # LAFAN1 -> 100STYLE exact world-frame skeleton retargeter
│   ├── preprocess_100style.py    # Trim, downsample (30 fps), retarget, canonicalize & compute style stats (CLI)
│   └── audit_style_space.py      # Continuous style-space quantile, correlation & preset diagnostics (CLI)
│
├── training/                     # Model training & objectives
│   ├── synthetic_data.py         # Body groups, continuous/path/root mask sampling, curriculum pose augmentation
│   ├── losses.py                 # Reconstruction, FK, foot-skating, floor-height, contact & boundary-snap losses
│   └── train.py                  # Flow Matching training, validation (cond/uncond/root-style) & checkpointing (CLI)
│
├── inference/                    # Generation, post-processing & DCC integration
│   ├── sampler.py                # Euler ODE sampler, CFG, Masked ODE FK Handle guidance, corridor & yaw guidance
│   ├── chaining.py               # Multi-window lookahead chaining, PCHIP trajectory & overlap stitching
│   ├── foot_ik.py                # 3-pass analytic 2-bone Foot-Lock IK + smooth pelvis lowering
│   ├── pipeline.py               # DCC-agnostic inference engine & CLI (--request / --list_styles)
│   ├── worker.py                 # Persistent warm JSON worker for low-latency Blender integration
│   └── eval_val.py               # Quick validation-clip reconstruction CLI
│
├── blender/                      # Blender UI addon
│   └── blender_inbetweener_ui.py # 5-tab 3D Viewport N-panel (Poses, Guides, Feel, Mapping, Settings)
│
├── docs/                         # Architecture, training & inference pipeline diagrams
├── data/                         # Preprocessed .pt datasets
├── checkpoints/                  # Saved model checkpoints
└── outputs/                      # Exported BVHs & Blender request/response metadata
```

## Quickstart

All CLI entrypoints work either directly (`python <folder>/<file>.py`) or as modules (`python -m <folder>.<file>`).

```powershell
# 1. Preprocess dataset
# Full 100STYLE + LAFAN1 (auto-detects 100STYLE/LAFAN1 if present):
python -m dataset.preprocess_100style --data_dir 100STYLE --out_pt data/full_100style_lafan.pt --styles ALL --window 120 --stride 30

# Or curated 32-style locomotion subset:
python -m dataset.preprocess_100style --data_dir 100STYLE --out_pt data/locomotion_subset.pt --styles FAST_FORWARD --stride 15

# Audit 12D style-space quantiles, correlations & presets:
python -m dataset.audit_style_space --data_pt data/full_100style_lafan.pt

# 2. Train on GPU (16.68M params; auto-streams large datasets from CPU RAM)
python -m training.train --data_pt data/full_100style_lafan.pt --out_dir checkpoints/inbetweener --epochs 250 --batch_size 128 --val_every 10

# 3. Quick validation-clip eval from CLI
python -m inference.eval_val --data_pt data/full_100style_lafan.pt --ckpt checkpoints/inbetweener/best.pt --val_index 0

# 4. Interactive Blender UI
# Open blender/blender_inbetweener_ui.py in Blender's Scripting tab and click Run Script (or install as Add-on).
# Open View3D -> Sidebar (N) -> "Inbetweener", set Dataset (.pt) & Checkpoint (.pt) in Settings, and Generate.
```
