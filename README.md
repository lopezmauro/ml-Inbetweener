# ml-Inbetweener

3D character motion in-betweening using a **Temporal Conditional Flow Matching Transformer** (`KeyframeInbetweener`) trained on **100STYLE**, retargeted **CMU Graphics Lab MoCap**, and **ACCAD Open Motion Project** BVH data (all commercially permissive). Features a continuous 12D time-varying **Motion Feel** style space, native continuous body-group constraint weights, 3D end-effector handles, floor path curves, multi-window lookahead chaining, 3-pass Foot-Lock IK, and plug-and-play plugins for **Blender (3.6–4.x)** and **Autodesk Maya (2022–2026)**.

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
- **Unified Pure-NumPy Inference Engine & Pluggable Backends (`inference/`)**: Zero-PyTorch, zero-SciPy inference math (analytic FK Jacobian, pure-NumPy rotations & PCHIP splines) shared across both **ONNX Runtime** (`DmlExecutionProvider` for NVIDIA/AMD/Intel Windows GPUs + CPU fallback) and lazy-loaded **PyTorch** checkpoints—complete with multi-window lookahead chaining, raised-cosine **Smooth Boundary Easing**, **3-pass analytic 2-bone Foot-Lock IK**, and a persistent **warm inference worker** (`inference/worker.py`).
- **Custom Rig Mapping & Generic Auto-Mapping (`inference/retarget.py`, `mapping_templates/`)**:
  - **Zero-Template Auto-Mapper**: Automatically maps arbitrary humanoid rigs—pure FK skeletons, Rigify, CloudRig, Maya NURBS control rigs, and Maya HumanIK—by combining a compact ~127 KB multilingual semantic table (`inference/rig_vocab_emb.npz`, distilled offline from MIT-licensed `intfloat/multilingual-e5-small` across 25+ languages & osteology terms + char n-gram fallback), scale-/facing-invariant 3D rest geometry, connected limb-chain hierarchy solving, constraint-graph tracing, and reversible **live micro-nudge probing** to verify active Hips, FK, and IK/pole controls.
  - **Bidirectional FK/IK Retargeting & Calibration**: Supports posing directly on your custom rig (or reading live from the timeline), automatic facing-yaw & A-pose/T-pose calibration (plus custom T-pose capture), leg-proportional travel scaling, target-proportion Foot-Lock IK, and portable Save/Load JSON presets (`mapping_templates/*.json`).
- **Dual-DCC Plug-and-Play Plugins (`blender/`, `maya/`, `packaging/`)**:
  - **Blender (`blender/blender_inbetweener_ui.py`)**: 5-tab 3D Viewport N-panel (`Poses`, `Guides`, `Feel`, `Mapping`, `Settings`) with interactive viewport gizmos, keyframeable Feel sliders, local range regeneration, and direct FK/IK armature baking.
  - **Autodesk Maya (`maya/`)**: 5-tab PySide2/PySide6 UI (`Poses`, `Guides`, `Feel`, `Mapping`, `Settings`, Maya 2022–2026) with custom rig mapping & live probing, NURBS floor path curves, 3D handle locators, shortest-path Euler-unwrapped keyframe baking, and drag-and-drop viewport installation.
  - **Offline Windows Releases**: Self-contained ~82 MB `.zip` packages bundling Windows Embeddable Python, `numpy`, `onnxruntime-directml`, and fp16 `model.onnx` + ~68 KB `model_meta.json`—no Python setup, PyTorch, or 5 GB dataset files required.

## Architecture, Training & Inference Pipelines

### Model Architecture (`KeyframeInbetweener`)
![KeyframeInbetweener Architecture](docs/architecture.jpg)

### Flow Matching Training Loop & Modular Losses
![Flow Matching Training Loop](docs/training_loop.jpg)

### DCC-Agnostic Inference & Guided Sampling
![DCC-Agnostic Inference Pipeline](docs/inference_pipeline.jpg)

## Plug-and-Play Installation (Artists — Windows)

Pre-built offline Windows packages (~82 MB each, GPU-accelerated via DirectML on NVIDIA/AMD/Intel with automatic CPU fallback) are published under **GitHub Releases**—no Python, PyTorch, or dataset downloads needed:

- **Blender (3.6–4.x):** Download `ml-inbetweener-blender-win64-v*.zip` and drag-and-drop it into Blender (or `Edit -> Preferences -> Get Extensions / Add-ons -> Install from Disk`). Open `View3D -> Sidebar (N) -> Inbetweener`.
- **Autodesk Maya (2022–2026):** Download `ml-inbetweener-maya-win64-v*.zip`, unzip to a permanent folder, and drag `drag_and_drop_install.py` directly into Maya's 3D viewport. Maya registers the module, adds an **Inbetweener** shelf button, and opens the UI immediately.

## Requirements & Installation (Developers & Training)

- **Python**: 3.10+
- **PyTorch**: 2.3+ (CUDA recommended for training and dev inference)
- **Training / Preprocessing Libraries**: `torch`, `numpy`, `scipy`, `tqdm`
- **ONNX Export & Packaging Libraries** *(optional)*: `onnx`, `onnxruntime-directml`
- **DCCs** *(optional)*: Blender 3.6+ and/or Autodesk Maya 2022–2026

```powershell
# 1. Install PyTorch with CUDA (match your NVIDIA driver at https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Install remaining Python dependencies for preprocessing & training
pip install numpy scipy tqdm

# 3. Optional: install ONNX export & Windows DirectML runtime for packaging releases
pip install onnx onnxruntime-directml
```

## Datasets (100STYLE + CMU + ACCAD)

The released pre-trained weights are trained exclusively on **commercially-permissive** open motion capture datasets:

- **100STYLE** *(CC BY 4.0 — Mason, Starke, & Komura, ACM I3D / PACMCGIT 2022)*: https://www.ianxmason.com/100style/ — Extract into `100STYLE/` so per-style BVH folders (e.g., `100STYLE/Neutral/Neutral_FW.bvh`) sit alongside `100STYLE/Frame_Cuts.csv`.
- **CMU Graphics Lab Motion Capture Database** *(Free for commercial & research use; cgspeed MotionBuilder-friendly BVH conversion)*: http://mocap.cs.cmu.edu/ — Place under `100STYLE/CMU/` (auto-detected via `--cmu_mode clean`, retargeted by `dataset/retarget_cmu.py`).
- **ACCAD Open Motion Project** *(CC BY 3.0 — The Ohio State University)*: https://accad.osu.edu/research/motion-lab/mocap-system-and-data — Place under `100STYLE/ACCAD/` (auto-detected via `--accad_mode all`, retargeted by `dataset/retarget_accad.py`).

*(Optional non-commercial research datasets: `dataset/retarget_lafan.py` and `dataset/retarget_sfu.py` also support LAFAN1 and SFU MoCap for non-commercial research experiments via `--lafan_mode` / `--sfu_mode`; both are excluded from the released weights.)*

Movement codes: `FW`/`FR`/`BW`/`BR`/`SW`/`SR`/`ID`/`TR1`–`TR3` (100STYLE), plus `CMU_LOCO`/`CMU_FLOOR`/`CMU_JUMP`/`CMU_ACTION` and `ACCAD_LOCO`/`ACCAD_RUN`/`ACCAD_FLOOR`/`ACCAD_JUMP`/`ACCAD_ACTION`.

## Project Structure

```text
ml-Inbetweener/
├── core/                         # Shared foundation imported across all stages
│   ├── bvh_io.py                 # BVH I/O, 6D rotations, FK, canonicalization, foot contacts, effectors
│   ├── motion_style.py           # 12D continuous style extraction, robust normalization, GPU recompute & presets
│   └── model.py                  # KeyframeInbetweener, FourierMotionStyleEncoder, temporal self-attention
│
├── dataset/                      # Offline dataset creation & diagnostics
│   ├── retarget_cmu.py           # CMU MoCap (31-joint) -> 100STYLE exact world-frame retargeter
│   ├── retarget_accad.py         # ACCAD Open Motion Project -> 100STYLE exact world-frame retargeter
│   ├── retarget_lafan.py         # Optional LAFAN1 -> 100STYLE retargeter (non-commercial research only)
│   ├── retarget_sfu.py           # Optional SFU -> 100STYLE retargeter (non-commercial research only)
│   ├── preprocess_locomotion_data.py # Trim, downsample (30 fps), retarget, canonicalize & compute style stats (CLI)
│   └── audit_style_space.py      # Continuous style-space quantile, correlation & preset diagnostics (CLI)
│
├── training/                     # Model training & objectives
│   ├── synthetic_data.py         # Body groups, continuous/path/root mask sampling, curriculum pose augmentation
│   ├── losses.py                 # Reconstruction, FK, foot-skating, floor-height, contact & boundary-snap losses
│   └── train.py                  # Flow Matching training, validation (cond/uncond/root-style) & checkpointing (CLI)
│
├── inference/                    # Unified zero-PyTorch/zero-SciPy inference engine & warm worker
│   ├── backends.py               # Pluggable OnnxBackend (DirectML/CPU) + lazy-imported TorchBackend (.pt)
│   ├── math_utils.py             # Documented pure-NumPy replacements for SciPy Rotation, PCHIP & FK autograd
│   ├── style_controls.py         # Pure-NumPy 12D Motion Feel controls & target-step conversion
│   ├── sampler.py                # Euler ODE sampler, CFG, analytic-FK handle guidance, corridor & yaw guidance
│   ├── chaining.py               # Multi-window lookahead chaining, PCHIP trajectory & SLERP overlap stitching
│   ├── foot_ik.py                # 3-pass analytic 2-bone Foot-Lock IK + smooth pelvis lowering
│   ├── retarget.py               # Generic semantic + 3D geometry + hierarchy auto-mapper & FK/IK retargeter
│   ├── rig_vocab_emb.npz         # Compact (~127 KB) precomputed multilingual rigging embedding table
│   ├── pipeline.py               # DCC-agnostic inference engine & CLI (--request / --model_dir / --list_styles)
│   ├── worker.py                 # Persistent warm JSON worker shared by Blender & Maya
│   └── eval_val.py               # Quick validation-clip reconstruction CLI (dev/PyTorch)
│
├── mapping_templates/            # Optional portable JSON rig presets (Rigify, CloudRig v3/v4, 100STYLE)
├── tools/                        # Offline utility scripts (e.g., build_rig_embeddings.py)
│
├── blender/                      # Blender 3.6-4.x addon (auto-detects bundled ONNX runtime or dev paths)
│   └── blender_inbetweener_ui.py # 5-tab 3D Viewport N-panel (Poses, Guides, Feel, Mapping, Settings)
│
├── maya/                         # Autodesk Maya 2022-2026 plug-and-play module
│   ├── drag_and_drop_install.py  # Drag into Maya viewport to register .mod, add shelf button & launch UI
│   ├── ml_inbetweener.mod        # Maya module descriptor
│   └── scripts/ml_inbetweener/   # PySide2/PySide6 5-tab UI, Mapping tab, Maya bridge & warm worker client
│
├── packaging/                    # ONNX export & offline Windows release builders (CPU-only)
│   ├── export_onnx.py            # Export .pt checkpoint -> self-contained model.onnx + model_meta.json (CLI)
│   └── build_release.py          # Build & isolated-test Blender + Maya Windows plug-and-play ZIPs (CLI)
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
# Full commercial-safe 100STYLE + CMU (clean) + ACCAD:
python -m dataset.preprocess_locomotion_data --data_dir 100STYLE --out_pt data/full_100style_cmu_accad.pt --100styles ALL --lafan_mode none --sfu_mode none --cmu_mode clean --accad_mode all --window 120 --stride 30 --rare_stride 10

# Or curated 32-style locomotion subset:
python -m dataset.preprocess_locomotion_data --data_dir 100STYLE --out_pt data/locomotion_subset.pt --100styles FAST_FORWARD --stride 15

# Audit 12D style-space quantiles, correlations & presets:
python -m dataset.audit_style_space --data_pt data/full_100style_lafan.pt

# 2. Train on GPU (16.68M params; auto-streams large datasets from CPU RAM)
python -m training.train --data_pt data/full_100style_lafan.pt --out_dir checkpoints/inbetweener --epochs 250 --batch_size 128 --val_every 10

# 3. Quick validation-clip eval from CLI
python -m inference.eval_val --data_pt data/full_100style_lafan.pt --ckpt checkpoints/inbetweener/best.pt --val_index 0

# 4. Interactive Blender UI (from source)
# Open blender/blender_inbetweener_ui.py in Blender's Scripting tab and click Run Script (or install as Add-on).
# Open View3D -> Sidebar (N) -> "Inbetweener", set Model/Dataset paths in Settings, and Generate.
```

## Exporting ONNX & Building Plug-and-Play Releases (CLI)

Both CLIs run strictly on **CPU** (`CUDA_VISIBLE_DEVICES=""`), so they are safe to execute alongside an active GPU training run.

### 1. Export a Checkpoint to a Self-Contained ONNX Bundle (`packaging/export_onnx.py`)

Exports `model.onnx` (~33 MB `fp16` mixed-precision or ~64 MB `fp32`), `model_meta.json` (~68 KB, replacing the multi-GB `data/*.pt`), and a 1-frame neutral `reference_rig.bvh`, then automatically verifies numerical parity against PyTorch across dynamic clip lengths:

```powershell
# First export (extracts compact skeleton & style metadata from dataset .pt):
python -m packaging.export_onnx `
    --ckpt checkpoints/full_100style_lafan_v2/best.pt `
    --data_pt data/full_100style_lafan_v2.pt `
    --out_dir dist/model `
    --precision fp16

# Fast re-export after retraining on the same skeleton (reuses model_meta.json, skips loading multi-GB data .pt):
python -m packaging.export_onnx `
    --ckpt checkpoints/new_run/best.pt `
    --meta_json dist/model/model_meta.json `
    --out_dir dist/model_v2 `
    --precision fp16
```

### 2. Build Windows Plug-and-Play ZIP Packages (`packaging/build_release.py`)

Downloads and caches official Windows Embeddable Python 3.10 + `numpy` + `onnxruntime-directml` under `build/packaging_cache/`, builds offline `.zip` releases under `dist/releases/`, and runs an isolated clean-environment self-test (stripped `PATH`, `PYTHONNOUSERSITE=1`) on each ZIP:

```powershell
# Export ONNX + build BOTH Blender and Maya Windows ZIPs in one command:
python -m packaging.build_release `
    --ckpt checkpoints/full_100style_lafan_v2/best.pt `
    --data_pt data/full_100style_lafan_v2.pt `
    --target all `
    --version 1.0.0

# Fast rebuild from an already-exported ONNX folder (target: blender | maya | all):
python -m packaging.build_release `
    --model_dir dist/model `
    --target all `
    --version 1.0.0
```

Outputs ready to upload to **GitHub Releases**:
- `dist/releases/ml-inbetweener-blender-win64-v<version>.zip` (~82 MB)
- `dist/releases/ml-inbetweener-maya-win64-v<version>.zip` (~82 MB)

## License & Dataset Attributions

- **Source Code (`LICENSE`)**: GNU General Public License v3.0 (`GPL-3.0`).
- **Pre-Trained Weights (`MODEL_LICENSE.txt` in releases)**: Licensed under **Creative Commons Attribution 4.0 International (`CC BY 4.0`)** — **free for both personal and commercial use** (games, films, VFX, client work) with attribution. The bundled weights are trained exclusively on commercially-permissive datasets:
  - **The 100STYLE Dataset** — Ian Mason, Sebastian Starke, and Taku Komura (*CC BY 4.0*, https://www.ianxmason.com/100style/).
  - **CMU Graphics Lab Motion Capture Database** — *The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217* (cgspeed MotionBuilder-friendly BVH conversion).
  - **Open Motion Project by ACCAD / The Ohio State University** (*CC BY 3.0*, https://accad.osu.edu/research/motion-lab/mocap-system-and-data).
