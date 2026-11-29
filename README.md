# ml-Inbetweener

3D character motion in-betweening using Conditional Flow Matching (`KeyframeInbetweener`) on 100STYLE BVH data, with variable-length masking, analytic 2-bone leg IK foot locking, and an interactive Blender N-panel UI.

## Project Structure

```text
ml-Inbetweener/
├── core/                         # Core library modules
│   ├── bvh_io.py                 # BVH I/O, 6D rotations, differentiable FK
│   ├── foot_ik.py                # Post-process analytic 2-bone leg IK foot locking
│   └── model.py                  # KeyframeInbetweener, StyledTemporalBlock, TemporalSelfAttention
├── scripts/                      # Runnable ML pipeline entrypoints
│   ├── preprocess_100style.py    # Trim, downsample (30 fps), canonicalize, compute style stride stats
│   ├── train.py                  # Conditional Flow Matching training with kinematic boundary losses
│   ├── sample.py                 # CLI inference (eval / custom 2-pose & 3-pose)
│   └── infer_from_blender.py     # Weighted Flow SDEdit inference backend called by Blender UI
├── blender/                      # Blender scripts & UI addon
│   ├── blender_inbetweener_ui.py # Interactive 3D Viewport N-panel UI (Start, End, N In-Betweens + weights)
│   └── blender_load_result.py    # Quick loader for CLI outputs/meta.json
├── data/                         # Preprocessed .pt datasets
├── checkpoints/                  # Saved model checkpoints
└── outputs/                      # Exported BVHs & Blender request/response metadata
```

## Quickstart

```powershell
# 1. Preprocess dataset (11 styles, FW/SW/TR1 locomotion clips)
python scripts/preprocess_100style.py --data_dir 100STYLE --out_pt data/multistyle_poc.pt --movements FW SW TR1 --stride 10

# 2. Train on GPU
python scripts/train.py --data_pt data/multistyle_poc.pt --out_dir checkpoints/multistyle_poc --batch_size 128 --epochs 300 --val_every 15

# 3. Sample from CLI
python scripts/sample.py --data_pt data/multistyle_poc.pt --ckpt checkpoints/multistyle_poc/best.pt --mode custom --style Angry --distance_m 3.0

# 4. Interactive Blender UI
# Open blender/blender_inbetweener_ui.py in Blender's Scripting tab and click Run Script (or install as Add-on).
# Then open View3D -> Sidebar (N) -> "Inbetweener".
```
