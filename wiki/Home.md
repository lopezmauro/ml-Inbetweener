| ▸ Home | [Installation](Installation) | [Poses & Timeline](Poses-and-Timeline-Workflow) | [Guides & Feel](Guides-and-Motion-Feel) | [Timing Strip HUD](Timing-Strip-HUD) | [Custom Rig Mapping](Custom-Rig-Mapping) | [Troubleshooting](Troubleshooting) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |

# ML Motion Inbetweener

**ML Motion Inbetweener** is a neural 3D character motion in-betweening tool for **Blender (4.2+ Extension, compatible with 3.6–5.0)** and **Autodesk Maya (2022–2026)** by **Mauro Lopez**.

Powered by a **Temporal Conditional Flow Matching Transformer** (`16.68M` parameters) running on a self-contained pure-NumPy + ONNX Runtime engine, it generates full-body character locomotion between your **Start**, **End**, and optional **In-Between** poses—directly on canonical skeletons or on your own custom character rigs, with zero Python or PyTorch setup required.

<p align="center">
  <img src="media/01_pose_to_pose_overview.gif" width="100%" alt="Pose-to-pose neural motion generation on Snow with Foot-Lock IK">
</p>

---

## Key Features

- **Pose-to-Pose & Live Timeline Workflow** — Pose directly on your mapped **Target Rig** (via live timeline reading or Capture/Restore snapshots) or on lightweight **Canonical Rigs**, with per-body-group soft/hard constraint weights (`0.0 = free`, `0.5 = soft`, `1.0 = lock`) on both In-Betweens and End poses.
- **3D Effector Handles & Floor Path Curves** — Guide `Head`, `Left/Right Hand`, and `Left/Right Foot` along static or animated 3D trajectories with configurable ease ramps, and sculpt floor travel curves with Timing Markers, Hold pauses, and live `m/s` speed feedback.
- **Continuous 12D Motion Feel Space** — Direct performance style with **17 curated presets**, **6 Primary axes** + **Step Cadence** (`Auto`, `Step Size`, `Target Steps`), **5 Advanced axes**, partial single-slider pinning, and **time-varying keyframed Feel curves** in both Blender and Maya (e.g., walk → crouch → sprint in one clip).
- **Interactive 5-Track Timing Strip HUD** — Direct-manipulation timeline for **Poses** (with live `m/s` speed pills), **Guides** (trapezoids with vertical `Weight` dragging), **Path Markers**, **keyable Foot-Lock IK (`0.0–1.0`)**, **expandable 12D Feel intensity curves** (2D time + intensity drag), **hollow Regen Range** handles, **`Auto Gen`** live regeneration, and middle-click delete with confirmation—available in both Blender (3D Viewport HUD) and Maya (dockable `PySide2`/`PySide6` panel). See **[Timing Strip HUD](Timing-Strip-HUD)**.
- **Zero-Template Custom Rig Auto-Mapping** — Automatically maps arbitrary humanoid rigs (Rigify, CloudRig v3/v4, Maya HumanIK, mGear, AdvancedSkeleton, custom NURBS control rigs, or pure FK skeletons) using multilingual semantic matching, 3D rest geometry, constraint tracing, and non-destructive live micro-nudge probing.
- **Production-Ready Cleanup & Splicing** — Built-in **keyable 3-pass analytic Foot-Lock IK (`0.0–1.0`)**, raised-cosine **Smooth Boundary Easing**, automatic **Sliding-Window / Multi-Window Chaining (>120f)**, and **Range** mode for seamless local regeneration without disturbing outer keyframes.
- **100% Offline Plug-and-Play Windows Releases** — ~82 MB self-contained `.zip` packages bundling Windows Embeddable Python 3.10, `numpy`, `onnxruntime-directml` (GPU acceleration on NVIDIA, AMD, and Intel with automatic CPU fallback), and the `fp16` ONNX model.

---

## Quick Start

1. **[Install the plugin](Installation)** in Blender (`Edit -> Preferences -> Get Extensions / Add-ons`) or Maya (drag `drag_and_drop_install.py` into the viewport).
2. **Set up poses** in the **Poses** tab:
   - *Custom rig:* Open the **Mapping** tab, pick your character rig, click **Auto-Map**, and return to **Poses** (now in Target Rig mode).
   - *Canonical skeleton:* Click **Spawn Rig** (Blender) or **Spawn Start + End Rigs** (Maya) and pose the skeletons.
3. *(Optional)* Add **In-Betweens**, **3D Effector Handles**, a **Floor Path Curve**, or pick a **Motion Feel** preset.
4. Click **Generate Motion** in the persistent footer—and click **Next Seed** to explore alternate takes instantly.

---

## Shared Workflow Across Blender & Maya

Both plugins talk to the exact same persistent warm inference worker (`inference/worker.py`) and mirror the same **6-tab layout + persistent Sticky Footer**:

<p align="center">
  <img src="media/ui_overview_poses_footer.png" width="100%" alt="Blender and Maya side-by-side: 6-tab workspace and persistent sticky footer">
</p>

| Tab / Area | Purpose |
|---|---|
| **Poses** | Target Rig vs. Canonical Rigs, Live Timeline or Snapshot Capture/Restore, End Pose Weights, In-Between Poses & per-body-group weights |
| **Guides** | 3D Effector Handles (static & trajectory) and Floor Path Curve with Timing Markers, Hold pauses, and live `m/s` speed feedback |
| **Feel** | 17 curated presets, `Feel Strength` (CFG), Step Timing, Primary & Advanced Feel axes, auto-pinning, and keyframed Feel curves |
| **Mapping** | Custom character rig auto-mapping, built-in templates, Save/Load JSON presets, T-Pose calibration, FK/IK limb drive, and instant retargeting |
| **Settings** | ODE denoise steps, keyable 3-Pass Foot-Lock IK (`0.0–1.0`), Smooth Boundary Easing, Chaining (>120f), GPU/CPU device selection, custom/dev paths, BVH export, and worker control |
| **About** | Installed release version, author credits, licenses, and repository/contact links |
| **Sticky Footer** | Always visible below all tabs: `Range` splice toggle, `Auto Duration` + `Scale`, `Seed`, `Start` / `End` + Sync, **Generate Motion / Generate Range**, **Next Seed**, **Open / Close Timing Strip**, Viewport Guides toggle, and live status/worker indicator |

### DCC-Specific Equivalents at a Glance

| Capability | Blender (`View3D -> Sidebar (N) -> Inbetweener`) | Autodesk Maya (`Inbetweener` shelf button) |
|---|---|---|
| **UI Container** | 3D Viewport N-panel (`INBTW_PT_MainPanel`) + bottom 3D Viewport Timing Strip HUD | Floating PySide2/PySide6 window (`ML Motion Inbetweener`) + dockable bottom Timing Strip (`workspaceControl`) |
| **Canonical Spawning** | `Spawn Rig` (`Pose_Rig`, duplicate for Start/End) | `Spawn Start + End Rigs` (`Start_Pose_GRP` + `End_Pose_GRP`) & `Spawn Single Rig` |
| **3D Effector Handles** | Sphere Empties (`Handle_<Effector>`) + OpenGL trails & tether | `spaceLocator` + wireframe rings & pulsing weight halos (`ML_Inbetweener_Guides_GRP`) |
| **Floor Path Curve** | 3D Bézier curve (`Motion_Path`) with `G` move, `Alt+S` width, `Ctrl+T` yaw tilt, & `Snap to 3D Cursor` | Degree-3 NURBS curve (`Motion_Path`) with CV editing, chevrons, Playhead Ghost, & `Snap` to selected object |
| **Animated Feel Curves** | Scene F-Curves via `Key` button (`Graph Editor`) | Native Maya `network` node (`ML_Inbetweener_Feel_CTRL`) via `K`, `Key Feel`, `Graph Ctrl`, `Clear Keys` |
| **Viewport Guides Toggle** | Eye icon in sticky footer (`show_viewport_guides`) | `Guides` toggle button in sticky footer (manages `ML_Inbetweener_Guides_GRP`) |
| **Target Rig Selection** | Armature pointer picker + Eyedropper (`Use Active Bone`) | `Use Sel` auto-resolver (joints, NURBS controls, groups, HumanIK) + searchable slot pickers |

---

## Documentation Guide

- **[Installation](Installation)** — Offline Windows setup for Blender and Maya, hardware/DirectML notes, and developer/custom model paths.
- **[Poses and Timeline Workflow](Poses-and-Timeline-Workflow)** — Target Rig vs. Canonical Rigs, Live Timeline vs. Snapshots, In-Betweens, body-group weights, Range splicing, and Next Seed.
- **[Guides and Motion Feel](Guides-and-Motion-Feel)** — 3D Effector Handles, Floor Path Curves, Timing Markers & speed feedback, 12D Feel sliders, presets, and animated Feel curves.
- **[Timing Strip HUD](Timing-Strip-HUD)** — Unified 5-track interactive timeline in Blender and Maya for retiming Poses, Guide weights, Path markers, keyable Foot-Lock IK (`0.0–1.0`), expandable 12D Feel intensity curves, Regen Range, and `Auto Gen`.
- **[Custom Rig Mapping](Custom-Rig-Mapping)** — Auto-Mapping, built-in templates, live micro-nudge probing, T-Pose calibration, FK/IK limb modes, JSON presets, and Retarget Now.
- **[Troubleshooting](Troubleshooting)** — Fixes for installation, GPU/DirectML worker errors, retargeting alignment, path conflicts, and timeline splicing.

---

## Project Info & Licensing

- **Author:** Mauro Lopez
- **Repository:** [github.com/lopezmauro/ml-Inbetweener](https://github.com/lopezmauro/ml-Inbetweener)
- **Wiki:** [github.com/lopezmauro/ml-Inbetweener/wiki](https://github.com/lopezmauro/ml-Inbetweener/wiki)
- **Code License:** GNU General Public License v3.0 (`GPL-3.0`)
- **Pre-Trained Weights License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`) — **free for both personal and commercial use** (games, films, VFX, client work) with attribution. The bundled weights are trained exclusively on commercially-permissive datasets:
  - **The 100STYLE Dataset** — Ian Mason, Sebastian Starke, and Taku Komura (*CC BY 4.0*, [ianxmason.com/100style](https://www.ianxmason.com/100style/))
  - **CMU Graphics Lab Motion Capture Database** — *The data used in this project was obtained from [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu/). The database was created with funding from NSF EIA-0196217* (cgspeed MotionBuilder-friendly BVH conversion)
  - **Open Motion Project by ACCAD / The Ohio State University** (*CC BY 3.0*, [accad.osu.edu](https://accad.osu.edu/research/motion-lab/mocap-system-and-data))
