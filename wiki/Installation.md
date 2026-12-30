| [Home](Home) | ▸ Installation | [Poses & Timeline](Poses-and-Timeline-Workflow) | [Guides & Feel](Guides-and-Motion-Feel) | [Timing Strip HUD](Timing-Strip-HUD) | [Custom Rig Mapping](Custom-Rig-Mapping) | [Troubleshooting](Troubleshooting) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |

# Installation

**ML Motion Inbetweener** ships as self-contained, 100% offline Windows `.zip` releases (~82 MB per DCC) on [GitHub Releases](https://github.com/lopezmauro/ml-Inbetweener/releases). Each release bundles:

- The DCC plugin (`Blender` extension/add-on or `Maya` module)
- The pure-NumPy `inference/` engine (zero PyTorch or SciPy dependencies)
- Pre-exported `fp16` ONNX weights (`model/model.onnx`, `model/model_meta.json`, and `model/reference_rig.bvh`)
- Official Windows Embeddable Python `3.10.11` with `numpy` and `onnxruntime-directml`
- Built-in rig mapping templates (`mapping_templates/`) and icons (`icons/`)

No external Python installation, virtual environment, CUDA toolkit, PyTorch, or dataset files are needed.

---

## System & Hardware Requirements

| Requirement | Supported / Recommended |
|---|---|
| **Operating System** | Windows 10 / 11 (64-bit, `windows-x64`) for pre-built offline releases |
| **Blender** | **Blender 4.2+** (Extension manifest `blender_version_min = "4.2.0"`). Also compatible with **Blender 3.6–4.1** (legacy add-on via `bl_info`) and **Blender 4.4–5.0** (Slotted Actions supported). |
| **Autodesk Maya** | **Maya 2022–2026** (automatically supports PySide2 on 2022–2024 and PySide6 on 2025–2026). |
| **GPU Acceleration (DirectML)** | Any DirectX 12–capable GPU (**NVIDIA**, **AMD**, or **Intel**) via `DmlExecutionProvider`. Recommended: 4 GB+ VRAM. |
| **CUDA (Developer / PyTorch Mode)** | Supported when running raw `.pt` checkpoints via `Custom / Developer Paths` with a PyTorch+CUDA Python environment. |
| **CPU Fallback** | Automatic fallback to `CPUExecutionProvider` if no compatible GPU is available, or switch manually to **CPU Only** in the **Settings** tab to leave 100% of GPU VRAM free for viewport/rendering. |

> [!TIP]
> The first generation in a session performs a one-time cold start to launch the persistent background worker and load `model.onnx`. Subsequent generations reuse the warm worker and finish in a fraction of the time.

---

## Installing in Blender (4.2+ Extension & 3.6–4.1 Add-on)

1. Download **`ml-inbetweener-blender-win64-v<version>.zip`** from [GitHub Releases](https://github.com/lopezmauro/ml-Inbetweener/releases). **Do not unzip it.**
2. Install the `.zip` using either method:
   - **Drag and drop** the `.zip` file directly onto the Blender window (Blender 4.2+), then confirm the Extension install dialog; **or**
   - Go to **`Edit -> Preferences -> Get Extensions`** (Blender 4.2+), click the top-right dropdown menu, and choose **`Install from Disk...`** -> select the `.zip` file.
   - *(Blender 3.6–4.1)* Go to **`Edit -> Preferences -> Add-ons -> Install...`**, select the `.zip`, and enable **Animation: ML Motion Inbetweener**.
3. In the 3D Viewport, press **`N`** to open the right Sidebar and click the **`Inbetweener`** tab (`View3D -> Sidebar (N) -> Inbetweener`).
4. Open the **Settings** tab to confirm **`Bundled ONNX Engine (Ready)`** is displayed.

### Upgrading in Blender

Uninstall or disable the previous **ML Motion Inbetweener** extension/add-on, restart Blender if `runtime/python.exe` was still loaded, and install the new `.zip` from disk.

---

## Installing in Autodesk Maya (2022–2026)

1. Download **`ml-inbetweener-maya-win64-v<version>.zip`** from [GitHub Releases](https://github.com/lopezmauro/ml-Inbetweener/releases).
2. **Extract the entire archive** to a permanent folder on your PC (for example, `Documents/maya/modules/ml_inbetweener_maya` or `C:/Tools/ml_inbetweener_maya`).
   > [!IMPORTANT]
   > Do not delete or move the extracted folder after installing—Maya's `.mod` file points directly to this location. If you ever move the folder later, simply drag `drag_and_drop_install.py` into Maya again to re-register the new path.
3. Open Autodesk Maya (2022–2026).
4. **Drag and drop `drag_and_drop_install.py`** from the extracted folder directly into Maya's 3D viewport.

<!-- GIF_SLOT: 02_maya_drag_drop_install.gif | 720p | 4–5s
Shot: Drag drag_and_drop_install.py into Maya's viewport, confirm Open UI in the installer dialog, and show the new Inbetweener shelf button and floating tool window.
Ready-to-drop Markdown:
![Maya drag-and-drop installation](media/02_maya_drag_drop_install.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/02_maya_drag_drop_install.gif`** *(720p, 4–5s)*
> Drag `drag_and_drop_install.py` into Maya's viewport, confirm **Open UI** in the installer dialog, and show the new **Inbetweener** shelf button and floating tool window.

5. In the **Install ML Motion Inbetweener** dialog:
   - Leave **`Create Shelf Button`** checked to add an **Inbetweener** icon button.
   - Choose a target **`Shelf:`** (defaults to Maya's **`Animation`** shelf, or your active shelf if `Animation` is not present).
   - Click **`Open UI`**.

<p align="center">
  <img src="media/ui_installer_dialog.png" width="480" alt="Maya Install ML Motion Inbetweener prompt highlighting Shelf Button and Open UI">
</p>

### What the Maya Installer Does Automatically

- **Registers the Maya Module (`.mod`):** Writes `<userAppDir>/modules/ml_inbetweener.mod` (typically `Documents/maya/modules/ml_inbetweener.mod`) with the absolute path to your extracted folder so Maya discovers `scripts/` and `icons/` automatically on every startup:
  ```text
  + ml_inbetweener <version> <absolute/path/to/ml_inbetweener_maya>
  scripts: scripts
  icons: icons
  ```
- **Creates/Updates the Shelf Button:** Adds an icon-only **`Inbetweener`** button (using `icons/ml_inbetweener.png`) to the chosen shelf that runs:
  ```python
  import ml_inbetweener
  ml_inbetweener.show()
  ```
- **Syncs Paths & Opens Immediately:** Resets any stale `QSettings` paths to match the installed folder and opens the floating **ML Motion Inbetweener** window right away—no Maya restart required.

> [!NOTE]
> In Maya, **ML Motion Inbetweener** opens as a floating `QDialog` parented to Maya's main window so it stays on top cleanly without locking your viewport. To re-open it anytime, click the **Inbetweener** shelf button or run `import ml_inbetweener; ml_inbetweener.show()` in a Python tab of the Script Editor.

---

## Hardware Device Selection (`Settings` Tab)

Both Blender and Maya let you choose the inference device under **Settings -> Engine & Model**:

<p align="center">
  <img src="media/ui_settings_engine_and_solver.png" width="100%" alt="Blender and Maya side-by-side: Settings tab highlighting Solver & Post-Process, Worker Device, Bundled ONNX Engine, and live worker badge">
</p>

- **`Auto (GPU)`** *(default)* — Uses **`DmlExecutionProvider` (DirectML)** for bundled ONNX models on NVIDIA, AMD, and Intel Windows GPUs, or **CUDA** when running raw PyTorch `.pt` checkpoints in developer mode, automatically falling back to **CPU** if no GPU provider is available.
- **`CPU Only`** — Forces inference onto the CPU (`CPUExecutionProvider`), keeping 100% of GPU VRAM free for heavy scenes or GPU renders.

The worker indicator in the bottom-right of the sticky footer displays the active state (`Idle`, `Ready (GPU)`, `Ready (CUDA)`, `Ready (CPU)`, or `Warm (DML|CUDA|CPU)`). Click **`Stop Worker (Free VRAM)`** (Blender) or **`Stop Background Worker`** (Maya) in **Settings** anytime to release memory; the worker restarts automatically on your next generation.

---

## Developer / Custom Model Mode (Optional)

If you are running directly from the source repository or testing your own trained checkpoints:

1. Open the **Settings** tab and check **`Custom / Developer Paths`**.
2. Configure the four path fields:
   - **`Python`** — Path to a Python executable with `onnxruntime-directml` (or `torch`) and `numpy` installed.
   - **`Project Dir`** — Folder containing `inference/worker.py` (your cloned repo root or release folder).
   - **`Model (.onnx/.pt)`** — Either an ONNX directory containing `model.onnx` + `model_meta.json`, a direct `model.onnx` file, or a PyTorch `.pt` checkpoint (e.g., `checkpoints/full_100style_lafan_v2/best.pt`).
   - **`Dataset / Meta`** *(Blender)* / **`Model Meta (.json/.pt)`** *(Maya)* — Path to `model_meta.json` (for `.onnx` models; Maya auto-fills sibling `model_meta.json` when you pick an `.onnx` file) or the preprocessed dataset `.pt` (required only for raw PyTorch `.pt` checkpoints).

> [!TIP]
> To export a custom PyTorch checkpoint into a lightweight self-contained ONNX bundle (~33 MB `fp16` + ~68 KB `model_meta.json`), run:
> ```powershell
> python -m packaging.export_onnx --ckpt checkpoints/my_run/best.pt --data_pt data/my_dataset.pt --out_dir dist/model --precision fp16
> ```
