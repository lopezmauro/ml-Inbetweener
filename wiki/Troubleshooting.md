| [Home](Home) | [Installation](Installation) | [Poses & Timeline](Poses-and-Timeline-Workflow) | [Guides & Feel](Guides-and-Motion-Feel) | [Timing Strip HUD](Timing-Strip-HUD) | [Custom Rig Mapping](Custom-Rig-Mapping) | ▸ Troubleshooting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |

# Troubleshooting

Common solutions for installation, GPU/DirectML worker startup, custom rig retargeting, guides/path curves, and timeline splicing in **Blender** and **Autodesk Maya**.

---

## Installation & Startup Issues

### Blender: Extension vs. Legacy Add-on Install Error
- **Blender 4.2+:** Use **`Edit -> Preferences -> Get Extensions -> Install from Disk...`** (or drag-and-drop `ml-inbetweener-blender-win64-v*.zip` directly into Blender). Do **not** unzip the archive beforehand.
- **Blender 3.6–4.1:** Use **`Edit -> Preferences -> Add-ons -> Install...`** and enable **Animation: ML Motion Inbetweener**.
- **Panel not visible:** Make sure the cursor is inside a **3D Viewport**, press **`N`** to toggle the right Sidebar, and click the **`Inbetweener`** tab.

### Maya: `Expected scripts folder at ...` or Moved Folder Error
- Ensure you **extracted the entire** `ml-inbetweener-maya-win64-v*.zip` archive before dragging `drag_and_drop_install.py` into Maya—do not drag the script from inside a zipped folder preview in Windows Explorer.
- If you later move or rename the extracted folder, drag `drag_and_drop_install.py` into Maya again. This rewrites `<userAppDir>/modules/ml_inbetweener.mod` and automatically refreshes the saved paths in `QSettings`.

### Maya: Shelf Button Was Skipped or Doesn't Appear
- If the installer reports `[ML Inbetweener] Shelf button skipped`, open Maya's **Animation** shelf (or your target shelf) first so Maya initializes the shelf layout, then re-drag `drag_and_drop_install.py`.
- You can always launch the UI manually from a **Python** tab in Maya's Script Editor:
  ```python
  import ml_inbetweener
  ml_inbetweener.show()
  ```
- If the shelf button displays a generic joint icon (`Inbtw`) instead of the custom icon, verify the `icons/ml_inbetweener.png` file exists inside your extracted module folder and re-drag `drag_and_drop_install.py`.

---

## GPU, DirectML & Warm Worker Issues

### First Generation Takes Several Seconds
- Normal on the first run of a session: the background worker process (`inference/worker.py`) starts up and initializes the DirectML/CUDA execution graph for `model.onnx`. A modal progress indicator displays the active stage (`Starting inference worker...` -> `Loading neural motion model...` -> `Generating motion...`).
- All subsequent generations reuse the warm worker (`● Warm (DML)` / `● Warm (CUDA)` / `● Warm (CPU)`) and run much faster.

### `Warm worker failed to start` or `Warm worker disconnected`
1. **Check the console for exact stderr:**
   - **Blender:** Open **`Window -> Toggle System Console`** (Windows) to read the worker error output.
   - **Maya:** Open the **Script Editor** and **Output Window**—the error popup also prints the last lines of `Worker stderr`.
2. **Test `CPU Only`:** Open **Settings -> Engine & Model**, switch **`Worker Device`** from **`Auto (GPU)`** to **`CPU Only`**, click **`Stop Worker (Free VRAM)`** (Blender) / **`Stop Background Worker`** (Maya), and try generating again.
   - If `CPU Only` works while `Auto (GPU)` fails, update your Windows GPU graphics driver (DirectX 12 / DirectML runtime) or free GPU VRAM by closing heavy viewport renders.
3. **Antivirus / Windows Defender:** Bundled releases execute `<addon_or_module>/runtime/python.exe`. If an endpoint security tool blocks unsigned embeddable executables, whitelist the plugin folder.
4. **Custom / Developer Paths (`Missing model_meta.json`, `Missing worker script`, or `Incompatible checkpoint arch`):**
   - When using a bundled release, uncheck **`Custom / Developer Paths`** in **Settings** so the plugin uses its built-in runtime and ONNX bundle (`Bundled ONNX Engine (Ready)`).
   - When running a custom `.onnx` model, ensure `model_meta.json` sits next to `model.onnx` (and is set in **`Dataset / Meta`** / **`Model Meta (.json/.pt)`**).
   - PyTorch `.pt` checkpoints must match `arch='flat_temporal_v3_fourier'` and require a matching preprocessed dataset `.pt` plus a Python environment with `torch` and `numpy`.

### Freeing GPU VRAM Between Heavy Renders
- Open the **Settings** tab and click **`Stop Worker (Free VRAM)`** (Blender) or **`Stop Background Worker`** (Maya). The worker shuts down cleanly and automatically restarts on your next generation.

<p align="center">
  <img src="media/ui_settings_engine_and_solver.png" width="100%" alt="Blender and Maya side-by-side: Settings tab showing Worker Device selection, Bundled ONNX Engine status, Stop Worker, and live worker badge">
</p>

---

## Custom Rig Mapping & Retargeting Issues

### `Missing required Target Rig mapping(s): ...`
- Open the **Mapping** tab and expand any group marked with a red error icon / **`Missing N`** badge (`Core`, `Arms`, `Legs`).
- Every rig needs: **`Hips / COG`**, at least one **`Spine`** slot, **`Head`**, limb Upper/Lower/End **`Read (Deform)`** bones, corresponding **`Write (Control)`** bones when `Split Deform / Control` is checked, and **`Hand IK`** / **`Foot IK`** targets for any limb set to **`IK`** Drive Mode.

### Arms Hang Too Low, Cross the Torso, or Twist After Retargeting
- Most commonly caused by a non-standard bind/rest pose (curved elbows, pitched clavicles, or deep A-Pose):
  1. Ensure **`Auto A-Pose`** is checked in **Mapping -> Retargeting & Calibration**.
  2. If the issue persists, manually pose your Target Rig into a clean **T-Pose** (straight horizontal arms, palms down, straight legs) and click **`Capture T-Pose`**.
  3. Click **`Retarget Generated_Motion Now`** to re-bake the existing clip immediately without re-running neural inference.

### Character Faces the Wrong Direction or Walks Backward
- Check the Calibration Health Badge in **Mapping** for `· Yaw Ndeg`. Auto-calibration detects rig facing yaw automatically, so if it's wrong, check that your **`Left`** and **`Right`** leg/arm slots are not swapped and that **`Hips / COG`** and **`Head`** point to the correct bones.

### Limbs Don't Move or Ignore Generated Motion (Control Rigs)
- **IK / FK switch mismatch:** Verify your character rig's own IK/FK switch attributes match the **`FK` / `IK`** Drive Mode selected for each limb in the **Mapping** tab—or re-run **`Auto-Map` -> `Detect Automatically`** so live micro-nudge probing detects the rig's currently active controls.
- **Locked or constrained channels (Maya):** Baking intentionally skips locked, non-keyable, or non-`animCurve` constrained channels to avoid breaking rig setups. If a control isn't receiving keys, check whether its translate/rotate channels are locked or driven by an active constraint.
- **Rigify / CloudRig pole vectors (Blender):** Built-in templates automatically enable `pole_vector` when limbs are in `IK` mode. If elbows/knees flip on a custom rig, assign **`Elbow Pole`** / **`Knee Pole`** slots in the **Mapping** tab.

### Feet Slide or Sink Below the Floor on a Custom Rig
- Confirm **`Foot-Lock IK`** is enabled in **both** the **Settings** tab (canonical generation) and the **Mapping** tab (target-proportion retargeting).
- Set **`Left Leg`** and **`Right Leg`** Drive Modes to **`IK`** with **`Foot IK`** mapped—IK legs preserve exact floor contacts far better than FK-only leg baking.
- Enable **`Scale Travel`** so horizontal root stride scales proportionally to your character's leg length.

### Maya Undo & Graph Editor Notes
- **Internal probes & viewport guides:** Micro-nudge probing and `ML_Inbetweener_Guides_GRP` updates run with undo suspended so they never clutter Maya's Undo stack.
- **Baking undo:** Keyframe baking writes keys directly across the clip frames without wrapping all frames in a single undo chunk—save your scene (or use **Range** mode / a backup animation layer) before overwriting hero keys.
- **Gimbal flips:** Both canonical and Target Rig bakers read each node's actual `.rotateOrder` and apply shortest-path Euler unwrapping (`setToClosestSolution`) frame-by-frame to prevent `±360°` jumps.

---

## Guides, Floor Path & Timeline Splicing Issues

### `Range` Checkbox Is Disabled / `Generate a full clip first before using Range mode`
- **`Range`** mode requires an existing **`Generated_Motion`** (Blender) or **`Generated_Motion_GRP`** (Maya) skeleton in the scene to supply seam-lock context frames on both sides of `[Start..End]`. Run a normal Full generation first (with `Range` unchecked).

### `Pose(s) conflict with Path Curve` Dialog Pops Up
- Triggered when Start/End poses are `>0.50m` away from the endpoints of `Motion_Path`, or an active In-Between with `Root Position > 0.1` is `>0.35m` off the curve.
- Choose the option matching your intent:
  - **`Move Pose(s) to Path`** — Moves the conflicting pose roots onto the curve.
  - **`Fit Path Curve to Start/End`** — Refits the curve endpoints to your Start/End poses.
  - **`Ignore Pose Root (Follow Path)`** — Sets conflicting In-Between `Root Position` weights to `0.0` so upper-body poses still apply while the root follows `Motion_Path`.

### Red Warning / `Fast!` Speed Tag on Path Timing Markers (`>4.2 m/s`)
- The character is being asked to cover too much distance along `Motion_Path` in too few frames. Increase the frame gap between markers, shorten the curve segment, or lower **`Hold`** frames on adjacent markers until the `In / Out` readout falls back into **`Walk`** (`<1.9 m/s`) or **`Run`** (`<3.6 m/s`).

### Timing Marker Frames Shift When `Auto Duration` Is Checked
- **`Auto Duration`** estimates clip length dynamically (expanding automatically for `Hold` frames). If you need Path Timing Markers or In-Betweens to land on **exact** timeline frames relative to a fixed clip end, uncheck **`Auto Duration`** in the Sticky Footer and set explicit **`Start`** and **`End`** frames.

### Animated Feel Curves Not Updating in Maya
- Make sure you keyed at least **2 keyframes** on the Feel axis (via the **`K`** button or **`Key Feel`**) so Maya creates an `animCurve` on **`ML_Inbetweener_Feel_CTRL`**, and verify the **`Animated: N Feel curve(s) on ML_Inbetweener_Feel_CTRL`** badge is visible in the **Feel** tab.
- To inspect or edit tangents, click **`Graph Ctrl`** and open Maya's **Graph Editor**.
- Remember that clicking **`Auto All`** unpins sliders; use **`Clear Keys`** if you also want to remove existing animation curves from `ML_Inbetweener_Feel_CTRL`.
