# Wiki Showcase GIF Shotlist (`wiki/media/`)

Production checklist for recording and dropping showcase GIFs into `wiki/media/`. Each filename below matches the exact placeholder comment and relative path (`media/<filename>`) already embedded in the corresponding Wiki page.

## Recording Guidelines

- **Resolution:** `1280×720` (720p) — crisp UI text + clean viewport framing.
- **Frame Rate:** `24–30 fps` (loopable clips `4–6s`, target `<5–8 MB` per GIF via palette optimization).
- **Drop-In Workflow:** Save each GIF into `wiki/media/<filename>`, then uncomment the `![Caption](media/<filename>)` line inside the matching `<!-- GIF_SLOT: ... -->` block and remove the temporary `> [!NOTE]` placeholder callout.

---

## Shotlist Checklist

| Done | # | Filename (`wiki/media/...`) | Target Wiki Page | Specs | DCC | 1-Sentence Shot Description |
|---|---|---|---|---|---|---|
| [ ] | 01 | `01_pose_to_pose_overview.gif` | [Home](Home.md) | 720p, 5–6s loop | Blender or Maya | Pose Start and End skeletons in the viewport, click **Generate Motion**, and play back the resulting full-body locomotion clip. |
| [ ] | 02 | `02_maya_drag_drop_install.gif` | [Installation](Installation.md) | 720p, 4–5s | Maya | Drag `drag_and_drop_install.py` into Maya's viewport, confirm **Open UI** in the installer dialog, and show the new **Inbetweener** shelf button and floating tool window. |
| [ ] | 03 | `03_inbetween_soft_weights.gif` | [Poses & Timeline](Poses-and-Timeline-Workflow.md) | 720p, 5–6s loop | Blender | Add an In-Between pose mid-clip, lower **Left Arm** and **Root Position** weights to soft (`~0.5`) vs. hard lock (`1.0`), and regenerate to show smooth partial guidance. |
| [ ] | 04 | `04_range_splice_timeline.gif` | [Poses & Timeline](Poses-and-Timeline-Workflow.md) | 720p, 5–6s loop | Blender | Enable **Range** mode in the sticky footer (highlighting the green/coral seam-lock floor zone in Blender), click **Generate Range**, and scrub across the seamless splice without disturbing outer keys. |
| [ ] | 05 | `05_next_seed_variations.gif` | [Poses & Timeline](Poses-and-Timeline-Workflow.md) | 720p, 4–5s loop | Blender or Maya | Click the **Next Seed** button twice on the same Start/End poses to cycle through distinct natural locomotion variations. |
| [ ] | 06 | `06_effector_handle_reach.gif` | [Guides & Feel](Guides-and-Motion-Feel.md) | 720p, 5–6s loop | Blender or Maya | Spawn a **Right Hand** 3D Handle (`Static` or animated `Trajectory`), adjust **Ease In / Ease Out**, and play back the character smoothly reaching through the target trail. |
| [ ] | 07 | `07_floor_path_curve_edit.gif` | [Guides & Feel](Guides-and-Motion-Feel.md) | 720p, 5–6s loop | Blender | Spawn `Motion_Path`, sculpt a turn in Edit Mode using `G`, widen corridor rails with `Alt+S`, twist facing chevrons with `Ctrl+T` for a sidestep/backward segment, and generate. |
| [ ] | 08 | `08_path_timing_markers.gif` | [Guides & Feel](Guides-and-Motion-Feel.md) | 720p, 5–6s loop | Blender or Maya | Add a Path Timing Marker with a **Hold** pause, watch live `In / Out m/s` speed tags update, and play back the character walking, pausing, and accelerating along the curve. |
| [ ] | 09 | `09_motion_feel_presets_and_keys.gif` | [Guides & Feel](Guides-and-Motion-Feel.md) | 720p, 5–6s loop | Blender or Maya | Pick a Feel preset (e.g., `Sneaky / Crouched` or `Happy / Skip`), drag a slider to auto-pin it (or keyframe a mid-clip Feel transition), and compare the generated gait. |
| [ ] | 10 | `10_custom_rig_automap_retarget.gif` | [Custom Rig Mapping](Custom-Rig-Mapping.md) | 720p, 5–6s loop | Blender or Maya | Pick a custom character rig (e.g., Rigify/CloudRig in Blender or NURBS/HIK rig in Maya), click **Auto-Map**, confirm green health status, and play back the retargeted motion with planted feet. |
| [ ] | 11 | `11_tpose_capture_and_retarget_now.gif` | [Custom Rig Mapping](Custom-Rig-Mapping.md) | 720p, 4–5s loop | Blender or Maya | Pose a non-standard rest rig into T-Pose, click **Capture T-Pose**, then click **Retarget Generated_Motion Now** to instantly fix arm alignment without re-running inference. |
