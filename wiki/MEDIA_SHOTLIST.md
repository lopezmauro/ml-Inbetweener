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
| [x] | 01 | `01_pose_to_pose_overview.gif` / `.mp4` | [Home](Home.md) | Edited capture + captions | Blender | Pick Start & End poses, click **Generate Motion**, and play back natural full-body movement. |
| [ ] | 02 | `02_maya_drag_drop_install.gif` | [Installation](Installation.md) | 720p, 4–5s | Maya | Drag `drag_and_drop_install.py` into Maya's viewport, confirm **Open UI** in the installer dialog, and show the new **Inbetweener** shelf button and floating tool window. |
| [x] | 03 | `03_inbetween_soft_weights.gif` / `.mp4` | [Poses & Timeline](Poses-and-Timeline-Workflow.md) | Edited capture + captions | Blender | Add a middle pose, compare full lock (`1.0`) vs. lowering arm weights (`0.0`) so arms swing freely. |
| [x] | 04 | `04_range_splice_timeline.gif` / `.mp4` | [Poses & Timeline](Poses-and-Timeline-Workflow.md) | Edited capture + captions | Blender | Enable **Range**, pick `Happy / Skip`, and click **Generate Range** so only the green zone updates. |
| [x] | 05 | `05_next_seed_variations.gif` / `.mp4` | [Poses & Timeline](Poses-and-Timeline-Workflow.md) | Edited capture + captions | Blender | Click **Next Seed** on the same Start/End poses to generate a fresh natural take instantly. |
| [x] | 06 | `06_effector_handle_reach.gif` / `.mp4` | [Guides & Feel](Guides-and-Motion-Feel.md) | Edited capture + captions | Blender | Guide a hand along an animated 3D trajectory target while the body leans and reaches smoothly. |
| [x] | 07 | `07_floor_path_curve_edit.gif` / `.mp4` | [Guides & Feel](Guides-and-Motion-Feel.md) | Edited capture + captions | Blender | Follow a sculpted Floor Path Curve with a Timing Marker **Hold** pause and live `m/s` speed feedback *(covers both Path Curve & Timing Markers)*. |
| [x] | 09 | `09_motion_feel_presets_and_keys.gif` / `.mp4` | [Guides & Feel](Guides-and-Motion-Feel.md) | Edited capture + captions | Blender | Switch Feel presets (`Happy / Skip`, `Swagger / Loose`) and keyframe them to blend styles mid-walk. |
| [x] | 10 | `10_custom_rig_automap_retarget.gif` / `.mp4` | [Custom Rig Mapping](Custom-Rig-Mapping.md) | Edited capture + captions | Blender | Pick a custom character rig (`RIG-Snow`), auto-map bones, and apply or generate motion straight onto the rig. |
| [x] | 11 | `11_several_rig_automap_retarget.gif` / `.mp4` | [Custom Rig Mapping](Custom-Rig-Mapping.md) | Edited capture + captions | Blender | Showcase one-click Auto-Map retargeting across multiple diverse rigs (Snow, tiny stylized `0.43x`, FK `Yaw 180°`, Rain). |
| [ ] | 12 | `11_tpose_capture_and_retarget_now.gif` | [Custom Rig Mapping](Custom-Rig-Mapping.md) | 720p, 4–5s loop | Blender or Maya | Pose a non-standard rest rig into T-Pose, click **Capture T-Pose**, then click **Retarget Generated_Motion Now** to instantly fix arm alignment without re-running inference. |
