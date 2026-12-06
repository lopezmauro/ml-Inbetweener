| [Home](Home) | [Installation](Installation) | ▸ Poses & Timeline | [Guides & Feel](Guides-and-Motion-Feel) | [Custom Rig Mapping](Custom-Rig-Mapping) | [Troubleshooting](Troubleshooting) |
| :---: | :---: | :---: | :---: | :---: | :---: |

# Poses and Timeline Workflow

The **Poses** tab and the persistent **Sticky Footer** form the core animation loop of **ML Motion Inbetweener**: define your Start, End, and optional In-Between poses, control how strongly each body group is constrained, generate full clips or splice local frame ranges, and explore takes rapidly with **Next Seed**.

<p align="center">
  <img src="media/ui_poses_target_and_weights.png" width="100%" alt="Blender and Maya side-by-side: Poses tab in Target Rig mode highlighting Pose Source switcher, Capture/Restore, Soft Body-Group Weights, and Footer controls">
</p>

---

## Target Rig Mode vs. Canonical Rigs Mode

When **Enable Target Rig Mapping** is turned off (or no custom rig is mapped yet), the **Poses** tab works with standalone **Canonical Rigs** (the model's native 23-joint 100STYLE skeleton).

Once you map a custom character rig in the **[Mapping](Custom-Rig-Mapping)** tab, a Pose Source switcher appears at the top of the **Poses** tab:

- **`Target Rig`** *(Blender)* / **`Target Rig Poses`** *(Maya)* — Pose and keyframe your custom character rig directly, either live from the timeline or via Capture/Restore snapshots. Generated motion bakes straight back onto your Target Rig (while also updating the internal `Generated_Motion` / `Generated_Motion_GRP` skeleton).
- **`Canonical Rigs`** — Pose separate lightweight canonical skeletons (`Pose_Rig` / `Start_Pose_GRP`, `End_Pose_GRP`, `InBetween_*`) and automatically retarget the generated output onto your mapped Target Rig. Useful for rapid blocking or laying out spatial staging in the viewport.

---

## Working in Target Rig Mode (Live Timeline vs. Snapshots)

Inside **`Target Rig Poses (<RigName>)`**, you can choose between two workflows with the **`Read Directly From Timeline`** checkbox:

### Option A: Live Timeline (`Read Directly From Timeline` Checked)

Ideal when you are blocking an animation directly on your character's timeline (e.g., keyframe A on frame 1, keyframe B on frame 72, and existing animation before or after):

1. Check **`Read Directly From Timeline`**.
2. Set **`Start`** and **`End`** in the Sticky Footer to match the range you want to fill (for example, `F1` to `F72`).
3. Click **`Generate Motion`**.

The plugin automatically reads your Target Rig's evaluated pose at `Start` and `End` on every generation, keeps your Start and End frames exact, and **splices** only the frames inside `[Start..End]`—all keyframes outside that range remain completely untouched.

> [!NOTE]
> When **`Read Directly From Timeline`** is checked, the clip uses your exact `[Start..End]` frame span rather than estimating a different duration.

### Option B: Snapshot Capture & Restore (`Read Directly From Timeline` Unchecked)

Ideal when you want to iterate freely on poses without committing keyframes first, or let **`Auto Duration`** calculate the optimal clip length from travel distance:

1. Pose your Target Rig for the beginning of the shot and click **`Capture Start Pose`** (updates to **`Start Pose (F#)`** with a checkmark).
2. Pose your Target Rig for the end of the shot and click **`Capture End Pose`** (updates to **`End Pose (F#)`**).
3. Or click **`Capture Both From Timeline (F# & F#)`** to capture both boundary frames in one click from your current footer `Start` and `End` frames.
4. Click **`Restore`** (circular rewind icon in Blender / **`Restore`** button in Maya) next to any captured slot to snap your Target Rig's controls back to that saved snapshot for tweaking.

---

## Working in Canonical Rigs Mode

When using **Canonical Rigs**:

- **Blender (`Boundary Poses`):**
  1. Click **`Spawn Rig`** to import a clean stick-display 100STYLE skeleton (`Pose_Rig`).
  2. Duplicate it (`Shift+D`) to create a second skeleton for your End pose, move/pose both in Pose Mode, and assign them to **`Start Pose`** and **`End Pose`**.
- **Maya (`Start & End Poses`):**
  1. Click **`Spawn Start + End Rigs`** to create `Start_Pose_GRP` at `(0, 0, 0)` and `End_Pose_GRP` 2.5m forward along Z—both fields populate automatically. *(Or click **`Spawn Single Rig`** for a single `Pose_Rig_GRP`.)*
  2. To assign an existing skeleton, select its root group or `Hips` joint and click **`Use Sel`** next to **`Start Rig:`** or **`End Rig:`**.

---

## In-Between Poses & Snap In-Between

Add as many interior **In-Between Poses** as you want to direct mid-clip staging, turns, jumps, or hero breakdowns.

### Adding & Managing In-Betweens

| Action | Blender | Maya | What It Does |
|---|---|---|---|
| **Add / Capture** | **`+`** button | **`Capture`** *(Target)* / **`Add Sel`** or **`Dup Start`** *(Canonical)* | In Target mode, captures the current Target Rig pose at the current frame. In Canonical mode, Blender duplicates `Generated_Motion` (or Start/End) at the current frame as `InBetween_F#`; Maya lets you add a selected rig or duplicate Start. |
| **Snap to Generated Frame** | **`Snap`** *(Canonical)* | **`Snap`** *(Canonical)* | Copies `Generated_Motion`'s evaluated pose at the current timeline frame onto the selected In-Between skeleton and sets `Frame` to that frame—great for scrubbing to a frame you almost like, snapping, tweaking one arm or hip, and regenerating. |
| **Update / Restore Snapshot** | **`Re-Capture`** / **`Restore`** *(Target)* | **`Re-Capture`** / **`Restore`** *(Target)* | Overwrites the active In-Between snapshot from the current frame, or restores it back onto your Target Rig controls. |
| **Remove** | **`-`** button | **`Remove`** | Removes the selected In-Between from the list (canonical scene rigs are kept unless deleted manually). |

- **`Auto Frame`** *(checked by default on new canonical entries)* — Automatically places the In-Between along the timeline proportionally by spatial arc-length distance between Start and End.
- **`Frame`** *(uncheck `Auto Frame`)* — Locks the In-Between to an exact timeline frame.
- Selecting an In-Between in the list highlights it in the viewport with a gold double ground halo (both Blender OpenGL overlays and Maya's `ML_Inbetweener_Guides_GRP`).

---

## Per-Body-Group Constraint Weights

Every **In-Between Pose**—and optionally the **End Pose**—supports continuous per-body-group weights from **`0.0` to `1.0`**:

- **`0.0` (Free)** — The model completely ignores this body group from the pose and synthesizes it naturally from surrounding momentum and Motion Feel.
- **`0.1 – 0.9` (Soft Guide)** — Softly biases the body group toward the pose without rigid snapping (trained natively with calibrated noise conditioning).
- **`1.0` (Hard Lock)** — Exact pose lock on that body group at the target frame.

The 7 controllable body groups are:

| Body Group (Blender / Maya) | What It Controls |
|---|---|
| **`Root Position`** / **`Root Pos:`** | Global pelvis XYZ translation (set to `0.0` if you want a pose's upper body to follow a Floor Path Curve instead) |
| **`Hips & Spine`** | Pelvis orientation and spine joints (`Chest` through `Chest4`) |
| **`Neck & Head`** | `Neck` and `Head` look direction/tilt |
| **`Left Arm`** / **`Right Arm`** | Collar, upper arm, forearm, and wrist |
| **`Left Leg`** / **`Right Leg`** | Thigh, shin, ankle, and toe |

To make the **End Pose** soft instead of hard-locked (for example, locking only where the character lands while letting the arms swing naturally), enable **`End Pose Weights`** (Blender) / **`Soft End Pose Weights (0 = free, 0.5 = soft, 1 = lock)`** (Maya) and lower individual limb weights.

<!-- GIF_SLOT: 03_inbetween_soft_weights.gif | 720p | 5–6s loop
Shot: Add an In-Between pose mid-clip, lower Left Arm and Root Position weights to soft (~0.5) vs. hard lock (1.0), and regenerate to show smooth partial guidance.
Ready-to-drop Markdown:
![In-Between pose with soft body-group weights](media/03_inbetween_soft_weights.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/03_inbetween_soft_weights.gif`** *(720p, 5–6s loop)*
> Add an In-Between pose mid-clip, lower **Left Arm** and **Root Position** weights to soft (`~0.5`) vs. hard lock (`1.0`), and regenerate to show smooth partial guidance.

---

## Full Generation vs. Range Splice Regeneration

The persistent **Sticky Footer** at the bottom of the panel controls timing and generation mode from any tab:

### Full Clip Mode (`Range` Unchecked)

- **`Auto Duration`** *(checked by default)* — Estimates natural clip duration from travel distance (and automatically expands to accommodate any **Floor Path Timing Marker** `Hold` frames). Adjust **`Scale`** (`0.50`–`1.50`, default `1.0`) to make the auto-estimated pacing faster (`<1.0`) or slower (`>1.0`).
- **Fixed Frame Range (`Auto Duration` unchecked)** — Set exact **`Start`** and **`End`** frames manually, or click **Sync** (preview-range icon in Blender / **`Sync`** button in Maya) to pull the range directly from your timeline playback/preview range.
- Click **`Generate Motion`** (shows `(F#-F#)` or `(F#+)` when starting after frame 1).

### Local Range Splice Mode (`Range` Checked)

Once a full clip exists (`Generated_Motion` in Blender / `Generated_Motion_GRP` in Maya), check **`Range`** in the sticky footer to re-roll or refine **only a sub-section** of the animation:

1. Check **`Range`** and set the splice **`Start`** and **`End`** frames (or click **Sync**).
2. *(Optional)* Add a 3D Handle, tweak Motion Feel, or change the **`Seed`** for just that span.
3. Click **`Generate Range (F#-F#)`**.

Under the hood, the solver pads at least `max(4, Overlap)` seam-lock context frames on both sides of `[Start..End]`, hard-locks those boundary context frames to the existing animation, generates the replacement interior, and splices only the selected range back into the action (and re-retargets your Target Rig if enabled). In Blender, the viewport highlights the active splice zone in **green** with **coral-red** seam-lock traces on each side.

<!-- GIF_SLOT: 04_range_splice_timeline.gif | 720p | 5–6s loop
Shot: Enable Range mode in the sticky footer (highlighting the green/coral seam-lock floor zone in Blender), click Generate Range, and scrub across the seamless splice without disturbing outer keys.
Ready-to-drop Markdown:
![Range mode local timeline splice regeneration](media/04_range_splice_timeline.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/04_range_splice_timeline.gif`** *(720p, 5–6s loop)*
> Enable **Range** mode in the sticky footer (highlighting the green/coral seam-lock floor zone in Blender), click **Generate Range**, and scrub across the seamless splice without disturbing outer keys.

---

## Seed & Next Seed Variations

The **`Seed`** field (`0`–`999999`, default `42`) controls the initial noise sample for the Flow Matching ODE solver. Changing the seed keeps every pose lock, path, handle, and Motion Feel setting identical while producing a fresh locomotion variation (different starting foot, stride timing, or subtle upper-body nuance).

Click **Next Seed** (refresh icon beside `Generate Motion` in Blender / **`Next Seed`** button in Maya) to increment `Seed` by `+1` and immediately generate a new take in one click—this works in both **Full** and **Range** modes.

<!-- GIF_SLOT: 05_next_seed_variations.gif | 720p | 4–5s loop
Shot: Click the Next Seed button twice on the same Start/End poses to cycle through distinct natural locomotion variations.
Ready-to-drop Markdown:
![Cycling motion variations with Next Seed](media/05_next_seed_variations.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/05_next_seed_variations.gif`** *(720p, 4–5s loop)*
> Click the **Next Seed** button twice on the same Start/End poses to cycle through distinct natural locomotion variations.

---

## Automatic Pre-Generate Smart Checks

Before launching inference, both Blender and Maya automatically run a **Pre-Check** dialog if any conflict or setup gap is detected:

1. **Missing Target Rig Captures** — Offers one-click options to **Capture Missing Pose(s) from Timeline**, **Enable 'Read Directly From Timeline'**, or **Switch to Canonical Rigs (Retarget Output)**.
2. **Uncaptured Canonical In-Betweens in Target Mode** — Offers to automatically retarget and capture canonical In-Betweens onto your Target Rig.
3. **Path Curve vs. Pose Conflicts** *(Start/End > 0.50m from path endpoints, or an In-Between with `Root Position > 0.1` > 0.35m off the curve)* — Lets you **Move Pose(s) to Path**, **Fit Path Curve to Start/End**, **Ignore Pose Root (Follow Path)**, or **Continue Anyway**.
4. **Clip Length Changed (>15% with Target Rig Mapping)** — Optionally rescales In-Between frames and Handle/Path Marker timings proportionally to fit the new clip length.

---

## Solver & Post-Process Reference (`Settings` Tab)

| Setting (Blender / Maya) | Default | What It Controls |
|---|---|---|
| **`Denoise Steps`** / **`ODE Steps`** | `20` (`4`–`60`/`64`) | Flow Matching ODE integration steps. `16–24` is fast and crisp; lower (`8–12`) previews faster, higher (`30+`) adds subtle refinement. |
| **`Foot-Lock IK`** / **`3-Pass Foot-Lock IK`** | On | Runs 3-pass analytic 2-bone IK + smooth pelvis lowering on stance feet to eliminate foot sliding and floor penetration. |
| **`Smooth Boundary Easing`** + **`Ease Frames`** | On (`6`f) | Blends any residual seam delta gently across adjacent frames using raised-cosine easing while keeping boundary poses exact. |
| **`Sliding-Window Chaining (>120f)`** / **`Multi-Window Chaining (>120f)`** + **`Handoff Frames`** / **`Overlap`** | On (`4`f) | Automatically chains overlapping windows with SLERP stitching so clips longer than 120 frames (up to 1,200 frames) generate seamlessly. |
| **`Also Export BVH`** / **`Also Export BVH to Temp Folder`** | Off | Writes `pred_blender.bvh` (next to `.blend` or temp) or `<temp>/ml_inbetweener/pred_maya.bvh` alongside direct keyframe baking. |
