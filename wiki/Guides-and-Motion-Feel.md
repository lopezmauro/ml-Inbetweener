| [Home](Home) | [Installation](Installation) | [Poses & Timeline](Poses-and-Timeline-Workflow) | ▸ Guides & Feel | [Custom Rig Mapping](Custom-Rig-Mapping) | [Troubleshooting](Troubleshooting) |
| :---: | :---: | :---: | :---: | :---: | :---: |

# Guides and Motion Feel

Use the **Guides** tab to direct *where* limbs and the character travel in 3D space, and the **Feel** tab to direct *how* the character moves—both globally and animated over time.

> [!TIP]
> Toggle real-time 3D viewport guides on or off anytime from the Sticky Footer: click the **eye icon** in Blender or the **`Guides`** toggle button in Maya (manages the click-through `ML_Inbetweener_Guides_GRP` node without touching your Undo stack).

<p align="center">
  <img src="media/ui_guides_handles_and_path.png" width="100%" alt="Blender and Maya side-by-side: Guides tab highlighting 3D Effector Handles, Floor Path Curve with Timing Markers, and Viewport Guides toggle">
</p>

---

## 3D Effector Handles (`Guides` Tab)

**3D Effector Handles** pull specific body parts toward static or animated 3D targets over any frame window using Masked ODE FK Guidance.

### Supported Effectors

- **`Head`**
- **`Left Hand`**
- **`Right Hand`**
- **`Left Foot`**
- **`Right Foot`**

### Creating & Editing Handles

- **Blender (`3D Effector Handles`):**
  - Click **`+`** to spawn a Sphere Empty (`Handle_<Effector>`) at the next unused effector's world position on the current frame.
  - Select any row to highlight its Empty in the viewport, or click **`Snap`** to snap an existing Empty onto the effector bone at the current frame.
  - Viewport overlays draw a color-coded 3D trail across `[Start..End]` (cyan at ease edges -> gold-orange at full weight), a pulsing sphere halo on the Empty, and a live tether line to the bone when the playhead is inside the active window.
- **Maya (`3D Effector Handles (Locators)`):**
  - Click **`Spawn`** to create a `spaceLocator` (`Handle_<Effector>`) decorated with 3 orthogonal wireframe sphere rings at the effector's current world position, or **`Add Sel`** to assign any existing Locator/Transform.
  - Click **`Snap`** to move the active handle Locator onto the character's effector at the current frame, or **`Remove`** to delete it from the list.
  - Native viewport guides (`ML_Inbetweener_Guides_GRP`) display `[F#-F#]` annotations and a pulsing halo that scales and shifts color (cyan -> gold -> emerald green) as you scrub through the handle's Ease In / Peak / Ease Out envelope.

### Handle Parameters

| Parameter | Default (Blender / Maya) | Description |
|---|---|---|
| **`Effector`** | Auto-picked unused | Body part guided toward the handle target (`Head`, `Left/Right Hand`, `Left/Right Foot`). |
| **`Mode`** | `Static` | **`Static`**: reach toward the target's static 3D position across `Start..End`. **`Trajectory`**: sample the target's animated 3D world position every frame across `Start..End`. |
| **`Start` / `End`** | `cur_f ± 10` | Active frame window during which the handle influences the effector. |
| **`Ease In` / `Ease Out`** | `8` / `8` frames | Number of frames to ramp handle strength smoothly from `0` up to peak weight and back down to `0`. |
| **`Ease` Curve** | `Smooth (S-Curve)` | Shape of the ease ramps: **`Smooth (S-Curve)`**, **`Linear`**, **`Ease In (Quad)`**, **`Ease Out (Quad)`**, or **`Cubic (Steep S)`**. |
| **`Weight`** | `1.0` *(Blender)* / `0.9` *(Maya)* | Peak guidance strength (`0.0` = off, `1.0` = strict contact/reach). |

<!-- GIF_SLOT: 06_effector_handle_reach.gif | 720p | 5–6s loop
Shot: Spawn a Right Hand 3D Handle (Static or animated Trajectory), adjust Ease In / Ease Out, and play back the character smoothly reaching through the target trail.
Ready-to-drop Markdown:
![3D Effector Handle guiding a character hand reach](media/06_effector_handle_reach.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/06_effector_handle_reach.gif`** *(720p, 5–6s loop)*
> Spawn a **Right Hand** 3D Handle (`Static` or animated `Trajectory`), adjust **Ease In / Ease Out**, and play back the character smoothly reaching through the target trail.

---

## Floor Path Curve (`Guides` Tab)

The **Floor Path Curve** guides the character's root trajectory across the floor with native Path-XZ conditioning and pelvis-yaw guidance.

### Spawning & Sculpting the Curve

1. Click **`Spawn`** in the **Floor Path Curve** section to create an editable `Motion_Path` curve connecting your Start, In-Between, and End poses (or a 3m default path if no poses are assigned yet).
2. Configure path tracking:
   - **`Path Follow`** *(Blender)* / **`Strength:`** *(Maya)* — Default `0.75` (`0.0` = ignore path, `1.0` = strict tracking).
   - **`Auto-Turn Along Curve`** *(Blender)* / **`Auto-Turn Pelvis Along Path`** *(Maya)* — Checked by default; automatically orients the pelvis along the curve's travel tangent.
3. Sculpt the curve directly in the viewport:
   - **Blender (3D Bézier Curve):** Press **`Tab`** to enter Edit Mode on `Motion_Path`:
     - **`G`** — Move control points to reshape turns and arcs.
     - **`Alt+S`** — Adjust **corridor width** (`radius`, shown by translucent cyan rails). Wider corridors give the character more lateral sway/freedom; tighter corridors enforce precise footing.
     - **`Ctrl+T`** — Adjust **facing yaw offset** (`tilt`, shown by directional chevrons: cyan = forward `<30°`, amber = strafe/turn `30°–135°`, magenta = backward `>135°`). Click the **Reset Facing Tilt** rewind button next to `Spawn` to zero all tilts.
     - Scrubbing the timeline shows a speed-colored centerline (blue = pause, green = walk, orange = run), frame beads every 5 frames, and a live green **Playhead Ghost** ring.
   - **Maya (Degree-3 NURBS Curve):** Right-click `Motion_Path` -> **Control Vertex** and move CVs to reshape the trajectory (click **`Use Sel`** to assign any existing NURBS curve, or **`Clear`** to detach). Native viewport guides (`ML_Inbetweener_Guides_GRP`) automatically update direction chevrons, Timing Marker pins, and the live green **Playhead Ghost** ring as you scrub. *(Maya NURBS curves use uniform corridor width and tangent facing without per-CV radius/tilt editing.)*

<!-- GIF_SLOT: 07_floor_path_curve_edit.gif | 720p | 5–6s loop
Shot: Spawn Motion_Path, sculpt a turn in Edit Mode using G, widen corridor rails with Alt+S, twist facing chevrons with Ctrl+T for a sidestep/backward segment, and generate.
Ready-to-drop Markdown:
![Sculpting Floor Path Curve trajectory, corridor width, and facing yaw](media/07_floor_path_curve_edit.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/07_floor_path_curve_edit.gif`** *(720p, 5–6s loop)*
> Spawn `Motion_Path`, sculpt a turn in Edit Mode using `G`, widen corridor rails with `Alt+S`, twist facing chevrons with `Ctrl+T` for a sidestep/backward segment, and generate.

---

## Path Timing Markers & Live `m/s` Speed Feedback

By default, the character moves along `Motion_Path` at **Constant Speed**. Add **Path Timing Markers** to choreograph stops, holds, slow-downs, and sprints along the curve:

1. Scrub to the frame where the character should reach a spot on the curve and click **`+`** (Blender) or **`Add`** (Maya).
2. Configure the marker:
   - **`Frame`** — Arrival frame on the timeline.
   - **`Hold`** (`0`–`300` frames) — Number of frames to pause/idle at that exact spot before resuming. When **`Auto Duration`** is checked in the footer, total clip duration automatically expands to fit all marker hold frames!
   - **`Pos`** (`0.0–1.0` in Blender / `0–100%` in Maya) — Arc-length progress along the curve (`0%` = start, `100%` = end).
   - **Snap Pos to Scene:**
     - **Blender:** Click the **3D Cursor** icon (**`Snap to 3D Cursor`**) to project Blender's 3D Cursor onto the closest point on `Motion_Path`.
     - **Maya:** Select any scene object/locator and click **`Snap`** to set `Pos%` to the closest point on `Motion_Path` to your selection.
   - **`Ease`** — **`Smooth`** (overshoot-free monotone PCHIP S-curve) or **`Linear`** (constant speed into this marker).
3. Click the **Reset** button (rewind icon in Blender / **`Reset`** in Maya) to clear all markers and return to constant speed.

### Reading Live `m/s` Speed Feedback

Both Blender and Maya calculate and display real-time incoming and outgoing travel speeds (`In: ... | Out: ...`) for the selected Timing Marker:

| Speed Range | Tag | Meaning |
|---|---|---|
| `< 0.15 m/s` | **`Pause`** | Standing still / Hold segment |
| `0.15 – 1.9 m/s` | **`Walk`** | Natural walking cadence |
| `1.9 – 3.6 m/s` | **`Run`** | Jogging to fast running |
| `>= 3.6 m/s` | **`Fast!`** | High-speed sprint (turns into a **red warning / error icon above `4.2 m/s`**, indicating you should spread frames further apart or shorten the segment) |

<!-- GIF_SLOT: 08_path_timing_markers.gif | 720p | 5–6s loop
Shot: Add a Path Timing Marker with a Hold pause, watch live In / Out m/s speed tags update, and play back the character walking, pausing, and accelerating along the curve.
Ready-to-drop Markdown:
![Path Timing Markers with hold pause and live speed feedback](media/08_path_timing_markers.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/08_path_timing_markers.gif`** *(720p, 5–6s loop)*
> Add a Path Timing Marker with a **Hold** pause, watch live `In / Out m/s` speed tags update, and play back the character walking, pausing, and accelerating along the curve.

---

## Motion Feel (`Feel` Tab)

The **Feel** tab gives you continuous, speed-residualized control over how the character performs the motion across a **12-dimensional kinematic style space**—no discrete style IDs required.

<p align="center">
  <img src="media/ui_feel_presets_and_keys.png" width="100%" alt="Blender and Maya side-by-side: Feel tab highlighting Curated Presets, Animated Feel keyframing, Primary Feel Axes, and Advanced Feel Axes">
</p>

### Presets, Pinning & `Auto All`

- **`Feel` Preset Dropdown** — Choose from **17 curated presets** (see table below). Picking a preset pins *only* the axes that define that style and leaves all remaining axes **unpinned (Auto)** so your poses and path speed stay natural.
- **Pinning vs. Auto:** Every axis has a pin toggle (pin icon in Blender / checkbox in Maya). Unpinned axes appear dimmed and are inferred automatically by the model. **Dragging or editing any slider automatically pins that axis.**
- **`Auto All`** — Unpins all axes, resets values to `0.0`, sets Step Timing to `Auto`, and resets the preset to `Auto (None)`.
- **`Feel Strength`** *(Blender)* / **`Feel Strength (CFG):`** *(Maya)* — Range `1.0`–`4.0` (default `1.75`). Controls Classifier-Free Guidance intensity: `1.0` is subtle, `1.5–2.2` is balanced, and `2.5+` strongly exaggerates pinned axes.

### 17 Curated Motion Feel Presets

| Preset | Character / Feel Focus |
|---|---|
| **`Auto (None)`** | All axes unpinned; pure pose/path-driven natural gait |
| **`Happy / Skip`** | High bounce & foot lift, tall hip height, lively arm swing |
| **`Marching`** | Crisp arm drive, tucked arm spread, elevated knees, upright torso |
| **`High Knees`** | Maximum foot lift, high body energy, long upbeat strides |
| **`Hop / Bouncy`** | Very high vertical pelvis spring, compact snappy steps |
| **`Proud / Strut`** | Leaned-back chest, fluid loose timing, hip/shoulder sway |
| **`Swagger / Loose`** | Strong hip/shoulder roll and twist, relaxed stride & wide arm swing |
| **`Angry / Heavy Drive`** | Aggressive forward arm drive, low flat bounce, snappy stance |
| **`Depressed / Slumped`** | Low body/arm energy, shuffling low foot lift, forward slump |
| **`Old / Hunched`** | Strong forward hunch, short slow steps, narrow stance, quiet tucked arms |
| **`Sneaky / Crouched`** | Deep hip crouch, forward torso lean, quiet arms, straight path |
| **`Tiptoe / Light`** | Elevated hip height on toes, crisp quiet arms, shorter steps |
| **`Robotic / Stiff`** | High stiffness, zero sway, tightly tucked arms, short mechanical steps |
| **`Wide / Heavy Stance`** | Broad lateral ankle stance, outstretched arms, heavy deliberate timing |
| **`Big Strides`** | Long bounding step size, lower hip drive, springy bounce |
| **`Limp (Favor Left)`** | Asymmetric left-favoring gait, stiffer cadence, low foot lift |
| **`Limp (Favor Right)`** | Asymmetric right-favoring gait, stiffer cadence, low foot lift |

### Primary Feel Axes & Step Cadence

All sliders span **`-2.5` to `+2.5`** (default `0.0`):

| Axis | `-2.5` (Negative) | `+2.5` (Positive) |
|---|---|---|
| **`Body Energy`** | Subdued, low-effort torso & leg drive | Vigorous, athletic drive |
| **`Arm Energy`** | Quiet, nearly still arms | Energetic, wide arm swing |
| **`Bounce`** | Flat, heavy vertical pelvis path | Bouncy, light vertical spring |
| **`Stiffness`** | Smooth, fluid timing | Snappy, abrupt accents |
| **`Swagger / Sway`** | Straight, rigid hips & shoulders | Loose hip/shoulder roll & twist |
| **`Crouch`** | Deep crouch / low hips | Tall posture / up on toes |

**Step Timing (`Steps` in Blender / `Step Timing:` in Maya):**
- **`Auto`** — Lets keyframes and travel speed pick natural stride cadence.
- **`Step Size`** *(Blender)* / **`Relative Step Size`** *(Maya)* (`-2.5` to `+2.5`) — Biases stride length (`-` quick tiny steps, `+` long loping strides).
- **`Target Steps`** *(Blender)* / **`Target Step Count`** *(Maya)* (`1`–`40`, default `4`) — Aims for an approximate number of footsteps across the clip.

### Advanced Feel Axes *(Collapsible)*

Expand **`Advanced Motion`** (Blender) or **`Advanced Feel Axes`** (Maya) for fine-grained posture and gait shaping (`-2.5` to `+2.5`):

| Axis | `-2.5` (Negative) | `+2.5` (Positive) |
|---|---|---|
| **`Torso Lean`** | Leaned back | Hunched / pitched forward |
| **`Foot Lift`** | Shuffling / dragging low | High-knee swing clearance |
| **`Stance Width`** | Narrow / tightrope footsteps | Wide, heavy lateral spacing |
| **`Limp / Asym`** | Favor left leg | Favor right leg (`0` = symmetric) |
| **`Arm Spread`** | Tucked close to torso | Outstretched wide from body |

---

## Animating Motion Feel Over Time (Both Blender & Maya)

You can keyframe Feel sliders across the timeline so a character smoothly transitions styles mid-clip (for example: normal walk on `F1` -> sneaky crouch on `F45` -> energetic sprint on `F90`).

### In Blender
1. Scrub to a frame, pin and adjust your desired Feel sliders (or pick a preset), and click **`Key`** in the **Motion Feel** header.
2. Scrub to another frame, adjust sliders (or pick another preset), and click **`Key`** again.
3. A **`Time-Varying: N axis curve(s) active`** badge appears in the Feel panel, and you can refine easing curves directly in Blender's **Graph Editor**.

### In Maya
1. Scrub to a frame and click **`K`** beside any individual Feel slider (or **`Relative Step Size`**) to key that axis—or click **`Key Feel`** in the toolbar to key all pinned/animated axes at once.
2. Maya automatically creates a native `network` node named **`ML_Inbetweener_Feel_CTRL`** storing keyable attributes for every Feel axis (`body_energy`, ..., `arm_spread`, `step_size`) plus their `use_<axis>` pin flags.
   - Keyed sliders highlight **red** on keyed frames and **rose-tinted** on interpolated frames, and update live as you scrub Maya's timeline.
   - Maya's **Auto Keyframe** toggle works automatically on any already-keyed Feel axis.
   - Click **`Graph Ctrl`** to select `ML_Inbetweener_Feel_CTRL` for curve editing in Maya's **Graph Editor** or **Channel Box**.
   - Click **`Clear Keys`** to delete all animation curves from `ML_Inbetweener_Feel_CTRL`.
3. An **`Animated: N Feel curve(s) on ML_Inbetweener_Feel_CTRL`** badge confirms active time-varying curves before you generate.

<!-- GIF_SLOT: 09_motion_feel_presets_and_keys.gif | 720p | 5–6s loop
Shot: Pick a Feel preset (e.g., Sneaky / Crouched or Happy / Skip), drag a slider to auto-pin it (or keyframe a mid-clip Feel transition), and compare the generated gait.
Ready-to-drop Markdown:
![Applying Motion Feel presets and animating Feel transitions](media/09_motion_feel_presets_and_keys.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/09_motion_feel_presets_and_keys.gif`** *(720p, 5–6s loop)*
> Pick a Feel preset (e.g., `Sneaky / Crouched` or `Happy / Skip`), drag a slider to auto-pin it (or keyframe a mid-clip Feel transition), and compare the generated gait.
