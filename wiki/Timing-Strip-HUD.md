| [Home](Home) | [Installation](Installation) | [Poses & Timeline](Poses-and-Timeline-Workflow) | [Guides & Feel](Guides-and-Motion-Feel) | ▸ Timing Strip HUD | [Custom Rig Mapping](Custom-Rig-Mapping) | [Troubleshooting](Troubleshooting) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |

# Interactive Timing Strip HUD

The **Interactive Timing Strip HUD** gives animators a unified, direct-manipulation 5-track timeline for **Poses**, **Guides (3D Effector Handles)**, **Floor Path Markers**, **Keyable Foot-Lock IK**, **12D Motion Feel Curves**, and **Regen Range**—right inside the **Blender 3D Viewport** and as a **dockable PySide2/PySide6 panel in Autodesk Maya**.

<p align="center">
  <img src="media/12_timing_strip_hud.gif" width="100%" alt="Interactive Timing Strip HUD walkthrough: dragging poses, guide weights, regen range, and 12D Feel intensity curves">
</p>

---

## Opening & Closing the Timing Strip

Click **`Open Timing Strip`** (or **`Close Timing Strip`** when active) directly below the **Generate Motion** button in the persistent Sticky Footer:

- **Blender:** Renders as a lightweight `POST_PIXEL` + modal HUD anchored at the bottom of the active **3D Viewport** (single-viewport bound, so multi-viewport layouts like the Animation workspace never draw duplicates).
- **Autodesk Maya:** Opens as a native dockable **`workspaceControl`** (`PySide2`/`PySide6`) docked cleanly at the bottom of the viewport above the Time Slider (and can be floated or re-docked anywhere).

---

## Visual Overview: Blender & Maya

### 5-Track Compact View (Poses, Guides, Path, Foot IK, Feel & Regen Range)

<p align="center">
  <img src="media/ui_timing_strip_blender_collapsed.png" width="100%" alt="Blender 3D Viewport Timing Strip HUD showing Poses with speed pills, Guides weight trapezoids, Path hold bars, Feel summary keys, and hollow green Regen Range">
</p>

<p align="center">
  <img src="media/ui_timing_strip_maya_collapsed.png" width="100%" alt="Autodesk Maya dockable Timing Strip widget showing the identical 4-track layout, weight handles, speed pills, and Regen Range">
</p>

### Expanded 12D Motion Feel Intensity Curves

Click **`▸ Feel`** on the left label column to unfold all **12 Motion Feel axes** (`Body`, `Arms`, `Bounce`, `Stiff`, `Sway`, `Crouch`, `Step`, `Lean`, `Lift`, `Stance`, `Asym`, `Spread`) with live evaluated curves over `[-2.5, +2.5]` and a `0.0` center baseline:

<p align="center">
  <img src="media/ui_timing_strip_blender_12d_feel.png" width="100%" alt="Blender Timing Strip HUD with 12D Feel track expanded showing individual intensity curves and 2D keyframe dragging">
</p>

<p align="center">
  <img src="media/ui_timing_strip_maya_12d_feel.png" width="100%" alt="Maya dockable Timing Strip widget with 12D Feel track expanded showing individual intensity curves and 2D keyframe dragging">
</p>

---

## Track-by-Track Reference

| Track | Visual Element | Direct Manipulation |
|---|---|---|
| **Ruler & Playhead** | Frame ticks + white vertical Playhead with blue `F#` badge | **Left-drag** anywhere on the ruler to scrub the timeline (synced live with Blender/Maya). |
| **1. Poses** *(Blue)* | `Start`, `In-Between`, and `End` diamonds + live `m/s` segment speed pills | **Click** to select the pose rig and jump to its frame. **Left-drag** horizontally to retime (automatically switches `End` or `In-Between` out of Auto mode). **Middle-click** an In-Between to confirm & delete. |
| **2. Guides** *(Teal)* | 3D Effector Handle trapezoids (slope = Ease-In / Ease-Out, height = `Weight`) | **Drag left/right edges** to resize `Start`/`End` frames. **Drag body** to slide the entire span. **Drag the top edge (`▲▼`)** up/down to edit `Weight` (`0.00–1.00`). **Middle-click** to confirm & delete. |
| **3. Path** *(Gold)* | Floor Path Timing Marker triangles + translucent Hold bars | **Click** to select the marker. **Left-drag** horizontally to retime. **Middle-click** to confirm & delete. |
| **4. Foot IK** *(Violet)* | Evaluated `Foot IK Weight` curve (`[0.00–1.00]`) + **`+Key`** button | **Click `+Key`** to key the current `Foot IK Weight` at the playhead (e.g., `1.0` on walks, `0.0` during jumps/flips). **Left-drag any diamond in 2D**: horizontal (**X**) retimes the key, vertical (**Y**) edits weight (`0.00–1.00`). **Middle-click** to confirm & delete. |
| **5. Feel** *(Amber)* | Summary keyframes + **`+Key`** button + **`▸`** expand toggle | **Click `+Key`** to key active Feel channels at the current frame. **Drag** a summary diamond to shift all Feel keys at that frame together. **Middle-click** to confirm & delete all Feel keys at that frame. |
| **5b. Expanded 12D Feel** | 12 individual axis sub-tracks with evaluated intensity curves (`[-2.5, +2.5]`) | **Left-drag any diamond in 2D**: horizontal (**X**) retimes that single axis, vertical (**Y**) edits its intensity (`-2.50` to `+2.50`). **Middle-click** to confirm & delete just that axis keyframe. |
| **Regen Range** *(Green)* | Hollow 2px green outline with **`◀` / `▶`** edge arrows | Toggle on/off with the **`Range`** checkbox (on the HUD header or main footer). **Drag left/right edges** to adjust `regen_start` / `regen_end`. |

---

## Header Controls & Shortcuts

- **`Range` Checkbox** — Shows or hides the hollow green Regen Range overlay and toggles local Range splicing (`use_regen_range`). If no full `Generated_Motion` clip exists yet in the active scene, clicking **Generate** automatically ignores Range mode and generates the full clip first.
- **`Auto Gen` Checkbox** *(Off by default)* — When enabled, releasing any timing, weight, or intensity drag (or confirming a middle-click deletion) automatically triggers **Generate** so you can sculpt motion timing interactively without clicking Generate after every tweak. Pure Playhead scrubbing and simple selection clicks do not trigger generation.
- **`Generate` Button** — Runs motion generation directly from the HUD (respecting Range mode when active and a generated clip exists).
- **`x` Close Button** — Closes the Timing Strip HUD and resets the main UI footer toggle to **Open Timing Strip**.
- **Middle-Click (`MMB`) Delete** — Middle-clicking any In-Between pose, Guide handle, Path marker, Foot IK key, collapsed Feel key, or individual 12D Feel key opens a native confirmation dialog (`Delete <item>?`) before removing it. `Start` and `End` boundary poses are protected from accidental deletion.

---

## Live Segment Speed Pills (`m/s`)

Between consecutive poses on the **Poses** track, the HUD computes real-world travel speed (`distance / duration`) and color-codes each segment pill:

- **Blue (`≤ 2.2 m/s`):** Comfortable walking / slow locomotion pace.
- **Amber (`2.2–4.5 m/s`):** Brisk jog / running pace.
- **Red (`> 4.5 m/s` or `< 6 frames`):** Very fast sprint or compressed transition—useful for spotting overly tight pose spacing before generating.
