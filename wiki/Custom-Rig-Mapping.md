| [Home](Home) | [Installation](Installation) | [Poses & Timeline](Poses-and-Timeline-Workflow) | [Guides & Feel](Guides-and-Motion-Feel) | ▸ Custom Rig Mapping | [Troubleshooting](Troubleshooting) |
| :---: | :---: | :---: | :---: | :---: | :---: |

# Custom Rig Mapping

The **Mapping** tab lets you pose directly on your own character rig and bake generated motion straight onto its FK or IK controls—supporting both **Blender** (Rigify, CloudRig, Mixamo, custom armatures) and **Autodesk Maya** (HumanIK, mGear, AdvancedSkeleton, NURBS control rigs, pure FK skeletons).

---

## How the Zero-Template Auto-Mapper Works

When you click **`Auto-Map`**, the engine combines two paths:

1. **Built-In Template Matching (`mapping_templates/`):** Checks your rig's bone/node names against shipped templates (**`Rigify`**, **`CloudRig v4`**, **`CloudRig v3`**, **`100STYLE`**). When a template matches (`>=85%` overlap), a dialog lets you choose **`Use Saved Template`** (instant exact mapping) or **`Detect Automatically`**.
2. **Generic Semantic + 3D Geometry + Live Micro-Nudge Probing:** For any unknown or custom rig, `inference/retarget.py` combines:
   - Compact multilingual semantic bone embeddings (`inference/rig_vocab_emb.npz` covering 25+ languages and anatomy terms + character n-gram fallback)
   - Scale- and facing-invariant 3D rest geometry and limb-chain hierarchy solving
   - Mesh skin-cluster / vertex-group and constraint/IK-handle graph tracing
   - **Reversible Live Micro-Nudge Probing** on control rigs (`Split Deform / Control`): temporarily suspends Undo (Maya) / mutes heavy viewport modifiers (Blender), nudges candidate Hips, IK targets, IK poles, and FK controls by a few centimeters/degrees to empirically confirm which controls actually move each deform joint—detecting active **IK vs. FK** limb modes automatically—then restores the exact original pose cleanly.

---

## Step-by-Step Setup

<p align="center">
  <img src="media/ui_mapping_automap_and_ik.png" width="100%" alt="Blender and Maya side-by-side: Mapping tab highlighting Target Rig Auto-Map, Calibration Health Badge, Retargeting options, and IK Legs slots">
</p>

### 1. Pick Your Target Rig

- **Blender (`Target Rig Mapping`):**
  1. Check **`Enable Target Rig Mapping`**.
  2. Pick your character Armature in **`Target Rig`**. Selecting an armature automatically checks for built-in templates or runs **`Auto-Map`**.
- **Maya (`Target Rig Mapping`):**
  1. Select **any** control curve, deform joint, rig root group, or HumanIK node (`HIKCharacterNode`, `hikIKEffector`, `hikFKJoint`) of your character in the viewport.
  2. Click **`Use Sel`** next to **`Target Rig:`**. Maya automatically resolves the true character rig root (handling sibling deform/control groups like mGear/AdvancedSkeleton and 2-hop HumanIK control rigs) and runs **`Auto-Map`** immediately.

### 2. Verify Calibration Health

Look at the status badge directly beneath the **`Auto-Map` / `Save` / `Load`** bar:

- **Green checkmark (Ready):**
  ```text
  Rigify · 22/23 · 1.04x · A-Pose 32deg
  ```
  Displays `<Template or Auto> · <mapped>/23 joints · <leg_scale>x · <T-Pose | A-Pose Ndeg | Custom T-Pose>` (plus `· Yaw Ndeg` if the rig does not face `+Z` by default).
- **Red warning (`Missing required: ...`):** Lists any required slots that must be filled before generating or retargeting (`Hips / COG`, at least one `Spine`, `Head`, limb Upper/Lower/End bones, FK write controls when split, and `Hand IK` / `Foot IK` targets for limbs set to `IK` mode).

<!-- GIF_SLOT: 10_custom_rig_automap_retarget.gif | 720p | 5–6s loop
Shot: Pick a custom character rig (e.g., Rigify/CloudRig in Blender or NURBS/HIK rig in Maya), click Auto-Map, confirm green health status, and play back the retargeted motion with planted feet.
Ready-to-drop Markdown:
![Auto-Mapping and retargeting onto a custom character rig](media/10_custom_rig_automap_retarget.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/10_custom_rig_automap_retarget.gif`** *(720p, 5–6s loop)*
> Pick a custom character rig (e.g., Rigify/CloudRig in Blender or NURBS/HIK rig in Maya), click **Auto-Map**, confirm green health status, and play back the retargeted motion with planted feet.

---

## Retargeting & Calibration Options

| Control (Blender / Maya) | Default | Description |
|---|---|---|
| **`Split Deform (Read) / Control (Write)`** / **`Split Deform / Control Bones (Control Rig)`** | Auto-set by `Auto-Map` | Enables dual columns (`Read (Deform)` + `Write (Control)`): poses are read from clean deform joints (`DEF-*` / skin joints) while baked animation writes to animator controls (`FK-*`, `IK-*`, NURBS curves, `torso`). Leave unchecked for pure single-skeleton FK rigs. |
| **`Foot-Lock IK`** | On | Runs target-proportion Foot-Lock IK during retargeting so stance feet stay firmly planted on the floor even on characters with very different leg lengths. |
| **`Scale Travel`** | On | Scales horizontal root travel distance by your Target Rig's leg-height ratio relative to the canonical skeleton (shorter characters take proportional strides; taller characters cover more ground). |
| **`Auto A-Pose`** | On | Automatically measures and compensates shoulder/arm rest drop angle when your rig's rest pose is an A-Pose instead of a T-Pose. |
| **`Capture T-Pose`** + **Reset** | Off | If your rig has an unusual rest pose (e.g., bent elbows, relaxed hands, non-standard clavicles), pose the character into a clean T-Pose and click **`Capture T-Pose`**. Click the adjacent **Reset** button (rewind icon in Blender / **`Reset`** in Maya) to revert to the default rest pose. |
| **`Retarget Generated_Motion Now`** | Enabled when `Generated_Motion` exists | Re-bakes the existing `Generated_Motion` animation onto your Target Rig immediately using your updated mapping, IK/FK modes, or T-Pose calibration—**without re-running neural inference**. |

<!-- GIF_SLOT: 11_tpose_capture_and_retarget_now.gif | 720p | 4–5s loop
Shot: Pose a non-standard rest rig into T-Pose, click Capture T-Pose, then click Retarget Generated_Motion Now to instantly fix arm alignment without re-running inference.
Ready-to-drop Markdown:
![Custom T-Pose calibration and instant Retarget Generated_Motion Now](media/11_tpose_capture_and_retarget_now.gif)
-->
> [!NOTE]
> **Showcase GIF Placeholder — `media/11_tpose_capture_and_retarget_now.gif`** *(720p, 4–5s loop)*
> Pose a non-standard rest rig into T-Pose, click **Capture T-Pose**, then click **Retarget Generated_Motion Now** to instantly fix arm alignment without re-running inference.

---

## Bone Slots & FK / IK Limb Modes

Expand any of the three collapsible groups (`Core (Hips, Spine, Head)`, `Arms (FK / IK)`, `Legs (FK / IK)`) to inspect or override individual slots. Each group header shows its completion status (`Checkmark` / `OK`, `Info` / `Partial`, or red `Error` / `Missing N`).

### Manual Slot Assignment

- **Blender:** Type/pick from the searchable bone dropdown, or select a bone in **Pose Mode** on your Target Rig and click the **Eyedropper** button (`Use Active Bone`) next to any slot.
- **Maya:** Type to filter inside the slot's searchable dropdown, or select the joint/control in Maya's viewport and click the **magnifying-glass pick button** next to the slot.

### Complete Slot Reference (23 Canonical Joints + 8 IK/Pole Slots)

| Group | Slot Label | Canonical Joint | Required? | Notes |
|---|---|---|---|---|
| **Core** | `Hips / COG` | `Hips` | **Required** | Root pelvis/COG control (receives world translation + rotation) |
| **Core** | `Spine 1`, `Spine 2`, `Spine 3`, `Chest (Top)` | `Chest`, `Chest2`, `Chest3`, `Chest4` | **At least 1** | Map whichever spine segments your rig has (e.g., 3-bone spines leave `Spine 3` blank) |
| **Core** | `Neck` | `Neck` | Optional | |
| **Core** | `Head` | `Head` | **Required** | |
| **Arms** *(L & R)* | **Drive Mode** (`FK` / `IK`) | — | Per-limb | Choose `FK` rotations or `IK` target + pole |
| **Arms** *(L & R)* | `Hand IK` *(when IK)* | — | **Required if IK** | World-space hand IK target control |
| **Arms** *(L & R)* | `Elbow Pole` *(when IK)* | — | Optional | Elbow pole vector control (recommended to avoid elbow flips) |
| **Arms** *(L & R)* | `Collar` | `LeftCollar` / `RightCollar` | Optional | Clavicle/shoulder control |
| **Arms** *(L & R)* | `Upper Arm`, `Forearm`, `Hand / Wrist` | `Shoulder`, `Elbow`, `Wrist` | **Required** | Read deform bones (and Write controls if `FK` mode) |
| **Legs** *(L & R)* | **Drive Mode** (`FK` / `IK`) | — | Per-limb | **`IK` recommended** for rock-solid Foot-Lock IK |
| **Legs** *(L & R)* | `Foot IK` *(when IK)* | — | **Required if IK** | World-space foot IK control |
| **Legs** *(L & R)* | `Knee Pole` *(when IK)* | — | Optional | Knee pole vector control |
| **Legs** *(L & R)* | `Thigh`, `Shin / Calf`, `Foot / Ankle` | `Hip`, `Knee`, `Ankle` | **Required** | Read deform bones (and Write controls if `FK` mode) |
| **Legs** *(L & R)* | `Toe / Ball` | `Toe` | Optional | Toe/ball roll joint or control |

---

## Saving & Loading Portable JSON Presets

Once your custom rig is mapped and verified:

1. Click **`Save`** to export a portable `.json` preset (stores `read_map`, `write_map`, `split_deform_control`, `limb_modes`, `ik_controls`, and optional rig property overrides).
2. Click **`Load`** on any future scene using that rig to restore the exact mapping instantly—even across teammates or between rigs sharing the same naming convention.

Shipped templates live in `mapping_templates/`:
- `rigify.json` (**Rigify**)
- `cloudrig_v4.json` (**CloudRig v4**)
- `cloudrig_v3.json` (**CloudRig v3**)
- `100style.json` (**100STYLE**)

---

## Rig-Specific Tips (Blender & Maya)

- **Rigify & CloudRig (Blender):** Both templates automatically configure `split_deform_control = true`, read from `DEF-*` deform bones, write to `torso` / `TORSO-Spine` + `FK-*` + `IK-*` controls, and enable pole vector switches via `rig_prop_overrides` when limbs are in `IK` mode. Make sure your rig's IK/FK switches match your chosen Drive Mode (or use **`Auto-Map` -> `Detect Automatically`** so live micro-nudge probing matches your rig's current switch state).
- **Maya HumanIK:** Selecting the `HIKCharacterNode`, any `hikIKEffector`, `hikFKJoint`, or a rig child with **`Use Sel`** automatically pulls both deform joints and the 2-hop HIK Control Rig (`HIKControlSetNode`).
- **Maya NURBS Control Rigs (mGear, AdvancedSkeleton, Custom):** Baking automatically sorts controls by true Maya DAG hierarchy (parent before child), applies world translation + rotation to translating IK-spine/core controls, respects each control's `.rotateOrder` with shortest-path Euler unwrapping (preventing `±360°` flips), handles `jointOrient` and `offsetParentMatrix`, and skips locked or constrained channels safely.
- **Namespaces & Duplicate Names (Maya):** Namespaced rigs (e.g., `Hero:hips_ctrl`) and duplicate short names across sub-hierarchies are disambiguated automatically by full DAG path.
- **Z-Up Scenes (Maya):** Maya's Target Rig retargeting, 3D Handles, Floor Path Curves, and Viewport Guides automatically handle both Maya **Y-up** and **Z-up** world settings as well as any linear unit (`cm`, `m`, `mm`, `in`, `ft`).
