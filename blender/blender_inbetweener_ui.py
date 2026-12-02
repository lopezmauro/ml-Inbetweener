bl_info = {
    "name": "ML Motion Inbetweener",
    "author": "ml-Inbetweener",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > Inbetweener",
    "description": "Generate neural in-between character motion from Start, End, and weighted In-Between poses.",
    "category": "Animation",
}

import json
import subprocess
from pathlib import Path
import bpy
from mathutils import Matrix

# Default workspace paths (editable in the UI panel).
DEFAULT_PROJECT_DIR = r"C:\Users\vince\Documents\dev\ml-Inbetweener"
DEFAULT_DATA_PT = r"data\forward_style_v2.pt"
DEFAULT_CKPT_PT = r"checkpoints\forward_style_v2\best.pt"

# Exact basis change from Blender Z-up (import_anim.bvh axis_forward=-Z, axis_up=Y) to BVH Y-up.
M_BL_TO_BVH = Matrix((
    (1.0,  0.0, 0.0),
    (0.0,  0.0, 1.0),
    (0.0, -1.0, 0.0),
))
M_BVH_TO_BL = M_BL_TO_BVH.transposed()

# Continuous motion style axes (matches core/motion_style.py STYLE_AXIS_NAMES).
PRIMARY_MOTION_AXES = (
    ("body_energy", "Body Energy", "Leg & torso drive (- subdued, + vigorous)"),
    ("arm_energy", "Arm Energy", "Arm swing activity (- tucked/still, + wide/wild)"),
    ("bounce", "Bounce", "Vertical pelvis spring (- flat/heavy, + bouncy/light)"),
    ("stiffness", "Stiffness", "Timing sharpness (- smooth/fluid, + snappy/stiff)"),
    ("sway", "Swagger / Sway", "Hip & shoulder roll (- straight/rigid, + loose/swagger)"),
    ("crouch", "Crouch", "Hip height (- low/crouched, + tall/on-toes)"),
)
ADVANCED_MOTION_AXES = (
    ("torso_lean", "Torso Lean", "Spine pitch (- leaned back, + hunched forward)"),
    ("foot_lift", "Foot Lift", "Swing foot clearance (- shuffling/dragging, + high knees)"),
    ("stance_width", "Stance Width", "Lateral ankle spacing (- narrow/tightrope, + wide)"),
    ("asymmetry", "Limp / Asym", "Signed L/R limp (- favor left, 0 symmetric, + favor right)"),
)
ALL_SLIDER_AXES = PRIMARY_MOTION_AXES + ADVANCED_MOTION_AXES

# Keep dynamic EnumProperty items & presets in module scope so Blender never garbage-collects strings.
# Populated dynamically from Dataset (.pt) when clicking Refresh Styles.
_STYLE_ITEMS = [
    ("None", "Auto (None)", "Unpin all axes — let keyframes and speed drive locomotion"),
]
_STYLE_PRESETS = {}

_UPDATING_PRESET = False


def _get_style_items(self, context):
    return _STYLE_ITEMS


def _make_auto_pin_cb(pin_prop_name: str):
    """Automatically pins a motion axis whenever the animator drags its slider."""
    def _cb(self, context):
        if not _UPDATING_PRESET and not getattr(self, pin_prop_name):
            setattr(self, pin_prop_name, True)
    return _cb


def _apply_preset_to_settings(settings, preset_name: str) -> None:
    """Populates continuous motion sliders from a preset centroid (or unpins all on 'None')."""
    global _UPDATING_PRESET
    _UPDATING_PRESET = True
    try:
        if preset_name.lower() in ("none", "auto"):
            for axis_key, _, _ in ALL_SLIDER_AXES:
                setattr(settings, f"use_{axis_key}", False)
                setattr(settings, axis_key, 0.0)
            settings.step_mode = "AUTO"
            settings.step_size = 0.0
            return

        coords = _STYLE_PRESETS.get(preset_name)
        if not coords:
            return

        for axis_key, _, _ in PRIMARY_MOTION_AXES:
            val = float(coords.get(axis_key, 0.0))
            setattr(settings, axis_key, max(-2.5, min(2.5, val)))
            setattr(settings, f"use_{axis_key}", True)

        # Pin advanced axes automatically only when a preset strongly expresses them (e.g. BentForward, HighKnees, LimpLeft).
        for axis_key, _, _ in ADVANCED_MOTION_AXES:
            val = float(coords.get(axis_key, 0.0))
            setattr(settings, axis_key, max(-2.5, min(2.5, val)))
            setattr(settings, f"use_{axis_key}", abs(val) >= 0.75)

        # Keep Steps on Auto unless the preset strongly defines stride size (e.g. BigSteps, Quail).
        step_val = float(coords.get("step_size", 0.0))
        settings.step_size = max(-2.5, min(2.5, step_val))
        settings.step_mode = "SIZE" if abs(step_val) >= 0.85 else "AUTO"
    finally:
        _UPDATING_PRESET = False


def _on_style_preset_update(self, context):
    if not _UPDATING_PRESET:
        _apply_preset_to_settings(self, self.style)


def _is_armature(self, obj):
    return obj is not None and obj.type == "ARMATURE"


def _resolve_path(project_dir: str, rel_or_abs: str) -> Path:
    path = Path(rel_or_abs)
    return path if path.is_absolute() else (Path(project_dir) / path)


def _group_weight_for_bone(owner, bone_name: str, prefix: str = "") -> float:
    """Maps a bone name to its corresponding body-group weight slider on an In-Between or End Pose."""
    low = bone_name.lower()
    if "neck" in low or "head" in low:
        return float(getattr(owner, f"{prefix}head_weight"))
    is_left = "left" in low
    is_right = "right" in low
    is_arm = any(k in low for k in ("collar", "shoulder", "arm", "elbow", "wrist", "hand"))
    is_leg = any(k in low for k in ("hip", "thigh", "upleg", "knee", "ankle", "foot", "toe"))
    if is_arm and is_left:
        return float(getattr(owner, f"{prefix}left_arm_weight"))
    if is_arm and is_right:
        return float(getattr(owner, f"{prefix}right_arm_weight"))
    if is_leg and is_left and low != "hips":
        return float(getattr(owner, f"{prefix}left_leg_weight"))
    if is_leg and is_right and low != "hips":
        return float(getattr(owner, f"{prefix}right_leg_weight"))
    return float(getattr(owner, f"{prefix}spine_weight"))


def extract_armature_pose_bvh(context, arm_obj) -> dict:
    """Extracts world root position (BVH Y-up meters) and per-bone BVH local 3x3 rotation matrices."""
    depsgraph = context.evaluated_depsgraph_get()
    arm_eval = arm_obj.evaluated_get(depsgraph)

    # Pure world rotation of the armature object (handles Object Mode rotation + Pose Mode edits).
    arm_rot_bl = arm_eval.matrix_world.to_quaternion().to_matrix()

    root_pb = next((pb for pb in arm_eval.pose.bones if pb.parent is None), None)
    if root_pb is None:
        raise RuntimeError(f"Armature '{arm_obj.name}' has no root bone.")

    hips_world_bl = arm_eval.matrix_world @ root_pb.head
    root_pos_bvh_m = M_BL_TO_BVH @ hips_world_bl

    # Detect whether Armature local rest space is Y-up (standard import_anim.bvh) or Z-up (Ctrl+A applied).
    max_y = max(abs(b.head_local.y) for b in arm_eval.data.bones)
    max_z = max(abs(b.head_local.z) for b in arm_eval.data.bones)
    arm_local_is_yup = max_y >= max_z

    world_rot_bvh = {}
    for pb in arm_eval.pose.bones:
        pose_rot = pb.matrix.to_3x3().to_quaternion().to_matrix()
        rest_rot = pb.bone.matrix_local.to_3x3().to_quaternion().to_matrix()
        delta_arm = pose_rot @ rest_rot.transposed()
        if arm_local_is_yup:
            # import_anim.bvh keeps bones in Y-up Armature space and tilts arm_obj by M_BVH_TO_BL.
            world_rot_bvh[pb.name] = M_BL_TO_BVH @ arm_rot_bl @ delta_arm
        else:
            world_rot_bvh[pb.name] = M_BL_TO_BVH @ (arm_rot_bl @ delta_arm) @ M_BVH_TO_BL

    local_rots_json = {}
    for pb in arm_eval.pose.bones:
        if pb.parent is None:
            local_m = world_rot_bvh[pb.name]
        else:
            local_m = world_rot_bvh[pb.parent.name].transposed() @ world_rot_bvh[pb.name]
        local_rots_json[pb.name] = [[float(v) for v in row] for row in local_m]

    return {
        "root_pos_m": [float(root_pos_bvh_m.x), float(root_pos_bvh_m.y), float(root_pos_bvh_m.z)],
        "local_rots": local_rots_json,
    }


def _sync_bone_weights_for_item(item) -> int:
    """Populates individual bone weight rows on an In-Between item from its assigned skeleton."""
    if item.armature is None or item.armature.type != "ARMATURE":
        return 0
    existing = {bw.bone_name: float(bw.weight) for bw in item.bone_weights}
    item.bone_weights.clear()
    for bone in item.armature.data.bones:
        entry = item.bone_weights.add()
        entry.bone_name = bone.name
        entry.weight = existing.get(bone.name, _group_weight_for_bone(item, bone.name))
    return len(item.bone_weights)


# --- Property Groups ---

class INBTW_BoneWeight(bpy.types.PropertyGroup):
    bone_name: bpy.props.StringProperty(name="Bone")
    weight: bpy.props.FloatProperty(name="Weight", default=1.0, min=0.0, max=1.0, subtype="FACTOR")


class INBTW_InbetweenPose(bpy.types.PropertyGroup):
    armature: bpy.props.PointerProperty(
        name="Skeleton",
        type=bpy.types.Object,
        poll=_is_armature,
        description="Posed armature for this in-between keyframe",
    )
    auto_frame: bpy.props.BoolProperty(
        name="Auto Frame",
        default=True,
        description="Place this pose evenly between Start and End",
    )
    frame: bpy.props.IntProperty(
        name="Frame",
        default=36,
        min=2,
        max=1199,
        description="1-based timeline frame index for this in-between pose",
    )

    # Body-group weight sliders (0 = ignore / model free, 0.5 = soft guide, 1.0 = exact hard lock).
    root_weight: bpy.props.FloatProperty(name="Root Position", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    spine_weight: bpy.props.FloatProperty(name="Hips & Spine", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    head_weight: bpy.props.FloatProperty(name="Neck & Head", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    left_arm_weight: bpy.props.FloatProperty(name="Left Arm", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    right_arm_weight: bpy.props.FloatProperty(name="Right Arm", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    left_leg_weight: bpy.props.FloatProperty(name="Left Leg", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    right_leg_weight: bpy.props.FloatProperty(name="Right Leg", default=1.0, min=0.0, max=1.0, subtype="FACTOR")

    use_individual_bones: bpy.props.BoolProperty(
        name="Per-Bone Weight Overrides",
        default=False,
        description="Use individual bone weight sliders instead of body-group sliders",
    )
    bone_weights: bpy.props.CollectionProperty(type=INBTW_BoneWeight)


class INBTW_Settings(bpy.types.PropertyGroup):
    show_paths: bpy.props.BoolProperty(name="Paths & Model Setup", default=False)
    python_exe: bpy.props.StringProperty(
        name="Python",
        default=r"C:\Users\vince\AppData\Local\Microsoft\WindowsApps\python.exe",
        description="Python executable with PyTorch + CUDA installed",
    )
    project_dir: bpy.props.StringProperty(
        name="Project Dir",
        default=DEFAULT_PROJECT_DIR,
        subtype="DIR_PATH",
    )
    data_pt: bpy.props.StringProperty(
        name="Dataset (.pt)",
        default=DEFAULT_DATA_PT,
        description="Path to preprocessed dataset .pt (relative to Project Dir or absolute)",
    )
    ckpt_pt: bpy.props.StringProperty(
        name="Checkpoint (.pt)",
        default=DEFAULT_CKPT_PT,
        description="Path to trained checkpoint .pt (relative to Project Dir or absolute)",
    )

    start_armature: bpy.props.PointerProperty(
        name="Start Pose",
        type=bpy.types.Object,
        poll=_is_armature,
        description="Armature defining the Start keyframe (Pose A)",
    )
    end_armature: bpy.props.PointerProperty(
        name="End Pose",
        type=bpy.types.Object,
        poll=_is_armature,
        description="Armature defining the End keyframe (Pose B)",
    )
    use_end_weights: bpy.props.BoolProperty(
        name="End Pose Weights",
        default=False,
        description="Customize body-group weights on the End Pose (e.g. lower legs so footsteps land naturally)",
    )
    end_root_weight: bpy.props.FloatProperty(name="Root Position", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    end_spine_weight: bpy.props.FloatProperty(name="Hips & Spine", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    end_head_weight: bpy.props.FloatProperty(name="Neck & Head", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    end_left_arm_weight: bpy.props.FloatProperty(name="Left Arm", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    end_right_arm_weight: bpy.props.FloatProperty(name="Right Arm", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    end_left_leg_weight: bpy.props.FloatProperty(name="Left Leg", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    end_right_leg_weight: bpy.props.FloatProperty(name="Right Leg", default=1.0, min=0.0, max=1.0, subtype="FACTOR")

    inbetweens: bpy.props.CollectionProperty(type=INBTW_InbetweenPose)
    active_inbetween_idx: bpy.props.IntProperty(name="Active In-Between", default=0)

    style: bpy.props.EnumProperty(
        name="Preset",
        items=_get_style_items,
        update=_on_style_preset_update,
        description="Load a motion style preset into the sliders (use Refresh Styles to load all presets from Dataset .pt)",
    )

    # Primary continuous Motion Feel axes (Pin toggle OFF = Auto from keyframes & speed).
    use_body_energy: bpy.props.BoolProperty(name="Pin Body Energy", default=False)
    body_energy: bpy.props.FloatProperty(name="Body Energy", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_body_energy"), description="Leg & torso drive (- subdued, + vigorous)")
    use_arm_energy: bpy.props.BoolProperty(name="Pin Arm Energy", default=False)
    arm_energy: bpy.props.FloatProperty(name="Arm Energy", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_arm_energy"), description="Arm swing activity (- tucked/still, + wide/wild)")
    use_bounce: bpy.props.BoolProperty(name="Pin Bounce", default=False)
    bounce: bpy.props.FloatProperty(name="Bounce", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_bounce"), description="Vertical spring (- flat/heavy, + bouncy/light)")
    use_stiffness: bpy.props.BoolProperty(name="Pin Stiffness", default=False)
    stiffness: bpy.props.FloatProperty(name="Stiffness", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_stiffness"), description="Timing sharpness (- smooth/fluid, + snappy/stiff)")
    use_sway: bpy.props.BoolProperty(name="Pin Sway", default=False)
    sway: bpy.props.FloatProperty(name="Swagger / Sway", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_sway"), description="Hip & shoulder roll (- straight/rigid, + loose/swagger)")
    use_crouch: bpy.props.BoolProperty(name="Pin Crouch", default=False)
    crouch: bpy.props.FloatProperty(name="Crouch", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_crouch"), description="Hip height relative to speed (- crouched/sneaky, + tall/on-toes)")

    step_mode: bpy.props.EnumProperty(
        name="Steps",
        items=[
            ("AUTO", "Auto", "Let keyframes & speed choose natural gait (walk -> jog -> run)"),
            ("SIZE", "Step Size", "Bias relative stride length (- small/quick, + long/loping)"),
            ("COUNT", "Target Steps", "Aim for an approximate number of footsteps along the path"),
        ],
        default="AUTO",
        description="Control step cadence / stride length or leave Auto for speed-adaptive gait",
    )
    step_size: bpy.props.FloatProperty(name="Step Size", default=0.0, min=-2.5, max=2.5, description="Relative stride size (- small/quick steps, + long/loping strides)")
    target_steps: bpy.props.IntProperty(name="Target Steps", default=4, min=1, max=40, description="Desired number of footsteps between Start and End")

    # Collapsible Advanced Motion axes (Auto by default).
    show_advanced_motion: bpy.props.BoolProperty(name="Advanced Motion", default=False)
    use_torso_lean: bpy.props.BoolProperty(name="Pin Torso Lean", default=False)
    torso_lean: bpy.props.FloatProperty(name="Torso Lean", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_torso_lean"), description="Spine pitch (- leaned back, + hunched forward)")
    use_foot_lift: bpy.props.BoolProperty(name="Pin Foot Lift", default=False)
    foot_lift: bpy.props.FloatProperty(name="Foot Lift", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_foot_lift"), description="Swing clearance (- shuffling/dragging, + high knees)")
    use_stance_width: bpy.props.BoolProperty(name="Pin Stance Width", default=False)
    stance_width: bpy.props.FloatProperty(name="Stance Width", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_stance_width"), description="Lateral ankle spacing (- narrow/tightrope, + wide)")
    use_asymmetry: bpy.props.BoolProperty(name="Pin Asymmetry", default=False)
    asymmetry: bpy.props.FloatProperty(name="Limp / Asym", default=0.0, min=-2.5, max=2.5, update=_make_auto_pin_cb("use_asymmetry"), description="Signed L/R limp (- favor left, 0 symmetric, + favor right)")
    auto_duration: bpy.props.BoolProperty(
        name="Auto Duration",
        default=True,
        description="Estimate frame count from path distance and style stride length",
    )
    duration_scale: bpy.props.FloatProperty(
        name="Timing Scale",
        default=1.0,
        min=0.5,
        max=1.5,
        description="Scale auto-estimated frame count (< 1.0 = brisker pace, > 1.0 = slower)",
    )
    frames: bpy.props.IntProperty(name="Frames", default=72, min=16, max=1200)
    enable_chaining: bpy.props.BoolProperty(
        name="Sliding-Window Chaining (>120f)",
        default=True,
        description="Chain overlapping re-canonicalized windows for long walks and curved paths",
    )
    chain_overlap: bpy.props.IntProperty(
        name="Handoff Frames",
        default=4,
        min=2,
        max=8,
        description="Number of locked overlap frames handed off between consecutive windows",
    )
    auto_turn_path: bpy.props.BoolProperty(
        name="Auto-Turn Along Curve",
        default=True,
        description="Gently guide intermediate window hip facing yaw along curved waypoint paths",
    )
    style_scale: bpy.props.FloatProperty(name="Style Scale", default=1.75, min=1.0, max=4.0)
    steps: bpy.props.IntProperty(name="Denoise Steps", default=20, min=4, max=60)
    seed: bpy.props.IntProperty(name="RandomSeed", default=42, min=0, max=999999)
    boundary_ease: bpy.props.BoolProperty(
        name="Smooth Boundary Easing",
        default=True,
        description="Ease leftover seam residuals across neighboring frames to remove 1-frame pops",
    )
    ease_frames: bpy.props.IntProperty(
        name="Ease Frames",
        default=6,
        min=2,
        max=16,
        description="Half-window (frames) for smooth cosine boundary easing",
    )
    foot_ik: bpy.props.BoolProperty(name="Foot-Lock IK", default=True)
    last_status: bpy.props.StringProperty(name="Status", default="Ready")


# --- UI List ---

class INBTW_UL_Inbetweens(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        rig_name = item.armature.name if item.armature else "<No Skeleton>"
        frame_txt = "Auto" if item.auto_frame else f"F{item.frame}"
        layout.label(text=f"{index + 1}. {rig_name}  [{frame_txt}]", icon="ARMATURE_DATA")


# --- Operators ---

class INBTW_OT_RefreshStyles(bpy.types.Operator):
    bl_idname = "inbetweener.refresh_styles"
    bl_label = "Refresh Styles"
    bl_description = "Load available style names from the configured Dataset .pt file"

    def execute(self, context):
        global _STYLE_ITEMS, _STYLE_PRESETS
        s = context.scene.inbetweener_settings
        script = _resolve_path(s.project_dir, r"scripts\infer_dcc.py")
        data_pt = _resolve_path(s.project_dir, s.data_pt)
        if not script.exists() or not data_pt.exists():
            self.report({"ERROR"}, f"Missing script or dataset: {data_pt}")
            return {"CANCELLED"}

        proc = subprocess.run(
            [s.python_exe, str(script), "--list_styles", "--data_pt", str(data_pt)],
            capture_output=True,
            text=True,
            cwd=s.project_dir,
        )
        if proc.returncode != 0:
            self.report({"ERROR"}, f"Failed to load styles: {proc.stderr.strip()[:200]}")
            return {"CANCELLED"}

        info = json.loads(proc.stdout.strip().splitlines()[-1])
        styles = info.get("styles", ["None"])
        _STYLE_ITEMS = [
            (st, "Auto (None)" if st == "None" else st, f"{st} preset")
            for st in styles
        ]
        loaded_presets = info.get("style_presets", {})
        if loaded_presets:
            _STYLE_PRESETS = loaded_presets
        kind = "continuous presets" if info.get("has_continuous_style") else "legacy styles"
        s.last_status = f"Loaded {len(styles) - 1} {kind} from {data_pt.name}"
        self.report({"INFO"}, s.last_status)
        return {"FINISHED"}


class INBTW_OT_ResetAutoMotion(bpy.types.Operator):
    bl_idname = "inbetweener.reset_auto_motion"
    bl_label = "Auto All"
    bl_description = "Unpin all motion feel sliders and reset Steps to Auto (pure keyframe/speed-driven)"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        _apply_preset_to_settings(s, "None")
        s.style = "None"
        return {"FINISHED"}


class INBTW_OT_SpawnPoseRig(bpy.types.Operator):
    bl_idname = "inbetweener.spawn_pose_rig"
    bl_label = "Spawn Reference Pose Rig"
    bl_description = "Import a clean 100STYLE stick skeleton you can duplicate and pose"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        candidates = [
            _resolve_path(s.project_dir, r"outputs\pose_a.bvh"),
            _resolve_path(s.project_dir, r"data\phase1_roundtrip_check.bvh"),
            _resolve_path(s.project_dir, r"100STYLE\Neutral\Neutral_FW.bvh"),
        ]
        ref_bvh = next((p for p in candidates if p.exists()), None)
        if ref_bvh is None:
            self.report({"ERROR"}, "No reference BVH found under Project Dir.")
            return {"CANCELLED"}

        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        bpy.ops.import_anim.bvh(
            filepath=str(ref_bvh),
            global_scale=0.01,
            axis_forward="-Z",
            axis_up="Y",
            use_fps_scale=False,
            update_scene_fps=False,
            update_scene_duration=False,
        )
        obj = context.active_object
        # Clear imported keyframes so the animator can freely pose this rig at any frame.
        if obj.animation_data and obj.animation_data.action:
            obj.animation_data_clear()
        obj.name = "Pose_Rig"
        obj.data.display_type = "STICK"
        obj.show_in_front = True
        self.report({"INFO"}, f"Spawned '{obj.name}' from {ref_bvh.name}")
        return {"FINISHED"}


class INBTW_OT_AddInbetween(bpy.types.Operator):
    bl_idname = "inbetweener.add_inbetween"
    bl_label = "Add In-Between"
    bl_description = "Add a new in-between pose slot"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        item = s.inbetweens.add()
        if context.active_object and context.active_object.type == "ARMATURE":
            if context.active_object not in (s.start_armature, s.end_armature):
                item.armature = context.active_object
        s.active_inbetween_idx = len(s.inbetweens) - 1
        return {"FINISHED"}


class INBTW_OT_RemoveInbetween(bpy.types.Operator):
    bl_idname = "inbetweener.remove_inbetween"
    bl_label = "Remove In-Between"
    bl_description = "Remove the selected in-between pose slot"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if 0 <= s.active_inbetween_idx < len(s.inbetweens):
            s.inbetweens.remove(s.active_inbetween_idx)
            s.active_inbetween_idx = min(s.active_inbetween_idx, max(0, len(s.inbetweens) - 1))
        return {"FINISHED"}


class INBTW_OT_SyncBones(bpy.types.Operator):
    bl_idname = "inbetweener.sync_bones"
    bl_label = "Sync Bones from Skeleton"
    bl_description = "Populate individual bone weight sliders from the selected in-between skeleton"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if not (0 <= s.active_inbetween_idx < len(s.inbetweens)):
            return {"CANCELLED"}
        item = s.inbetweens[s.active_inbetween_idx]
        count = _sync_bone_weights_for_item(item)
        if count == 0:
            self.report({"WARNING"}, "Assign an Armature to this In-Between slot first.")
            return {"CANCELLED"}
        item.use_individual_bones = True
        self.report({"INFO"}, f"Populated {count} bones.")
        return {"FINISHED"}


class INBTW_OT_ApplyGroupsToBones(bpy.types.Operator):
    bl_idname = "inbetweener.apply_groups_to_bones"
    bl_label = "Copy Group Sliders -> Bones"
    bl_description = "Overwrite individual bone weights with the current body-group sliders"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if not (0 <= s.active_inbetween_idx < len(s.inbetweens)):
            return {"CANCELLED"}
        item = s.inbetweens[s.active_inbetween_idx]
        if len(item.bone_weights) == 0:
            _sync_bone_weights_for_item(item)
        for bw in item.bone_weights:
            bw.weight = _group_weight_for_bone(item, bw.bone_name)
        return {"FINISHED"}


class INBTW_OT_Generate(bpy.types.Operator):
    bl_idname = "inbetweener.generate"
    bl_label = "Generate In-Between Motion"
    bl_description = "Run the neural inbetweener on the configured Start, End, and In-Between poses"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if s.start_armature is None or s.end_armature is None:
            self.report({"ERROR"}, "Please assign both Start Pose and End Pose skeletons.")
            return {"CANCELLED"}

        proj = Path(s.project_dir)
        script = proj / "scripts" / "infer_dcc.py"
        data_pt = _resolve_path(s.project_dir, s.data_pt)
        ckpt_pt = _resolve_path(s.project_dir, s.ckpt_pt)
        out_dir = proj / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)

        req_path = out_dir / "blender_request.json"
        resp_path = out_dir / "blender_response.json"
        out_bvh = out_dir / "pred_blender.bvh"

        if not script.exists():
            self.report({"ERROR"}, f"Inference script not found: {script}")
            return {"CANCELLED"}
        if not data_pt.exists() or not ckpt_pt.exists():
            self.report({"ERROR"}, f"Missing dataset or checkpoint:\n{data_pt}\n{ckpt_pt}")
            return {"CANCELLED"}

        # Extract Start, End, and all In-Between poses + resolved per-bone weights.
        start_pose = extract_armature_pose_bvh(context, s.start_armature)
        end_pose = extract_armature_pose_bvh(context, s.end_armature)

        inbetween_payload = []
        for item in s.inbetweens:
            if item.armature is None:
                continue
            pose_data = extract_armature_pose_bvh(context, item.armature)
            bone_weights_dict = {}
            if item.use_individual_bones and len(item.bone_weights) > 0:
                for bw in item.bone_weights:
                    bone_weights_dict[bw.bone_name] = float(bw.weight)
            else:
                for bone_name in pose_data["local_rots"].keys():
                    bone_weights_dict[bone_name] = _group_weight_for_bone(item, bone_name)

            inbetween_payload.append({
                "pose": pose_data,
                "auto_frame": bool(item.auto_frame),
                "frame": int(item.frame),
                "root_weight": float(item.root_weight),
                "bone_weights": bone_weights_dict,
            })

        end_bone_weights = None
        if s.use_end_weights:
            end_bone_weights = {
                bone_name: _group_weight_for_bone(s, bone_name, prefix="end_")
                for bone_name in end_pose["local_rots"].keys()
            }

        style_controls = {
            axis_key: {
                "enabled": bool(getattr(s, f"use_{axis_key}")),
                "value": float(getattr(s, axis_key)),
            }
            for axis_key, _, _ in ALL_SLIDER_AXES
        }

        request_data = {
            "data_pt": str(data_pt),
            "ckpt_pt": str(ckpt_pt),
            "out_bvh": str(out_bvh),
            "response_json": str(resp_path),
            "style": s.style,
            "style_controls": style_controls,
            "step_mode": s.step_mode.lower(),
            "step_size": float(s.step_size),
            "target_steps": int(s.target_steps),
            "frames": 0 if s.auto_duration else int(s.frames),
            "duration_scale": float(s.duration_scale),
            "enable_chaining": bool(s.enable_chaining),
            "chain_overlap": int(s.chain_overlap),
            "auto_turn_path": bool(s.auto_turn_path),
            "cfg": float(s.style_scale),
            "steps": int(s.steps),
            "seed": int(s.seed),
            "boundary_ease": bool(s.boundary_ease),
            "ease_frames": int(s.ease_frames),
            "foot_ik": bool(s.foot_ik),
            "start_pose": start_pose,
            "end_pose": end_pose,
            "end_root_weight": float(s.end_root_weight) if s.use_end_weights else 1.0,
            "end_bone_weights": end_bone_weights,
            "inbetweens": inbetween_payload,
        }
        req_path.write_text(json.dumps(request_data, indent=2), encoding="utf-8")

        proc = subprocess.run(
            [s.python_exe, str(script), "--request", str(req_path)],
            capture_output=True,
            text=True,
            cwd=str(proj),
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            s.last_status = "Error (see System Console)"
            print("[Inbetweener ERROR]\n", proc.stdout, "\n", proc.stderr)
            self.report({"ERROR"}, "Inference failed: " + " | ".join(err_msg)[:220])
            return {"CANCELLED"}

        resp = json.loads(resp_path.read_text(encoding="utf-8"))
        gen_frames = int(resp["frames"])
        gen_windows = int(resp.get("num_windows", 1))

        # Replace previous Generated_Motion armature cleanly so iterations don't clutter the scene.
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        prev_obj = bpy.data.objects.get("Generated_Motion")
        if prev_obj is not None:
            bpy.data.objects.remove(prev_obj, do_unlink=True)

        bpy.ops.import_anim.bvh(
            filepath=str(out_bvh),
            global_scale=0.01,
            axis_forward="-Z",
            axis_up="Y",
            use_fps_scale=False,
            update_scene_fps=False,
            update_scene_duration=False,
        )
        gen_obj = context.active_object
        gen_obj.name = "Generated_Motion"
        gen_obj.show_in_front = True

        context.scene.render.fps = 30
        context.scene.frame_start = 1
        context.scene.frame_end = gen_frames
        context.scene.frame_set(1)

        win_suffix = f", {gen_windows} windows" if gen_windows > 1 else ""
        style_tag = resp.get("style", s.style)
        s.last_status = f"Generated {gen_frames}f ({style_tag}{win_suffix}, {len(inbetween_payload)} mid poses)"
        self.report({"INFO"}, s.last_status)
        return {"FINISHED"}


# --- Main Sidebar Panel ---

class INBTW_PT_MainPanel(bpy.types.Panel):
    bl_label = "ML Motion Inbetweener"
    bl_idname = "INBTW_PT_MainPanel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Inbetweener"

    def draw(self, context):
        layout = self.layout
        s = context.scene.inbetweener_settings

        # 1. Collapsible Paths & Setup section.
        box = layout.box()
        row = box.row()
        row.prop(
            s,
            "show_paths",
            icon="TRIA_DOWN" if s.show_paths else "TRIA_RIGHT",
            emboss=False,
        )
        if s.show_paths:
            box.prop(s, "python_exe")
            box.prop(s, "project_dir")
            box.prop(s, "data_pt")
            box.prop(s, "ckpt_pt")
            row = box.row(align=True)
            row.operator("inbetweener.refresh_styles", icon="FILE_REFRESH")
            row.operator("inbetweener.spawn_pose_rig", icon="OUTLINER_OB_ARMATURE")
        else:
            box.operator("inbetweener.spawn_pose_rig", icon="OUTLINER_OB_ARMATURE")

        # 2. Start & End Boundary Poses.
        box = layout.box()
        box.label(text="Boundary Poses", icon="KEYFRAME_HLT")
        box.prop(s, "start_armature")
        box.prop(s, "end_armature")
        box.prop(s, "use_end_weights")
        if s.use_end_weights:
            sub_end = box.box()
            sub_end.prop(s, "end_root_weight", slider=True)
            col_ew = sub_end.column(align=True)
            col_ew.prop(s, "end_spine_weight", slider=True)
            col_ew.prop(s, "end_head_weight", slider=True)
            col_ew.prop(s, "end_left_arm_weight", slider=True)
            col_ew.prop(s, "end_right_arm_weight", slider=True)
            col_ew.prop(s, "end_left_leg_weight", slider=True)
            col_ew.prop(s, "end_right_leg_weight", slider=True)

        # 3. Dynamic In-Between Poses List + Weights.
        box = layout.box()
        box.label(text="In-Between Poses", icon="KEYFRAME")
        row = box.row()
        row.template_list(
            "INBTW_UL_Inbetweens", "", s, "inbetweens", s, "active_inbetween_idx", rows=3
        )
        col = row.column(align=True)
        col.operator("inbetweener.add_inbetween", icon="ADD", text="")
        col.operator("inbetweener.remove_inbetween", icon="REMOVE", text="")

        if 0 <= s.active_inbetween_idx < len(s.inbetweens):
            item = s.inbetweens[s.active_inbetween_idx]
            sub = box.box()
            sub.prop(item, "armature")
            frow = sub.row(align=True)
            frow.prop(item, "auto_frame")
            if not item.auto_frame:
                frow.prop(item, "frame")

            sub.label(text="Constraint Weights (0 = free, 0.5 = soft, 1 = lock):", icon="MOD_ARMATURE")
            sub.prop(item, "root_weight", slider=True)

            if not item.use_individual_bones:
                col_w = sub.column(align=True)
                col_w.prop(item, "spine_weight", slider=True)
                col_w.prop(item, "head_weight", slider=True)
                col_w.prop(item, "left_arm_weight", slider=True)
                col_w.prop(item, "right_arm_weight", slider=True)
                col_w.prop(item, "left_leg_weight", slider=True)
                col_w.prop(item, "right_leg_weight", slider=True)

            brow = sub.row(align=True)
            brow.prop(item, "use_individual_bones")
            if item.use_individual_bones:
                btn_row = sub.row(align=True)
                btn_row.operator("inbetweener.sync_bones", icon="BONE_DATA")
                btn_row.operator("inbetweener.apply_groups_to_bones", icon="PASTEDOWN")
                if len(item.bone_weights) == 0:
                    sub.label(text="Click 'Sync Bones' to edit individual bones.", icon="INFO")
                else:
                    bone_box = sub.column(align=True)
                    for bw in item.bone_weights:
                        bone_box.prop(bw, "weight", text=bw.bone_name, slider=True)

        # 4. Motion Feel (Continuous Style Space).
        box = layout.box()
        hdr = box.row(align=True)
        hdr.label(text="Motion Feel", icon="FORCE_HARMONIC")
        hdr.operator("inbetweener.reset_auto_motion", text="Auto All", icon="LOOP_BACK")

        srow = box.row(align=True)
        srow.prop(s, "style")
        srow.operator("inbetweener.refresh_styles", icon="FILE_REFRESH", text="")

        col_m = box.column(align=True)
        for axis_key, _, _ in PRIMARY_MOTION_AXES:
            pinned = bool(getattr(s, f"use_{axis_key}"))
            arow = col_m.row(align=True)
            arow.prop(s, f"use_{axis_key}", text="", icon="PINNED" if pinned else "UNPINNED")
            s_sub = arow.row(align=True)
            s_sub.active = pinned
            s_sub.prop(s, axis_key, slider=True)

        step_row = box.row(align=True)
        step_row.prop(s, "step_mode")
        if s.step_mode == "SIZE":
            box.prop(s, "step_size", slider=True)
        elif s.step_mode == "COUNT":
            box.prop(s, "target_steps")

        adv_row = box.row()
        adv_row.prop(
            s,
            "show_advanced_motion",
            icon="TRIA_DOWN" if s.show_advanced_motion else "TRIA_RIGHT",
            emboss=False,
        )
        if s.show_advanced_motion:
            col_adv = box.column(align=True)
            for axis_key, _, _ in ADVANCED_MOTION_AXES:
                pinned = bool(getattr(s, f"use_{axis_key}"))
                arow = col_adv.row(align=True)
                arow.prop(s, f"use_{axis_key}", text="", icon="PINNED" if pinned else "UNPINNED")
                s_sub = arow.row(align=True)
                s_sub.active = pinned
                s_sub.prop(s, axis_key, slider=True)

        # 5. Timing & Sampling Settings.
        box = layout.box()
        box.label(text="Timing & Sampling", icon="TIME")

        trow = box.row(align=True)
        trow.prop(s, "auto_duration")
        if s.auto_duration:
            trow.prop(s, "duration_scale")
        else:
            trow.prop(s, "frames")

        crow = box.row(align=True)
        crow.prop(s, "enable_chaining")
        if s.enable_chaining:
            crow.prop(s, "chain_overlap")
            box.prop(s, "auto_turn_path")

        col_s = box.column(align=True)
        col_s.prop(s, "style_scale")
        col_s.prop(s, "steps")
        col_s.prop(s, "seed")
        erow = box.row(align=True)
        erow.prop(s, "boundary_ease")
        if s.boundary_ease:
            erow.prop(s, "ease_frames")
        box.prop(s, "foot_ik")

        # 6. Generate Button & Status.
        row = layout.row()
        row.scale_y = 1.5
        row.operator("inbetweener.generate", icon="PLAY")
        layout.label(text=s.last_status, icon="INFO")


CLASSES = (
    INBTW_BoneWeight,
    INBTW_InbetweenPose,
    INBTW_Settings,
    INBTW_UL_Inbetweens,
    INBTW_OT_RefreshStyles,
    INBTW_OT_ResetAutoMotion,
    INBTW_OT_SpawnPoseRig,
    INBTW_OT_AddInbetween,
    INBTW_OT_RemoveInbetween,
    INBTW_OT_SyncBones,
    INBTW_OT_ApplyGroupsToBones,
    INBTW_OT_Generate,
    INBTW_PT_MainPanel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.inbetweener_settings = bpy.props.PointerProperty(type=INBTW_Settings)


def unregister():
    if hasattr(bpy.types.Scene, "inbetweener_settings"):
        del bpy.types.Scene.inbetweener_settings
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass


if __name__ == "__main__":
    # Safe re-register when running directly from Blender's Text Editor.
    try:
        unregister()
    except Exception:
        pass
    register()
