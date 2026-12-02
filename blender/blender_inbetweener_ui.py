bl_info = {
    "name": "ML Motion Inbetweener",
    "author": "ml-Inbetweener",
    "version": (0, 2, 0),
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

BODY_WEIGHT_SLIDERS = (
    ("spine_weight", "Hips & Spine"),
    ("head_weight", "Neck & Head"),
    ("left_arm_weight", "Left Arm"),
    ("right_arm_weight", "Right Arm"),
    ("left_leg_weight", "Left Leg"),
    ("right_leg_weight", "Right Leg"),
)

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

# Dynamic EnumProperty items & presets (populated from Dataset .pt via Refresh Styles).
_STYLE_ITEMS = [("None", "Auto (None)", "Unpin all axes — let keyframes and speed drive locomotion")]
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

        for axis_key, _, _ in ADVANCED_MOTION_AXES:
            val = float(coords.get(axis_key, 0.0))
            setattr(settings, axis_key, max(-2.5, min(2.5, val)))
            setattr(settings, f"use_{axis_key}", abs(val) >= 0.75)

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


def _import_bvh(context, filepath: Path, name: str, stick: bool = False):
    """Imports a 100STYLE-scale BVH into Blender with consistent axis conversion."""
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.import_anim.bvh(
        filepath=str(filepath),
        global_scale=0.01,
        axis_forward="-Z",
        axis_up="Y",
        use_fps_scale=False,
        update_scene_fps=False,
        update_scene_duration=False,
    )
    obj = context.active_object
    obj.name = name
    obj.show_in_front = True
    if stick:
        obj.data.display_type = "STICK"
    return obj


def _group_weight_for_bone(owner, bone_name: str, prefix: str = "") -> float:
    """Maps a bone name to its corresponding body-group weight slider."""
    low = bone_name.lower()
    if "neck" in low or "head" in low:
        return float(getattr(owner, f"{prefix}head_weight"))
    is_left, is_right = "left" in low, "right" in low
    is_arm = any(k in low for k in ("collar", "shoulder", "arm", "elbow", "wrist", "hand"))
    is_leg = any(k in low for k in ("hip", "thigh", "upleg", "knee", "ankle", "foot", "toe")) and low != "hips"
    if is_arm and (is_left or is_right):
        return float(getattr(owner, f"{prefix}{'left' if is_left else 'right'}_arm_weight"))
    if is_leg and (is_left or is_right):
        return float(getattr(owner, f"{prefix}{'left' if is_left else 'right'}_leg_weight"))
    return float(getattr(owner, f"{prefix}spine_weight"))


def extract_armature_pose_bvh(context, arm_obj) -> dict:
    """Extracts world root position (BVH Y-up meters) and per-bone BVH local 3x3 rotation matrices."""
    arm_eval = arm_obj.evaluated_get(context.evaluated_depsgraph_get())
    arm_rot_bl = arm_eval.matrix_world.to_quaternion().to_matrix()

    root_pb = next((pb for pb in arm_eval.pose.bones if pb.parent is None), None)
    if root_pb is None:
        raise RuntimeError(f"Armature '{arm_obj.name}' has no root bone.")

    root_pos_bvh_m = M_BL_TO_BVH @ (arm_eval.matrix_world @ root_pb.head)
    max_y = max(abs(b.head_local.y) for b in arm_eval.data.bones)
    max_z = max(abs(b.head_local.z) for b in arm_eval.data.bones)
    arm_local_is_yup = max_y >= max_z

    world_rot_bvh = {}
    for pb in arm_eval.pose.bones:
        pose_rot = pb.matrix.to_3x3().to_quaternion().to_matrix()
        rest_rot = pb.bone.matrix_local.to_3x3().to_quaternion().to_matrix()
        delta_arm = pose_rot @ rest_rot.transposed()
        if arm_local_is_yup:
            world_rot_bvh[pb.name] = M_BL_TO_BVH @ arm_rot_bl @ delta_arm
        else:
            world_rot_bvh[pb.name] = M_BL_TO_BVH @ (arm_rot_bl @ delta_arm) @ M_BVH_TO_BL

    local_rots_json = {}
    for pb in arm_eval.pose.bones:
        local_m = world_rot_bvh[pb.name] if pb.parent is None else (world_rot_bvh[pb.parent.name].transposed() @ world_rot_bvh[pb.name])
        local_rots_json[pb.name] = [[float(v) for v in row] for row in local_m]

    return {
        "root_pos_m": [float(root_pos_bvh_m.x), float(root_pos_bvh_m.y), float(root_pos_bvh_m.z)],
        "local_rots": local_rots_json,
    }


def _draw_body_weights(layout, owner, prefix: str = "") -> None:
    layout.prop(owner, f"{prefix}root_weight", slider=True)
    col = layout.column(align=True)
    for prop_key, _ in BODY_WEIGHT_SLIDERS:
        col.prop(owner, f"{prefix}{prop_key}", slider=True)


def _draw_axis_sliders(layout, settings, axes) -> None:
    col = layout.column(align=True)
    for axis_key, _, _ in axes:
        pinned = bool(getattr(settings, f"use_{axis_key}"))
        row = col.row(align=True)
        row.prop(settings, f"use_{axis_key}", text="", icon="PINNED" if pinned else "UNPINNED")
        sub = row.row(align=True)
        sub.active = pinned
        sub.prop(settings, axis_key, slider=True)


# --- Property Groups ---

class INBTW_InbetweenPose(bpy.types.PropertyGroup):
    armature: bpy.props.PointerProperty(name="Skeleton", type=bpy.types.Object, poll=_is_armature)
    auto_frame: bpy.props.BoolProperty(name="Auto Frame", default=True, description="Place evenly by arc length")
    frame: bpy.props.IntProperty(name="Frame", default=36, min=2, max=1199)
    root_weight: bpy.props.FloatProperty(name="Root Position", default=1.0, min=0.0, max=1.0, subtype="FACTOR")


for _w_key, _w_label in BODY_WEIGHT_SLIDERS:
    INBTW_InbetweenPose.__annotations__[_w_key] = bpy.props.FloatProperty(
        name=_w_label, default=1.0, min=0.0, max=1.0, subtype="FACTOR"
    )


class INBTW_Settings(bpy.types.PropertyGroup):
    show_paths: bpy.props.BoolProperty(name="Paths & Model Setup", default=False)
    python_exe: bpy.props.StringProperty(
        name="Python",
        default=r"C:\Users\vince\AppData\Local\Microsoft\WindowsApps\python.exe",
        description="Python executable with PyTorch + CUDA installed",
    )
    project_dir: bpy.props.StringProperty(name="Project Dir", default=DEFAULT_PROJECT_DIR, subtype="DIR_PATH")
    data_pt: bpy.props.StringProperty(name="Dataset (.pt)", default=DEFAULT_DATA_PT)
    ckpt_pt: bpy.props.StringProperty(name="Checkpoint (.pt)", default=DEFAULT_CKPT_PT)

    start_armature: bpy.props.PointerProperty(name="Start Pose", type=bpy.types.Object, poll=_is_armature)
    end_armature: bpy.props.PointerProperty(name="End Pose", type=bpy.types.Object, poll=_is_armature)
    use_end_weights: bpy.props.BoolProperty(name="End Pose Weights", default=False)
    end_root_weight: bpy.props.FloatProperty(name="Root Position", default=1.0, min=0.0, max=1.0, subtype="FACTOR")

    inbetweens: bpy.props.CollectionProperty(type=INBTW_InbetweenPose)
    active_inbetween_idx: bpy.props.IntProperty(name="Active In-Between", default=0)

    style: bpy.props.EnumProperty(name="Preset", items=_get_style_items, update=_on_style_preset_update)
    step_mode: bpy.props.EnumProperty(
        name="Steps",
        items=[
            ("AUTO", "Auto", "Let keyframes & speed choose natural gait"),
            ("SIZE", "Step Size", "Bias relative stride length (- small/quick, + long/loping)"),
            ("COUNT", "Target Steps", "Aim for an approximate number of footsteps along the path"),
        ],
        default="AUTO",
    )
    step_size: bpy.props.FloatProperty(name="Step Size", default=0.0, min=-2.5, max=2.5)
    target_steps: bpy.props.IntProperty(name="Target Steps", default=4, min=1, max=40)
    show_advanced_motion: bpy.props.BoolProperty(name="Advanced Motion", default=False)

    auto_duration: bpy.props.BoolProperty(name="Auto Duration", default=True)
    duration_scale: bpy.props.FloatProperty(name="Timing Scale", default=1.0, min=0.5, max=1.5)
    frames: bpy.props.IntProperty(name="Frames", default=72, min=16, max=1200)
    enable_chaining: bpy.props.BoolProperty(name="Sliding-Window Chaining (>120f)", default=True)
    chain_overlap: bpy.props.IntProperty(name="Handoff Frames", default=4, min=2, max=8)
    auto_turn_path: bpy.props.BoolProperty(name="Auto-Turn Along Curve", default=True)
    style_scale: bpy.props.FloatProperty(name="Style Scale", default=1.75, min=1.0, max=4.0)
    steps: bpy.props.IntProperty(name="Denoise Steps", default=20, min=4, max=60)
    seed: bpy.props.IntProperty(name="RandomSeed", default=42, min=0, max=999999)
    boundary_ease: bpy.props.BoolProperty(name="Smooth Boundary Easing", default=True)
    ease_frames: bpy.props.IntProperty(name="Ease Frames", default=6, min=2, max=16)
    foot_ik: bpy.props.BoolProperty(name="Foot-Lock IK", default=True)
    last_status: bpy.props.StringProperty(name="Status", default="Ready")


for _w_key, _w_label in BODY_WEIGHT_SLIDERS:
    INBTW_Settings.__annotations__[f"end_{_w_key}"] = bpy.props.FloatProperty(
        name=_w_label, default=1.0, min=0.0, max=1.0, subtype="FACTOR"
    )
for _axis_key, _axis_label, _axis_desc in ALL_SLIDER_AXES:
    INBTW_Settings.__annotations__[f"use_{_axis_key}"] = bpy.props.BoolProperty(name=f"Pin {_axis_label}", default=False)
    INBTW_Settings.__annotations__[_axis_key] = bpy.props.FloatProperty(
        name=_axis_label, default=0.0, min=-2.5, max=2.5,
        update=_make_auto_pin_cb(f"use_{_axis_key}"), description=_axis_desc,
    )


# --- UI List & Operators ---

class INBTW_UL_Inbetweens(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        rig_name = item.armature.name if item.armature else "<No Skeleton>"
        frame_txt = "Auto" if item.auto_frame else f"F{item.frame}"
        layout.label(text=f"{index + 1}. {rig_name}  [{frame_txt}]", icon="ARMATURE_DATA")


class INBTW_OT_RefreshStyles(bpy.types.Operator):
    bl_idname = "inbetweener.refresh_styles"
    bl_label = "Refresh Styles"
    bl_description = "Load available continuous style presets from Dataset (.pt)"

    def execute(self, context):
        global _STYLE_ITEMS, _STYLE_PRESETS
        s = context.scene.inbetweener_settings
        proj = Path(s.project_dir)
        script = proj / "inference" / "pipeline.py"
        data_pt = _resolve_path(s.project_dir, s.data_pt)
        if not script.exists() or not data_pt.exists():
            self.report({"ERROR"}, f"Missing script or dataset:\n{script}\n{data_pt}")
            return {"CANCELLED"}

        proc = subprocess.run(
            [s.python_exe, str(script), "--list_styles", "--data_pt", str(data_pt)],
            capture_output=True, text=True, cwd=str(proj),
        )
        if proc.returncode != 0:
            self.report({"ERROR"}, f"Style load failed: {(proc.stderr or proc.stdout).strip()[:200]}")
            return {"CANCELLED"}

        info = json.loads(proc.stdout.strip().splitlines()[-1])
        styles = info.get("styles", ["None"])
        _STYLE_ITEMS = [(st, "Auto (None)" if st == "None" else st, f"{st} preset") for st in styles]
        _STYLE_PRESETS = info.get("style_presets", {})
        s.last_status = f"Loaded {len(styles) - 1} presets from {data_pt.name}"
        self.report({"INFO"}, s.last_status)
        return {"FINISHED"}


class INBTW_OT_ResetAutoMotion(bpy.types.Operator):
    bl_idname = "inbetweener.reset_auto_motion"
    bl_label = "Auto All"
    bl_description = "Unpin all motion feel sliders and reset Steps to Auto"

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

        obj = _import_bvh(context, ref_bvh, "Pose_Rig", stick=True)
        if obj.animation_data and obj.animation_data.action:
            obj.animation_data_clear()
        self.report({"INFO"}, f"Spawned '{obj.name}' from {ref_bvh.name}")
        return {"FINISHED"}


class INBTW_OT_AddInbetween(bpy.types.Operator):
    bl_idname = "inbetweener.add_inbetween"
    bl_label = "Add In-Between"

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

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if 0 <= s.active_inbetween_idx < len(s.inbetweens):
            s.inbetweens.remove(s.active_inbetween_idx)
            s.active_inbetween_idx = min(s.active_inbetween_idx, max(0, len(s.inbetweens) - 1))
        return {"FINISHED"}


class INBTW_OT_Generate(bpy.types.Operator):
    bl_idname = "inbetweener.generate"
    bl_label = "Generate In-Between Motion"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if s.start_armature is None or s.end_armature is None:
            self.report({"ERROR"}, "Please assign both Start Pose and End Pose skeletons.")
            return {"CANCELLED"}

        proj = Path(s.project_dir)
        script = proj / "inference" / "pipeline.py"
        data_pt = _resolve_path(s.project_dir, s.data_pt)
        ckpt_pt = _resolve_path(s.project_dir, s.ckpt_pt)
        out_dir = proj / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        req_path, resp_path, out_bvh = out_dir / "blender_request.json", out_dir / "blender_response.json", out_dir / "pred_blender.bvh"

        if not script.exists() or not data_pt.exists() or not ckpt_pt.exists():
            self.report({"ERROR"}, f"Missing script, dataset, or checkpoint:\n{script}\n{data_pt}\n{ckpt_pt}")
            return {"CANCELLED"}

        start_pose = extract_armature_pose_bvh(context, s.start_armature)
        end_pose = extract_armature_pose_bvh(context, s.end_armature)
        inbetween_payload = [
            {
                "pose": (pose_data := extract_armature_pose_bvh(context, item.armature)),
                "auto_frame": bool(item.auto_frame),
                "frame": int(item.frame),
                "root_weight": float(item.root_weight),
                "bone_weights": {bn: _group_weight_for_bone(item, bn) for bn in pose_data["local_rots"]},
            }
            for item in s.inbetweens
            if item.armature is not None
        ]
        end_bone_weights = (
            {bn: _group_weight_for_bone(s, bn, prefix="end_") for bn in end_pose["local_rots"]}
            if s.use_end_weights
            else None
        )
        style_controls = {
            axis_key: {"enabled": bool(getattr(s, f"use_{axis_key}")), "value": float(getattr(s, axis_key))}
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
            capture_output=True, text=True, cwd=str(proj),
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            s.last_status = "Error (see System Console)"
            print("[Inbetweener ERROR]\n", proc.stdout, "\n", proc.stderr)
            self.report({"ERROR"}, "Inference failed: " + " | ".join(err_msg)[:220])
            return {"CANCELLED"}

        resp = json.loads(resp_path.read_text(encoding="utf-8"))
        gen_frames, gen_windows = int(resp["frames"]), int(resp.get("num_windows", 1))

        prev_obj = bpy.data.objects.get("Generated_Motion")
        if prev_obj is not None:
            bpy.data.objects.remove(prev_obj, do_unlink=True)
        _import_bvh(context, out_bvh, "Generated_Motion")

        context.scene.render.fps = 30
        context.scene.frame_start = 1
        context.scene.frame_end = gen_frames
        context.scene.frame_set(1)

        win_suffix = f", {gen_windows} windows" if gen_windows > 1 else ""
        s.last_status = f"Generated {gen_frames}f ({resp.get('style', s.style)}{win_suffix}, {len(inbetween_payload)} mid poses)"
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

        # 1. Collapsible Paths & Setup.
        box = layout.box()
        box.row().prop(s, "show_paths", icon="TRIA_DOWN" if s.show_paths else "TRIA_RIGHT", emboss=False)
        if s.show_paths:
            for prop in ("python_exe", "project_dir", "data_pt", "ckpt_pt"):
                box.prop(s, prop)
            row = box.row(align=True)
            row.operator("inbetweener.refresh_styles", icon="FILE_REFRESH")
            row.operator("inbetweener.spawn_pose_rig", icon="OUTLINER_OB_ARMATURE")
        else:
            box.operator("inbetweener.spawn_pose_rig", icon="OUTLINER_OB_ARMATURE")

        # 2. Boundary Poses.
        box = layout.box()
        box.label(text="Boundary Poses", icon="KEYFRAME_HLT")
        box.prop(s, "start_armature")
        box.prop(s, "end_armature")
        box.prop(s, "use_end_weights")
        if s.use_end_weights:
            _draw_body_weights(box.box(), s, prefix="end_")

        # 3. In-Between Poses.
        box = layout.box()
        box.label(text="In-Between Poses", icon="KEYFRAME")
        row = box.row()
        row.template_list("INBTW_UL_Inbetweens", "", s, "inbetweens", s, "active_inbetween_idx", rows=3)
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
            _draw_body_weights(sub, item)

        # 4. Motion Feel.
        box = layout.box()
        hdr = box.row(align=True)
        hdr.label(text="Motion Feel", icon="FORCE_HARMONIC")
        hdr.operator("inbetweener.reset_auto_motion", text="Auto All", icon="LOOP_BACK")

        srow = box.row(align=True)
        srow.prop(s, "style")
        srow.operator("inbetweener.refresh_styles", icon="FILE_REFRESH", text="")
        _draw_axis_sliders(box, s, PRIMARY_MOTION_AXES)

        box.row(align=True).prop(s, "step_mode")
        if s.step_mode == "SIZE":
            box.prop(s, "step_size", slider=True)
        elif s.step_mode == "COUNT":
            box.prop(s, "target_steps")

        box.row().prop(s, "show_advanced_motion", icon="TRIA_DOWN" if s.show_advanced_motion else "TRIA_RIGHT", emboss=False)
        if s.show_advanced_motion:
            _draw_axis_sliders(box, s, ADVANCED_MOTION_AXES)

        # 5. Timing & Sampling.
        box = layout.box()
        box.label(text="Timing & Sampling", icon="TIME")
        trow = box.row(align=True)
        trow.prop(s, "auto_duration")
        trow.prop(s, "duration_scale" if s.auto_duration else "frames")

        crow = box.row(align=True)
        crow.prop(s, "enable_chaining")
        if s.enable_chaining:
            crow.prop(s, "chain_overlap")
            box.prop(s, "auto_turn_path")

        col_s = box.column(align=True)
        for prop in ("style_scale", "steps", "seed"):
            col_s.prop(s, prop)
        erow = box.row(align=True)
        erow.prop(s, "boundary_ease")
        if s.boundary_ease:
            erow.prop(s, "ease_frames")
        box.prop(s, "foot_ik")

        # 6. Generate.
        row = layout.row()
        row.scale_y = 1.5
        row.operator("inbetweener.generate", icon="PLAY")
        layout.label(text=s.last_status, icon="INFO")


CLASSES = (
    INBTW_InbetweenPose,
    INBTW_Settings,
    INBTW_UL_Inbetweens,
    INBTW_OT_RefreshStyles,
    INBTW_OT_ResetAutoMotion,
    INBTW_OT_SpawnPoseRig,
    INBTW_OT_AddInbetween,
    INBTW_OT_RemoveInbetween,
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
    try:
        unregister()
    except Exception:
        pass
    register()
