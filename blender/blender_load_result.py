import json
import sys
from pathlib import Path
import bpy

# Point to outputs/meta.json (or pass via CLI after '--')
DEFAULT_META = Path(r"C:\Users\vince\Documents\dev\ml-Inbetweener\outputs/meta.json")
meta_path = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else DEFAULT_META
meta = json.loads(meta_path.read_text(encoding="utf-8"))

bpy.context.scene.render.fps = 30
bpy.context.scene.frame_start = 1
bpy.context.scene.frame_end = meta["frames"]


def import_armature(bvh_path: str, name: str, x_offset: float = 0.0):
    bpy.ops.import_anim.bvh(
        filepath=bvh_path,
        global_scale=0.01,        # 100STYLE cm -> Blender meters
        axis_forward="-Z",
        axis_up="Y",
        use_fps_scale=False,
        update_scene_fps=False,
        update_scene_duration=False,
    )
    armature_obj = bpy.context.active_object
    armature_obj.name = name
    armature_obj.location.x += x_offset
    armature_obj.show_in_front = True
    return armature_obj


import_armature(meta["pred_bvh"], "Generated_Motion", x_offset=0.0)
if meta.get("gt_bvh") and Path(meta["gt_bvh"]).exists():
    import_armature(meta["gt_bvh"], "GroundTruth_Motion", x_offset=1.5)

for meta_key, armature_name in (
    ("pose_a_bvh", "Pose_A_Skeleton"),
    ("pose_mid_bvh", "Pose_Mid_Skeleton"),
    ("pose_b_bvh", "Pose_B_Skeleton"),
):
    pose_bvh_path = meta.get(meta_key)
    if pose_bvh_path and Path(pose_bvh_path).exists():
        pose_armature = import_armature(pose_bvh_path, armature_name, x_offset=0.0)
        pose_armature.data.display_type = "STICK"