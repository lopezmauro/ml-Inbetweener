"""Exact world-frame skeleton retargeter from CMU Graphics Lab Motion Capture Database
(MotionBuilder-friendly cgspeed BVH conversion: 31 joints, 120 fps, Frame-0 calibrated T-pose)
to the 100STYLE BVH skeleton (23 joints, 30 fps, Y-up +Z-facing +X-left T-pose).

How it works:
  1. Computes Frame-0 world rotations R_src_tpose (31, 3, 3) via FK on Bruce Hahne's calibrated
     MotionBuilder T-pose (frame 0 of every CMU BVH) so Q[j] = R_src_tpose[j]^T maps CMU's rest
     bone bases exactly into 100STYLE's identity T-pose world axes.
  2. Drops the synthetic Frame-0 T-pose and downsamples 120 fps -> 30 fps before FK for speed.
  3. Transfers world rotations R_tgt_world = R_src_world @ Q[j] and recovers 100STYLE
     parent-relative local rotations via R_parent^T @ R_child.
  4. Scales root trajectory by rest leg-length ratio (automatically converting CMU's native
     units to meters) and aligns the clip ground plane to 100STYLE toes (~0.015m).
"""

import re
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import torch

from core.bvh_io import BVHData, forward_kinematics
from core.motion_style import compute_rest_leg_length

# Mapping: 100STYLE 23-joint name -> CMU 31-joint MotionBuilder-friendly source joint name.
# 100STYLE has 4 chest joints (Chest..Chest4) vs CMU's 3 (LowerBack, Spine, Spine1);
# Chest3 and Chest4 both map to Spine1 so Chest4 gets identity local rot and exact world orientation.
TARGET_TO_CMU_JOINT: Dict[str, str] = {
    "Hips": "Hips",
    "Chest": "LowerBack",
    "Chest2": "Spine",
    "Chest3": "Spine1",
    "Chest4": "Spine1",
    "Neck": "Neck1",
    "Head": "Head",
    "RightCollar": "RightShoulder",
    "RightShoulder": "RightArm",
    "RightElbow": "RightForeArm",
    "RightWrist": "RightHand",
    "LeftCollar": "LeftShoulder",
    "LeftShoulder": "LeftArm",
    "LeftElbow": "LeftForeArm",
    "LeftWrist": "LeftHand",
    "RightHip": "RightUpLeg",
    "RightKnee": "RightLeg",
    "RightAnkle": "RightFoot",
    "RightToe": "RightToeBase",
    "LeftHip": "LeftUpLeg",
    "LeftKnee": "LeftLeg",
    "LeftAnkle": "LeftFoot",
    "LeftToe": "LeftToeBase",
}

_EXCL_KEYWORDS: Tuple[str, ...] = (
    "playground",
    "climb",
    "ladder",
    "stair",
    "uneven terrain",
    "chair",
    "stool",
    "bench",
    "motorcycle",
    "bicycle",
    "swim",
    "hang",
    "dangle",
    "beam",
    "tightrope",
    "trampoline",
    "treadmill",
)

_FLOOR_KEYWORDS: Tuple[str, ...] = (
    "cartwheel",
    "roll",
    "flip",
    "somersault",
    "backflip",
    "frontflip",
    "handstand",
    "handspring",
    "crawl",
    "get up",
    "getup",
    "stand up",
    "standup",
    "fall",
    "lie",
    "lying",
    "prone",
    "supine",
    "crouch",
    "kneel",
    "bridge",
    "acrobat",
    "gymnast",
    "breakdance",
    "tumbl",
    "dive",
    "duck",
    "ground",
    "floor",
    "sit down",
)

_JUMP_KEYWORDS: Tuple[str, ...] = (
    "jump",
    "hop",
    "leap",
    "vault",
    "skip",
    "hurdle",
    "bounce",
)

_ACTION_KEYWORDS: Tuple[str, ...] = (
    "dance",
    "fight",
    "punch",
    "kick",
    "box",
    "sword",
    "martial",
    "wushu",
    "karate",
    "taichi",
    "tai chi",
    "basketball",
    "soccer",
    "football",
    "golf",
    "baseball",
    "tennis",
    "throw",
    "catch",
    "ballet",
    "salsa",
    "charleston",
    "modern",
    "pirouette",
    "turn",
    "spin",
    "stretch",
    "exercise",
    "squat",
    "lunge",
)


def is_cmu_skeleton(joint_names: Sequence[str]) -> bool:
    """Detects CMU MotionBuilder-friendly 31-joint BVH skeleton by canonical joint names."""
    name_set = set(joint_names)
    return {
        "Hips",
        "LHipJoint",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToeBase",
        "LowerBack",
        "Spine1",
        "Neck1",
        "LeftForeArm",
        "LeftFingerBase",
    }.issubset(name_set)


def load_cmu_descriptions(cmu_dir: Path) -> Dict[str, str]:
    """Parses cmu-mocap-index-text.txt (if present) into {clip_stem: lowercase_description}."""
    index_path = cmu_dir / "cmu-mocap-index-text.txt"
    if not index_path.exists():
        return {}
    descs: Dict[str, str] = {}
    for line in index_path.read_text(encoding="latin-1", errors="ignore").splitlines():
        m = re.match(r"^(\d+_\d+)\s+(.+)$", line.strip())
        if m:
            descs[m.group(1)] = m.group(2).strip().lower()
    return descs


def classify_cmu_clip(stem: str, description: str = "") -> Tuple[str, str, bool]:
    """Returns (style_label, movement_label, is_excluded) for a CMU BVH clip."""
    desc = description.lower()
    is_excluded = any(k in desc for k in _EXCL_KEYWORDS)
    if any(k in desc for k in _FLOOR_KEYWORDS):
        return "CMU_Floor", "CMU_FLOOR", is_excluded
    if any(k in desc for k in _JUMP_KEYWORDS):
        return "CMU_Jump", "CMU_JUMP", is_excluded
    if any(k in desc for k in _ACTION_KEYWORDS):
        return "CMU_Action", "CMU_ACTION", is_excluded
    return "CMU_Loco", "CMU_LOCO", is_excluded


def retarget_cmu_to_100style(
    src_bvh: BVHData,
    target_bvh: BVHData,
    scale_to_m: float = 0.01,
    target_fps: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retargets a CMU MotionBuilder-friendly BVH clip onto the 100STYLE 23-joint skeleton at target_fps.

    Returns:
      root_pos_m : (F, 3) float32 meters, Y-up (scaled to 100STYLE proportions & ground-aligned)
      local_rots : (F, 23, 3, 3) float32 parent-relative rotation matrices on 100STYLE skeleton
    """
    assert is_cmu_skeleton(src_bvh.joint_names), (
        f"Expected CMU 31-joint rig, got {len(src_bvh.joint_names)} joints."
    )
    if len(src_bvh.root_pos) < 6:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, len(target_bvh.joint_names), 3, 3), dtype=np.float32)

    src_offsets_raw = src_bvh.offsets.astype(np.float32)
    src_parents = src_bvh.parents.tolist()

    # Compute leg-length scale directly from raw CMU units -> 100STYLE meters.
    src_leg = compute_rest_leg_length(
        src_parents, src_offsets_raw, src_bvh.joint_names, include_toe=False
    )
    tgt_leg = compute_rest_leg_length(
        target_bvh.parents.tolist(), target_bvh.offsets * scale_to_m, target_bvh.joint_names, include_toe=False
    )
    leg_scale = tgt_leg / src_leg
    src_offsets_m = torch.from_numpy((src_offsets_raw * leg_scale).astype(np.float32))

    # 1. Extract Frame-0 calibrated T-pose world rotations -> exact basis offset Q = R_tpose^T.
    with torch.no_grad():
        _, wr_tpose = forward_kinematics(
            torch.from_numpy((src_bvh.root_pos[:1] * leg_scale).astype(np.float32)),
            torch.from_numpy(src_bvh.local_rots[:1].astype(np.float32)),
            src_parents,
            src_offsets_m,
        )
    wr_tpose_np = wr_tpose[0].numpy()  # (31, 3, 3)

    # 2. Drop synthetic Frame-0 T-pose and downsample 120 fps -> 30 fps.
    step = max(1, int(round(1.0 / max(src_bvh.frame_time * target_fps, 1e-6))))
    tgt_root_m = (src_bvh.root_pos[1::step] * leg_scale).astype(np.float32)
    src_rots = src_bvh.local_rots[1::step].astype(np.float32)

    with torch.no_grad():
        _, src_wr = forward_kinematics(
            torch.from_numpy(tgt_root_m),
            torch.from_numpy(src_rots),
            src_parents,
            src_offsets_m,
        )
    src_wr_np = src_wr.numpy()  # (F, 31, 3, 3)
    num_frames = src_wr_np.shape[0]
    num_tgt = len(target_bvh.joint_names)
    src_name_to_idx = {name: i for i, name in enumerate(src_bvh.joint_names)}

    # 3. Map CMU world rotations -> 100STYLE world rotations via Frame-0 T-pose alignment.
    tgt_world_rots = np.zeros((num_frames, num_tgt, 3, 3), dtype=np.float32)
    for tgt_idx, tgt_name in enumerate(target_bvh.joint_names):
        src_idx = src_name_to_idx[TARGET_TO_CMU_JOINT[tgt_name]]
        q_mat = wr_tpose_np[src_idx].T  # (3, 3)
        tgt_world_rots[:, tgt_idx] = src_wr_np[:, src_idx] @ q_mat

    # 4. Recover parent-relative 100STYLE local rotations.
    tgt_local_rots = np.zeros_like(tgt_world_rots)
    for tgt_idx, parent_idx in enumerate(target_bvh.parents.tolist()):
        if parent_idx < 0:
            tgt_local_rots[:, tgt_idx] = tgt_world_rots[:, tgt_idx]
        else:
            tgt_local_rots[:, tgt_idx] = np.einsum(
                "fji,fjk->fik", tgt_world_rots[:, parent_idx], tgt_world_rots[:, tgt_idx]
            )

    # 5. Align clip ground plane so lowest toes sit at ~0.015m (matching 100STYLE/LAFAN/SFU).
    tgt_offsets_m = torch.from_numpy((target_bvh.offsets * scale_to_m).astype(np.float32))
    with torch.no_grad():
        tgt_wp, _ = forward_kinematics(
            torch.from_numpy(tgt_root_m),
            torch.from_numpy(tgt_local_rots),
            target_bvh.parents.tolist(),
            tgt_offsets_m,
        )
    tgt_wp_np = tgt_wp.numpy()
    toe_indices = [i for i, n in enumerate(target_bvh.joint_names) if "toe" in n.lower()]
    if toe_indices:
        floor_y = float(np.percentile(tgt_wp_np[:, toe_indices, 1], 1.5))
        tgt_root_m[:, 1] -= (floor_y - 0.015)

    return tgt_root_m.astype(np.float32), tgt_local_rots.astype(np.float32)
