"""Exact world-frame skeleton retargeter from SFU Motion Capture Database
(25 joints, 120 fps, Y-up +Z-facing +X-left T-pose) to the 100STYLE BVH skeleton
(23 joints, 30 fps, Y-up +Z-facing +X-left T-pose).

How it works:
  1. Downsamples SFU (120 fps -> 30 fps) before FK for speed.
  2. Computes SFU world rotations R_src_world (F, 25, 3, 3) via forward kinematics.
     Because SFU's rest skeleton is already in the same Y-up +Z-facing +X-left T-pose
     basis as 100STYLE, world rotations transfer directly without basis offsets.
  3. Recovers 100STYLE parent-relative local rotations via R_parent^T @ R_child
     (mapping SFU Spine1 across 100STYLE Chest2..Chest4 so Chest4 matches Spine1's
     exact world orientation where Neck and Collars attach).
  4. Scales root trajectory by rest leg-length ratio (automatically converting SFU's
     native units to meters) and aligns the clip ground plane to 100STYLE toes.
"""

from typing import Dict, Sequence, Tuple
import numpy as np
import torch

from core.bvh_io import BVHData, forward_kinematics
from core.motion_style import compute_rest_leg_length

# Mapping: 100STYLE joint name -> SFU source joint name.
# 100STYLE has 4 chest joints (Chest..Chest4) vs SFU's 2 (Spine, Spine1);
# Chest2..Chest4 map to Spine1 so Chest3/Chest4 get identity local rot and exact world orientation.
TARGET_TO_SFU_JOINT: Dict[str, str] = {
    "Hips": "Hips",
    "Chest": "Spine",
    "Chest2": "Spine1",
    "Chest3": "Spine1",
    "Chest4": "Spine1",
    "Neck": "Neck",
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


def is_sfu_skeleton(joint_names: Sequence[str]) -> bool:
    """Detects SFU Mocap 25-joint skeleton by canonical joint names."""
    name_set = set(joint_names)
    return {
        "Hips",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToeBase",
        "Spine1",
        "LeftForeArm",
        "L_Wrist_End",
    }.issubset(name_set)


def retarget_sfu_to_100style(
    src_bvh: BVHData,
    target_bvh: BVHData,
    scale_to_m: float = 0.01,
    target_fps: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retargets an SFU Mocap BVH clip onto the 100STYLE 23-joint skeleton at target_fps (30 fps).

    Returns:
      root_pos_m : (F, 3) float32 meters, Y-up (scaled to 100STYLE proportions & ground-aligned)
      local_rots : (F, 23, 3, 3) float32 parent-relative rotation matrices on 100STYLE skeleton
    """
    assert is_sfu_skeleton(src_bvh.joint_names), (
        f"Expected SFU 25-joint rig, got {len(src_bvh.joint_names)} joints."
    )

    step = max(1, int(round(1.0 / max(src_bvh.frame_time * target_fps, 1e-6))))
    src_root_raw = src_bvh.root_pos[::step].astype(np.float32)
    src_rots = src_bvh.local_rots[::step].astype(np.float32)
    src_offsets_raw = src_bvh.offsets.astype(np.float32)

    # Compute leg-length scale directly from raw source units -> 100STYLE meters.
    src_leg = compute_rest_leg_length(
        src_bvh.parents.tolist(), src_offsets_raw, src_bvh.joint_names, include_toe=False
    )
    tgt_leg = compute_rest_leg_length(
        target_bvh.parents.tolist(), target_bvh.offsets * scale_to_m, target_bvh.joint_names, include_toe=False
    )
    leg_scale = tgt_leg / src_leg
    tgt_root_m = (src_root_raw * leg_scale).astype(np.float32)

    with torch.no_grad():
        _, src_wr = forward_kinematics(
            torch.from_numpy(tgt_root_m),
            torch.from_numpy(src_rots),
            src_bvh.parents.tolist(),
            torch.from_numpy(src_offsets_raw * leg_scale),
        )
    src_wr_np = src_wr.numpy()  # (F, 25, 3, 3)
    num_frames = src_wr_np.shape[0]
    num_tgt = len(target_bvh.joint_names)

    src_name_to_idx = {name: i for i, name in enumerate(src_bvh.joint_names)}

    # 1. Direct world-rotation transfer (SFU and 100STYLE share Y-up +Z-facing +X-left T-pose).
    tgt_world_rots = np.zeros((num_frames, num_tgt, 3, 3), dtype=np.float32)
    for tgt_idx, tgt_name in enumerate(target_bvh.joint_names):
        src_idx = src_name_to_idx[TARGET_TO_SFU_JOINT[tgt_name]]
        tgt_world_rots[:, tgt_idx] = src_wr_np[:, src_idx]

    # 2. Recover parent-relative 100STYLE local rotations.
    tgt_local_rots = np.zeros_like(tgt_world_rots)
    for tgt_idx, parent_idx in enumerate(target_bvh.parents.tolist()):
        if parent_idx < 0:
            tgt_local_rots[:, tgt_idx] = tgt_world_rots[:, tgt_idx]
        else:
            tgt_local_rots[:, tgt_idx] = np.einsum(
                "fji,fjk->fik", tgt_world_rots[:, parent_idx], tgt_world_rots[:, tgt_idx]
            )

    # 3. Align clip ground plane so lowest toes sit at ~0.015m (matching 100STYLE).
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
