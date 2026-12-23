"""Exact world-frame skeleton retargeter from Ubisoft LAFAN1 (22 joints, 30 fps, +X-along-bone)
to the 100STYLE BVH skeleton (23 joints, 30 fps, Y-up +Z-facing T-pose).

How it works:
  1. Computes LAFAN1 world rotations R_src_world (F, 22, 3, 3) via forward kinematics.
  2. Applies exact per-bone constant basis alignment Q[j] mapping LAFAN1's +X-along-bone
     local axes into 100STYLE's T-pose world axes so R_tgt_world = R_src_world @ Q[j].
  3. Recovers 100STYLE parent-relative local rotations via R_parent^T @ R_child
     (splitting LAFAN1 Spine2 smoothly across 100STYLE Chest3/Chest4).
  4. Scales root trajectory by leg-length ratio and aligns floor height to 100STYLE ankles
     so foot contacts match 100STYLE cleanly with zero floating/sinking.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from core.bvh_io import BVHData, forward_kinematics
from core.motion_style import compute_rest_leg_length

# Locomotion-focused LAFAN1 action prefixes (walks, runs, sprints, crouches/obstacles, jumps, aiming, transitions).
LAFAN_LOCOMOTION_PREFIXES: Tuple[str, ...] = (
    "walk",
    "run",
    "sprint",
    "obstacles",
    "jumps",
    "aiming",
    "multipleactions",
    "push",
)

# Mapping: 100STYLE joint name -> LAFAN1 source joint name.
# 100STYLE has 4 chest joints (Chest..Chest4) vs LAFAN1's 3 (Spine..Spine2);
# Chest3 and Chest4 both map to Spine2 (so Chest4 gets identity local rot, keeping exact world orientation).
TARGET_TO_LAFAN_JOINT: Dict[str, str] = {
    "Hips": "Hips",
    "Chest": "Spine",
    "Chest2": "Spine1",
    "Chest3": "Spine2",
    "Chest4": "Spine2",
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
    "RightToe": "RightToe",
    "LeftHip": "LeftUpLeg",
    "LeftKnee": "LeftLeg",
    "LeftAnkle": "LeftFoot",
    "LeftToe": "LeftToe",
}


def is_lafan_skeleton(joint_names: Sequence[str]) -> bool:
    """Detects Ubisoft LAFAN1 22-joint skeleton by canonical joint names."""
    name_set = set(joint_names)
    return len(joint_names) == 22 and {"Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "Spine2", "LeftForeArm"}.issubset(name_set)


def is_lafan_locomotion_file(bvh_path: Path) -> bool:
    """Returns True if a LAFAN1 filename belongs to upright/crouched locomotion (excludes floor falls)."""
    stem_low = bvh_path.stem.lower()
    if stem_low.startswith("pushandfall"):
        return False
    return any(stem_low.startswith(prefix) for prefix in LAFAN_LOCOMOTION_PREFIXES)


def _build_lafan_basis_offsets(target_bvh: BVHData) -> Dict[str, np.ndarray]:
    """Returns constant 3x3 basis matrices Q[target_joint] mapping LAFAN1 local axes -> 100STYLE T-pose axes.

    Each R_src_tpose has columns [LAFAN_X_in_100style_Tpose, LAFAN_Y_in_100style_Tpose, LAFAN_Z_in_100style_Tpose],
    and Q = R_src_tpose.T so that in T-pose, R_src_world @ Q == I.
    """
    # Exact ankle-to-toe unit vector on the 100STYLE rest skeleton (~[0, -0.452, +0.892]).
    toe_idx = target_bvh.joint_names.index("LeftToe")
    toe_off = target_bvh.offsets[toe_idx].astype(np.float64)
    toe_off[0] = 0.0
    u_foot = toe_off / max(float(np.linalg.norm(toe_off)), 1e-6)
    z_foot = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    y_foot = np.cross(z_foot, u_foot)
    y_foot /= max(float(np.linalg.norm(y_foot)), 1e-6)
    r_foot_tpose = np.column_stack([u_foot, y_foot, z_foot]).astype(np.float32)

    # Exact orthogonal T-pose basis matrices (all det == +1):
    # Spine/Hips/Head: +X = +Y (up), +Y = +Z (fwd), +Z = +X (left)
    r_spine_tpose = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    # Legs (Hip/Knee): +X = -Y (down), +Y = +Z (fwd), +Z = -X (right)
    r_leg_tpose = np.array(
        [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    # Toes: +X = +Z (fwd), +Y = +Y (up), +Z = -X (right)
    r_toe_tpose = np.array(
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32
    )
    # Left arm: +X = +X (left), +Y = -Z (back), +Z = +Y (up)
    r_larm_tpose = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32
    )
    # Right arm: +X = -X (right), +Y = -Z (back), +Z = -Y (down)
    r_rarm_tpose = np.array(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float32
    )

    q_map: Dict[str, np.ndarray] = {}
    for name in target_bvh.joint_names:
        if name in ("Hips", "Chest", "Chest2", "Chest3", "Chest4", "Neck", "Head"):
            q_map[name] = r_spine_tpose.T
        elif name in ("LeftHip", "LeftKnee", "RightHip", "RightKnee"):
            q_map[name] = r_leg_tpose.T
        elif name in ("LeftAnkle", "RightAnkle"):
            q_map[name] = r_foot_tpose.T
        elif name in ("LeftToe", "RightToe"):
            q_map[name] = r_toe_tpose.T
        elif name in ("LeftCollar", "LeftShoulder", "LeftElbow", "LeftWrist"):
            q_map[name] = r_larm_tpose.T
        elif name in ("RightCollar", "RightShoulder", "RightElbow", "RightWrist"):
            q_map[name] = r_rarm_tpose.T
        else:
            q_map[name] = np.eye(3, dtype=np.float32)
    return q_map


def _trim_tpose_margins(
    world_pos_m: np.ndarray,
    joint_names: Sequence[str],
    max_trim_frames: int = 120,
) -> Tuple[int, int]:
    """Trims leading/trailing static T-pose calibration frames (arms raised horizontal & standing still)."""
    num_frames = world_pos_m.shape[0]
    if num_frames < 180:
        return 0, num_frames

    l_sh = joint_names.index("LeftShoulder")
    l_wr = joint_names.index("LeftWrist")
    r_sh = joint_names.index("RightShoulder")
    r_wr = joint_names.index("RightWrist")

    # T-pose signature: upright standing posture, wrists near shoulder height, and stationary root.
    upright = (
        (world_pos_m[:, 0, 1] > 0.65)
        & (world_pos_m[:, l_sh, 1] > 1.0)
        & (world_pos_m[:, r_sh, 1] > 1.0)
    )
    l_arm_flat = np.abs(world_pos_m[:, l_wr, 1] - world_pos_m[:, l_sh, 1]) < 0.18
    r_arm_flat = np.abs(world_pos_m[:, r_wr, 1] - world_pos_m[:, r_sh, 1]) < 0.18
    root_vel = np.zeros(num_frames, dtype=np.float32)
    root_vel[1:] = np.linalg.norm(world_pos_m[1:, 0] - world_pos_m[:-1, 0], axis=-1) * 30.0
    is_tpose = upright & l_arm_flat & r_arm_flat & (root_vel < 0.15)

    start = 0
    while start < min(max_trim_frames, num_frames - 120) and is_tpose[start]:
        start += 1
    # Skip 10 extra transition frames after T-pose drops.
    if start > 0:
        start = min(start + 10, num_frames - 120)

    end = num_frames
    while end > max(start + 120, num_frames - max_trim_frames) and is_tpose[end - 1]:
        end -= 1
    if end < num_frames:
        end = max(end - 10, start + 120)
    return start, end


def retarget_lafan_to_100style(
    src_bvh: BVHData,
    target_bvh: BVHData,
    scale_to_m: float = 0.01,
    trim_tpose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retargets a LAFAN1 BVH clip onto the 100STYLE 23-joint skeleton at native 30 fps.

    Returns:
      root_pos_m : (F, 3) float32 meters, Y-up (scaled to 100STYLE proportions & ground-aligned)
      local_rots : (F, 23, 3, 3) float32 parent-relative rotation matrices on 100STYLE skeleton
    """
    assert is_lafan_skeleton(src_bvh.joint_names), f"Expected LAFAN1 22-joint rig, got {len(src_bvh.joint_names)} joints."

    src_root_m = (src_bvh.root_pos * scale_to_m).astype(np.float32)
    src_rots = src_bvh.local_rots.astype(np.float32)
    src_offsets_m = torch.from_numpy((src_bvh.offsets * scale_to_m).astype(np.float32))

    with torch.no_grad():
        src_wp, src_wr = forward_kinematics(
            torch.from_numpy(src_root_m),
            torch.from_numpy(src_rots),
            src_bvh.parents.tolist(),
            src_offsets_m,
        )
    src_wr_np = src_wr.numpy()  # (F, 22, 3, 3)
    num_frames = src_wr_np.shape[0]
    num_tgt = len(target_bvh.joint_names)

    src_name_to_idx = {name: i for i, name in enumerate(src_bvh.joint_names)}
    q_map = _build_lafan_basis_offsets(target_bvh)

    # 1. Map LAFAN1 world rotations -> 100STYLE world rotations via exact T-pose basis alignment.
    tgt_world_rots = np.zeros((num_frames, num_tgt, 3, 3), dtype=np.float32)
    for tgt_idx, tgt_name in enumerate(target_bvh.joint_names):
        src_idx = src_name_to_idx[TARGET_TO_LAFAN_JOINT[tgt_name]]
        tgt_world_rots[:, tgt_idx] = src_wr_np[:, src_idx] @ q_map[tgt_name]

    # 2. Recover parent-relative 100STYLE local rotations.
    tgt_local_rots = np.zeros_like(tgt_world_rots)
    for tgt_idx, parent_idx in enumerate(target_bvh.parents.tolist()):
        if parent_idx < 0:
            tgt_local_rots[:, tgt_idx] = tgt_world_rots[:, tgt_idx]
        else:
            tgt_local_rots[:, tgt_idx] = np.einsum(
                "fji,fjk->fik", tgt_world_rots[:, parent_idx], tgt_world_rots[:, tgt_idx]
            )

    # 3. Scale root trajectory by leg-length ratio and align ground floor cleanly to 100STYLE feet.
    src_leg = compute_rest_leg_length(src_bvh.parents.tolist(), src_bvh.offsets * scale_to_m, src_bvh.joint_names, include_toe=False)
    tgt_leg = compute_rest_leg_length(target_bvh.parents.tolist(), target_bvh.offsets * scale_to_m, target_bvh.joint_names, include_toe=False)
    leg_scale = tgt_leg / src_leg
    tgt_root_m = (src_root_m * leg_scale).astype(np.float32)

    # Run 100STYLE FK to check floor height of ankles/toes and shift Y so lowest foot touches y ~ 0.01m.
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
        # In 100STYLE, toes sit ~0.015m above floor (end-site is 1.29cm below toe joint).
        floor_y = float(np.percentile(tgt_wp_np[:, toe_indices, 1], 1.5))
        tgt_root_m[:, 1] -= (floor_y - 0.015)
        tgt_wp_np[:, :, 1] -= (floor_y - 0.015)

    if trim_tpose:
        s_idx, e_idx = _trim_tpose_margins(tgt_wp_np, target_bvh.joint_names)
        tgt_root_m = tgt_root_m[s_idx:e_idx]
        tgt_local_rots = tgt_local_rots[s_idx:e_idx]

    return tgt_root_m.astype(np.float32), tgt_local_rots.astype(np.float32)
