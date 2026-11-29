from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from core.bvh_io import forward_kinematics


def _axis_angle_to_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation formula mapping unit axis + angle to a 3x3 rotation matrix."""
    if abs(angle_rad) < 1e-8:
        return np.eye(3, dtype=np.float32)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return np.eye(3, dtype=np.float32)
    u = axis / norm
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    one_c = 1.0 - c
    return np.array(
        [
            [c + ux * ux * one_c, ux * uy * one_c - uz * s, ux * uz * one_c + uy * s],
            [uy * ux * one_c + uz * s, c + uy * uy * one_c, uy * uz * one_c - ux * s],
            [uz * ux * one_c - uy * s, uz * uy * one_c + ux * s, c + uz * uz * one_c],
        ],
        dtype=np.float32,
    )


def _rotation_between_vectors(vec_from: np.ndarray, vec_to: np.ndarray) -> np.ndarray:
    """Minimal 3x3 rotation matrix aligning vec_from onto vec_to."""
    n1 = float(np.linalg.norm(vec_from))
    n2 = float(np.linalg.norm(vec_to))
    if n1 < 1e-8 or n2 < 1e-8:
        return np.eye(3, dtype=np.float32)
    u1, u2 = vec_from / n1, vec_to / n2
    dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    if dot > 1.0 - 1e-7:
        return np.eye(3, dtype=np.float32)
    cross = np.cross(u1, u2)
    cross_norm = float(np.linalg.norm(cross))
    if cross_norm < 1e-7:
        # Vectors are opposite: pick any orthogonal axis.
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(u1[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        axis = np.cross(u1, ortho)
        return _axis_angle_to_matrix(axis, np.pi)
    angle = float(np.arctan2(cross_norm, dot))
    return _axis_angle_to_matrix(cross / cross_norm, angle)


def find_biped_leg_chains(
    joint_names: List[str], parents: List[int]
) -> Dict[str, Tuple[int, int, int]]:
    """Finds {side: (hip_idx, knee_idx, ankle_idx)} by tracing parents up from each ankle/foot."""
    chains: Dict[str, Tuple[int, int, int]] = {}
    for side in ("left", "right"):
        ankle_idx: Optional[int] = None
        for idx, name in enumerate(joint_names):
            low = name.lower()
            if side in low and ("ankle" in low or "foot" in low) and "toe" not in low:
                ankle_idx = idx
                break
        if ankle_idx is None:
            continue
        knee_idx = parents[ankle_idx]
        hip_idx = parents[knee_idx] if knee_idx >= 0 else -1
        if hip_idx >= 0 and knee_idx >= 0:
            chains[side] = (hip_idx, knee_idx, ankle_idx)
    return chains


def _clean_binary_contacts(flags: np.ndarray, min_gap: int = 2, min_run: int = 2) -> np.ndarray:
    """Fills brief 1-2 frame dropouts and removes 1-frame contact spikes."""
    cleaned = flags.astype(bool).copy()
    num_frames = len(cleaned)
    # Fill tiny gaps inside a stance phase.
    i = 0
    while i < num_frames:
        if not cleaned[i]:
            j = i
            while j < num_frames and not cleaned[j]:
                j += 1
            if i > 0 and j < num_frames and (j - i) <= min_gap:
                cleaned[i:j] = True
            i = j
        else:
            i += 1
    # Remove isolated flicker frames.
    i = 0
    while i < num_frames:
        if cleaned[i]:
            j = i
            while j < num_frames and cleaned[j]:
                j += 1
            if (j - i) < min_run:
                cleaned[i:j] = False
            i = j
        else:
            i += 1
    return cleaned


def _extract_intervals(flags: np.ndarray) -> List[Tuple[int, int]]:
    """Returns inclusive (start_frame, end_frame) intervals where flags is True."""
    intervals: List[Tuple[int, int]] = []
    num_frames = len(flags)
    i = 0
    while i < num_frames:
        if flags[i]:
            j = i
            while j < num_frames and flags[j]:
                j += 1
            intervals.append((i, j - 1))
            i = j
        else:
            i += 1
    return intervals


def _solve_two_bone_ik_frame(
    hip_pos: np.ndarray,
    knee_pos: np.ndarray,
    ankle_pos: np.ndarray,
    target_ankle_pos: np.ndarray,
    parent_world_rot: np.ndarray,
    hip_world_rot: np.ndarray,
    knee_world_rot: np.ndarray,
    ankle_world_rot: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic 2-bone IK returning updated (local_hip, local_knee, local_ankle) rotation matrices."""
    thigh_vec = knee_pos - hip_pos
    shin_vec = ankle_pos - knee_pos
    len_thigh = float(np.linalg.norm(thigh_vec))
    len_shin = float(np.linalg.norm(shin_vec))
    if len_thigh < 1e-6 or len_shin < 1e-6:
        return (
            parent_world_rot.T @ hip_world_rot,
            hip_world_rot.T @ knee_world_rot,
            knee_world_rot.T @ ankle_world_rot,
        )

    target_vec = target_ankle_pos - hip_pos
    target_dist_raw = float(np.linalg.norm(target_vec))
    # Clamp reach slightly inside full extension to prevent knee popping.
    min_reach = abs(len_thigh - len_shin) + 1e-3
    max_reach = (len_thigh + len_shin) * 0.998
    target_dist = float(np.clip(target_dist_raw, min_reach, max_reach))
    target_dir = target_vec / max(target_dist_raw, 1e-8)
    clamped_target_vec = target_dir * target_dist

    # Law of Cosines for exterior knee bend angle (0 = straight leg, pi/2 = 90 deg bend).
    cur_leg_dist = float(np.linalg.norm(ankle_pos - hip_pos))
    cos_cur = np.clip((cur_leg_dist**2 - len_thigh**2 - len_shin**2) / (2.0 * len_thigh * len_shin), -1.0, 1.0)
    cos_des = np.clip((target_dist**2 - len_thigh**2 - len_shin**2) / (2.0 * len_thigh * len_shin), -1.0, 1.0)
    theta_cur = float(np.arccos(cos_cur))
    theta_des = float(np.arccos(cos_des))

    # Preserve original knee bend plane; fallback to lateral +X axis if leg is nearly straight.
    bend_axis = np.cross(thigh_vec, shin_vec)
    if float(np.linalg.norm(bend_axis)) < 1e-5:
        bend_axis = knee_world_rot[:, 0]
    rot_knee_delta = _axis_angle_to_matrix(bend_axis, theta_des - theta_cur)
    new_shin_vec = rot_knee_delta @ shin_vec
    new_leg_vec = thigh_vec + new_shin_vec

    # Swing the hip so the bent leg lands directly on the locked ankle target.
    rot_hip_delta = _rotation_between_vectors(new_leg_vec, clamped_target_vec)
    new_hip_world_rot = rot_hip_delta @ hip_world_rot
    new_knee_world_rot = rot_hip_delta @ rot_knee_delta @ knee_world_rot

    new_local_hip = parent_world_rot.T @ new_hip_world_rot
    new_local_knee = new_hip_world_rot.T @ new_knee_world_rot
    # Preserve world-space foot orientation so the sole stays flat on the ground.
    new_local_ankle = new_knee_world_rot.T @ ankle_world_rot
    return new_local_hip, new_local_knee, new_local_ankle


def apply_foot_lock_ik(
    root_pos_m: np.ndarray,                 # (F, 3) meters
    local_rots: np.ndarray,                 # (F, J, 3, 3) rotation matrices
    pred_contacts: Optional[np.ndarray],    # (F, C) probabilities in [0, 1] or None
    joint_names: List[str],
    parents: List[int],
    offsets_m: np.ndarray,                  # (J, 3) meters
    foot_indices: List[int],
    locked_frames: Sequence[int] = (0, -1),
    blend_frames: int = 4,
    fps: float = 30.0,
) -> np.ndarray:
    """Locks planted feet in world space via analytic 2-bone leg IK with smooth ease-in/out."""
    num_frames = local_rots.shape[0]
    chains = find_biped_leg_chains(joint_names, parents)
    if not chains or num_frames < 4:
        return local_rots

    # Normalize negative locked frame indices (e.g., -1 -> num_frames - 1).
    locked_set = {(f if f >= 0 else num_frames + f) for f in locked_frames}

    with torch.no_grad():
        world_pos_t, world_rot_t = forward_kinematics(
            torch.from_numpy(root_pos_m.astype(np.float32)),
            torch.from_numpy(local_rots.astype(np.float32)),
            parents,
            torch.from_numpy(offsets_m.astype(np.float32)),
        )
    world_pos = world_pos_t.numpy()
    world_rot = world_rot_t.numpy()
    fixed_local_rots = local_rots.copy()

    for side, (hip_idx, knee_idx, ankle_idx) in chains.items():
        ankle_pos = world_pos[:, ankle_idx, :]  # (F, 3)
        floor_y = float(np.percentile(ankle_pos[:, 1], 5.0))

        # Horizontal ankle speed for kinematic contact verification.
        ankle_speed_xz = np.zeros(num_frames, dtype=np.float32)
        ankle_speed_xz[1:] = np.linalg.norm(ankle_pos[1:, [0, 2]] - ankle_pos[:-1, [0, 2]], axis=-1) * fps
        ankle_speed_xz[0] = ankle_speed_xz[1]
        near_floor = (ankle_pos[:, 1] - floor_y) < 0.08

        # Match predicted contact channels belonging to this leg (ankle/foot/toe).
        side_contact_cols = [
            col_idx for col_idx, j_idx in enumerate(foot_indices) if side in joint_names[j_idx].lower()
        ]
        if pred_contacts is not None and side_contact_cols:
            contact_prob = pred_contacts[:, side_contact_cols].max(axis=-1)
            raw_planted = ((contact_prob > 0.5) & near_floor) | ((ankle_speed_xz < 0.22) & near_floor)
        else:
            raw_planted = (ankle_speed_xz < 0.25) & near_floor

        planted = _clean_binary_contacts(raw_planted, min_gap=2, min_run=2)
        intervals = _extract_intervals(planted)
        if not intervals:
            continue

        # Build per-frame target offsets and cosine blend weights so transitions stay pop-free.
        target_pos = ankle_pos.copy()
        blend_weight = np.zeros(num_frames, dtype=np.float32)

        for start_f, end_f in intervals:
            # If stance touches a locked boundary keyframe, anchor to its exact position.
            if start_f in locked_set:
                anchor_xz = ankle_pos[start_f, [0, 2]].copy()
                anchor_y = float(ankle_pos[start_f, 1])
            elif end_f in locked_set:
                anchor_xz = ankle_pos[end_f, [0, 2]].copy()
                anchor_y = float(ankle_pos[end_f, 1])
            else:
                anchor_xz = np.median(ankle_pos[start_f : end_f + 1, [0, 2]], axis=0)
                anchor_y = float(min(np.median(ankle_pos[start_f : end_f + 1, 1]), floor_y + 0.02))

            anchor = np.array([anchor_xz[0], anchor_y, anchor_xz[1]], dtype=np.float32)
            target_pos[start_f : end_f + 1] = anchor
            blend_weight[start_f : end_f + 1] = 1.0

            # Smoothly ease IK target in before touchdown and out after liftoff.
            for offset in range(1, blend_frames + 1):
                alpha = 0.5 * (1.0 + np.cos(np.pi * offset / (blend_frames + 1)))
                pre_f = start_f - offset
                if pre_f >= 0 and blend_weight[pre_f] < alpha:
                    target_pos[pre_f] = ankle_pos[pre_f] + alpha * (anchor - ankle_pos[pre_f])
                    blend_weight[pre_f] = max(blend_weight[pre_f], float(alpha))
                post_f = end_f + offset
                if post_f < num_frames and blend_weight[post_f] < alpha:
                    target_pos[post_f] = ankle_pos[post_f] + alpha * (anchor - ankle_pos[post_f])
                    blend_weight[post_f] = max(blend_weight[post_f], float(alpha))

        # Never modify locked keyframes (Pose A / Pose B stay 100% exact).
        for locked_f in locked_set:
            if 0 <= locked_f < num_frames:
                blend_weight[locked_f] = 0.0

        hip_parent = parents[hip_idx]
        for f in range(num_frames):
            if blend_weight[f] <= 1e-4:
                continue
            parent_rot = world_rot[f, hip_parent] if hip_parent >= 0 else np.eye(3, dtype=np.float32)
            new_hip_l, new_knee_l, new_ankle_l = _solve_two_bone_ik_frame(
                world_pos[f, hip_idx],
                world_pos[f, knee_idx],
                world_pos[f, ankle_idx],
                target_pos[f],
                parent_rot,
                world_rot[f, hip_idx],
                world_rot[f, knee_idx],
                world_rot[f, ankle_idx],
            )
            fixed_local_rots[f, hip_idx] = new_hip_l
            fixed_local_rots[f, knee_idx] = new_knee_l
            fixed_local_rots[f, ankle_idx] = new_ankle_l

    return fixed_local_rots
