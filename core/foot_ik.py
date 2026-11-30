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
    """Minimal 3x3 rotation matrix aligning vec_from onto vec_to (float64-safe against 180-deg flips)."""
    v1 = np.asarray(vec_from, dtype=np.float64)
    v2 = np.asarray(vec_to, dtype=np.float64)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return np.eye(3, dtype=np.float32)
    u1, u2 = v1 / n1, v2 / n2
    dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    if dot > 1.0 - 1e-6:
        return np.eye(3, dtype=np.float32)
    cross = np.cross(u1, u2)
    cross_norm = float(np.linalg.norm(cross))
    if cross_norm < 1e-6:
        # Collinear: return identity if same direction, or 180-deg flip only if truly opposite.
        if dot > 0.0:
            return np.eye(3, dtype=np.float32)
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(u1[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(u1, ortho)
        return _axis_angle_to_matrix(axis.astype(np.float32), float(np.pi))
    angle = float(np.arctan2(cross_norm, dot))
    return _axis_angle_to_matrix((cross / cross_norm).astype(np.float32), angle)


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
    cur_leg_dist = float(np.linalg.norm(ankle_pos - hip_pos))
    # Clamp reach slightly inside full extension to prevent knee popping without buckling straight stances.
    min_reach = abs(len_thigh - len_shin) + 1e-3
    max_reach = max((len_thigh + len_shin) * 0.992, min(cur_leg_dist, (len_thigh + len_shin) * 0.998))
    target_dist = float(np.clip(target_dist_raw, min_reach, max_reach))
    target_dir = target_vec / max(target_dist_raw, 1e-8)
    clamped_target_vec = target_dir * target_dist

    # Law of Cosines for desired exterior knee bend angle (always >= 0 anatomical flexion).
    cos_des = np.clip((target_dist**2 - len_thigh**2 - len_shin**2) / (2.0 * len_thigh * len_shin), -1.0, 1.0)
    theta_des = float(np.arccos(cos_des))

    # Build an anatomical knee hinge axis (+X in 100STYLE) so IK can never invert the knee backward.
    thigh_dir = thigh_vec / len_thigh
    shin_dir = shin_vec / len_shin
    ref_hinge = knee_world_rot[:, 0] - float(np.dot(knee_world_rot[:, 0], thigh_dir)) * thigh_dir
    if float(np.linalg.norm(ref_hinge)) < 1e-5:
        ref_hinge = hip_world_rot[:, 0] - float(np.dot(hip_world_rot[:, 0], thigh_dir)) * thigh_dir
    ref_hinge = ref_hinge / max(float(np.linalg.norm(ref_hinge)), 1e-8)

    cross_ts = np.cross(thigh_dir, shin_dir)
    cross_norm = float(np.linalg.norm(cross_ts))
    if cross_norm > 0.08 and float(np.dot(cross_ts / cross_norm, ref_hinge)) > 0.5:
        bend_axis = cross_ts / cross_norm
    else:
        bend_axis = ref_hinge

    # Place the bent shin strictly in the anatomical forward-knee plane, then swing the hip onto target.
    bend_back_dir = np.cross(bend_axis, thigh_dir)
    bend_back_dir = bend_back_dir / max(float(np.linalg.norm(bend_back_dir)), 1e-8)
    new_shin_vec = (float(np.cos(theta_des)) * thigh_dir + float(np.sin(theta_des)) * bend_back_dir) * len_shin
    rot_knee_delta = _rotation_between_vectors(shin_vec, new_shin_vec)
    new_leg_vec = thigh_vec + new_shin_vec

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
        near_floor = (ankle_pos[:, 1] - floor_y) < 0.065

        # Match predicted contact channels belonging to this leg (ankle/foot/toe).
        side_contact_cols = [
            col_idx for col_idx, j_idx in enumerate(foot_indices) if side in joint_names[j_idx].lower()
        ]
        if pred_contacts is not None and side_contact_cols:
            contact_prob = pred_contacts[:, side_contact_cols].max(axis=-1)
            # Gate contact probability by horizontal speed so low stepping feet are never glued down.
            raw_planted = near_floor & (
                ((contact_prob > 0.55) & (ankle_speed_xz < 0.45)) | (ankle_speed_xz < 0.18)
            )
        else:
            raw_planted = (ankle_speed_xz < 0.20) & near_floor

        planted = _clean_binary_contacts(raw_planted, min_gap=2, min_run=2)
        intervals = _extract_intervals(planted)
        if not intervals:
            continue

        # Build per-frame target offsets and cosine blend weights so transitions stay pop-free.
        target_pos = ankle_pos.copy()
        blend_weight = np.zeros(num_frames, dtype=np.float32)
        len_thigh = float(np.linalg.norm(world_pos[0, knee_idx] - world_pos[0, hip_idx]))
        len_shin = float(np.linalg.norm(world_pos[0, ankle_idx] - world_pos[0, knee_idx]))
        safe_leg_reach = (len_thigh + len_shin) * 0.990

        for start_f, end_f in intervals:
            med_xz = np.median(ankle_pos[start_f : end_f + 1, [0, 2]], axis=0)
            med_y = float(min(np.median(ankle_pos[start_f : end_f + 1, 1]), floor_y + 0.02))
            # Only anchor directly to a locked boundary if it lies near this stance (never yank across steps).
            if start_f in locked_set and float(np.linalg.norm(ankle_pos[start_f, [0, 2]] - med_xz)) < 0.15:
                anchor_xz = ankle_pos[start_f, [0, 2]].copy()
                anchor_y = float(ankle_pos[start_f, 1])
            elif end_f in locked_set and float(np.linalg.norm(ankle_pos[end_f, [0, 2]] - med_xz)) < 0.15:
                anchor_xz = ankle_pos[end_f, [0, 2]].copy()
                anchor_y = float(ankle_pos[end_f, 1])
            else:
                anchor_xz = med_xz
                anchor_y = med_y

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
        max_pull_m = 0.14
        for f in range(num_frames):
            if blend_weight[f] <= 1e-4:
                continue
            # Cap pull displacement and attenuate out-of-reach targets so IK never over-stretches the leg.
            pull_vec = target_pos[f] - ankle_pos[f]
            pull_dist = float(np.linalg.norm(pull_vec))
            if pull_dist > max_pull_m:
                pull_vec = pull_vec * (max_pull_m / pull_dist)
            safe_target = ankle_pos[f] + pull_vec
            cur_reach = float(np.linalg.norm(ankle_pos[f] - world_pos[f, hip_idx]))
            tgt_reach = float(np.linalg.norm(safe_target - world_pos[f, hip_idx]))
            if tgt_reach > max(safe_leg_reach, cur_reach) and tgt_reach > cur_reach + 1e-5:
                reach_scale = max(0.0, (max(safe_leg_reach, cur_reach) - cur_reach) / (tgt_reach - cur_reach))
                safe_target = ankle_pos[f] + reach_scale * (safe_target - ankle_pos[f])

            parent_rot = world_rot[f, hip_parent] if hip_parent >= 0 else np.eye(3, dtype=np.float32)
            new_hip_l, new_knee_l, new_ankle_l = _solve_two_bone_ik_frame(
                world_pos[f, hip_idx],
                world_pos[f, knee_idx],
                world_pos[f, ankle_idx],
                safe_target,
                parent_rot,
                world_rot[f, hip_idx],
                world_rot[f, knee_idx],
                world_rot[f, ankle_idx],
            )
            fixed_local_rots[f, hip_idx] = new_hip_l
            fixed_local_rots[f, knee_idx] = new_knee_l
            fixed_local_rots[f, ankle_idx] = new_ankle_l

    return fixed_local_rots
