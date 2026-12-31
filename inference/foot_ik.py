"""Pure-NumPy 3-pass analytic 2-bone Foot-Lock IK (zero PyTorch / SciPy imports)."""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from inference.math_utils import forward_kinematics_np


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
    total_len = len_thigh + len_shin
    min_reach = abs(len_thigh - len_shin) + 1e-3
    # C1-continuous soft-IK reach curve prevents hard knee-pop wall near full leg extension.
    soft_reach = total_len * 0.960
    max_reach = max(total_len * 0.996, min(cur_leg_dist, total_len * 0.9985))
    if target_dist_raw <= soft_reach:
        target_dist = max(min_reach, target_dist_raw)
    else:
        span = max(max_reach - soft_reach, 1e-5)
        target_dist = soft_reach + span * (1.0 - float(np.exp(-(target_dist_raw - soft_reach) / span)))
    target_dir = target_vec / max(target_dist_raw, 1e-8)
    clamped_target_vec = target_dir * target_dist

    cos_des = np.clip((target_dist**2 - len_thigh**2 - len_shin**2) / (2.0 * len_thigh * len_shin), -1.0, 1.0)
    theta_des = float(np.arccos(cos_des))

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
    new_local_ankle = new_knee_world_rot.T @ ankle_world_rot
    return new_local_hip, new_local_knee, new_local_ankle


def _find_toe_child(ankle_idx: int, joint_names: List[str], parents: List[int]) -> Optional[int]:
    """Finds the direct toe/ball child of an ankle joint if present."""
    for idx, parent in enumerate(parents):
        if parent == ankle_idx and any(k in joint_names[idx].lower() for k in ("toe", "ball")):
            return idx
    for idx, parent in enumerate(parents):
        if parent == ankle_idx:
            return idx
    return None


def _smooth_pelvis_drops(raw_drops: np.ndarray, locked_set: set, radius: int = 4) -> np.ndarray:
    """Spreads needed pelvis-Y drops smoothly with a raised-cosine envelope while keeping locked frames exact."""
    num_frames = len(raw_drops)
    smooth = raw_drops.copy()
    for f in range(num_frames):
        d = float(raw_drops[f])
        if d <= 1e-5:
            continue
        for offset in range(1, radius + 1):
            alpha = 0.5 * (1.0 + np.cos(np.pi * offset / (radius + 1)))
            val = d * float(alpha)
            if f - offset >= 0 and smooth[f - offset] < val:
                smooth[f - offset] = val
            if f + offset < num_frames and smooth[f + offset] < val:
                smooth[f + offset] = val

    for lf in locked_set:
        if 0 <= lf < num_frames:
            smooth[lf] = 0.0
            for offset in range(1, 3):
                scale = float(offset) / 3.0
                if lf - offset >= 0:
                    smooth[lf - offset] *= scale
                if lf + offset < num_frames:
                    smooth[lf + offset] *= scale
    return smooth


def _smooth_delta_curve(delta: np.ndarray, locked_set: set, passes: int = 2) -> np.ndarray:
    """Light 3-tap temporal low-pass on IK correction offsets while keeping hard-locked frames exact."""
    out = delta.astype(np.float32).copy()
    num_frames = len(out)
    if num_frames < 3:
        return out
    for _ in range(passes):
        nxt = out.copy()
        nxt[1:-1] = 0.18 * out[:-2] + 0.64 * out[1:-1] + 0.18 * out[2:]
        for lf in locked_set:
            if 0 <= lf < num_frames:
                nxt[lf] = 0.0
        out = nxt
    return out


def _normalize_foot_ik_weights(
    foot_ik_weights: Optional[Sequence[float]], num_frames: int
) -> Optional[np.ndarray]:
    """Normalizes an optional per-frame Foot-Lock IK weight curve onto (num_frames,) in [0, 1]."""
    if foot_ik_weights is None or num_frames <= 0:
        return None
    arr = np.asarray(foot_ik_weights, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    arr = np.clip(arr, 0.0, 1.0)
    if arr.size == 1:
        return np.full(num_frames, float(arr[0]), dtype=np.float32)
    if arr.size != num_frames:
        xs = np.linspace(0.0, float(arr.size - 1), num_frames, dtype=np.float32)
        arr = np.interp(xs, np.arange(arr.size, dtype=np.float32), arr).astype(np.float32)
    return arr


def _plan_leg_lock(
    side: str,
    hip_idx: int,
    knee_idx: int,
    ankle_idx: int,
    world_pos: np.ndarray,
    world_rot: np.ndarray,
    pred_contacts: Optional[np.ndarray],
    joint_names: List[str],
    parents: List[int],
    foot_indices: List[int],
    locked_set: set,
    blend_frames: int,
    fps: float,
    max_pull_m: float,
    max_pelvis_drop_m: float,
    char_scale: float = 1.0,
    foot_ik_weights: Optional[np.ndarray] = None,
) -> Optional[Tuple[dict, np.ndarray]]:
    """Pass 1 (per leg): detects stances, plans continuous foot-roll ankle targets, and measures pelvis-drop need."""
    s = max(0.15, float(char_scale))
    num_frames = world_pos.shape[0]
    # Only lock feet when pelvis is upright and off the floor (skips lying, rolling, and inverted acrobatics).
    is_upright = (world_pos[:, 0, 1] >= (0.45 * s)) & (world_rot[:, 0, 1, 1] >= 0.45)
    if not np.any(is_upright):
        return None

    toe_idx = _find_toe_child(ankle_idx, joint_names, parents)
    ankle_pos = world_pos[:, ankle_idx, :]
    ankle_floor_y = max(0.02 * s, float(np.percentile(ankle_pos[is_upright, 1], 5.0)))

    ankle_speed_xz = np.zeros(num_frames, dtype=np.float32)
    ankle_speed_xz[1:] = np.linalg.norm(ankle_pos[1:, [0, 2]] - ankle_pos[:-1, [0, 2]], axis=-1) * fps
    ankle_speed_xz[0] = ankle_speed_xz[1]
    ankle_near_floor = (ankle_pos[:, 1] - ankle_floor_y) < (0.065 * s)

    if toe_idx is not None:
        toe_pos = world_pos[:, toe_idx, :]
        toe_floor_y = max(0.0, float(np.percentile(toe_pos[is_upright, 1], 5.0)))
        toe_speed_xz = np.zeros(num_frames, dtype=np.float32)
        toe_speed_xz[1:] = np.linalg.norm(toe_pos[1:, [0, 2]] - toe_pos[:-1, [0, 2]], axis=-1) * fps
        toe_speed_xz[0] = toe_speed_xz[1]
        near_floor = ankle_near_floor | ((toe_pos[:, 1] - toe_floor_y) < (0.045 * s))
        min_speed_xz = np.minimum(ankle_speed_xz, toe_speed_xz)
    else:
        toe_pos = None
        toe_floor_y = ankle_floor_y
        near_floor = ankle_near_floor
        min_speed_xz = ankle_speed_xz

    side_contact_cols = [c for c, j in enumerate(foot_indices) if side in joint_names[j].lower()]
    if pred_contacts is not None and side_contact_cols:
        contact_prob = pred_contacts[:, side_contact_cols].max(axis=-1)
        raw_planted = is_upright & near_floor & (
            ((contact_prob > 0.70) & (min_speed_xz < (1.10 * s)))
            | ((contact_prob > 0.45) & (min_speed_xz < (0.65 * s)))
            | (min_speed_xz < (0.25 * s))
        )
    else:
        raw_planted = is_upright & near_floor & (min_speed_xz < (0.25 * s))

    if foot_ik_weights is not None:
        raw_planted = raw_planted & (foot_ik_weights > 0.05)

    intervals = _extract_intervals(_clean_binary_contacts(raw_planted, min_gap=2, min_run=2))
    if not intervals:
        return None

    delta_pos = np.zeros_like(ankle_pos, dtype=np.float32)
    blend_weight = np.zeros(num_frames, dtype=np.float32)
    len_thigh = float(np.linalg.norm(world_pos[0, knee_idx] - world_pos[0, hip_idx]))
    len_shin = float(np.linalg.norm(world_pos[0, ankle_idx] - world_pos[0, knee_idx]))
    safe_leg_reach = (len_thigh + len_shin) * 0.970

    for start_f, end_f in intervals:
        interval_frames = np.arange(start_f, end_f + 1)
        flat_frames = interval_frames[ankle_near_floor[start_f : end_f + 1]]
        if len(flat_frames) == 0:
            flat_frames = interval_frames

        med_xz = np.median(ankle_pos[flat_frames][:, [0, 2]], axis=0)
        med_y = float(min(np.median(ankle_pos[flat_frames, 1]), ankle_floor_y + 0.015 * s))
        locked_in_span = [
            lf for lf in range(start_f, end_f + 1)
            if lf in locked_set and float(np.linalg.norm(ankle_pos[lf, [0, 2]] - med_xz)) < (0.25 * s)
        ]
        if locked_in_span:
            ref_lf = locked_in_span[0]
            ankle_anchor = ankle_pos[ref_lf].copy()
        else:
            ref_lf = -1
            ankle_anchor = np.array([med_xz[0], med_y, med_xz[1]], dtype=np.float32)

        if toe_pos is not None:
            if ref_lf >= 0:
                toe_anchor = toe_pos[ref_lf].copy()
            else:
                toe_med_xz = np.median(toe_pos[flat_frames][:, [0, 2]], axis=0)
                toe_med_y = float(max(toe_floor_y, min(np.median(toe_pos[flat_frames, 1]), toe_floor_y + 0.012 * s)))
                toe_anchor = np.array([toe_med_xz[0], toe_med_y, toe_med_xz[1]], dtype=np.float32)

            # Continuous heel-to-toe foot-roll target (eliminates binary toe-off teleport & toe underground dip).
            for f in range(start_f, end_f + 1):
                toe_rel = toe_pos[f] - ankle_pos[f]
                toe_pivoted_ankle = toe_anchor - toe_rel
                lift_m = max(0.0, float(ankle_pos[f, 1]) - (ankle_floor_y + 0.012 * s))
                roll_u = min(1.0, lift_m / (0.055 * s))
                flat_w = 0.5 * (1.0 + float(np.cos(np.pi * roll_u)))

                tgt = flat_w * ankle_anchor + (1.0 - flat_w) * toe_pivoted_ankle
                # Keep toe from dipping below floor while heel pitches forward into toe-off.
                min_ankle_y = float(toe_anchor[1] - toe_rel[1])
                if tgt[1] < min_ankle_y:
                    tgt[1] = min_ankle_y
                delta_pos[f] = tgt - ankle_pos[f]
        else:
            delta_pos[start_f : end_f + 1] = ankle_anchor - ankle_pos[start_f : end_f + 1]

        # Clamp raw stance offset smoothly so far outliers never over-pull the leg.
        for f in range(start_f, end_f + 1):
            d_norm = float(np.linalg.norm(delta_pos[f]))
            if d_norm > max_pull_m:
                delta_pos[f] *= max_pull_m / d_norm
        blend_weight[start_f : end_f + 1] = 1.0

        # Blend the residual offset (not absolute position) into/out of stance so swing velocity stays natural.
        delta_start = delta_pos[start_f].copy()
        delta_end = delta_pos[end_f].copy()
        for offset in range(1, blend_frames + 1):
            alpha = 0.5 * (1.0 + float(np.cos(np.pi * offset / (blend_frames + 1))))
            pre_f, post_f = start_f - offset, end_f + offset
            if pre_f >= 0 and blend_weight[pre_f] < 0.999:
                if blend_weight[pre_f] > 1e-4:
                    w_sum = blend_weight[pre_f] + alpha
                    delta_pos[pre_f] = (delta_pos[pre_f] * blend_weight[pre_f] + (alpha * delta_start) * alpha) / w_sum
                    blend_weight[pre_f] = max(float(blend_weight[pre_f]), alpha)
                else:
                    delta_pos[pre_f] = alpha * delta_start
                    blend_weight[pre_f] = alpha
            if post_f < num_frames and blend_weight[post_f] < 0.999:
                if blend_weight[post_f] > 1e-4:
                    w_sum = blend_weight[post_f] + alpha
                    delta_pos[post_f] = (delta_pos[post_f] * blend_weight[post_f] + (alpha * delta_end) * alpha) / w_sum
                    blend_weight[post_f] = max(float(blend_weight[post_f]), alpha)
                else:
                    delta_pos[post_f] = alpha * delta_end
                    blend_weight[post_f] = alpha

    taper_span = max(int(blend_frames), 5)
    for locked_f in locked_set:
        if 0 <= locked_f < num_frames:
            blend_weight[locked_f] = 0.0
            delta_pos[locked_f] = 0.0
            for offset in range(1, taper_span + 1):
                scale = 0.5 * (1.0 - float(np.cos(np.pi * offset / float(taper_span + 1))))
                for nf in (locked_f - offset, locked_f + offset):
                    if 0 <= nf < num_frames and blend_weight[nf] > 1e-4:
                        delta_pos[nf] *= scale
                        blend_weight[nf] *= scale

    delta_pos = _smooth_delta_curve(delta_pos, locked_set, passes=2)
    if foot_ik_weights is not None:
        delta_pos = delta_pos * foot_ik_weights[:, None]
        blend_weight = blend_weight * foot_ik_weights
    target_pos = ankle_pos + delta_pos

    leg_drop = np.zeros(num_frames, dtype=np.float32)
    if max_pelvis_drop_m > 0.0:
        for f in range(num_frames):
            if blend_weight[f] <= 0.05 or f in locked_set:
                continue
            desired_tgt = target_pos[f]
            hip_p = world_pos[f, hip_idx]
            horiz_d = float(np.hypot(desired_tgt[0] - hip_p[0], desired_tgt[2] - hip_p[2]))
            vert_d = float(hip_p[1] - desired_tgt[1])
            if float(np.hypot(horiz_d, vert_d)) > safe_leg_reach and horiz_d < safe_leg_reach and vert_d > 0.0:
                max_vert = float(np.sqrt(max(safe_leg_reach * safe_leg_reach - horiz_d * horiz_d, 0.0)))
                leg_drop[f] = min(max(0.0, vert_d - max_vert), max_pelvis_drop_m) * float(blend_weight[f])

    plan = {
        "hip_idx": hip_idx,
        "knee_idx": knee_idx,
        "ankle_idx": ankle_idx,
        "target_pos": target_pos,
        "blend_weight": blend_weight,
        "safe_leg_reach": safe_leg_reach,
    }
    return plan, leg_drop


def _solve_leg_ik(
    plan: dict,
    world_pos: np.ndarray,
    world_rot: np.ndarray,
    smooth_drops: np.ndarray,
    parents: List[int],
    fixed_local_rots: np.ndarray,
    max_pull_m: float,
) -> None:
    """Pass 3 (per leg): solves smooth analytic 2-bone IK into fixed_local_rots in place."""
    hip_idx, knee_idx, ankle_idx = plan["hip_idx"], plan["knee_idx"], plan["ankle_idx"]
    target_pos, blend_weight = plan["target_pos"], plan["blend_weight"]
    ankle_pos = world_pos[:, ankle_idx, :]
    hip_parent = parents[hip_idx]

    for f in range(world_pos.shape[0]):
        if blend_weight[f] <= 1e-4:
            continue
        tgt_f = target_pos[f].copy()
        tgt_f[1] -= (1.0 - float(blend_weight[f])) * float(smooth_drops[f])
        pull_vec = tgt_f - ankle_pos[f]
        pull_dist = float(np.linalg.norm(pull_vec))
        if pull_dist > max_pull_m:
            pull_vec = pull_vec * (max_pull_m / pull_dist)
        safe_target = ankle_pos[f] + pull_vec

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


def apply_foot_lock_ik(
    root_pos_m: np.ndarray,
    local_rots: np.ndarray,
    pred_contacts: Optional[np.ndarray],
    joint_names: List[str],
    parents: List[int],
    offsets_m: np.ndarray,
    foot_indices: List[int],
    locked_frames: Sequence[int] = (0, -1),
    blend_frames: int = 4,
    fps: float = 30.0,
    max_pelvis_drop_m: float = 0.06,
    char_scale: float = 1.0,
    foot_ik_weights: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Locks planted ankles & push-off toes in world space via pelvis-Y lowering + analytic 2-bone IK."""
    s = max(0.15, float(char_scale))
    num_frames = local_rots.shape[0]
    chains = find_biped_leg_chains(joint_names, parents)
    fixed_root_pos_m = root_pos_m.astype(np.float32).copy()
    if not chains or num_frames < 4:
        return fixed_root_pos_m, local_rots

    ik_w = _normalize_foot_ik_weights(foot_ik_weights, num_frames)
    if ik_w is not None and float(ik_w.max()) <= 1e-4:
        return fixed_root_pos_m, local_rots

    locked_set = {(f if f >= 0 else num_frames + f) for f in locked_frames}
    offsets_f32 = np.asarray(offsets_m, dtype=np.float32)
    rots_f32 = np.asarray(local_rots, dtype=np.float32)
    world_pos, world_rot = forward_kinematics_np(fixed_root_pos_m, rots_f32, parents, offsets_f32)

    max_pull_m = 0.28 * s
    scaled_pelvis_drop = float(max_pelvis_drop_m) * s
    leg_plans: List[dict] = []
    raw_pelvis_drop = np.zeros(num_frames, dtype=np.float32)
    for side, (hip_idx, knee_idx, ankle_idx) in chains.items():
        planned = _plan_leg_lock(
            side, hip_idx, knee_idx, ankle_idx, world_pos, world_rot, pred_contacts,
            joint_names, parents, foot_indices, locked_set, blend_frames, fps,
            max_pull_m, scaled_pelvis_drop, char_scale=s, foot_ik_weights=ik_w,
        )
        if planned is not None:
            plan, leg_drop = planned
            leg_plans.append(plan)
            raw_pelvis_drop = np.maximum(raw_pelvis_drop, leg_drop)

    smooth_drops = np.zeros(num_frames, dtype=np.float32)
    if scaled_pelvis_drop > 0.0 and float(raw_pelvis_drop.max()) > 1e-4:
        smooth_drops = _smooth_pelvis_drops(raw_pelvis_drop, locked_set, radius=4)
        fixed_root_pos_m[:, 1] -= smooth_drops
        world_pos, world_rot = forward_kinematics_np(fixed_root_pos_m, rots_f32, parents, offsets_f32)

    fixed_local_rots = local_rots.copy()
    for plan in leg_plans:
        _solve_leg_ik(plan, world_pos, world_rot, smooth_drops, parents, fixed_local_rots, max_pull_m)

    return fixed_root_pos_m, fixed_local_rots
