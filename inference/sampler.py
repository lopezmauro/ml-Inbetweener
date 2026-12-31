"""Unified pure-NumPy Flow Matching ODE sampler (works with OnnxBackend or TorchBackend).

Zero top-level PyTorch or SciPy imports:
  - Transformer forward pass delegates to ``inbetweener.predict(...)`` (ONNX Runtime or PyTorch)
  - 3D Effector Handle guidance uses exact analytic FK Jacobian (``fk_effector_rot6d_grad``)
  - Temporal smoothing uses pure NumPy depthwise 1D convolution
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union
import numpy as np

from inference.foot_ik import apply_foot_lock_ik
from inference.math_utils import (
    EFFECTOR_NAMES,
    fk_effector_rot6d_grad,
    forward_kinematics_np,
    mat_to_rot6d_np,
    resolve_effector_indices,
    rot6d_to_mat_np,
    write_bvh_np,
)


def estimate_transition_frames(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
    style_name: Optional[str],
    meta_pkg: dict,
    min_frames: int = 24,
    max_frames: Optional[int] = 120,
    fps: float = 30.0,
    duration_buffer: float = 1.00,
    waypoint_poses: Optional[Sequence[np.ndarray]] = None,
    path_dist_override_m: Optional[float] = None,
) -> int:
    """Estimates natural frame count from total XZ path length (including waypoints) and style speed."""
    if path_dist_override_m is not None:
        dist_m = float(path_dist_override_m)
    else:
        path_points = [pose_a] + list(waypoint_poses or []) + [pose_b]
        dist_m = sum(
            math.hypot(float(b[0] - a[0]), float(b[2] - a[2]))
            for a, b in zip(path_points[:-1], path_points[1:])
        )

    style_stats = meta_pkg.get("style_stats", {})
    neutral_key = next((k for k in style_stats if k.lower() == "neutral"), None)
    if style_name and style_name in style_stats:
        speed_mps = max(float(style_stats[style_name]["avg_speed_mps"]), 0.20)
        resolved_label = style_name
    elif neutral_key is not None:
        # Floor unconditional Neutral to 1.15 m/s (100STYLE's Neutral_FW median of 0.75 m/s is slowed by its 3x4m room).
        speed_mps = max(float(style_stats[neutral_key]["avg_speed_mps"]), 1.15)
        resolved_label = f"Uncond->{neutral_key}"
    else:
        speed_mps = 1.20
        resolved_label = "Default"

    raw_frames = int(round((dist_m / speed_mps) * fps * duration_buffer))
    chosen_frames = max(min_frames, raw_frames) if max_frames is None else max(min_frames, min(max_frames, raw_frames))
    print(
        f"[Duration Est] Style='{resolved_label}' | path_dist={dist_m:.2f}m | "
        f"speed={speed_mps:.2f} m/s ({int(round((duration_buffer - 1.0) * 100)):+d}%) "
        f"-> {chosen_frames} frames ({chosen_frames / fps:.2f}s)"
    )
    return chosen_frames


def _project_xz_onto_polyline(points_xz: np.ndarray, poly_xz: np.ndarray) -> np.ndarray:
    """Projects each XZ point (B, N, 2) orthogonally onto the closest point on polyline (1, M, 2)."""
    if poly_xz.shape[1] < 2:
        return np.broadcast_to(poly_xz[:, :1, :], points_xz.shape).copy()
    seg_a = poly_xz[:, :-1, :]
    seg_b = poly_xz[:, 1:, :]
    seg_ab = seg_b - seg_a
    seg_len2 = np.maximum(np.sum(seg_ab * seg_ab, axis=-1), 1e-8)

    diff = points_xz[:, :, None, :] - seg_a[:, None, :, :]
    t_proj = np.clip(np.sum(diff * seg_ab[:, None, :, :], axis=-1) / seg_len2[:, None, :], 0.0, 1.0)
    proj = seg_a[:, None, :, :] + t_proj[..., None] * seg_ab[:, None, :, :]
    dist2 = np.sum((points_xz[:, :, None, :] - proj) ** 2, axis=-1)
    best_idx = np.argmin(dist2, axis=-1)
    b_idx = np.arange(points_xz.shape[0])[:, None]
    n_idx = np.arange(points_xz.shape[1])[None, :]
    return proj[b_idx, n_idx, best_idx, :]


def _predict_clean_clip(
    inbetweener,
    current_clip: np.ndarray,
    target_poses_norm: np.ndarray,
    weight_mask: np.ndarray,
    progress: np.ndarray,
    cond_vec: np.ndarray,
    cond_mask: np.ndarray,
    zeros: np.ndarray,
    cfg_scale: float,
    use_cfg: bool,
) -> np.ndarray:
    """Asks the active backend (ONNX or PyTorch) to predict the clean clip x_1 from x_t."""
    if not use_cfg:
        return inbetweener.predict(
            noisy_clip=current_clip,
            target_poses=target_poses_norm,
            weight_mask=weight_mask,
            denoise_progress=progress,
            style_vec=cond_vec,
            style_mask=cond_mask,
        )

    batched_pred = inbetweener.predict(
        noisy_clip=np.concatenate([current_clip, current_clip], axis=0),
        target_poses=np.concatenate([target_poses_norm, target_poses_norm], axis=0),
        weight_mask=np.concatenate([weight_mask, weight_mask], axis=0),
        denoise_progress=np.concatenate([progress, progress], axis=0),
        style_vec=np.concatenate([cond_vec, zeros], axis=0),
        style_mask=np.concatenate([cond_mask, zeros], axis=0),
    )
    pred_styled, pred_unstyled = batched_pred[0:1], batched_pred[1:2]
    return pred_unstyled + cfg_scale * (pred_styled - pred_unstyled)


def _prepare_path_guide(
    path_xz_m: Optional[np.ndarray],
    mean_xz: Optional[np.ndarray],
    std_xz: Optional[np.ndarray],
    num_frames: int,
    corridor_radius_m: Union[float, np.ndarray],
    path_guide_strength: float,
    pace_deadzone_m: float,
    pace_guide_strength: float,
    pace_weights: Optional[np.ndarray],
) -> Optional[dict]:
    if path_xz_m is None or mean_xz is None or std_xz is None or path_guide_strength <= 0.0:
        return None

    path_xz = np.asarray(path_xz_m, dtype=np.float32)
    corridor_r = (
        np.asarray(corridor_radius_m, dtype=np.float32)
        if isinstance(corridor_radius_m, np.ndarray)
        else np.full((1, 1, 1), float(corridor_radius_m), dtype=np.float32)
    )

    tan_raw = np.zeros_like(path_xz)
    if path_xz.shape[1] >= 2:
        tan_raw[:, 1:-1] = path_xz[:, 2:] - path_xz[:, :-2]
        tan_raw[:, 0] = path_xz[:, 1] - path_xz[:, 0]
        tan_raw[:, -1] = path_xz[:, -1] - path_xz[:, -2]
    tan_norm = np.linalg.norm(tan_raw, axis=-1, keepdims=True)
    is_moving = tan_norm > 1e-5
    path_tan = np.where(is_moving, tan_raw / np.maximum(tan_norm, 1e-5), np.zeros_like(tan_raw))

    pace_w = (
        np.asarray(pace_weights, dtype=np.float32)
        if pace_weights is not None
        else np.ones((1, num_frames, 1), dtype=np.float32)
    )
    return {
        "path_xz": path_xz,
        "mean_xz": np.asarray(mean_xz, dtype=np.float32).reshape(1, 1, 2),
        "std_xz": np.asarray(std_xz, dtype=np.float32).reshape(1, 1, 2),
        "corridor_r": corridor_r,
        "path_strength": float(path_guide_strength),
        "use_along_pace": pace_guide_strength > 0.0 and path_xz.shape[1] == num_frames,
        "is_moving": is_moving,
        "path_tan": path_tan,
        "pace_deadzone": float(pace_deadzone_m),
        "pace_strength": float(pace_guide_strength),
        "pace_w": pace_w,
    }


def _apply_path_corridor_guidance(
    pred_clean: np.ndarray,
    hard_mask: np.ndarray,
    progress: float,
    guide: dict,
) -> np.ndarray:
    """Nudges pred_clean's root (X, Z) back into the planned floor corridor during early/mid ODE steps."""
    if progress >= 0.70:
        return pred_clean

    mean_xz, std_xz = guide["mean_xz"], guide["std_xz"]
    path_xz = guide["path_xz"]
    pred_xz_m = np.stack([pred_clean[:, :, 0], pred_clean[:, :, 2]], axis=-1) * std_xz + mean_xz

    corridor_alpha = (
        guide["path_strength"]
        if progress < 0.50
        else guide["path_strength"] * ((0.70 - progress) / 0.20)
    )
    closest_xz_m = _project_xz_onto_polyline(pred_xz_m, path_xz)
    err_vec = pred_xz_m - closest_xz_m
    err_dist = np.linalg.norm(err_vec, axis=-1, keepdims=True)
    excess = np.maximum(err_dist - guide["corridor_r"], 0.0)
    clamped_xz_m = pred_xz_m - err_vec * (excess / np.maximum(err_dist, 1e-6))
    guided_xz_m = pred_xz_m + corridor_alpha * (clamped_xz_m - pred_xz_m)

    if guide["use_along_pace"] and progress < 0.65:
        pace_alpha = (
            guide["pace_strength"]
            if progress < 0.45
            else guide["pace_strength"] * ((0.65 - progress) / 0.20)
        )
        deadzone = guide["pace_deadzone"]

        along_signed = np.sum((guided_xz_m - path_xz) * guide["path_tan"], axis=-1, keepdims=True)
        along_excess = np.maximum(np.abs(along_signed) - deadzone, 0.0)
        along_corr = np.sign(along_signed) * along_excess * guide["path_tan"]

        pause_delta = guided_xz_m - path_xz
        pause_dist = np.linalg.norm(pause_delta, axis=-1, keepdims=True)
        pause_excess = np.maximum(pause_dist - deadzone, 0.0)
        pause_corr = pause_delta * (pause_excess / np.maximum(pause_dist, 1e-6))

        pace_corr = np.where(guide["is_moving"], along_corr, pause_corr)
        guided_xz_m = guided_xz_m - (pace_alpha * guide["pace_w"]) * pace_corr

    guided_xz_norm = (guided_xz_m - mean_xz) / std_xz
    out = pred_clean.copy()
    out[:, :, 0] = hard_mask[:, :, 0] * pred_clean[:, :, 0] + (1.0 - hard_mask[:, :, 0]) * guided_xz_norm[:, :, 0]
    out[:, :, 2] = hard_mask[:, :, 2] * pred_clean[:, :, 2] + (1.0 - hard_mask[:, :, 2]) * guided_xz_norm[:, :, 1]
    return out


def _apply_path_yaw_guidance(
    pred_clean: np.ndarray,
    hard_mask: np.ndarray,
    progress: float,
    target_yaw_rad: np.ndarray,
    yaw_weights: np.ndarray,
    mean_root_rot: np.ndarray,
    std_root_rot: np.ndarray,
    yaw_guide_strength: float,
    yaw_deadzone_rad: float = 0.05,
) -> np.ndarray:
    """Steers pelvis horizontal facing yaw toward the curve's target heading (tangent + Ctrl+T tilt)."""
    if progress >= 0.80 or yaw_guide_strength <= 0.0:
        return pred_clean

    alpha = yaw_guide_strength if progress < 0.60 else yaw_guide_strength * ((0.80 - progress) / 0.20)
    hips_rot6d = pred_clean[:, :, 3:9] * std_root_rot + mean_root_rot
    r_hips = rot6d_to_mat_np(hips_rot6d)

    fwd = r_hips[..., :, 2]
    cur_yaw = np.arctan2(fwd[..., 0], fwd[..., 2])
    err = np.arctan2(np.sin(target_yaw_rad - cur_yaw), np.cos(target_yaw_rad - cur_yaw))
    excess = np.maximum(np.abs(err) - yaw_deadzone_rad, 0.0) * np.sign(err)
    delta_yaw = alpha * yaw_weights.squeeze(-1) * excess

    cos_y = np.cos(delta_yaw)
    sin_y = np.sin(delta_yaw)
    zeros = np.zeros_like(cos_y)
    ones = np.ones_like(cos_y)
    rot_y = np.stack(
        [
            np.stack([cos_y, zeros, sin_y], axis=-1),
            np.stack([zeros, ones, zeros], axis=-1),
            np.stack([-sin_y, zeros, cos_y], axis=-1),
        ],
        axis=-2,
    ).astype(np.float32)

    guided_rot6d = mat_to_rot6d_np(np.matmul(rot_y, r_hips))
    guided_norm = (guided_rot6d - mean_root_rot) / std_root_rot

    out = pred_clean.copy()
    hm = hard_mask[:, :, 3:9]
    out[:, :, 3:9] = hm * pred_clean[:, :, 3:9] + (1.0 - hm) * guided_norm
    return out


def _build_effector_joint_masks(
    joint_names: List[str],
    parents: List[int],
    effector_indices: List[int],
) -> np.ndarray:
    num_eff = len(effector_indices)
    num_joints = len(parents)
    masks = np.zeros((num_eff, num_joints), dtype=np.float32)

    for e_idx, eff_name in enumerate(EFFECTOR_NAMES[:num_eff]):
        joint_idx = int(effector_indices[e_idx])
        is_hand = "hand" in eff_name
        is_foot = "foot" in eff_name
        is_head = "head" in eff_name

        cur = parents[joint_idx] if 0 <= joint_idx < num_joints else -1
        while cur >= 0:
            low = joint_names[cur].lower()
            if cur == 0:
                w = 0.15 if is_head else 0.0
            elif is_hand:
                if any(k in low for k in ("elbow", "shoulder", "arm")):
                    w = 1.0
                elif "collar" in low:
                    w = 0.30
                else:
                    w = 0.06
            elif is_foot:
                w = 1.0 if any(k in low for k in ("knee", "hip", "thigh", "upleg")) else 0.0
            elif is_head:
                w = 1.0 if "neck" in low else 0.50
            else:
                w = 0.50

            if w > 0.0:
                masks[e_idx, cur] = w
            cur = parents[cur]
    return masks


def _make_gaussian_kernel(radius: int, sigma: float) -> np.ndarray:
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    return np.exp(-0.5 * (offsets / max(sigma, 1.0)) ** 2).astype(np.float32)


def _conv1d_time_depthwise(x: np.ndarray, kernel: np.ndarray, pad: int, pad_mode: str) -> np.ndarray:
    """Applies a 1D temporal convolution along axis=1 for array (1, N, C) without PyTorch/SciPy."""
    if pad_mode == "edge":
        x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    else:
        x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant", constant_values=0.0)
    num_frames = x.shape[1]
    out = np.zeros_like(x, dtype=np.float32)
    for k_idx, weight in enumerate(kernel):
        out += float(weight) * x_pad[:, k_idx : k_idx + num_frames, :]
    return out


def _prepare_effector_guide(
    effector_targets: Optional[np.ndarray],
    effector_weights: Optional[np.ndarray],
    joint_names: Optional[List[str]],
    parents: Optional[List[int]],
    offsets_m: Optional[np.ndarray],
    mean: Optional[np.ndarray],
    std: Optional[np.ndarray],
) -> Optional[dict]:
    if (
        effector_targets is None
        or effector_weights is None
        or joint_names is None
        or parents is None
        or offsets_m is None
        or mean is None
        or std is None
    ):
        return None

    eff_w = np.clip(np.asarray(effector_weights, dtype=np.float32), 0.0, 1.0)
    active_effs = [e for e in range(eff_w.shape[-1]) if float(eff_w[..., e].max()) > 1e-4]
    if not active_effs:
        return None

    eff_indices = resolve_effector_indices(joint_names)
    joint_masks = _build_effector_joint_masks(joint_names, parents, eff_indices)

    delta_lpf = _make_gaussian_kernel(radius=4, sigma=1.8)
    delta_lpf = delta_lpf / float(delta_lpf.sum())
    return {
        "targets": np.asarray(effector_targets, dtype=np.float32),
        "weights": eff_w,
        "active_effs": active_effs,
        "eff_indices": eff_indices,
        "joint_masks": joint_masks,
        "parents": list(parents),
        "offsets_m": np.asarray(offsets_m, dtype=np.float32),
        "mean": np.asarray(mean, dtype=np.float32).reshape(1, 1, -1),
        "std": np.asarray(std, dtype=np.float32).reshape(1, 1, -1),
        "delta_lpf": delta_lpf,
        "delta_lpf_pad": 4,
        "point_kernel": _make_gaussian_kernel(radius=10, sigma=4.5),
        "point_pad": 10,
    }


def _smooth_temporal_update(delta: np.ndarray, active_frames: np.ndarray, kernel: np.ndarray, pad: int) -> np.ndarray:
    smoothed = _conv1d_time_depthwise(delta, kernel, pad, pad_mode="edge")
    density = _conv1d_time_depthwise(active_frames[..., None], kernel, pad, pad_mode="constant")
    return smoothed / np.maximum(density, 1.0)


def _lowpass_delta(delta: np.ndarray, kernel: np.ndarray, pad: int) -> np.ndarray:
    return _conv1d_time_depthwise(delta, kernel, pad, pad_mode="edge")


def _apply_effector_fk_guidance(
    pred_clean: np.ndarray,
    hard_mask: np.ndarray,
    progress: float,
    guide: dict,
    ode_compound_horizon: float = 6.0,
    jac_damping: float = 5e-3,
    max_rot_delta: float = 0.35,
) -> np.ndarray:
    """Steers pred_clean toward 3D effector handles using exact analytic FK Jacobian (zero autograd)."""
    if progress < 0.05:
        return pred_clean

    if progress >= 0.92:
        schedule_scale = 0.90
        inner_steps = 2
    elif progress >= 0.65:
        schedule_scale = 1.0
        inner_steps = 3
    elif progress >= 0.40:
        schedule_scale = 1.0
        inner_steps = 2
    else:
        schedule_scale = min(1.0, (progress - 0.05) / 0.35 + 0.35)
        inner_steps = 1

    num_joints = len(guide["parents"])
    rot_end = 3 + 6 * num_joints
    mean, std = guide["mean"], guide["std"]
    parents, offsets_m = guide["parents"], guide["offsets_m"]

    unnorm = pred_clean.astype(np.float32) * std + mean
    root_pos = unnorm[..., :3]
    rot6d_prior = unnorm[..., 3:rot_end].reshape(1, -1, num_joints, 6)
    rot6d = rot6d_prior.copy()
    free_rot = (1.0 - hard_mask.astype(np.float32)[..., 3:rot_end]).reshape(1, -1, num_joints, 6)

    for _ in range(inner_steps):
        world_pos, world_rot = forward_kinematics_np(root_pos, rot6d_to_mat_np(rot6d), parents, offsets_m)

        total_step = np.zeros_like(rot6d)
        for e_idx in guide["active_effs"]:
            j_idx = guide["eff_indices"][e_idx]
            w_e = guide["weights"][:, :, e_idx]
            active_e = (w_e > 1e-4).astype(np.float32)
            err_vec = world_pos[:, :, j_idx, :] - guide["targets"][:, :, e_idx, :]
            err_sq = np.sum(err_vec * err_vec, axis=-1)
            loss_e = 0.5 * float(np.sum(err_sq * active_e))
            if loss_e < 1e-7:
                continue

            # Exact analytic gradient d(loss_e)/d(rot6d) replacing torch.autograd.grad.
            grad_eff_pos = err_vec * active_e[..., None]
            grad_rot = fk_effector_rot6d_grad(rot6d, world_pos, world_rot, parents, j_idx, grad_eff_pos)

            chain_m = guide["joint_masks"][e_idx].reshape(1, 1, num_joints, 1) * free_rot
            g_masked = grad_rot * chain_m

            w_step = 1.0 - np.power(1.0 - 0.99 * w_e, 1.0 / ode_compound_horizon)
            g_norm_sq = np.sum(g_masked * g_masked, axis=(-2, -1), keepdims=True)
            err_sq_4d = err_sq[..., None, None]
            lm_step = (0.5 * schedule_scale * w_step[..., None, None]) * err_sq_4d / (
                g_norm_sq + jac_damping * err_sq_4d + 1e-8
            )
            frame_delta = (-lm_step * g_masked) * active_e[..., None, None]
            frame_delta = np.clip(frame_delta, -max_rot_delta, max_rot_delta)

            delta_flat = frame_delta.reshape(1, -1, 6 * num_joints)
            if int(active_e.sum()) <= 1:
                smooth_flat = _smooth_temporal_update(
                    delta_flat, active_e, guide["point_kernel"], guide["point_pad"]
                )
            else:
                smooth_flat = _lowpass_delta(delta_flat, guide["delta_lpf"], guide["delta_lpf_pad"])
            total_step = total_step + smooth_flat.reshape(1, -1, num_joints, 6)

        updated_rot = rot6d + np.clip(total_step, -max_rot_delta, max_rot_delta) * free_rot
        rot6d = free_rot * mat_to_rot6d_np(rot6d_to_mat_np(updated_rot)) + (1.0 - free_rot) * rot6d

    net_delta = (rot6d - rot6d_prior).reshape(1, -1, 6 * num_joints)
    smooth_delta = _lowpass_delta(net_delta, guide["delta_lpf"], guide["delta_lpf_pad"]).reshape(
        1, -1, num_joints, 6
    )
    rot6d_clean = free_rot * mat_to_rot6d_np(rot6d_to_mat_np(rot6d_prior + smooth_delta)) + (1.0 - free_rot) * rot6d_prior

    rot_norm = (rot6d_clean.reshape(1, -1, 6 * num_joints) - mean[..., 3:rot_end]) / std[..., 3:rot_end]
    out = pred_clean.copy()
    out[..., 3:rot_end] = rot_norm.astype(np.float32)
    return out


def _prepare_foot_lock_guide(
    foot_lock_guide: bool,
    foot_indices: Optional[List[int]],
    joint_names: Optional[List[str]],
    parents: Optional[List[int]],
    offsets_m: Optional[np.ndarray],
    mean: Optional[np.ndarray],
    std: Optional[np.ndarray],
    effector_guide: Optional[dict],
    foot_lock_strength: float,
    foot_ik_weights: Optional[np.ndarray] = None,
) -> Optional[dict]:
    """Precomputes leg-chain masks & handle exclusions for mid/late-step ODE foot-lock guidance."""
    if (
        not foot_lock_guide
        or foot_lock_strength <= 0.0
        or not foot_indices
        or joint_names is None
        or parents is None
        or offsets_m is None
        or mean is None
        or std is None
    ):
        return None
    ik_w = None
    if foot_ik_weights is not None:
        ik_w = np.clip(np.asarray(foot_ik_weights, dtype=np.float32).reshape(-1), 0.0, 1.0)
        if ik_w.size == 0 or float(ik_w.max()) <= 1e-4:
            return None

    num_joints = len(parents)
    foot_joint_masks: List[np.ndarray] = []
    foot_sides: List[str] = []
    for j_idx in foot_indices:
        low_j = joint_names[int(j_idx)].lower()
        side = "left" if "left" in low_j else ("right" if "right" in low_j else "")
        foot_sides.append(side)
        mask = np.zeros(num_joints, dtype=np.float32)
        cur = int(parents[int(j_idx)])
        while cur >= 0:
            low = joint_names[cur].lower()
            if any(k in low for k in ("knee", "hip", "thigh", "upleg")):
                mask[cur] = 1.0
            elif any(k in low for k in ("ankle", "foot")):
                mask[cur] = 0.35
            cur = int(parents[cur])
        foot_joint_masks.append(mask)

    # Suppress foot-lock on any frame where the user placed a 3D foot handle on that same side.
    handle_excl: Dict[str, Optional[np.ndarray]] = {"left": None, "right": None}
    if effector_guide is not None:
        eff_w = effector_guide["weights"]  # (1, N, 5)
        for e_idx, eff_name in enumerate(EFFECTOR_NAMES[: eff_w.shape[-1]]):
            if eff_name == "left_foot":
                handle_excl["left"] = (1.0 - np.clip(eff_w[0, :, e_idx], 0.0, 1.0)).astype(np.float32)
            elif eff_name == "right_foot":
                handle_excl["right"] = (1.0 - np.clip(eff_w[0, :, e_idx], 0.0, 1.0)).astype(np.float32)

    delta_lpf = _make_gaussian_kernel(radius=3, sigma=1.5)
    delta_lpf = delta_lpf / float(delta_lpf.sum())
    return {
        "foot_indices": [int(j) for j in foot_indices],
        "foot_sides": foot_sides,
        "foot_joint_masks": foot_joint_masks,
        "handle_excl": handle_excl,
        "parents": list(parents),
        "offsets_m": np.asarray(offsets_m, dtype=np.float32),
        "mean": np.asarray(mean, dtype=np.float32).reshape(1, 1, -1),
        "std": np.asarray(std, dtype=np.float32).reshape(1, 1, -1),
        "strength": float(foot_lock_strength),
        "ik_weights": ik_w,
        "delta_lpf": delta_lpf,
        "delta_lpf_pad": 3,
    }


def _apply_foot_lock_guidance(
    pred_clean: np.ndarray,
    hard_mask: np.ndarray,
    progress: float,
    guide: dict,
    jac_damping: float = 1e-2,
    max_rot_delta: float = 0.08,
    max_root_delta: float = 0.015,
) -> np.ndarray:
    """Mid/late-step ODE foot-lock guidance: reduces planted-foot XZ skating & floor penetration before IK."""
    if progress < 0.45 or progress >= 0.96:
        return pred_clean

    if progress < 0.60:
        sched = (progress - 0.45) / 0.15
    elif progress <= 0.85:
        sched = 1.0
    else:
        sched = (0.96 - progress) / 0.11
    eff_strength = guide["strength"] * float(sched)
    if eff_strength <= 1e-4:
        return pred_clean

    num_joints = len(guide["parents"])
    rot_end = 3 + 6 * num_joints
    mean, std = guide["mean"], guide["std"]
    parents, offsets_m = guide["parents"], guide["offsets_m"]

    unnorm = pred_clean.astype(np.float32) * std + mean
    root_pos = unnorm[..., :3].copy()
    rot6d_prior = unnorm[..., 3:rot_end].reshape(1, -1, num_joints, 6)
    rot6d = rot6d_prior.copy()
    num_frames = rot6d.shape[1]
    if num_frames < 4 or unnorm.shape[-1] <= rot_end:
        return pred_clean

    pred_contacts = np.clip(unnorm[0, :, rot_end:], 0.0, 1.0)
    free_rot = (1.0 - hard_mask.astype(np.float32)[..., 3:rot_end]).reshape(1, num_frames, num_joints, 6)
    free_root = (1.0 - hard_mask.astype(np.float32)[..., :3])

    world_pos, world_rot = forward_kinematics_np(root_pos, rot6d_to_mat_np(rot6d), parents, offsets_m)
    is_upright = ((root_pos[0, :, 1] >= 0.45) & (world_rot[0, :, 0, 1, 1] >= 0.45)).astype(np.float32)
    if float(is_upright.max()) < 0.5:
        return pred_clean

    total_rot_step = np.zeros_like(rot6d)
    total_root_grad = np.zeros_like(root_pos)

    ik_w = guide.get("ik_weights")
    if ik_w is not None:
        if ik_w.size != num_frames:
            xs = np.linspace(0.0, float(ik_w.size - 1), num_frames, dtype=np.float32)
            ik_w = np.interp(xs, np.arange(ik_w.size, dtype=np.float32), ik_w).astype(np.float32)
        if float(ik_w.max()) <= 1e-4:
            return pred_clean

    for c_idx, j_idx in enumerate(guide["foot_indices"]):
        if c_idx >= pred_contacts.shape[-1]:
            break
        p = world_pos[0, :, j_idx, :]  # (N, 3)
        upright_bool = is_upright > 0.5
        floor_y = max(0.0, float(np.percentile(p[upright_bool, 1], 5.0)))
        height_gate = np.clip(1.0 - np.maximum(p[:, 1] - floor_y - 0.025, 0.0) / 0.055, 0.0, 1.0)
        w_c = np.clip((pred_contacts[:, c_idx] - 0.40) / 0.40, 0.0, 1.0) * height_gate * is_upright

        if ik_w is not None:
            w_c = w_c * ik_w

        excl = guide["handle_excl"].get(guide["foot_sides"][c_idx])
        if excl is not None:
            w_c = w_c * excl

        if float(w_c.max()) < 0.05 and float(np.min(p[:, 1] - floor_y)) >= -1e-4:
            continue

        # 1. Soft anti-skating XZ velocity spring on consecutive planted frames (zero binary jumps).
        w_pair = np.minimum(w_c[1:], w_c[:-1])
        dp_xz = np.clip(p[1:, [0, 2]] - p[:-1, [0, 2]], -0.08, 0.08)
        grad_pos = np.zeros((1, num_frames, 3), dtype=np.float32)
        grad_pos[0, 1:, 0] += w_pair * dp_xz[:, 0]
        grad_pos[0, :-1, 0] -= w_pair * dp_xz[:, 0]
        grad_pos[0, 1:, 2] += w_pair * dp_xz[:, 1]
        grad_pos[0, :-1, 2] -= w_pair * dp_xz[:, 1]

        # 2. Soft floor penetration push-up + gentle planted settle.
        pen_y = np.minimum(p[:, 1] - floor_y, 0.0)
        if ik_w is not None:
            pen_y = pen_y * ik_w
        grad_pos[0, :, 1] += 1.5 * pen_y + 0.20 * w_c * np.clip(p[:, 1] - floor_y, 0.0, 0.03)

        err_sq = np.sum(grad_pos * grad_pos, axis=-1)  # (1, N)
        if float(err_sq.max()) < 1e-8:
            continue

        grad_rot = fk_effector_rot6d_grad(rot6d, world_pos, world_rot, parents, j_idx, grad_pos)
        chain_m = guide["foot_joint_masks"][c_idx].reshape(1, 1, num_joints, 1) * free_rot
        g_masked = grad_rot * chain_m
        g_norm_sq = np.sum(g_masked * g_masked, axis=(-2, -1), keepdims=True)
        err_sq_4d = err_sq[..., None, None]
        lm_step = (0.35 * eff_strength) * err_sq_4d / (g_norm_sq + jac_damping * err_sq_4d + 1e-8)
        frame_delta = np.clip(-lm_step * g_masked, -max_rot_delta, max_rot_delta)
        total_rot_step = total_rot_step + frame_delta

        total_root_grad = total_root_grad + grad_pos

    if float(np.abs(total_rot_step).max()) < 1e-7 and float(np.abs(total_root_grad).max()) < 1e-7:
        return pred_clean

    # Temporally smooth leg rotation delta so ODE velocity stays silky across frames.
    smooth_rot_delta = _lowpass_delta(
        np.clip(total_rot_step, -max_rot_delta, max_rot_delta).reshape(1, num_frames, 6 * num_joints),
        guide["delta_lpf"],
        guide["delta_lpf_pad"],
    ).reshape(1, num_frames, num_joints, 6)
    rot6d_clean = (
        free_rot * mat_to_rot6d_np(rot6d_to_mat_np(rot6d_prior + smooth_rot_delta))
        + (1.0 - free_rot) * rot6d_prior
    )

    # Gentle temporally smoothed pelvis nudge so hips naturally accommodate planted feet.
    root_step = np.zeros_like(total_root_grad)
    root_step[..., 0] = -0.10 * eff_strength * total_root_grad[..., 0]
    root_step[..., 1] = -0.18 * eff_strength * total_root_grad[..., 1]
    root_step[..., 2] = -0.10 * eff_strength * total_root_grad[..., 2]
    root_step = np.clip(root_step, -max_root_delta, max_root_delta)
    smooth_root_delta = _lowpass_delta(root_step, guide["delta_lpf"], guide["delta_lpf_pad"]) * free_root
    root_clean = root_pos + smooth_root_delta

    out = pred_clean.copy()
    out[..., :3] = ((root_clean - mean[..., :3]) / std[..., :3]).astype(np.float32)
    out[..., 3:rot_end] = (
        (rot6d_clean.reshape(1, num_frames, 6 * num_joints) - mean[..., 3:rot_end]) / std[..., 3:rot_end]
    ).astype(np.float32)
    return out


def _prepare_floor_repulsion_guide(
    floor_repulsion: bool,
    target_poses_norm: np.ndarray,
    hard_mask: np.ndarray,
    parents: Optional[List[int]],
    offsets_m: Optional[np.ndarray],
    mean: Optional[np.ndarray],
    std: Optional[np.ndarray],
    strength: float = 0.85,
) -> Optional[dict]:
    if not floor_repulsion or strength <= 0.0 or parents is None or offsets_m is None or mean is None or std is None:
        return None
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
    num_joints = len(parents)
    rot_end = 3 + 6 * num_joints
    offsets_arr = np.asarray(offsets_m, dtype=np.float32)

    # Respect any user hard-locked keyframe that intentionally sits slightly below y=0.
    floor_y_min = 0.0
    locked_frames = np.where(np.min(hard_mask[0, :, :rot_end], axis=-1) >= 0.999)[0]
    if len(locked_frames) > 0:
        unnorm_tgt = target_poses_norm[:, locked_frames] * std_arr + mean_arr
        tgt_wp, _ = forward_kinematics_np(
            unnorm_tgt[..., :3],
            rot6d_to_mat_np(unnorm_tgt[..., 3:rot_end].reshape(1, len(locked_frames), num_joints, 6)),
            parents,
            offsets_arr,
        )
        floor_y_min = min(0.0, float(tgt_wp[..., 1].min()))

    return {
        "parents": [int(p) for p in parents],
        "offsets_m": offsets_arr,
        "mean": mean_arr,
        "std": std_arr,
        "num_joints": num_joints,
        "rot_end": rot_end,
        "floor_y_min": float(floor_y_min),
        "strength": float(strength),
        "lpf": np.array([0.25, 0.50, 0.25], dtype=np.float32),
        "lpf_pad": 1,
    }


def _apply_floor_repulsion_guidance(
    pred_clean: np.ndarray,
    hard_mask: np.ndarray,
    progress: float,
    guide: dict,
) -> np.ndarray:
    """Pushes any joint penetrating below floor_y_min back above the floor via analytic FK gradients."""
    if progress < 0.20 or progress > 0.96:
        return pred_clean

    mean, std = guide["mean"], guide["std"]
    parents, offsets_m = guide["parents"], guide["offsets_m"]
    num_joints, rot_end = guide["num_joints"], guide["rot_end"]
    floor_y_min = guide["floor_y_min"]

    unnorm = pred_clean * std + mean
    root_pos = unnorm[..., :3].copy()
    rot6d_prior = unnorm[..., 3:rot_end].reshape(1, -1, num_joints, 6)
    num_frames = rot6d_prior.shape[1]

    world_pos, world_rot = forward_kinematics_np(root_pos, rot6d_to_mat_np(rot6d_prior), parents, offsets_m)
    pen_all = np.maximum(floor_y_min - world_pos[0, :, :, 1], 0.0)  # (N, J)
    if float(pen_all.max()) < 1e-4:
        return pred_clean

    # Ramp smoothly into full strength as ODE noise clears.
    ramp = min(1.0, (progress - 0.20) / 0.20)
    eff_strength = guide["strength"] * ramp
    free_rot = (1.0 - hard_mask.astype(np.float32)[..., 3:rot_end]).reshape(1, num_frames, num_joints, 6)
    free_root_y = 1.0 - hard_mask.astype(np.float32)[..., 1]

    total_rot_step = np.zeros_like(rot6d_prior)
    max_rot_delta = 0.22
    jac_damping = 0.06

    for j_idx in range(1, num_joints):
        pen_j = pen_all[:, j_idx]
        if float(pen_j.max()) < 1e-4:
            continue
        grad_pos = np.zeros((1, num_frames, 3), dtype=np.float32)
        grad_pos[0, :, 1] = -pen_j
        grad_rot = fk_effector_rot6d_grad(rot6d_prior, world_pos, world_rot, parents, j_idx, grad_pos)
        # Keep root orientation untouched unless no intermediate joint can lift the limb.
        g_masked = grad_rot * free_rot
        g_norm_sq = np.sum(g_masked * g_masked, axis=(-2, -1), keepdims=True)
        err_sq_4d = (pen_j * pen_j).reshape(1, num_frames, 1, 1)
        lm_step = (0.55 * eff_strength) * err_sq_4d / (g_norm_sq + jac_damping * err_sq_4d + 1e-8)
        total_rot_step += np.clip(-lm_step * g_masked, -max_rot_delta, max_rot_delta)

    smooth_rot_delta = _lowpass_delta(
        np.clip(total_rot_step, -max_rot_delta, max_rot_delta).reshape(1, num_frames, 6 * num_joints),
        guide["lpf"],
        guide["lpf_pad"],
    ).reshape(1, num_frames, num_joints, 6)
    rot6d_clean = (
        free_rot * mat_to_rot6d_np(rot6d_to_mat_np(rot6d_prior + smooth_rot_delta))
        + (1.0 - free_rot) * rot6d_prior
    )

    # Also lift pelvis Y slightly on frames where deep penetration remains (e.g., hips/torso/wrist below floor).
    max_frame_pen = pen_all.max(axis=-1).reshape(1, num_frames, 1)
    root_y_lift = np.clip(0.35 * eff_strength * max_frame_pen, 0.0, 0.06)
    smooth_y_lift = _lowpass_delta(root_y_lift, guide["lpf"], guide["lpf_pad"])[..., 0] * free_root_y
    root_pos[..., 1] = root_pos[..., 1] + smooth_y_lift

    out = pred_clean.copy()
    out[..., :3] = ((root_pos - mean[..., :3]) / std[..., :3]).astype(np.float32)
    out[..., 3:rot_end] = (
        (rot6d_clean.reshape(1, num_frames, 6 * num_joints) - mean[..., 3:rot_end]) / std[..., 3:rot_end]
    ).astype(np.float32)
    return out


def sample_inbetween_clip(
    inbetweener,
    target_poses_norm: np.ndarray,
    weight_mask: np.ndarray,
    cfg_scale: float = 1.75,
    steps: int = 20,
    seed: int = 42,
    style_vec: Optional[np.ndarray] = None,
    style_mask: Optional[np.ndarray] = None,
    path_xz_m: Optional[np.ndarray] = None,
    mean_xz: Optional[np.ndarray] = None,
    std_xz: Optional[np.ndarray] = None,
    corridor_radius_m: Union[float, np.ndarray] = 0.06,
    path_guide_strength: float = 0.75,
    pace_deadzone_m: float = 0.15,
    pace_guide_strength: float = 0.45,
    pace_weights: Optional[np.ndarray] = None,
    path_yaw_rad: Optional[np.ndarray] = None,
    path_yaw_weights: Optional[np.ndarray] = None,
    yaw_guide_strength: float = 0.0,
    effector_targets: Optional[np.ndarray] = None,
    effector_weights: Optional[np.ndarray] = None,
    joint_names: Optional[List[str]] = None,
    parents: Optional[List[int]] = None,
    offsets_m: Optional[np.ndarray] = None,
    foot_indices: Optional[List[int]] = None,
    foot_lock_guide: bool = False,
    foot_lock_strength: float = 0.65,
    foot_ik_weights: Optional[np.ndarray] = None,
    floor_repulsion: bool = True,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
    init_noise: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Integrates the Flow Matching ODE from t=0 (noise) to t=1 (motion)."""
    target_poses_norm = np.asarray(target_poses_norm, dtype=np.float32)
    weight_mask = np.asarray(weight_mask, dtype=np.float32)
    hard_mask = (weight_mask >= 0.999).astype(np.float32)

    if init_noise is not None:
        noise = np.asarray(init_noise, dtype=np.float32)
    else:
        rng = np.random.default_rng(int(seed))
        noise = rng.standard_normal(target_poses_norm.shape).astype(np.float32)
    current_clip = hard_mask * target_poses_norm + (1.0 - hard_mask) * noise

    cond_vec = (
        np.zeros((1, inbetweener.style_dim), dtype=np.float32)
        if style_vec is None
        else np.asarray(style_vec, dtype=np.float32)
    )
    zeros = np.zeros_like(cond_vec)
    cond_mask = zeros if style_mask is None else np.asarray(style_mask, dtype=np.float32)
    use_cfg = abs(cfg_scale - 1.0) > 1e-4 and bool(np.any(cond_mask > 1e-4))

    path_guide = _prepare_path_guide(
        path_xz_m=path_xz_m,
        mean_xz=mean_xz,
        std_xz=std_xz,
        num_frames=target_poses_norm.shape[1],
        corridor_radius_m=corridor_radius_m,
        path_guide_strength=path_guide_strength,
        pace_deadzone_m=pace_deadzone_m,
        pace_guide_strength=pace_guide_strength,
        pace_weights=pace_weights,
    )
    use_yaw_guide = (
        path_yaw_rad is not None
        and mean is not None
        and std is not None
        and yaw_guide_strength > 0.0
    )
    if use_yaw_guide:
        target_yaw = np.asarray(path_yaw_rad, dtype=np.float32)
        yaw_w = (
            np.asarray(path_yaw_weights, dtype=np.float32)
            if path_yaw_weights is not None
            else np.ones((1, target_poses_norm.shape[1], 1), dtype=np.float32)
        )
        mean_root_rot = np.asarray(mean[3:9], dtype=np.float32).reshape(1, 1, 6)
        std_root_rot = np.asarray(std[3:9], dtype=np.float32).reshape(1, 1, 6)

    effector_guide = _prepare_effector_guide(
        effector_targets=effector_targets,
        effector_weights=effector_weights,
        joint_names=joint_names,
        parents=parents,
        offsets_m=offsets_m,
        mean=mean,
        std=std,
    )
    foot_guide = _prepare_foot_lock_guide(
        foot_lock_guide=foot_lock_guide,
        foot_indices=foot_indices,
        joint_names=joint_names,
        parents=parents,
        offsets_m=offsets_m,
        mean=mean,
        std=std,
        effector_guide=effector_guide,
        foot_lock_strength=foot_lock_strength,
        foot_ik_weights=foot_ik_weights,
    )
    floor_guide = _prepare_floor_repulsion_guide(
        floor_repulsion=floor_repulsion,
        target_poses_norm=target_poses_norm,
        hard_mask=hard_mask,
        parents=parents,
        offsets_m=offsets_m,
        mean=mean,
        std=std,
    )

    step_size = 1.0 / steps
    for step_idx in range(steps):
        progress_scalar = step_idx * step_size
        progress_arr = np.array([progress_scalar], dtype=np.float32)

        pred_clean = _predict_clean_clip(
            inbetweener=inbetweener,
            current_clip=current_clip,
            target_poses_norm=target_poses_norm,
            weight_mask=weight_mask,
            progress=progress_arr,
            cond_vec=cond_vec,
            cond_mask=cond_mask,
            zeros=zeros,
            cfg_scale=cfg_scale,
            use_cfg=use_cfg,
        )

        pred_clean = hard_mask * target_poses_norm + (1.0 - hard_mask) * pred_clean

        if path_guide is not None:
            pred_clean = _apply_path_corridor_guidance(pred_clean, hard_mask, progress_scalar, path_guide)
        if use_yaw_guide:
            pred_clean = _apply_path_yaw_guidance(
                pred_clean,
                hard_mask,
                progress_scalar,
                target_yaw,
                yaw_w,
                mean_root_rot,
                std_root_rot,
                yaw_guide_strength,
            )
        if effector_guide is not None:
            pred_clean = _apply_effector_fk_guidance(pred_clean, hard_mask, progress_scalar, effector_guide)
        if foot_guide is not None:
            pred_clean = _apply_foot_lock_guidance(pred_clean, hard_mask, progress_scalar, foot_guide)
        if floor_guide is not None:
            pred_clean = _apply_floor_repulsion_guidance(pred_clean, hard_mask, progress_scalar, floor_guide)

        flow_velocity = (pred_clean - current_clip) / max(1.0 - progress_scalar, 1e-5)
        current_clip = current_clip + step_size * flow_velocity
        current_clip = hard_mask * target_poses_norm + (1.0 - hard_mask) * current_clip

    return current_clip


def export_motion_to_bvh(
    motion_features: np.ndarray,
    meta_pkg: dict,
    out_path: Path,
    apply_ik: bool = False,
    locked_frames: tuple = (0, -1),
) -> None:
    """Converts un-normalized (N, D) motion array to BVH, optionally applying 2-bone foot-lock IK."""
    feats = np.asarray(motion_features, dtype=np.float32)
    parents = [int(p) for p in meta_pkg["parents"]]
    num_joints = len(parents)
    fps = float(meta_pkg.get("fps", 30.0))
    root_pos_m = feats[:, :3]
    rot6d = feats[:, 3 : 3 + 6 * num_joints].reshape(-1, num_joints, 6)
    local_rots = rot6d_to_mat_np(rot6d)

    if apply_ik and feats.shape[0] >= 4:
        pred_contacts = np.clip(feats[:, 3 + 6 * num_joints :], 0.0, 1.0)
        offsets_raw = meta_pkg["offsets_m"]
        offsets_np = offsets_raw.detach().cpu().numpy() if hasattr(offsets_raw, "detach") else np.asarray(offsets_raw, dtype=np.float32)
        root_pos_m, local_rots = apply_foot_lock_ik(
            root_pos_m=root_pos_m,
            local_rots=local_rots,
            pred_contacts=pred_contacts,
            joint_names=list(meta_pkg["joint_names"]),
            parents=parents,
            offsets_m=offsets_np,
            foot_indices=[int(i) for i in meta_pkg["foot_indices"]],
            locked_frames=locked_frames,
            blend_frames=4,
            fps=fps,
        )

    write_bvh_np(
        out_path,
        meta_pkg["header_text"],
        meta_pkg["channels"],
        meta_pkg["rot_orders"],
        root_pos_m / float(meta_pkg["scale_to_m"]),
        local_rots,
        frame_time=1.0 / fps,
    )
