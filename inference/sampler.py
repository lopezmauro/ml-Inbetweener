import math
from pathlib import Path
from typing import List, Optional, Sequence, Union
import torch
import torch.nn.functional as F

from core.bvh_io import (
    EFFECTOR_NAMES,
    forward_kinematics,
    mat_to_rot6d,
    resolve_effector_indices,
    rot6d_to_mat,
    write_bvh,
)
from core.model import KeyframeInbetweener
from inference.foot_ik import apply_foot_lock_ik


def load_inbetweener_from_checkpoint(checkpoint: dict, device: torch.device) -> KeyframeInbetweener:
    """Instantiates and loads a Flat Temporal Fourier KeyframeInbetweener checkpoint."""
    arch = checkpoint.get("arch", "")
    if arch != "flat_temporal_v3_fourier":
        raise RuntimeError(
            f"Incompatible checkpoint arch='{arch}'. Expected 'flat_temporal_v3_fourier'."
        )
    model = KeyframeInbetweener(
        feat_dim=int(checkpoint["feat_dim"]),
        style_dim=int(checkpoint["style_dim"]),
        d_model=int(checkpoint.get("d_model", 384)),
        n_layers=int(checkpoint.get("n_layers", 6)),
        n_heads=int(checkpoint.get("n_heads", 6)),
        mlp_ratio=float(checkpoint.get("mlp_ratio", 4.0)),
        max_time_dist=int(checkpoint.get("max_time_dist", 16)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def estimate_transition_frames(
    pose_a: torch.Tensor,
    pose_b: torch.Tensor,
    style_name: Optional[str],
    dataset_pkg: dict,
    min_frames: int = 24,
    max_frames: Optional[int] = 120,
    fps: float = 30.0,
    duration_buffer: float = 1.00,
    waypoint_poses: Optional[Sequence[torch.Tensor]] = None,
    path_dist_override_m: Optional[float] = None,
) -> int:
    """Estimates natural frame count from total XZ path length (including waypoints) and style speed."""
    if path_dist_override_m is not None:
        dist_m = float(path_dist_override_m)
    else:
        path_points = [pose_a] + list(waypoint_poses or []) + [pose_b]
        dist_m = sum(
            math.hypot(float(b[0].item() - a[0].item()), float(b[2].item() - a[2].item()))
            for a, b in zip(path_points[:-1], path_points[1:])
        )

    style_stats = dataset_pkg.get("style_stats", {})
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


def _project_xz_onto_polyline(
    points_xz: torch.Tensor,   # (B, N, 2) meters
    poly_xz: torch.Tensor,     # (1, M, 2) meters
) -> torch.Tensor:
    """Projects each XZ point orthogonally onto the closest point on a 2D polyline."""
    if poly_xz.shape[1] < 2:
        return poly_xz[:, :1, :].expand_as(points_xz)
    seg_a = poly_xz[:, :-1, :]
    seg_b = poly_xz[:, 1:, :]
    seg_ab = seg_b - seg_a
    seg_len2 = (seg_ab * seg_ab).sum(dim=-1).clamp(min=1e-8)

    diff = points_xz.unsqueeze(2) - seg_a.unsqueeze(1)
    t_proj = ((diff * seg_ab.unsqueeze(1)).sum(dim=-1) / seg_len2.unsqueeze(1)).clamp(0.0, 1.0)
    proj = seg_a.unsqueeze(1) + t_proj.unsqueeze(-1) * seg_ab.unsqueeze(1)
    dist2 = ((points_xz.unsqueeze(2) - proj) ** 2).sum(dim=-1)
    best_idx = dist2.argmin(dim=-1)
    gather_idx = best_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 2)
    return torch.gather(proj, dim=2, index=gather_idx).squeeze(2)


def _predict_clean_clip(
    inbetweener: KeyframeInbetweener,
    current_clip: torch.Tensor,         # (1, N, D) current noisy ODE state x_t
    target_poses_norm: torch.Tensor,    # (1, N, D) user keyframe targets (normalized)
    weight_mask: torch.Tensor,          # (1, N, D) per-channel weights in [0, 1]
    progress: torch.Tensor,             # (1,) current flow time t in [0, 1)
    cond_vec: torch.Tensor,             # (1, K) or (1, N, K) active style coordinates
    cond_mask: torch.Tensor,            # (1, K) or (1, N, K) active style mask
    zeros: torch.Tensor,                # same shape as cond_vec, all zeros (unconditional)
    cfg_scale: float,
    use_cfg: bool,
) -> torch.Tensor:
    """Asks the Transformer to predict the finished clean clip (x_1) from x_t.

    With Classifier-Free Guidance (CFG), we run styled + unstyled in one batch of size 2
    and extrapolate past the unstyled prediction: unstyled + cfg * (styled - unstyled).
    This amplifies the requested Motion Feel without changing locked keyframes.
    """
    if not use_cfg:
        return inbetweener(
            noisy_clip=current_clip,
            target_poses=target_poses_norm,
            weight_mask=weight_mask,
            denoise_progress=progress,
            style_vec=cond_vec,
            style_mask=cond_mask,
        )

    batched_pred = inbetweener(
        noisy_clip=torch.cat([current_clip, current_clip], dim=0),
        target_poses=torch.cat([target_poses_norm, target_poses_norm], dim=0),
        weight_mask=torch.cat([weight_mask, weight_mask], dim=0),
        denoise_progress=torch.cat([progress, progress], dim=0),
        style_vec=torch.cat([cond_vec, zeros], dim=0),
        style_mask=torch.cat([cond_mask, zeros], dim=0),
    )
    pred_styled, pred_unstyled = batched_pred[0:1], batched_pred[1:2]
    return pred_unstyled + cfg_scale * (pred_styled - pred_unstyled)


def _prepare_path_guide(
    path_xz_m: Optional[torch.Tensor],
    mean_xz: Optional[torch.Tensor],
    std_xz: Optional[torch.Tensor],
    num_frames: int,
    corridor_radius_m: Union[float, torch.Tensor],
    path_guide_strength: float,
    pace_deadzone_m: float,
    pace_guide_strength: float,
    pace_weights: Optional[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[dict]:
    """Precomputes floor-path geometry (unit tangents, pause mask, corridor radii) once before the ODE loop."""
    if path_xz_m is None or mean_xz is None or std_xz is None or path_guide_strength <= 0.0:
        return None

    path_xz_t = path_xz_m.to(device=device, dtype=dtype)
    corridor_r_t = (
        corridor_radius_m.to(device=device, dtype=dtype)
        if isinstance(corridor_radius_m, torch.Tensor)
        else torch.full((1, 1, 1), float(corridor_radius_m), device=device, dtype=dtype)
    )

    # Central-difference tangents along the path tell us "forward along path" vs "paused in place".
    tan_raw = torch.zeros_like(path_xz_t)
    if path_xz_t.shape[1] >= 2:
        tan_raw[:, 1:-1] = path_xz_t[:, 2:] - path_xz_t[:, :-2]
        tan_raw[:, 0] = path_xz_t[:, 1] - path_xz_t[:, 0]
        tan_raw[:, -1] = path_xz_t[:, -1] - path_xz_t[:, -2]
    tan_norm = torch.linalg.norm(tan_raw, dim=-1, keepdim=True)
    is_moving = tan_norm > 1e-5
    path_tan_t = torch.where(is_moving, tan_raw / tan_norm.clamp(min=1e-5), torch.zeros_like(tan_raw))

    pace_w_t = (
        pace_weights.to(device=device, dtype=dtype)
        if pace_weights is not None
        else torch.ones((1, num_frames, 1), device=device, dtype=dtype)
    )
    return {
        "path_xz": path_xz_t,
        "mean_xz": mean_xz.to(device=device, dtype=dtype).view(1, 1, 2),
        "std_xz": std_xz.to(device=device, dtype=dtype).view(1, 1, 2),
        "corridor_r": corridor_r_t,
        "path_strength": float(path_guide_strength),
        "use_along_pace": pace_guide_strength > 0.0 and path_xz_t.shape[1] == num_frames,
        "is_moving": is_moving,
        "path_tan": path_tan_t,
        "pace_deadzone": float(pace_deadzone_m),
        "pace_strength": float(pace_guide_strength),
        "pace_w": pace_w_t,
    }


def _apply_path_corridor_guidance(
    pred_clean: torch.Tensor,   # (1, N, D) predicted clean clip (normalized)
    hard_mask: torch.Tensor,    # (1, N, D) 1.0 on hard-locked channels
    progress: float,            # current ODE progress t in [0, 1)
    guide: dict,
) -> torch.Tensor:
    """Nudges pred_clean's root (X, Z) back into the planned floor corridor during early/mid ODE steps.

    Intuition:
    - Cross-track corridor (active t < 0.70, fades over [0.50, 0.70]): pulls root back only if it
      drifts farther than corridor_r from the curve, leaving a deadzone for natural hip sway.
    - Along-path pacing (active t < 0.65, fades over [0.45, 0.65]): keeps frame timing aligned with
      the curve's progress (radial hold when paused), with a deadzone so stride cadence stays organic.
    - Both fade out completely before t = 0.70 so the final 30% of ODE steps refine crisp foot contacts.
    """
    if progress >= 0.70:
        return pred_clean

    mean_xz, std_xz = guide["mean_xz"], guide["std_xz"]
    path_xz = guide["path_xz"]
    pred_xz_m = torch.stack([pred_clean[:, :, 0], pred_clean[:, :, 2]], dim=-1) * std_xz + mean_xz

    # 1. Cross-track corridor clamp (orthogonal to polyline, deadzone = corridor_r).
    corridor_alpha = (
        guide["path_strength"]
        if progress < 0.50
        else guide["path_strength"] * ((0.70 - progress) / 0.20)
    )
    closest_xz_m = _project_xz_onto_polyline(pred_xz_m, path_xz)
    err_vec = pred_xz_m - closest_xz_m
    err_dist = torch.linalg.norm(err_vec, dim=-1, keepdim=True)
    excess = (err_dist - guide["corridor_r"]).clamp(min=0.0)
    clamped_xz_m = pred_xz_m - err_vec * (excess / err_dist.clamp(min=1e-6))
    guided_xz_m = pred_xz_m + corridor_alpha * (clamped_xz_m - pred_xz_m)

    # 2. Gentle along-path pacing (tangent error when moving; radial error when paused).
    if guide["use_along_pace"] and progress < 0.65:
        pace_alpha = (
            guide["pace_strength"]
            if progress < 0.45
            else guide["pace_strength"] * ((0.65 - progress) / 0.20)
        )
        deadzone = guide["pace_deadzone"]

        along_signed = ((guided_xz_m - path_xz) * guide["path_tan"]).sum(dim=-1, keepdim=True)
        along_excess = (along_signed.abs() - deadzone).clamp(min=0.0)
        along_corr = torch.sign(along_signed) * along_excess * guide["path_tan"]

        pause_delta = guided_xz_m - path_xz
        pause_dist = torch.linalg.norm(pause_delta, dim=-1, keepdim=True)
        pause_excess = (pause_dist - deadzone).clamp(min=0.0)
        pause_corr = pause_delta * (pause_excess / pause_dist.clamp(min=1e-6))

        pace_corr = torch.where(guide["is_moving"], along_corr, pause_corr)
        guided_xz_m = guided_xz_m - (pace_alpha * guide["pace_w"]) * pace_corr

    # Write guided root X (ch 0) & Z (ch 2) back without touching hard-locked root frames or Root Y.
    guided_xz_norm = (guided_xz_m - mean_xz) / std_xz
    out = pred_clean.clone()
    out[:, :, 0] = hard_mask[:, :, 0] * pred_clean[:, :, 0] + (1.0 - hard_mask[:, :, 0]) * guided_xz_norm[:, :, 0]
    out[:, :, 2] = hard_mask[:, :, 2] * pred_clean[:, :, 2] + (1.0 - hard_mask[:, :, 2]) * guided_xz_norm[:, :, 1]
    return out


def _apply_path_yaw_guidance(
    pred_clean: torch.Tensor,         # (1, N, D) predicted clean clip (normalized)
    hard_mask: torch.Tensor,          # (1, N, D) 1.0 on hard-locked channels
    progress: float,                  # current ODE progress t in [0, 1)
    target_yaw_rad: torch.Tensor,     # (1, N) desired canonical pelvis facing yaw (rad)
    yaw_weights: torch.Tensor,        # (1, N, 1) per-frame weight in [0, 1] (0 near locked poses)
    mean_root_rot: torch.Tensor,      # (1, 1, 6) normalization mean for Hips rot6d (channels 3:9)
    std_root_rot: torch.Tensor,       # (1, 1, 6) normalization std for Hips rot6d (channels 3:9)
    yaw_guide_strength: float,
    yaw_deadzone_rad: float = 0.05,
) -> torch.Tensor:
    """Steers pelvis horizontal facing yaw toward the curve's target heading (tangent + Ctrl+T tilt).

    Intuition:
    - Left-multiplies Hips rotation by a pure vertical-Y rotation R_y(Δyaw), preserving exact
      pelvis pitch and hip roll while smoothly turning the character to face forward, strafe,
      or walk backward along the path.
    - Active during early/mid ODE steps (t < 0.72, fading over [0.50, 0.72]) so the Transformer
      has the final ~28% of steps to naturally synthesize sidesteps, turns, and crisp foot contacts.
    """
    if progress >= 0.80 or yaw_guide_strength <= 0.0:
        return pred_clean

    alpha = yaw_guide_strength if progress < 0.60 else yaw_guide_strength * ((0.80 - progress) / 0.20)
    hips_rot6d = pred_clean[:, :, 3:9].float() * std_root_rot + mean_root_rot
    r_hips = rot6d_to_mat(hips_rot6d)  # (1, N, 3, 3)

    # Hips local +Z column points forward in BVH Y-up canonical space.
    fwd = r_hips[..., :, 2]  # (1, N, 3)
    cur_yaw = torch.atan2(fwd[..., 0], fwd[..., 2])
    err = torch.atan2(torch.sin(target_yaw_rad - cur_yaw), torch.cos(target_yaw_rad - cur_yaw))
    excess = (err.abs() - yaw_deadzone_rad).clamp(min=0.0) * torch.sign(err)
    delta_yaw = alpha * yaw_weights.squeeze(-1) * excess

    cos_y = torch.cos(delta_yaw)
    sin_y = torch.sin(delta_yaw)
    zeros = torch.zeros_like(cos_y)
    ones = torch.ones_like(cos_y)
    rot_y = torch.stack(
        [
            torch.stack([cos_y, zeros, sin_y], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-sin_y, zeros, cos_y], dim=-1),
        ],
        dim=-2,
    )
    guided_rot6d = mat_to_rot6d(torch.matmul(rot_y, r_hips))
    guided_norm = (guided_rot6d - mean_root_rot) / std_root_rot

    out = pred_clean.clone()
    hm = hard_mask[:, :, 3:9]
    out[:, :, 3:9] = hm * pred_clean[:, :, 3:9] + (1.0 - hm) * guided_norm.to(dtype=pred_clean.dtype)
    return out


def _build_effector_joint_masks(
    joint_names: List[str],
    parents: List[int],
    effector_indices: List[int],
    device: torch.device,
) -> torch.Tensor:
    """Builds per-effector (E, J) rotation masks restricting each handle to its own kinematic chain.

    Intuition:
    - Hips translation is never modified by FK guidance, so the skeleton cannot slide away.
    - Each handle only rotates its own ancestor chain (e.g. Elbow/Shoulder=1.0, Collar=0.65,
      Spine=0.25 for a hand handle; Hip/Knee=1.0 for a foot handle; Neck=1.0, Spine=0.5 for Head).
    """
    num_eff = len(effector_indices)
    num_joints = len(parents)
    masks = torch.zeros((num_eff, num_joints), dtype=torch.float32, device=device)

    for e_idx, eff_name in enumerate(EFFECTOR_NAMES[:num_eff]):
        joint_idx = int(effector_indices[e_idx])
        is_hand = "hand" in eff_name
        is_foot = "foot" in eff_name
        is_head = "head" in eff_name

        # Walk ancestors from the effector's parent up to root (the tip's own rotation doesn't move its origin).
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
                    # Spread gentle torso lean/twist across the 4 stacked spine bones (~0.24 combined).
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


def _make_gaussian_kernel(radius: int, sigma: float, device: torch.device) -> torch.Tensor:
    offsets = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    return torch.exp(-0.5 * (offsets / max(sigma, 1.0)).pow(2)).view(1, 1, -1)


def _prepare_effector_guide(
    effector_targets: Optional[torch.Tensor],   # (1, N, E, 3) canonical meters
    effector_weights: Optional[torch.Tensor],   # (1, N, E) continuous weights in [0, 1]
    joint_names: Optional[List[str]],
    parents: Optional[List[int]],
    offsets_m: Optional[torch.Tensor],
    mean: Optional[torch.Tensor],
    std: Optional[torch.Tensor],
    device: torch.device,
) -> Optional[dict]:
    """Precomputes per-effector chain masks and smoothing kernels once before the ODE loop."""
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

    eff_w = effector_weights.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    active_effs = [e for e in range(eff_w.shape[-1]) if float(eff_w[..., e].max().item()) > 1e-4]
    if not active_effs:
        return None

    eff_indices = resolve_effector_indices(joint_names)
    joint_masks = _build_effector_joint_masks(joint_names, parents, eff_indices, device)

    # Multi-frame handles carry their own user ease-in/out curve (polished by a unit-sum low-pass filter
    # applied strictly to Δrot = rot_guided - rot_prior so base motion is never blurred); single-frame
    # impulse pins (Start == End) keep a wider fallback bell (radius=10) to avoid 1-frame snaps.
    delta_lpf = _make_gaussian_kernel(radius=4, sigma=1.8, device=device)
    delta_lpf = delta_lpf / delta_lpf.sum()
    return {
        "targets": effector_targets.to(device=device, dtype=torch.float32),
        "weights": eff_w,
        "active_effs": active_effs,
        "eff_indices": eff_indices,
        "joint_masks": joint_masks,
        "parents": list(parents),
        "offsets_m": offsets_m.to(device=device, dtype=torch.float32),
        "mean": mean.to(device=device, dtype=torch.float32).view(1, 1, -1),
        "std": std.to(device=device, dtype=torch.float32).view(1, 1, -1),
        "delta_lpf": delta_lpf,
        "delta_lpf_pad": 4,
        "point_kernel": _make_gaussian_kernel(radius=10, sigma=4.5, device=device),
        "point_pad": 10,
    }


def _smooth_temporal_update(delta: torch.Tensor, active_frames: torch.Tensor, kernel: torch.Tensor, pad: int) -> torch.Tensor:
    """Temporally smooths sparse updates while normalizing by overlapping active-frame density."""
    # delta: (1, N, C), active_frames: (1, N) in [0, 1]
    d_t = delta.transpose(1, 2)  # (1, C, N)
    d_pad = F.pad(d_t, (pad, pad), mode="replicate")
    k_d = kernel.expand(d_t.shape[1], 1, -1)
    smoothed = F.conv1d(d_pad, k_d, groups=d_t.shape[1]).transpose(1, 2)

    a_pad = F.pad(active_frames.unsqueeze(1), (pad, pad), mode="constant", value=0.0)
    density = F.conv1d(a_pad, kernel).squeeze(1).clamp(min=1.0)
    return smoothed / density.unsqueeze(-1)


def _lowpass_delta(delta: torch.Tensor, kernel: torch.Tensor, pad: int) -> torch.Tensor:
    """Applies a unit-sum zero-phase Gaussian filter along time to remove high-frequency IK buzz."""
    d_t = delta.transpose(1, 2)  # (1, C, N)
    d_pad = F.pad(d_t, (pad, pad), mode="replicate")
    k_d = kernel.expand(d_t.shape[1], 1, -1)
    return F.conv1d(d_pad, k_d, groups=d_t.shape[1]).transpose(1, 2)


def _apply_effector_fk_guidance(
    pred_clean: torch.Tensor,   # (1, N, D) predicted clean clip (normalized)
    hard_mask: torch.Tensor,    # (1, N, D) 1.0 on hard-locked keyframe channels
    progress: float,            # current ODE progress t in [0, 1)
    guide: dict,
    ode_compound_horizon: float = 6.0,
    jac_damping: float = 5e-3,
    max_rot_delta: float = 0.35,
) -> torch.Tensor:
    """Steers pred_clean toward 3D effector handles using per-frame ease-in/out weights.

    Intuition:
    - Operates directly in UNNORMALIZED rot6d space (never Hips translation) so sideways shoulder
      abduction and forward arm swing have identical rotational leverage instead of being skewed
      by walking-dataset std^2. Re-projects updated rotations onto exact SO(3).
    - De-compounded per-step rate:
          w_step = 1 - (1 - 0.99 * w)^(1 / K)
      Because guidance runs across multiple ODE steps, using linear w directly would compound
      even w=0.25 into ~95% pull (turning an ease curve into a flat cliff). Inverting the
      compounding makes the integrated reach faithfully track the user's ease-in/out curve.
    - Heavy lock-in micro-steps run in mid-to-late ODE (0.65 <= t < 0.92), tapering to 1 gentle
      polish step at t >= 0.92, and the total guidance delta Δrot = rot_guided - rot_prior is
      low-pass filtered along time so high-frequency buzz is removed without blurring base motion.
    """
    if progress < 0.05:
        return pred_clean

    # Ramp in by t=0.35, lock in strongly during [0.65, 0.92), and polish cleanly on the final step.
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

    unnorm = pred_clean.detach().float() * std + mean
    root_pos = unnorm[..., :3]  # Held strictly fixed — FK guidance never slides the root.
    rot6d_prior = unnorm[..., 3:rot_end].reshape(1, -1, num_joints, 6)
    rot6d = rot6d_prior.clone()
    free_rot = (1.0 - hard_mask.float()[..., 3:rot_end]).reshape(1, -1, num_joints, 6)

    with torch.enable_grad():
        for _ in range(inner_steps):
            rot_var = rot6d.detach().requires_grad_(True)
            world_pos, _ = forward_kinematics(root_pos, rot6d_to_mat(rot_var), parents, offsets_m)

            total_step = torch.zeros_like(rot6d)
            for e_idx in guide["active_effs"]:
                j_idx = guide["eff_indices"][e_idx]
                w_e = guide["weights"][:, :, e_idx]                    # (1, N) in [0, 1]
                active_e = (w_e > 1e-4).float()                        # (1, N)
                err_vec = world_pos[:, :, j_idx, :] - guide["targets"][:, :, e_idx, :]
                err_sq = (err_vec * err_vec).sum(dim=-1)               # (1, N) m^2
                loss_e = 0.5 * (err_sq * active_e).sum()
                if float(loss_e.item()) < 1e-7:
                    continue

                (grad_rot,) = torch.autograd.grad(loss_e, rot_var, retain_graph=True)
                # Restrict gradient strictly to this effector's ancestor joints and unlocked channels.
                chain_m = guide["joint_masks"][e_idx].view(1, 1, num_joints, 1) * free_rot
                g_masked = grad_rot * chain_m

                # De-compound per-frame weight so multi-step ODE integration preserves ease-in/out curves.
                w_step = 1.0 - (1.0 - 0.99 * w_e).pow(1.0 / ode_compound_horizon)
                g_norm_sq = (g_masked * g_masked).sum(dim=(-2, -1), keepdim=True)
                err_sq_4d = err_sq.unsqueeze(-1).unsqueeze(-1)
                lm_step = (0.5 * schedule_scale * w_step.unsqueeze(-1).unsqueeze(-1)) * err_sq_4d / (
                    g_norm_sq + jac_damping * err_sq_4d + 1e-8
                )
                frame_delta = (-lm_step * g_masked) * active_e.unsqueeze(-1).unsqueeze(-1)
                frame_delta = frame_delta.clamp(-max_rot_delta, max_rot_delta)

                delta_flat = frame_delta.reshape(1, -1, 6 * num_joints)
                if int(active_e.sum().item()) <= 1:
                    smooth_flat = _smooth_temporal_update(
                        delta_flat, active_e, guide["point_kernel"], guide["point_pad"]
                    )
                else:
                    smooth_flat = _lowpass_delta(delta_flat, guide["delta_lpf"], guide["delta_lpf_pad"])
                total_step = total_step + smooth_flat.reshape(1, -1, num_joints, 6)

            # Update unlocked rotations and re-project onto SO(3) so rot6d stays strictly orthonormal.
            updated_rot = rot6d + total_step.clamp(-max_rot_delta, max_rot_delta) * free_rot
            rot6d = free_rot * mat_to_rot6d(rot6d_to_mat(updated_rot)) + (1.0 - free_rot) * rot6d

    # Low-pass filter the net guidance delta Δrot = rot6d - rot6d_prior along time to eliminate buzz
    # without blurring the Transformer's underlying motion or locked keyframes.
    net_delta = (rot6d - rot6d_prior).reshape(1, -1, 6 * num_joints)
    smooth_delta = _lowpass_delta(net_delta, guide["delta_lpf"], guide["delta_lpf_pad"]).reshape(
        1, -1, num_joints, 6
    )
    rot6d_clean = free_rot * mat_to_rot6d(rot6d_to_mat(rot6d_prior + smooth_delta)) + (1.0 - free_rot) * rot6d_prior

    rot_norm = (rot6d_clean.reshape(1, -1, 6 * num_joints) - mean[..., 3:rot_end]) / std[..., 3:rot_end]
    out = pred_clean.clone()
    out[..., 3:rot_end] = rot_norm.to(dtype=pred_clean.dtype)
    return out


@torch.no_grad()
def sample_inbetween_clip(
    inbetweener: KeyframeInbetweener,
    target_poses_norm: torch.Tensor,    # (1, N, D)
    weight_mask: torch.Tensor,          # (1, N, D) continuous weights in [0, 1]
    cfg_scale: float = 1.75,
    steps: int = 20,
    seed: int = 42,
    style_vec: Optional[torch.Tensor] = None,   # (1, K) or (1, N, K) continuous motion style coords
    style_mask: Optional[torch.Tensor] = None,  # (1, K) or (1, N, K) active axis mask in [0, 1]
    path_xz_m: Optional[torch.Tensor] = None,   # (1, M, 2) canonical planned root XZ path in meters
    mean_xz: Optional[torch.Tensor] = None,     # (2,) root [X, Z] normalization mean
    std_xz: Optional[torch.Tensor] = None,      # (2,) root [X, Z] normalization std
    corridor_radius_m: Union[float, torch.Tensor] = 0.06,
    path_guide_strength: float = 0.75,
    pace_deadzone_m: float = 0.15,
    pace_guide_strength: float = 0.45,
    pace_weights: Optional[torch.Tensor] = None,  # (1, N, 1) per-frame pacing weight in [0, 1]
    path_yaw_rad: Optional[torch.Tensor] = None,  # (1, N) canonical target pelvis yaw (rad)
    path_yaw_weights: Optional[torch.Tensor] = None,  # (1, N, 1) per-frame yaw weight in [0, 1]
    yaw_guide_strength: float = 0.0,
    effector_targets: Optional[torch.Tensor] = None,  # (1, N, E, 3) canonical 3D handle coords (m)
    effector_weights: Optional[torch.Tensor] = None,  # (1, N, E) continuous handle weights in [0, 1]
    joint_names: Optional[List[str]] = None,
    parents: Optional[List[int]] = None,
    offsets_m: Optional[torch.Tensor] = None,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Generates a clean motion clip by integrating the Flow Matching ODE from t=0 (noise) to t=1 (motion).

    Intuition of Flow Matching sampling:
    - During training, the model saw straight-line blends x_t = (1 - t) * noise + t * clean_clip
      and learned to predict the clean destination x_1 ('pred_clean') from any x_t.
    - At inference, we start at t=0 with Gaussian noise on all unconstrained/soft channels, while
      hard-locked keyframe channels (weight == 1.0) stay pinned to target_poses_norm throughout.
    - At each step t -> t + dt:
        1. Predict the clean finished clip 'pred_clean' (optionally amplified with style CFG).
        2. Pin hard-locked keyframe channels (exact projection in root/rotation space).
        3. Apply optional ODE steering to 'pred_clean':
           3a. Floor path corridor & pacing on root (X, Z), fading out by t=0.70.
           3b. Masked FK guidance for 3D effector handles on limb/spine rotations (active t >= 0.05).
        4. Step along the straight-line velocity v = (pred_clean - x_t) / (1 - t) toward clean motion.
    """
    device = target_poses_norm.device
    rng = torch.Generator(device=device).manual_seed(seed)

    # Hard locks (w == 1) are pinned directly at every step; soft (0 < w < 1) and free channels flow from noise.
    hard_mask = (weight_mask >= 0.999).float()
    noise = torch.randn(target_poses_norm.shape, generator=rng, device=device)
    current_clip = hard_mask * target_poses_norm + (1.0 - hard_mask) * noise

    # Prepare continuous style conditioning and decide whether Classifier-Free Guidance is active.
    cond_vec = (
        torch.zeros((1, inbetweener.style_dim), dtype=torch.float32, device=device)
        if style_vec is None
        else style_vec.to(device=device, dtype=torch.float32)
    )
    zeros = torch.zeros_like(cond_vec)
    cond_mask = zeros if style_mask is None else style_mask.to(device=device, dtype=torch.float32)
    use_cfg = abs(cfg_scale - 1.0) > 1e-4 and bool((cond_mask > 1e-4).any().item())

    # Precompute optional floor path-corridor and 3D effector-FK guidance metadata once before the loop.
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
        device=device,
        dtype=target_poses_norm.dtype,
    )
    use_yaw_guide = (
        path_yaw_rad is not None
        and mean is not None
        and std is not None
        and yaw_guide_strength > 0.0
    )
    if use_yaw_guide:
        target_yaw_t = path_yaw_rad.to(device=device, dtype=torch.float32)
        yaw_w_t = (
            path_yaw_weights.to(device=device, dtype=torch.float32)
            if path_yaw_weights is not None
            else torch.ones((1, target_poses_norm.shape[1], 1), device=device, dtype=torch.float32)
        )
        mean_root_rot_t = mean[3:9].to(device=device, dtype=torch.float32).view(1, 1, 6)
        std_root_rot_t = std[3:9].to(device=device, dtype=torch.float32).view(1, 1, 6)

    effector_guide = _prepare_effector_guide(
        effector_targets=effector_targets,
        effector_weights=effector_weights,
        joint_names=joint_names,
        parents=parents,
        offsets_m=offsets_m,
        mean=mean,
        std=std,
        device=device,
    )

    step_size = 1.0 / steps
    for step_idx in range(steps):
        progress_scalar = step_idx * step_size
        progress_tensor = torch.tensor([progress_scalar], dtype=torch.float32, device=device)

        # 1. Estimate the finished clean clip x_1 from the current noisy state x_t.
        pred_clean = _predict_clean_clip(
            inbetweener=inbetweener,
            current_clip=current_clip,
            target_poses_norm=target_poses_norm,
            weight_mask=weight_mask,
            progress=progress_tensor,
            cond_vec=cond_vec,
            cond_mask=cond_mask,
            zeros=zeros,
            cfg_scale=cfg_scale,
            use_cfg=use_cfg,
        )

        # 2. Enforce exact hard-locked keyframes (direct projection before guidance & Euler step).
        pred_clean = hard_mask * target_poses_norm + (1.0 - hard_mask) * pred_clean

        # 3a. Optional early-ODE path guidance: steer root XZ & pelvis yaw, fading out by t=0.70..0.72.
        if path_guide is not None:
            pred_clean = _apply_path_corridor_guidance(pred_clean, hard_mask, progress_scalar, path_guide)
        if use_yaw_guide:
            pred_clean = _apply_path_yaw_guidance(
                pred_clean,
                hard_mask,
                progress_scalar,
                target_yaw_t,
                yaw_w_t,
                mean_root_rot_t,
                std_root_rot_t,
                yaw_guide_strength,
            )

        # 3b. Optional Masked ODE FK guidance: steer limb/spine rotations toward 3D handles without sliding Hips.
        if effector_guide is not None:
            pred_clean = _apply_effector_fk_guidance(pred_clean, hard_mask, progress_scalar, effector_guide)

        # 4. Flow Matching Euler step: move x_t a fraction dt / (1 - t) toward the predicted clean clip.
        flow_velocity = (pred_clean - current_clip) / max(1.0 - progress_scalar, 1e-5)
        current_clip = current_clip + step_size * flow_velocity
        current_clip = hard_mask * target_poses_norm + (1.0 - hard_mask) * current_clip

    return current_clip


def export_tensor_to_bvh(
    motion_features: torch.Tensor,
    dataset_pkg: dict,
    out_path: Path,
    apply_ik: bool = False,
    locked_frames: tuple = (0, -1),
) -> None:
    """Converts un-normalized (N, D) tensor back to BVH, optionally applying 2-bone foot-lock IK."""
    num_joints = len(dataset_pkg["parents"])
    fps = float(dataset_pkg.get("fps", 30.0))
    root_pos_m = motion_features[:, :3].cpu().numpy()
    rot6d = motion_features[:, 3 : 3 + 6 * num_joints].reshape(-1, num_joints, 6)
    local_rots = rot6d_to_mat(rot6d).cpu().numpy()

    if apply_ik and motion_features.shape[0] >= 4:
        pred_contacts = motion_features[:, 3 + 6 * num_joints :].clamp(0.0, 1.0).cpu().numpy()
        root_pos_m, local_rots = apply_foot_lock_ik(
            root_pos_m=root_pos_m,
            local_rots=local_rots,
            pred_contacts=pred_contacts,
            joint_names=dataset_pkg["joint_names"],
            parents=dataset_pkg["parents"],
            offsets_m=dataset_pkg["offsets_m"].cpu().numpy(),
            foot_indices=dataset_pkg["foot_indices"],
            locked_frames=locked_frames,
            blend_frames=4,
            fps=fps,
        )

    write_bvh(
        out_path,
        dataset_pkg["header_text"],
        dataset_pkg["channels"],
        dataset_pkg["rot_orders"],
        root_pos_m / dataset_pkg["scale_to_m"],
        local_rots,
        frame_time=1.0 / fps,
    )
