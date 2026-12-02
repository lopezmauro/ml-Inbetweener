import math
from pathlib import Path
from typing import Optional, Sequence, Union
import torch

from core.bvh_io import rot6d_to_mat, write_bvh
from core.model import KeyframeInbetweener
from inference.foot_ik import apply_foot_lock_ik


def load_inbetweener_from_checkpoint(checkpoint: dict, device: torch.device) -> KeyframeInbetweener:
    """Instantiates and loads a Flat Temporal Fourier KeyframeInbetweener checkpoint (v3 or v4 handles)."""
    arch = checkpoint.get("arch", "")
    if arch not in ("flat_temporal_v3_fourier", "flat_temporal_v4_handles"):
        raise RuntimeError(
            f"Incompatible checkpoint arch='{arch}'. Expected 'flat_temporal_v3_fourier' or 'flat_temporal_v4_handles'."
        )
    model = KeyframeInbetweener(
        feat_dim=int(checkpoint["feat_dim"]),
        style_dim=int(checkpoint["style_dim"]),
        d_model=int(checkpoint.get("d_model", 384)),
        n_layers=int(checkpoint.get("n_layers", 6)),
        n_heads=int(checkpoint.get("n_heads", 6)),
        mlp_ratio=float(checkpoint.get("mlp_ratio", 4.0)),
        max_time_dist=int(checkpoint.get("max_time_dist", 16)),
        num_effectors=int(checkpoint.get("num_effectors", 0)),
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
    effector_targets: Optional[torch.Tensor] = None,  # (1, N, E, 3) canonical 3D handle coords (m)
    effector_weights: Optional[torch.Tensor] = None,  # (1, N, E) continuous handle weights in [0, 1]
    path_xz_m: Optional[torch.Tensor] = None,   # (1, M, 2) canonical planned root XZ path in meters
    mean_xz: Optional[torch.Tensor] = None,     # (2,) root [X, Z] normalization mean
    std_xz: Optional[torch.Tensor] = None,      # (2,) root [X, Z] normalization std
    corridor_radius_m: Union[float, torch.Tensor] = 0.06,
    path_guide_strength: float = 0.75,
    pace_deadzone_m: float = 0.15,
    pace_guide_strength: float = 0.45,
    pace_weights: Optional[torch.Tensor] = None,  # (1, N, 1) per-frame pacing weight in [0, 1]
) -> torch.Tensor:
    """Integrates the Flow Matching ODE with continuous per-channel weights, masked style CFG,
    and optional early-ODE XZ path corridor + along-path pacing."""
    device = target_poses_norm.device
    rng = torch.Generator(device=device).manual_seed(seed)

    hard_mask = (weight_mask >= 0.999).float()
    noise = torch.randn(target_poses_norm.shape, generator=rng, device=device)
    current_clip = hard_mask * target_poses_norm + (1.0 - hard_mask) * noise

    cond_vec = (
        torch.zeros((1, inbetweener.style_dim), dtype=torch.float32, device=device)
        if style_vec is None
        else style_vec.to(device=device, dtype=torch.float32)
    )
    zeros = torch.zeros_like(cond_vec)
    cond_mask = zeros if style_mask is None else style_mask.to(device=device, dtype=torch.float32)
    use_cfg = abs(cfg_scale - 1.0) > 1e-4 and bool((cond_mask > 1e-4).any().item())

    use_path_corridor = (
        path_xz_m is not None
        and mean_xz is not None
        and std_xz is not None
        and path_guide_strength > 0.0
    )
    if use_path_corridor:
        path_xz_t = path_xz_m.to(device=device, dtype=target_poses_norm.dtype)
        mean_xz_t = mean_xz.to(device=device, dtype=target_poses_norm.dtype).view(1, 1, 2)
        std_xz_t = std_xz.to(device=device, dtype=target_poses_norm.dtype).view(1, 1, 2)
        corridor_r_t = (
            corridor_radius_m.to(device=device, dtype=target_poses_norm.dtype)
            if isinstance(corridor_radius_m, torch.Tensor)
            else torch.full((1, 1, 1), float(corridor_radius_m), device=device, dtype=target_poses_norm.dtype)
        )
        tan_raw = torch.zeros_like(path_xz_t)
        if path_xz_t.shape[1] >= 2:
            tan_raw[:, 1:-1] = path_xz_t[:, 2:] - path_xz_t[:, :-2]
            tan_raw[:, 0] = path_xz_t[:, 1] - path_xz_t[:, 0]
            tan_raw[:, -1] = path_xz_t[:, -1] - path_xz_t[:, -2]
        tan_norm = torch.linalg.norm(tan_raw, dim=-1, keepdim=True)
        is_moving = tan_norm > 1e-5
        path_tan_t = torch.where(is_moving, tan_raw / tan_norm.clamp(min=1e-5), torch.zeros_like(tan_raw))
        use_along_pace = pace_guide_strength > 0.0 and path_xz_t.shape[1] == target_poses_norm.shape[1]
        pace_w_t = (
            pace_weights.to(device=device, dtype=target_poses_norm.dtype)
            if pace_weights is not None
            else torch.ones((1, target_poses_norm.shape[1], 1), device=device, dtype=target_poses_norm.dtype)
        )
    else:
        use_along_pace = False

    eff_tgt = effector_targets.to(device=device, dtype=torch.float32) if effector_targets is not None else None
    eff_w = effector_weights.to(device=device, dtype=torch.float32) if effector_weights is not None else None
    eff_tgt_cfg = torch.cat([eff_tgt, eff_tgt], dim=0) if (use_cfg and eff_tgt is not None) else None
    eff_w_cfg = torch.cat([eff_w, eff_w], dim=0) if (use_cfg and eff_w is not None) else None

    step_size = 1.0 / steps
    for step_idx in range(steps):
        progress_scalar = step_idx * step_size
        progress_tensor = torch.tensor([progress_scalar], dtype=torch.float32, device=device)

        if use_cfg:
            batched_pred = inbetweener(
                noisy_clip=torch.cat([current_clip, current_clip], dim=0),
                target_poses=torch.cat([target_poses_norm, target_poses_norm], dim=0),
                weight_mask=torch.cat([weight_mask, weight_mask], dim=0),
                denoise_progress=torch.cat([progress_tensor, progress_tensor], dim=0),
                style_vec=torch.cat([cond_vec, zeros], dim=0),
                style_mask=torch.cat([cond_mask, zeros], dim=0),
                effector_targets=eff_tgt_cfg,
                effector_weights=eff_w_cfg,
            )
            pred_styled, pred_unstyled = batched_pred[0:1], batched_pred[1:2]
            pred_clean = pred_unstyled + cfg_scale * (pred_styled - pred_unstyled)
        else:
            pred_clean = inbetweener(
                noisy_clip=current_clip,
                target_poses=target_poses_norm,
                weight_mask=weight_mask,
                denoise_progress=progress_tensor,
                style_vec=cond_vec,
                style_mask=cond_mask,
                effector_targets=eff_tgt,
                effector_weights=eff_w,
            )

        pred_clean = hard_mask * target_poses_norm + (1.0 - hard_mask) * pred_clean

        # Cross-track XZ corridor (fades to 0 over [0.50, 0.70]) + gentle early along-path pacing
        # (fades to 0 over [0.45, 0.65]), leaving the final 30% of steps unguided for crisp foot contacts.
        if use_path_corridor and progress_scalar < 0.70:
            guide_alpha = path_guide_strength if progress_scalar < 0.50 else path_guide_strength * ((0.70 - progress_scalar) / 0.20)
            pred_xz_m = torch.stack([pred_clean[:, :, 0], pred_clean[:, :, 2]], dim=-1) * std_xz_t + mean_xz_t
            closest_xz_m = _project_xz_onto_polyline(pred_xz_m, path_xz_t)
            err_vec = pred_xz_m - closest_xz_m
            err_dist = torch.linalg.norm(err_vec, dim=-1, keepdim=True)
            excess = (err_dist - corridor_r_t).clamp(min=0.0)
            clamped_xz_m = pred_xz_m - err_vec * (excess / err_dist.clamp(min=1e-6))
            guided_xz_m = pred_xz_m + guide_alpha * (clamped_xz_m - pred_xz_m)

            if use_along_pace and progress_scalar < 0.65:
                pace_alpha = pace_guide_strength if progress_scalar < 0.45 else pace_guide_strength * ((0.65 - progress_scalar) / 0.20)
                # Along-tangent pacing when moving; radial pull toward path_xz_t when paused (tan_norm <= 1e-5).
                along_signed = ((guided_xz_m - path_xz_t) * path_tan_t).sum(dim=-1, keepdim=True)
                along_excess = (along_signed.abs() - pace_deadzone_m).clamp(min=0.0)
                along_corr = torch.sign(along_signed) * along_excess * path_tan_t

                pause_delta = guided_xz_m - path_xz_t
                pause_dist = torch.linalg.norm(pause_delta, dim=-1, keepdim=True)
                pause_excess = (pause_dist - pace_deadzone_m).clamp(min=0.0)
                pause_corr = pause_delta * (pause_excess / pause_dist.clamp(min=1e-6))

                pace_corr = torch.where(is_moving, along_corr, pause_corr)
                guided_xz_m = guided_xz_m - (pace_alpha * pace_w_t) * pace_corr

            guided_xz_norm = (guided_xz_m - mean_xz_t) / std_xz_t
            pred_clean = pred_clean.clone()
            pred_clean[:, :, 0] = hard_mask[:, :, 0] * pred_clean[:, :, 0] + (1.0 - hard_mask[:, :, 0]) * guided_xz_norm[:, :, 0]
            pred_clean[:, :, 2] = hard_mask[:, :, 2] * pred_clean[:, :, 2] + (1.0 - hard_mask[:, :, 2]) * guided_xz_norm[:, :, 1]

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
