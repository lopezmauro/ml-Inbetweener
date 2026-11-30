from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

from core.bvh_io import forward_kinematics, rot6d_to_mat

DEFAULT_LOSS_WEIGHTS: Dict[str, float] = {
    "rec": 2.0,
    "fk": 2.0,
    "vel": 1.0,
    "acc": 0.5,
    "rvel": 0.5,
    "foot": 1.5,
    "snap_vel": 1.0,
    "snap_rot": 1.0,
}


def unpack_features(features: torch.Tensor, num_joints: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splits flat clip features (..., D) into (root_pos, rot6d, contacts)."""
    root_pos = features[..., :3]
    rot6d = features[..., 3 : 3 + 6 * num_joints].reshape(*features.shape[:-1], num_joints, 6)
    contacts = features[..., 3 + 6 * num_joints :]
    return root_pos, rot6d, contacts


def _build_keyframe_proximity_weights(
    weight_mask: torch.Tensor, valid_frames: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Boosts velocity/acceleration weights by 5x within +-4 frames of any constrained keyframe."""
    valid_pairs = valid_frames[:, 1:] * valid_frames[:, :-1]
    valid_triples = valid_pairs[:, 1:] * valid_pairs[:, :-1]
    any_constrained = (weight_mask.amax(dim=-1) > 0.05).float()
    near_constrained = F.max_pool1d(any_constrained.unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
    vel_weights = (1.0 + 4.0 * torch.maximum(near_constrained[:, 1:], near_constrained[:, :-1])) * valid_pairs
    acc_weights = (1.0 + 4.0 * near_constrained[:, 1:-1]) * valid_triples
    return valid_pairs, vel_weights, acc_weights


def reconstruction_loss(
    pred_norm: torch.Tensor,
    gt_norm: torch.Tensor,
    valid_frames: torch.Tensor,
    weight: float = DEFAULT_LOSS_WEIGHTS["rec"],
) -> torch.Tensor:
    """Weighted normalized feature MSE across all active (unpadded) frames."""
    if weight <= 0.0:
        return pred_norm.new_zeros(())
    num_valid = valid_frames.sum().clamp(min=1.0)
    raw = ((pred_norm.float() - gt_norm.float()).pow(2) * valid_frames.unsqueeze(-1)).sum() / (
        num_valid * pred_norm.shape[-1]
    )
    return weight * raw


def fk_position_loss(
    pred_world_pos: torch.Tensor,
    gt_world_pos: torch.Tensor,
    valid_frames: torch.Tensor,
    weight: float = DEFAULT_LOSS_WEIGHTS["fk"],
) -> torch.Tensor:
    """Weighted global forward-kinematics joint position MSE in m^2."""
    if weight <= 0.0:
        return pred_world_pos.new_zeros(())
    num_valid = valid_frames.sum().clamp(min=1.0)
    num_joints = pred_world_pos.shape[2]
    raw = ((pred_world_pos - gt_world_pos).pow(2) * valid_frames[:, :, None, None]).sum() / (
        num_valid * num_joints * 3.0
    )
    return weight * raw


def velocity_loss(
    pred_vel_mps: torch.Tensor,
    gt_vel_mps: torch.Tensor,
    vel_weights: torch.Tensor,
    kin_time_scale: torch.Tensor,
    weight: float = DEFAULT_LOSS_WEIGHTS["vel"],
) -> torch.Tensor:
    """Weighted, flow-time-scaled world joint velocity MSE in (m/s)^2."""
    if weight <= 0.0:
        return pred_vel_mps.new_zeros(())
    num_joints = pred_vel_mps.shape[2]
    raw = ((pred_vel_mps - gt_vel_mps).pow(2) * (vel_weights * kin_time_scale[:, None])[:, :, None, None]).sum() / (
        vel_weights.sum().clamp(min=1.0) * num_joints * 3.0
    )
    return weight * raw


def acceleration_loss(
    pred_vel_mps: torch.Tensor,
    gt_vel_mps: torch.Tensor,
    acc_weights: torch.Tensor,
    kin_time_scale: torch.Tensor,
    weight: float = DEFAULT_LOSS_WEIGHTS["acc"],
) -> torch.Tensor:
    """Weighted, flow-time-scaled joint acceleration MSE for smooth ease-in/ease-out motion."""
    if weight <= 0.0:
        return pred_vel_mps.new_zeros(())
    num_joints = pred_vel_mps.shape[2]
    pred_acc = pred_vel_mps[:, 1:] - pred_vel_mps[:, :-1]
    gt_acc = gt_vel_mps[:, 1:] - gt_vel_mps[:, :-1]
    raw = ((pred_acc - gt_acc).pow(2) * (acc_weights * kin_time_scale[:, None])[:, :, None, None]).sum() / (
        acc_weights.sum().clamp(min=1.0) * num_joints * 3.0
    )
    return weight * raw


def rotation_velocity_loss(
    pred_rot_vel: torch.Tensor,
    gt_rot_vel: torch.Tensor,
    vel_weights: torch.Tensor,
    kin_time_scale: torch.Tensor,
    weight: float = DEFAULT_LOSS_WEIGHTS["rvel"],
) -> torch.Tensor:
    """Weighted, flow-time-scaled 6D local rotation velocity MSE."""
    if weight <= 0.0:
        return pred_rot_vel.new_zeros(())
    num_joints = pred_rot_vel.shape[2]
    raw = ((pred_rot_vel - gt_rot_vel).pow(2) * (vel_weights * kin_time_scale[:, None])[:, :, None, None]).sum() / (
        vel_weights.sum().clamp(min=1.0) * num_joints * 6.0
    )
    return weight * raw


def foot_skating_loss(
    pred_world_pos: torch.Tensor,
    gt_contacts: torch.Tensor,
    valid_pairs: torch.Tensor,
    kin_time_scale: torch.Tensor,
    foot_indices: List[int],
    fps: float,
    weight: float = DEFAULT_LOSS_WEIGHTS["foot"],
) -> torch.Tensor:
    """Weighted horizontal foot velocity penalty in (m/s)^2 strictly over planted stance frames."""
    if weight <= 0.0:
        return pred_world_pos.new_zeros(())
    foot_vel_xz = (
        pred_world_pos[:, 1:, foot_indices][:, :, :, [0, 2]]
        - pred_world_pos[:, :-1, foot_indices][:, :, :, [0, 2]]
    ) * fps
    planted = (gt_contacts[:, 1:] > 0.5).float() * (gt_contacts[:, :-1] > 0.5).float() * valid_pairs.unsqueeze(-1)
    raw = (foot_vel_xz.pow(2).sum(dim=-1) * planted * kin_time_scale[:, None, None]).sum() / planted.sum().clamp(min=1.0)
    return weight * raw


def boundary_snap_vel_loss(
    pred_vel_mps: torch.Tensor,
    gt_vel_mps: torch.Tensor,
    weight_mask: torch.Tensor,
    valid_pairs: torch.Tensor,
    weight: float = DEFAULT_LOSS_WEIGHTS["snap_vel"],
) -> torch.Tensor:
    """Undiluted world-velocity seam loss strictly on frame transitions touching hard-locked frames."""
    if weight <= 0.0:
        return pred_vel_mps.new_zeros(())
    num_joints = pred_vel_mps.shape[2]
    any_hard = weight_mask.amax(dim=-1) >= 0.999
    pos_seam = (any_hard[:, 1:] ^ any_hard[:, :-1]).float() * valid_pairs
    raw = ((pred_vel_mps - gt_vel_mps).pow(2) * pos_seam[:, :, None, None]).sum() / (
        pos_seam.sum().clamp(min=1.0) * num_joints * 3.0
    )
    return weight * raw


def boundary_snap_rot_loss(
    pred_rot_vel: torch.Tensor,
    gt_rot_vel: torch.Tensor,
    weight_mask: torch.Tensor,
    valid_pairs: torch.Tensor,
    weight: float = DEFAULT_LOSS_WEIGHTS["snap_rot"],
) -> torch.Tensor:
    """Undiluted per-joint rotation-velocity seam loss strictly on hard-locked bone transitions."""
    if weight <= 0.0:
        return pred_rot_vel.new_zeros(())
    num_joints = pred_rot_vel.shape[2]
    rot6d_end = 3 + 6 * num_joints
    hard_rot = (
        weight_mask[:, :, 3:rot6d_end].reshape(weight_mask.shape[0], weight_mask.shape[1], num_joints, 6).amax(dim=-1)
        >= 0.999
    )
    rot_seam = (hard_rot[:, 1:] ^ hard_rot[:, :-1]).float() * valid_pairs.unsqueeze(-1)
    raw = ((pred_rot_vel - gt_rot_vel).pow(2) * rot_seam.unsqueeze(-1)).sum() / (rot_seam.sum().clamp(min=1.0) * 6.0)
    return weight * raw


def compute_losses(
    pred_norm: torch.Tensor,              # (B, N, D)
    gt_norm: torch.Tensor,                # (B, N, D)
    weight_mask: torch.Tensor,            # (B, N, D) continuous in [0, 1]
    denoise_progress: torch.Tensor,       # (B,) flow progress in [0, 1]
    frame_pad_mask: torch.Tensor,         # (B, N)
    mean: torch.Tensor,
    std: torch.Tensor,
    parents: List[int],
    offsets_m: torch.Tensor,
    foot_indices: List[int],
    fps: float = 30.0,
    loss_weights: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computes total weighted loss and per-term weighted contributions (sum == total)."""
    weights = {**DEFAULT_LOSS_WEIGHTS, **(loss_weights or {})}
    valid_frames = (~frame_pad_mask).float()
    num_joints = len(parents)

    # Scale kinematic smoothing down at noisy t -> 0 so Flow Matching commits to crisp steps.
    kin_time_scale = 0.30 + 0.70 * denoise_progress.float().pow(2)

    # Clamp only hard-locked channels (w == 1) before FK so boundary snaps are directly penalized.
    hard_mask = (weight_mask >= 0.999).float()
    pred_unnorm = (hard_mask * gt_norm.float() + (1.0 - hard_mask) * pred_norm.float()) * std + mean
    gt_unnorm = gt_norm.float() * std + mean

    pred_root, pred_rot6d, _ = unpack_features(pred_unnorm, num_joints)
    gt_root, gt_rot6d, gt_contacts = unpack_features(gt_unnorm, num_joints)
    pred_world_pos, _ = forward_kinematics(pred_root, rot6d_to_mat(pred_rot6d), parents, offsets_m)
    with torch.no_grad():
        gt_world_pos, _ = forward_kinematics(gt_root, rot6d_to_mat(gt_rot6d), parents, offsets_m)

    # Compute finite-difference velocities once and share across kinematic and seam losses.
    valid_pairs, vel_weights, acc_weights = _build_keyframe_proximity_weights(weight_mask, valid_frames)
    pred_vel_mps = (pred_world_pos[:, 1:] - pred_world_pos[:, :-1]) * fps
    gt_vel_mps = (gt_world_pos[:, 1:] - gt_world_pos[:, :-1]) * fps
    pred_rot_vel = (pred_rot6d[:, 1:] - pred_rot6d[:, :-1]) * fps
    gt_rot_vel = (gt_rot6d[:, 1:] - gt_rot6d[:, :-1]) * fps

    l_rec = reconstruction_loss(pred_norm, gt_norm, valid_frames, weight=weights["rec"])
    l_fk = fk_position_loss(pred_world_pos, gt_world_pos, valid_frames, weight=weights["fk"])
    l_vel = velocity_loss(pred_vel_mps, gt_vel_mps, vel_weights, kin_time_scale, weight=weights["vel"])
    l_acc = acceleration_loss(pred_vel_mps, gt_vel_mps, acc_weights, kin_time_scale, weight=weights["acc"])
    l_rvel = rotation_velocity_loss(pred_rot_vel, gt_rot_vel, vel_weights, kin_time_scale, weight=weights["rvel"])
    l_foot = foot_skating_loss(pred_world_pos, gt_contacts, valid_pairs, kin_time_scale, foot_indices, fps, weight=weights["foot"])
    l_snap_vel = boundary_snap_vel_loss(pred_vel_mps, gt_vel_mps, weight_mask, valid_pairs, weight=weights["snap_vel"])
    l_snap_rot = boundary_snap_rot_loss(pred_rot_vel, gt_rot_vel, weight_mask, valid_pairs, weight=weights["snap_rot"])

    total_loss = l_rec + l_fk + l_vel + l_acc + l_rvel + l_foot + l_snap_vel + l_snap_rot
    return total_loss, {
        "rec": l_rec.item(),
        "fk": l_fk.item(),
        "vel": l_vel.item(),
        "acc": l_acc.item(),
        "rvel": l_rvel.item(),
        "foot": l_foot.item(),
        "snap": (l_snap_vel + l_snap_rot).item(),
    }
