import argparse
import math
import sys
from pathlib import Path
from typing import List, Tuple
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import forward_kinematics, mat_to_rot6d, rot6d_to_mat
from core.model import (
    JOINT_FEAT_DIM,
    KeyframeInbetweener,
    build_joint_metadata,
    compute_skeleton_graph_distances,
    pack_flat_to_joint_tokens,
    unpack_joint_tokens_to_flat,
)


def build_valid_channel_mask(
    num_joints: int, foot_indices: List[int], device: torch.device
) -> torch.Tensor:
    """Marks active slots in (1, 1, J, 10): rot6d on all joints, root XYZ on joint 0, contact on feet."""
    valid_mask = torch.zeros((1, 1, num_joints, JOINT_FEAT_DIM), dtype=torch.float32, device=device)
    valid_mask[:, :, :, 0:6] = 1.0
    valid_mask[:, :, 0, 6:9] = 1.0
    for foot_idx in foot_indices:
        if 0 <= foot_idx < num_joints:
            valid_mask[:, :, foot_idx, 9] = 1.0
    return valid_mask


def build_body_group_masks(
    joint_names: List[str], device: torch.device
) -> Tuple[torch.Tensor, List[int], List[float], List[int]]:
    """Groups bones to match the Blender UI sliders and identifies upper-body bones safe to augment."""
    num_joints = len(joint_names)
    # 6 groups matching UI: 0=spine, 1=head, 2=left_arm, 3=right_arm, 4=left_leg, 5=right_leg.
    group_masks = torch.zeros((6, num_joints), dtype=torch.bool, device=device)
    upper_indices: List[int] = []
    upper_max_rad: List[float] = []
    shoulder_indices: List[int] = []

    for joint_idx, name in enumerate(joint_names):
        low = name.lower()
        is_left = "left" in low
        is_right = "right" in low
        is_head = "neck" in low or "head" in low
        is_arm = any(k in low for k in ("collar", "shoulder", "arm", "elbow", "wrist", "hand"))
        is_leg = any(k in low for k in ("hip", "thigh", "upleg", "knee", "ankle", "foot", "toe")) and low != "hips"

        if is_head:
            group_masks[1, joint_idx] = True
            upper_indices.append(joint_idx)
            upper_max_rad.append(math.radians(30.0))
        elif is_arm and is_left:
            group_masks[2, joint_idx] = True
            upper_indices.append(joint_idx)
            arm_deg = 105.0 if "shoulder" in low else (85.0 if "elbow" in low else 40.0)
            upper_max_rad.append(math.radians(arm_deg))
            if "shoulder" in low:
                shoulder_indices.append(joint_idx)
        elif is_arm and is_right:
            group_masks[3, joint_idx] = True
            upper_indices.append(joint_idx)
            arm_deg = 105.0 if "shoulder" in low else (85.0 if "elbow" in low else 40.0)
            upper_max_rad.append(math.radians(arm_deg))
            if "shoulder" in low:
                shoulder_indices.append(joint_idx)
        elif is_leg and is_left:
            group_masks[4, joint_idx] = True
        elif is_leg and is_right:
            group_masks[5, joint_idx] = True
        else:
            group_masks[0, joint_idx] = True
            # Augment spine/chest bends (skip root Hips so leg stance and foot contacts stay exact).
            if joint_idx > 0:
                upper_indices.append(joint_idx)
                upper_max_rad.append(math.radians(28.0))

    return group_masks, upper_indices, upper_max_rad, shoulder_indices


def axis_angle_to_rot_matrix(axis: torch.Tensor, angle_rad: torch.Tensor) -> torch.Tensor:
    """Vectorized Rodrigues formula mapping unit axis (..., 3) and angle (..., 1) to (..., 3, 3)."""
    unit_axis = F.normalize(axis, dim=-1, eps=1e-6)
    ux, uy, uz = unit_axis.unbind(-1)
    zeros = torch.zeros_like(ux)
    # Build skew-symmetric cross-product matrix K for batched rotation.
    skew = torch.stack(
        [
            torch.stack([zeros, -uz, uy], dim=-1),
            torch.stack([uz, zeros, -ux], dim=-1),
            torch.stack([-uy, ux, zeros], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device).expand_as(skew)
    sin_a = torch.sin(angle_rad).unsqueeze(-1)
    one_minus_cos = (1.0 - torch.cos(angle_rad)).unsqueeze(-1)
    return eye + sin_a * skew + one_minus_cos * torch.matmul(skew, skew)


def compute_aug_curriculum(
    epoch: int, total_epochs: int, target_aug_prob: float
) -> Tuple[float, float]:
    """Schedules augmentation: pure mocap warmup -> linear ramp -> steady refinement."""
    if target_aug_prob <= 0.0:
        return 0.0, 0.0
    warmup_end = max(1, int(round(total_epochs * 0.16)))
    ramp_end = max(warmup_end + 1, int(round(total_epochs * 0.50)))
    if epoch <= warmup_end:
        return 0.0, 0.0
    if epoch < ramp_end:
        alpha = (epoch - warmup_end) / float(ramp_end - warmup_end)
        return target_aug_prob * alpha, 0.25 + 0.75 * alpha
    return target_aug_prob, 1.0


def augment_clips_with_smooth_pose_edits(
    raw_clips: torch.Tensor,              # (B, N, D_flat) unnormalized clips
    joint_weights: torch.Tensor,          # (B, N, J, 10) continuous constraint weights
    num_joints: int,
    anchor_frames: torch.Tensor,          # (B,) constrained keyframe index to center edits on
    upper_indices: List[int],
    upper_max_rad: List[float],
    shoulder_indices: List[int],
    aug_prob: float = 0.35,
    angle_scale: float = 1.0,
) -> torch.Tensor:
    """Applies smooth Gaussian-windowed upper-body offsets strictly to joints constrained at
    anchor_frames so unlocked arms always retain natural mocap counter-swing logic."""
    if not upper_indices or aug_prob <= 0.0 or angle_scale <= 0.0:
        return raw_clips

    device = raw_clips.device
    batch_size, max_frames, _ = raw_clips.shape
    apply_aug = torch.rand(batch_size, device=device) < aug_prob
    if not apply_aug.any():
        return raw_clips

    augmented = raw_clips.clone()
    rot6d_end = 3 + 6 * num_joints
    local_rot6d = augmented[:, :, 3:rot6d_end].reshape(batch_size, max_frames, num_joints, 6)

    # Always center edits on an actual constrained keyframe with a smooth 16..50 frame bell curve.
    center_frame = anchor_frames.float()
    sigma_frames = torch.empty(batch_size, device=device).uniform_(8.0, 24.0)
    frame_grid = torch.arange(max_frames, device=device, dtype=torch.float32).unsqueeze(0)
    envelope = torch.exp(-0.5 * ((frame_grid - center_frame.unsqueeze(1)) / sigma_frames.unsqueeze(1)).pow(2))
    envelope = envelope * apply_aug.float().unsqueeze(1)  # (B, N)

    upper_idx_t = torch.tensor(upper_indices, dtype=torch.long, device=device)
    max_rad_t = torch.tensor(upper_max_rad, dtype=torch.float32, device=device) * angle_scale
    num_upper = len(upper_indices)

    # Select 2..5 upper-body joints (35% co-selecting both shoulders), gated by active constraints.
    joint_scores = torch.rand((batch_size, num_upper), device=device)
    num_pick = torch.randint(2, min(6, num_upper + 1), (batch_size, 1), device=device)
    ranks = joint_scores.argsort(dim=1).argsort(dim=1)
    selected_upper = ranks < num_pick

    if len(shoulder_indices) == 2:
        both_arms = torch.rand(batch_size, device=device) < 0.35
        for sh_idx in shoulder_indices:
            pos_in_upper = upper_indices.index(sh_idx)
            selected_upper[:, pos_in_upper] = selected_upper[:, pos_in_upper] | both_arms

    # Gate strictly to joints actually weighted (w > 0.05) at anchor_frame so w == 0 arms stay natural.
    batch_arange = torch.arange(batch_size, device=device)
    anchor_rot_w = joint_weights[batch_arange, anchor_frames, :, 0:6].amax(dim=-1)
    selected_upper = selected_upper & (anchor_rot_w[:, upper_idx_t] > 0.05)

    # Sample random 3D axis and angle per selected joint, scaled by the smooth temporal envelope.
    rand_axes = torch.randn((batch_size, 1, num_upper, 3), device=device).expand(batch_size, max_frames, num_upper, 3)
    base_angles = (torch.rand((batch_size, num_upper), device=device) * 2.0 - 1.0) * max_rad_t.unsqueeze(0)
    base_angles = base_angles * selected_upper.float()
    timed_angles = (base_angles.unsqueeze(1) * envelope.unsqueeze(-1)).unsqueeze(-1)  # (B, N, U, 1)

    delta_mats = axis_angle_to_rot_matrix(rand_axes, timed_angles)  # (B, N, U, 3, 3)
    orig_upper_mats = rot6d_to_mat(local_rot6d[:, :, upper_idx_t, :])
    aug_upper_mats = torch.matmul(delta_mats, orig_upper_mats)
    local_rot6d[:, :, upper_idx_t, :] = mat_to_rot6d(aug_upper_mats)

    augmented[:, :, 3:rot6d_end] = local_rot6d.reshape(batch_size, max_frames, 6 * num_joints)
    return augmented


def _sample_continuous_weights(
    shape: tuple, device: torch.device, free_prob: float, hard_prob: float
) -> torch.Tensor:
    """Samples weights mixing 0 (free), 1 (hard lock), and continuous soft values in [0.2, 0.92]."""
    roll = torch.rand(shape, device=device)
    soft_vals = torch.empty(shape, device=device).uniform_(0.20, 0.92)
    weights = torch.where(roll < free_prob, torch.zeros_like(roll), soft_vals)
    weights = torch.where(roll >= (1.0 - hard_prob), torch.ones_like(roll), weights)
    return weights


def sample_training_masks_and_weights(
    batch_size: int,
    max_frames: int,
    num_joints: int,
    foot_indices: List[int],
    group_masks: torch.Tensor,            # (6, J) bool
    valid_channel_mask: torch.Tensor,     # (1, 1, J, 10)
    min_frames: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Samples variable clip lengths and continuous per-joint weights (B, N, J, 10) in [0, 1]:
      - 20%: Start + End full-body hard locks only
      - 25%: Start + End + 1..3 interior full-body keyframes (hard or soft continuous weight)
      - 40%: Start + End + 1..3 interior partial-body (per-group or per-bone) mixed weights
      - 15%: Start + End + 2..4 interior root-position-only (XYZ) sparse handles
    """
    low_len = min(max(min_frames, 12), max_frames)
    rand_lengths = torch.randint(low_len, max_frames + 1, (batch_size,), device=device)
    use_full = torch.rand(batch_size, device=device) < 0.25
    clip_lengths = torch.where(use_full, torch.full_like(rand_lengths, max_frames), rand_lengths)

    frame_grid = torch.arange(max_frames, device=device).unsqueeze(0)
    frame_pad_mask = frame_grid >= clip_lengths.unsqueeze(1)

    # Lock 1 frame (65%) or 2..4 frames (35%) at both start and active clip end.
    max_end_lock = (clip_lengths // 4).clamp(min=1, max=4)
    raw_start = torch.where(
        torch.rand(batch_size, device=device) < 0.65,
        torch.ones(batch_size, dtype=torch.long, device=device),
        torch.randint(2, 5, (batch_size,), device=device),
    )
    raw_end = torch.where(
        torch.rand(batch_size, device=device) < 0.65,
        torch.ones(batch_size, dtype=torch.long, device=device),
        torch.randint(2, 5, (batch_size,), device=device),
    )
    num_start_locked = torch.minimum(raw_start, max_end_lock)
    num_end_locked = torch.minimum(raw_end, max_end_lock)

    start_mask = frame_grid < num_start_locked.unsqueeze(1)
    end_mask = (frame_grid >= (clip_lengths - num_end_locked).unsqueeze(1)) & (~frame_pad_mask)
    boundary_mask = start_mask | end_mask

    joint_weights = torch.zeros((batch_size, max_frames, num_joints, JOINT_FEAT_DIM), device=device)
    joint_weights[boundary_mask] = 1.0

    # Sample up to 4 candidate interior frames per clip in one vectorized GPU pass (zero CPU syncs).
    max_slots = 4
    mode_roll = torch.rand(batch_size, device=device)
    interior_span = (clip_lengths - num_start_locked - num_end_locked).clamp(min=1)
    cand_frames = (
        num_start_locked.unsqueeze(1)
        + (torch.rand((batch_size, max_slots), device=device) * interior_span.unsqueeze(1)).long()
    ).clamp(max=max_frames - 1)

    is_full_mid = (mode_roll >= 0.20) & (mode_roll < 0.45)
    is_partial_mid = (mode_roll >= 0.45) & (mode_roll < 0.85)
    is_root_mid = mode_roll >= 0.85

    num_kfs = torch.zeros(batch_size, dtype=torch.long, device=device)
    num_kfs = torch.where(is_full_mid | is_partial_mid, torch.randint(1, 4, (batch_size,), device=device), num_kfs)
    num_kfs = torch.where(is_root_mid, torch.randint(2, 5, (batch_size,), device=device), num_kfs)
    slot_active = torch.arange(max_slots, device=device).unsqueeze(0) < num_kfs.unsqueeze(1)  # (B, 4)

    # 1. Full-body interior candidate weights (55% hard lock, 45% uniform soft weight).
    full_hard = torch.rand((batch_size, max_slots), device=device) < 0.55
    full_w = torch.where(full_hard, torch.ones_like(cand_frames, dtype=torch.float32), torch.empty((batch_size, max_slots), device=device).uniform_(0.25, 0.92))
    full_rot_w = full_w.unsqueeze(-1).expand(batch_size, max_slots, num_joints)
    full_root_w = full_w
    full_contact_w = full_hard.float()

    # 2. Partial-body interior candidate weights (75% per UI body group, 25% per individual bone).
    per_bone_w = _sample_continuous_weights((batch_size, max_slots, num_joints), device, free_prob=0.40, hard_prob=0.30)
    per_group_w = _sample_continuous_weights((batch_size, max_slots, 6), device, free_prob=0.35, hard_prob=0.30)
    group_bone_w = (per_group_w.unsqueeze(-1) * group_masks.float()[None, None, :, :]).max(dim=2).values
    use_per_bone = torch.rand((batch_size, max_slots, 1), device=device) < 0.25
    part_rot_w = torch.where(use_per_bone, per_bone_w, group_bone_w)
    part_root_w = _sample_continuous_weights((batch_size, max_slots), device, free_prob=0.30, hard_prob=0.35)

    # Ensure every partial keyframe activates at least one body group or root handle.
    empty_kf = (part_rot_w.amax(dim=-1) < 0.05) & (part_root_w < 0.05)
    fallback_group = group_masks[torch.randint(0, 6, (batch_size, max_slots), device=device)]
    part_rot_w = torch.where(empty_kf.unsqueeze(-1) & fallback_group, torch.ones_like(part_rot_w), part_rot_w)
    part_contact_w = ((part_root_w >= 0.999) & (part_rot_w.amin(dim=-1) >= 0.999)).float()

    # 3. Root-only sparse trajectory handles.
    root_hard = torch.rand((batch_size, max_slots), device=device) < 0.60
    root_only_w = torch.where(root_hard, torch.ones_like(cand_frames, dtype=torch.float32), torch.empty((batch_size, max_slots), device=device).uniform_(0.30, 0.90))

    # Select each clip's active mode and pack into candidate (B, 4, J, 10) weights.
    rot_w = torch.zeros((batch_size, max_slots, num_joints), device=device)
    rot_w = torch.where(is_full_mid[:, None, None], full_rot_w, rot_w)
    rot_w = torch.where(is_partial_mid[:, None, None], part_rot_w, rot_w)

    root_w = torch.zeros((batch_size, max_slots), device=device)
    root_w = torch.where(is_full_mid[:, None], full_root_w, root_w)
    root_w = torch.where(is_partial_mid[:, None], part_root_w, root_w)
    root_w = torch.where(is_root_mid[:, None], root_only_w, root_w)

    contact_w = torch.zeros((batch_size, max_slots), device=device)
    contact_w = torch.where(is_full_mid[:, None], full_contact_w, contact_w)
    contact_w = torch.where(is_partial_mid[:, None], part_contact_w, contact_w)

    cand_weights = torch.zeros((batch_size, max_slots, num_joints, JOINT_FEAT_DIM), device=device)
    cand_weights[:, :, :, 0:6] = rot_w.unsqueeze(-1)
    cand_weights[:, :, 0, 6:9] = root_w.unsqueeze(-1)
    cand_weights[:, :, :, 9] = contact_w.unsqueeze(-1)
    cand_weights = cand_weights * slot_active[:, :, None, None].float()

    # Scatter all 4 candidate slots into the timeline with zero CPU syncs.
    batch_arange = torch.arange(batch_size, device=device)
    for slot_idx in range(max_slots):
        frame_idx = cand_frames[:, slot_idx]
        joint_weights[batch_arange, frame_idx] = torch.maximum(
            joint_weights[batch_arange, frame_idx], cand_weights[:, slot_idx]
        )

    # Pick one representative keyframe per clip so pose augmentation can align directly with it.
    boundary_anchor = torch.where(
        torch.rand(batch_size, device=device) < 0.5,
        torch.zeros(batch_size, dtype=torch.long, device=device),
        clip_lengths - 1,
    )
    use_mid_anchor = (is_full_mid | is_partial_mid) & (torch.rand(batch_size, device=device) < 0.65)
    anchor_frames = torch.where(use_mid_anchor, cand_frames[:, 0], boundary_anchor)

    joint_weights = joint_weights * valid_channel_mask
    joint_weights = joint_weights.masked_fill(frame_pad_mask[:, :, None, None], 0.0)
    return joint_weights, frame_pad_mask, clip_lengths, anchor_frames


def unpack_flat_features(features: torch.Tensor, num_joints: int):
    root_pos = features[..., :3]
    rot6d = features[..., 3 : 3 + 6 * num_joints].reshape(*features.shape[:-1], num_joints, 6)
    contacts = features[..., 3 + 6 * num_joints :]
    return root_pos, rot6d, contacts


def compute_losses(
    pred_joints_norm: torch.Tensor,       # (B, N, J, 10)
    gt_joints_norm: torch.Tensor,         # (B, N, J, 10)
    joint_weights: torch.Tensor,          # (B, N, J, 10) continuous in [0, 1]
    denoise_progress: torch.Tensor,       # (B,) flow progress in [0, 1]
    frame_pad_mask: torch.Tensor,         # (B, N)
    mean: torch.Tensor,                   # (D_flat,)
    std: torch.Tensor,                    # (D_flat,)
    parents: List[int],
    offsets_m: torch.Tensor,
    foot_indices: List[int],
    fps: float = 30.0,
):
    valid_frames = (~frame_pad_mask).float()
    valid_pairs = valid_frames[:, 1:] * valid_frames[:, :-1]
    valid_triples = valid_pairs[:, 1:] * valid_pairs[:, :-1]
    num_valid = valid_frames.sum().clamp(min=1.0)
    num_joints = len(parents)

    # Scale smoothing/foot penalties down at noisy t -> 0 so Flow Matching commits to crisp steps.
    kin_time_scale = 0.20 + 0.80 * denoise_progress.float().pow(2)  # (B,)

    pred_flat_norm = unpack_joint_tokens_to_flat(pred_joints_norm.float(), foot_indices)
    gt_flat_norm = unpack_joint_tokens_to_flat(gt_joints_norm.float(), foot_indices)
    hard_mask_flat = unpack_joint_tokens_to_flat((joint_weights >= 0.999).float(), foot_indices)
    feat_dim = pred_flat_norm.shape[-1]

    # 1. Masked normalized feature reconstruction MSE across all active frames.
    loss_rec = ((pred_flat_norm - gt_flat_norm).pow(2) * valid_frames.unsqueeze(-1)).sum() / (
        num_valid * feat_dim
    )

    # Clamp only hard-locked channels (w == 1) before FK/velocity losses so boundary pops are penalized.
    pred_clamped_norm = hard_mask_flat * gt_flat_norm + (1.0 - hard_mask_flat) * pred_flat_norm
    pred_unnorm = pred_clamped_norm * std + mean
    gt_unnorm = gt_flat_norm * std + mean

    pred_root_pos, pred_rot6d, _ = unpack_flat_features(pred_unnorm, num_joints)
    gt_root_pos, gt_rot6d, gt_contacts = unpack_flat_features(gt_unnorm, num_joints)

    pred_world_pos, _ = forward_kinematics(pred_root_pos, rot6d_to_mat(pred_rot6d), parents, offsets_m)
    with torch.no_grad():
        gt_world_pos, _ = forward_kinematics(gt_root_pos, rot6d_to_mat(gt_rot6d), parents, offsets_m)

    # Boost velocity/acceleration penalties within +-4 frames of ANY hard or soft keyframe.
    any_constrained = (joint_weights.amax(dim=(-2, -1)) > 0.05).float()
    near_constrained = F.max_pool1d(any_constrained.unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
    pair_near = torch.maximum(near_constrained[:, 1:], near_constrained[:, :-1])
    vel_weights = (1.0 + 4.0 * pair_near) * valid_pairs
    acc_weights = (1.0 + 4.0 * near_constrained[:, 1:-1]) * valid_triples

    # 2. Global FK joint position loss (m^2).
    fk_sq_err = (pred_world_pos - gt_world_pos).pow(2) * valid_frames[:, :, None, None]
    loss_fk = fk_sq_err.sum() / (num_valid * num_joints * 3.0)

    # 3. Time-scaled joint velocity loss in (m/s)^2.
    pred_vel_mps = (pred_world_pos[:, 1:] - pred_world_pos[:, :-1]) * fps
    gt_vel_mps = (gt_world_pos[:, 1:] - gt_world_pos[:, :-1]) * fps
    vel_sq_err = (pred_vel_mps - gt_vel_mps).pow(2) * (vel_weights * kin_time_scale[:, None])[:, :, None, None]
    loss_vel = vel_sq_err.sum() / (vel_weights.sum().clamp(min=1.0) * num_joints * 3.0)

    # 4. Time-scaled acceleration loss for smooth ease-in/ease-out curves.
    pred_acc = pred_vel_mps[:, 1:] - pred_vel_mps[:, :-1]
    gt_acc = gt_vel_mps[:, 1:] - gt_vel_mps[:, :-1]
    acc_sq_err = (pred_acc - gt_acc).pow(2) * (acc_weights * kin_time_scale[:, None])[:, :, None, None]
    loss_acc = acc_sq_err.sum() / (acc_weights.sum().clamp(min=1.0) * num_joints * 3.0)

    # 5. Time-scaled 6D rotation-velocity loss.
    pred_rot_vel = (pred_rot6d[:, 1:] - pred_rot6d[:, :-1]) * fps
    gt_rot_vel = (gt_rot6d[:, 1:] - gt_rot6d[:, :-1]) * fps
    rot_vel_sq_err = (pred_rot_vel - gt_rot_vel).pow(2) * (vel_weights * kin_time_scale[:, None])[:, :, None, None]
    loss_rot_vel = rot_vel_sq_err.sum() / (vel_weights.sum().clamp(min=1.0) * num_joints * 6.0)

    # 6. Time-scaled foot-skating loss in (m/s)^2 strictly over planted valid foot frames.
    foot_vel_xz_mps = (
        pred_world_pos[:, 1:, foot_indices, :][:, :, :, [0, 2]]
        - pred_world_pos[:, :-1, foot_indices, :][:, :, :, [0, 2]]
    ) * fps
    planted = (
        (gt_contacts[:, 1:] > 0.5).float()
        * (gt_contacts[:, :-1] > 0.5).float()
        * valid_pairs.unsqueeze(-1)
    )
    loss_foot = (foot_vel_xz_mps.pow(2).sum(dim=-1) * planted * kin_time_scale[:, None, None]).sum() / (
        planted.sum().clamp(min=1.0)
    )

    # 7. Explicit boundary-snap losses strictly on transitions touching a hard-locked frame (undiluted).
    hard_rot = joint_weights[..., 0:6].amax(dim=-1) >= 0.999  # (B, N, J)
    rot_boundary_pair = (hard_rot[:, 1:] ^ hard_rot[:, :-1]).float() * valid_pairs.unsqueeze(-1)
    loss_snap_rot = (
        (pred_rot_vel - gt_rot_vel).pow(2) * rot_boundary_pair.unsqueeze(-1)
    ).sum() / (rot_boundary_pair.sum().clamp(min=1.0) * 6.0)

    any_hard_frame = joint_weights.amax(dim=(-2, -1)) >= 0.999  # (B, N)
    pos_boundary_pair = (any_hard_frame[:, 1:] ^ any_hard_frame[:, :-1]).float() * valid_pairs
    loss_snap_vel = (
        (pred_vel_mps - gt_vel_mps).pow(2) * pos_boundary_pair[:, :, None, None]
    ).sum() / (pos_boundary_pair.sum().clamp(min=1.0) * num_joints * 3.0)

    # Prioritize sharp pose reconstruction (rec + fk) while keeping boundaries snap-free and feet planted.
    total_loss = (
        4.0 * loss_rec
        + 2.0 * loss_fk
        + 0.75 * loss_vel
        + 0.35 * loss_acc
        + 0.35 * loss_rot_vel
        + 0.75 * loss_foot
        + 0.5 * loss_snap_vel
        + 0.5 * loss_snap_rot
    )
    return total_loss, {
        "rec": loss_rec.item(),
        "fk": loss_fk.item(),
        "vel": loss_vel.item(),
        "acc": loss_acc.item(),
        "rvel": loss_rot_vel.item(),
        "foot": loss_foot.item(),
        "snap": (loss_snap_vel + loss_snap_rot).item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_pt", type=Path, default=Path("data/multistyle_poc.pt"))
    parser.add_argument("--out_dir", type=Path, default=Path("checkpoints/multistyle_poc"))
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--n_layers", type=int, default=5)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--mlp_ratio", type=float, default=3.0)
    parser.add_argument("--cfg_drop", type=float, default=0.15)
    parser.add_argument("--aug_prob", type=float, default=0.35, help="Target probability of scheduled upper-body pose augmentation")
    parser.add_argument("--soft_noise_scale", type=float, default=1.5, help="Normalized guide noise scale at w -> 0")
    parser.add_argument("--min_frames", type=int, default=30, help="Minimum active clip length for variable-length training")
    parser.add_argument("--val_every", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    print(f"[Device] {gpu_name} | arch=skeletal_temporal | amp={'bfloat16' if use_amp else 'off'}")

    dataset_pkg = torch.load(args.data_pt, weights_only=False)
    motions, style_ids, is_val = dataset_pkg["motions"], dataset_pkg["style_ids"], dataset_pkg["is_val"]
    parents: List[int] = dataset_pkg["parents"]
    joint_names: List[str] = dataset_pkg["joint_names"]
    foot_indices: List[int] = dataset_pkg["foot_indices"]
    fps = float(dataset_pkg.get("fps", 30.0))
    num_joints = len(parents)

    # Floor only ultra-rigid spine/collar stds (0.05) so leg/shoulder swing keeps full 1.0 variance.
    mean_cpu = dataset_pkg["mean"].clone()
    std_cpu = dataset_pkg["std"].clone()
    std_cpu[:3] = std_cpu[:3].clamp(min=0.05)
    std_cpu[3 : 3 + 6 * num_joints] = std_cpu[3 : 3 + 6 * num_joints].clamp(min=0.05)

    mean = mean_cpu.to(device)
    std = std_cpu.to(device)
    offsets_m = dataset_pkg["offsets_m"].to(device)

    # Keep raw unnormalized train clips so smooth 3D pose augmentation runs cleanly in SO(3) space.
    train_motions_raw = motions[~is_val]
    train_style_ids = style_ids[~is_val]
    val_motions_norm = (motions[is_val] - mean_cpu) / std_cpu
    val_style_ids = style_ids[is_val]

    preload_gpu = device.type == "cuda" and (motions.numel() * 4) < (1024 ** 3)
    if preload_gpu:
        train_motions_raw = train_motions_raw.to(device)
        train_style_ids = train_style_ids.to(device)
        val_motions_norm = val_motions_norm.to(device)
        val_style_ids = val_style_ids.to(device)
        print(f"[FastPath] Preloaded {len(train_motions_raw)} train / {len(val_motions_norm)} val clips on GPU.")

    # Precompute static skeleton graph distances, per-joint metadata, and UI body groups once.
    graph_dist_matrix = compute_skeleton_graph_distances(parents, max_dist=8).to(device)
    joint_metadata = build_joint_metadata(parents, offsets_m, foot_indices).to(device)
    valid_channel_mask = build_valid_channel_mask(num_joints, foot_indices, device)
    group_masks, upper_indices, upper_max_rad, shoulder_indices = build_body_group_masks(joint_names, device)

    num_styles = len(dataset_pkg["style_to_id"])
    max_frames = motions.shape[1]
    feat_dim = motions.shape[-1]
    effective_cfg_drop = 0.0 if num_styles <= 1 else args.cfg_drop

    inbetweener = KeyframeInbetweener(
        num_styles=num_styles,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        max_graph_dist=8,
    ).to(device)
    num_params_m = sum(p.numel() for p in inbetweener.parameters()) / 1e6
    print(f"[Model] Skeletal-Temporal d_model={args.d_model}, layers={args.n_layers}, heads={args.n_heads} ({num_params_m:.2f}M params)")

    optimizer = torch.optim.AdamW(inbetweener.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    num_train = len(train_motions_raw)
    num_val = len(val_motions_norm)
    eff_batch_size = min(args.batch_size, num_train)
    steps_per_epoch = max(num_train // eff_batch_size, 1)
    print(f"[Schedule] batch_size={eff_batch_size} | {steps_per_epoch} steps/epoch | {steps_per_epoch * args.epochs} total steps")

    for epoch in range(1, args.epochs + 1):
        inbetweener.train()
        epoch_train_loss = 0.0
        cur_aug_prob, cur_angle_scale = compute_aug_curriculum(epoch, args.epochs, args.aug_prob)
        perm = torch.randperm(num_train, device=train_motions_raw.device)

        for batch_idx in tqdm(range(steps_per_epoch), desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            batch_ids = perm[batch_idx * eff_batch_size : (batch_idx + 1) * eff_batch_size]
            clean_raw = train_motions_raw[batch_ids].to(device, non_blocking=True)
            style_id = train_style_ids[batch_ids].to(device, non_blocking=True)
            batch_size = clean_raw.shape[0]

            # 1. Sample variable clip lengths and continuous per-joint constraint weights.
            joint_weights, frame_pad_mask, clip_lengths, anchor_frames = sample_training_masks_and_weights(
                batch_size=batch_size,
                max_frames=max_frames,
                num_joints=num_joints,
                foot_indices=foot_indices,
                group_masks=group_masks,
                valid_channel_mask=valid_channel_mask,
                min_frames=args.min_frames,
                device=device,
            )

            # 2. Apply scheduled keyframe-gated upper-body pose edits before normalizing.
            clean_raw = augment_clips_with_smooth_pose_edits(
                raw_clips=clean_raw,
                joint_weights=joint_weights,
                num_joints=num_joints,
                anchor_frames=anchor_frames,
                upper_indices=upper_indices,
                upper_max_rad=upper_max_rad,
                shoulder_indices=shoulder_indices,
                aug_prob=cur_aug_prob,
                angle_scale=cur_angle_scale,
            )
            clean_flat_norm = (clean_raw - mean) / std
            clean_joints = pack_flat_to_joint_tokens(clean_flat_norm, num_joints, foot_indices)

            # 3. Build Flow Matching state: only hard locks (w == 1) are pinned exact; soft/free channels flow.
            hard_mask = (joint_weights >= 0.999).float()
            soft_mask = (joint_weights > 1e-4).float() * (1.0 - hard_mask)

            denoise_progress = torch.rand(batch_size, device=device)
            flow_noise = torch.randn_like(clean_joints) * valid_channel_mask
            interp_joints = (
                (1.0 - denoise_progress[:, None, None, None]) * flow_noise
                + denoise_progress[:, None, None, None] * clean_joints
            )
            noisy_joints = hard_mask * clean_joints + (1.0 - hard_mask) * interp_joints
            noisy_joints = noisy_joints.masked_fill(frame_pad_mask[:, :, None, None], 0.0)

            # 4. Perturb soft-weighted target hints proportionally to (1 - w) so soft sliders blend smoothly.
            guide_noise_std = (1.0 - joint_weights) * args.soft_noise_scale
            noisy_guide = clean_joints + guide_noise_std * torch.randn_like(clean_joints) * valid_channel_mask
            target_joints = hard_mask * clean_joints + soft_mask * noisy_guide
            target_joints = target_joints.masked_fill(frame_pad_mask[:, :, None, None], 0.0)

            drop_style_mask = torch.rand(batch_size, device=device) < effective_cfg_drop
            cond_style_id = torch.where(
                drop_style_mask, torch.full_like(style_id, inbetweener.null_style_id), style_id
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred_joints = inbetweener(
                    noisy_joints=noisy_joints,
                    target_joints=target_joints,
                    joint_weights=joint_weights,
                    denoise_progress=denoise_progress,
                    style_id=cond_style_id,
                    joint_metadata=joint_metadata,
                    graph_dist_matrix=graph_dist_matrix,
                    frame_pad_mask=frame_pad_mask,
                )
            loss, _ = compute_losses(
                pred_joints_norm=pred_joints,
                gt_joints_norm=clean_joints,
                joint_weights=joint_weights,
                denoise_progress=denoise_progress,
                frame_pad_mask=frame_pad_mask,
                mean=mean,
                std=std,
                parents=parents,
                offsets_m=offsets_m,
                foot_indices=foot_indices,
                fps=fps,
            )

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(inbetweener.parameters(), 1.0)
            if torch.isfinite(grad_norm):
                optimizer.step()
            epoch_train_loss += loss.item()

        scheduler.step()
        epoch_train_loss /= steps_per_epoch

        if epoch % args.val_every == 0 or epoch == args.epochs:
            inbetweener.eval()
            val_totals = {"total": 0.0, "rec": 0.0, "fk": 0.0, "vel": 0.0, "acc": 0.0, "rvel": 0.0, "foot": 0.0, "snap": 0.0}
            val_batches = 0
            val_rng = torch.Generator(device=device).manual_seed(1234)
            with torch.no_grad():
                for start_i in range(0, num_val, args.batch_size):
                    clean_flat = val_motions_norm[start_i : start_i + args.batch_size].to(device, non_blocking=True)
                    style_id = val_style_ids[start_i : start_i + args.batch_size].to(device, non_blocking=True)
                    batch_size = clean_flat.shape[0]
                    clean_joints = pack_flat_to_joint_tokens(clean_flat, num_joints, foot_indices)

                    # Cycle short/medium/full lengths and mix 2-pose + partial mid-pose checks.
                    length_choices = torch.tensor(
                        [max(args.min_frames, max_frames // 2), (max_frames * 3) // 4, max_frames],
                        device=device,
                    )
                    clip_lengths = length_choices[torch.arange(batch_size, device=device) % len(length_choices)]
                    frame_grid = torch.arange(max_frames, device=device).unsqueeze(0)
                    frame_pad_mask = frame_grid >= clip_lengths.unsqueeze(1)

                    joint_weights = torch.zeros_like(clean_joints)
                    joint_weights[:, 0, :, :] = 1.0
                    joint_weights[torch.arange(batch_size, device=device), clip_lengths - 1, :, :] = 1.0
                    # Add a partial upper-body + soft-root mid-keyframe on every odd validation clip.
                    odd_idx = torch.arange(1, batch_size, 2, device=device)
                    if len(odd_idx) > 0:
                        mid_frames = (clip_lengths[odd_idx] - 1) // 2
                        upper_group = group_masks[1] | group_masks[2] | group_masks[3]
                        joint_weights[odd_idx[:, None], mid_frames[:, None], upper_group.nonzero(as_tuple=True)[0][None, :], 0:6] = 1.0
                        joint_weights[odd_idx, mid_frames, 0, 6:9] = 0.5
                    joint_weights = joint_weights * valid_channel_mask

                    hard_mask = (joint_weights >= 0.999).float()
                    denoise_progress = torch.full((batch_size,), 0.5, device=device)
                    val_noise = torch.randn(clean_joints.shape, generator=val_rng, device=device) * valid_channel_mask
                    interp_joints = 0.5 * val_noise + 0.5 * clean_joints
                    noisy_joints = hard_mask * clean_joints + (1.0 - hard_mask) * interp_joints
                    noisy_joints = noisy_joints.masked_fill(frame_pad_mask[:, :, None, None], 0.0)

                    pred_joints = inbetweener(
                        noisy_joints=noisy_joints,
                        target_joints=clean_joints,
                        joint_weights=joint_weights,
                        denoise_progress=denoise_progress,
                        style_id=style_id,
                        joint_metadata=joint_metadata,
                        graph_dist_matrix=graph_dist_matrix,
                        frame_pad_mask=frame_pad_mask,
                    )
                    loss, parts = compute_losses(
                        pred_joints_norm=pred_joints,
                        gt_joints_norm=clean_joints,
                        joint_weights=joint_weights,
                        denoise_progress=denoise_progress,
                        frame_pad_mask=frame_pad_mask,
                        mean=mean,
                        std=std,
                        parents=parents,
                        offsets_m=offsets_m,
                        foot_indices=foot_indices,
                        fps=fps,
                    )
                    val_totals["total"] += loss.item()
                    for key, val in parts.items():
                        val_totals[key] += val
                    val_batches += 1

            for key in val_totals:
                val_totals[key] /= max(val_batches, 1)

            print(
                f"Epoch {epoch:03d} (aug={cur_aug_prob:.2f}) | train={epoch_train_loss:.4f} | val={val_totals['total']:.4f} "
                f"(rec={val_totals['rec']:.4f}, fk={val_totals['fk']:.4f}, vel={val_totals['vel']:.4f}, "
                f"acc={val_totals['acc']:.4f}, rvel={val_totals['rvel']:.4f}, foot={val_totals['foot']:.4f}, snap={val_totals['snap']:.4f})"
            )

            checkpoint = {
                "arch": "skeletal_temporal",
                "model": inbetweener.state_dict(),
                "mean": mean_cpu,
                "std": std_cpu,
                "epoch": epoch,
                "feat_dim": feat_dim,
                "num_joints": num_joints,
                "joint_feat_dim": JOINT_FEAT_DIM,
                "num_styles": num_styles,
                "d_model": args.d_model,
                "n_layers": args.n_layers,
                "n_heads": args.n_heads,
                "mlp_ratio": args.mlp_ratio,
                "max_graph_dist": 8,
                "max_time_dist": 16,
                "min_frames": args.min_frames,
                "max_frames": max_frames,
            }
            torch.save(checkpoint, args.out_dir / "latest.pt")
            if val_totals["total"] < best_val_loss:
                best_val_loss = val_totals["total"]
                torch.save(checkpoint, args.out_dir / "best.pt")


if __name__ == "__main__":
    main()
