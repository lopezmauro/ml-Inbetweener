import math
from typing import List, Tuple
import torch
import torch.nn.functional as F

from core.bvh_io import mat_to_rot6d, rot6d_to_mat


def build_body_group_masks(
    joint_names: List[str], device: torch.device
) -> Tuple[torch.Tensor, List[int], List[float], List[int]]:
    """Groups bones to match the Blender UI sliders and identifies upper-body joints safe to augment."""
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
        elif is_arm and (is_left or is_right):
            group_masks[2 if is_left else 3, joint_idx] = True
            upper_indices.append(joint_idx)
            arm_deg = 105.0 if "shoulder" in low else (85.0 if "elbow" in low else 40.0)
            upper_max_rad.append(math.radians(arm_deg))
            if "shoulder" in low:
                shoulder_indices.append(joint_idx)
        elif is_leg and (is_left or is_right):
            group_masks[4 if is_left else 5, joint_idx] = True
        else:
            group_masks[0, joint_idx] = True
            # Augment spine/chest bends while keeping root Hips untouched so foot contacts stay exact.
            if joint_idx > 0:
                upper_indices.append(joint_idx)
                upper_max_rad.append(math.radians(28.0))

    return group_masks, upper_indices, upper_max_rad, shoulder_indices


def axis_angle_to_rot_matrix(axis: torch.Tensor, angle_rad: torch.Tensor) -> torch.Tensor:
    """Vectorized Rodrigues formula mapping unit axis (..., 3) and angle (..., 1) to (..., 3, 3)."""
    unit_axis = F.normalize(axis, dim=-1, eps=1e-6)
    ux, uy, uz = unit_axis.unbind(-1)
    zeros = torch.zeros_like(ux)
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
    weight_mask: torch.Tensor,            # (B, N, D_flat) continuous constraint weights
    num_joints: int,
    anchor_frames: torch.Tensor,          # (B,) constrained keyframe index to center edits on
    upper_indices: List[int],
    upper_max_rad: List[float],
    shoulder_indices: List[int],
    aug_prob: float = 0.35,
    angle_scale: float = 1.0,
) -> torch.Tensor:
    """Applies smooth Gaussian upper-body offsets strictly to joints weighted at anchor_frames."""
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

    # Center edits on an actual constrained keyframe with a smooth 16..50 frame bell curve.
    sigma_frames = torch.empty(batch_size, device=device).uniform_(8.0, 24.0)
    frame_grid = torch.arange(max_frames, device=device, dtype=torch.float32).unsqueeze(0)
    envelope = torch.exp(-0.5 * ((frame_grid - anchor_frames.float().unsqueeze(1)) / sigma_frames.unsqueeze(1)).pow(2))
    envelope = envelope * apply_aug.float().unsqueeze(1)

    upper_idx_t = torch.tensor(upper_indices, dtype=torch.long, device=device)
    max_rad_t = torch.tensor(upper_max_rad, dtype=torch.float32, device=device) * angle_scale
    num_upper = len(upper_indices)

    # Pick 2..5 upper-body joints (35% co-selecting both shoulders), gated by active constraints.
    joint_scores = torch.rand((batch_size, num_upper), device=device)
    num_pick = torch.randint(2, min(6, num_upper + 1), (batch_size, 1), device=device)
    selected_upper = joint_scores.argsort(dim=1).argsort(dim=1) < num_pick

    if len(shoulder_indices) == 2:
        both_arms = torch.rand(batch_size, device=device) < 0.35
        for sh_idx in shoulder_indices:
            pos_in_upper = upper_indices.index(sh_idx)
            selected_upper[:, pos_in_upper] = selected_upper[:, pos_in_upper] | both_arms

    # Gate strictly to joints weighted (w > 0.05) at anchor_frame so unlocked arms keep natural swing.
    batch_arange = torch.arange(batch_size, device=device)
    anchor_rot_w = weight_mask[batch_arange, anchor_frames, 3:rot6d_end].reshape(batch_size, num_joints, 6).amax(dim=-1)
    selected_upper = selected_upper & (anchor_rot_w[:, upper_idx_t] > 0.05)

    # Rotate selected upper-body joints by smoothly enveloped random 3D axis-angle offsets.
    rand_axes = torch.randn((batch_size, 1, num_upper, 3), device=device).expand(batch_size, max_frames, num_upper, 3)
    base_angles = (torch.rand((batch_size, num_upper), device=device) * 2.0 - 1.0) * max_rad_t.unsqueeze(0)
    timed_angles = ((base_angles * selected_upper.float()).unsqueeze(1) * envelope.unsqueeze(-1)).unsqueeze(-1)

    delta_mats = axis_angle_to_rot_matrix(rand_axes, timed_angles)
    orig_upper_mats = rot6d_to_mat(local_rot6d[:, :, upper_idx_t, :])
    local_rot6d[:, :, upper_idx_t, :] = mat_to_rot6d(torch.matmul(delta_mats, orig_upper_mats))
    augmented[:, :, 3:rot6d_end] = local_rot6d.reshape(batch_size, max_frames, 6 * num_joints)
    return augmented


def _sample_continuous_weights(
    shape: tuple, device: torch.device, free_prob: float, hard_prob: float
) -> torch.Tensor:
    """Samples weights mixing 0 (free), 1 (hard lock), and continuous soft values in [0.2, 0.92]."""
    roll = torch.rand(shape, device=device)
    soft_vals = torch.empty(shape, device=device).uniform_(0.20, 0.92)
    weights = torch.where(roll < free_prob, torch.zeros_like(roll), soft_vals)
    return torch.where(roll >= (1.0 - hard_prob), torch.ones_like(roll), weights)


def _pack_channel_weights(
    root_w: torch.Tensor,      # (...,)
    rot_w: torch.Tensor,       # (..., J)
    contact_w: torch.Tensor,   # (...,)
    feat_dim: int,
) -> torch.Tensor:
    """Packs per-group/joint weights into flat feature layout: [root(3), rot6d(6J), contacts(C)]."""
    num_joints = rot_w.shape[-1]
    rot6d_end = 3 + 6 * num_joints
    packed = torch.zeros((*root_w.shape, feat_dim), device=root_w.device)
    packed[..., 0:3] = root_w.unsqueeze(-1)
    packed[..., 3:rot6d_end] = rot_w.unsqueeze(-1).expand(*rot_w.shape, 6).reshape(*root_w.shape, 6 * num_joints)
    packed[..., rot6d_end:] = contact_w.unsqueeze(-1)
    return packed


def _sample_end_pose_weights(
    batch_size: int,
    num_joints: int,
    feat_dim: int,
    group_masks: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Samples End Pose weights: 75% full hard lock, 12.5% free/soft legs, 12.5% mixed partial/root-only."""
    end_mode_roll = torch.rand(batch_size, device=device)
    is_soft_legs = (end_mode_roll >= 0.75) & (end_mode_roll < 0.875)
    is_partial = end_mode_roll >= 0.875
    end_is_soft = is_soft_legs | is_partial

    # 12.5%: Root + Upper Body locked while Left/Right Legs are free (60%) or soft [0.10, 0.55].
    leg_roll = torch.rand((batch_size, 2), device=device)
    leg_soft = torch.empty((batch_size, 2), device=device).uniform_(0.10, 0.55)
    leg_group_w = torch.where(leg_roll < 0.60, torch.zeros_like(leg_roll), leg_soft)
    soft_leg_rot_w = torch.ones((batch_size, num_joints), device=device)
    soft_leg_rot_w = torch.where(group_masks[4].unsqueeze(0), leg_group_w[:, 0:1], soft_leg_rot_w)
    soft_leg_rot_w = torch.where(group_masks[5].unsqueeze(0), leg_group_w[:, 1:2], soft_leg_rot_w)
    soft_leg_end_w = _pack_channel_weights(
        torch.ones(batch_size, device=device), soft_leg_rot_w, torch.zeros(batch_size, device=device), feat_dim
    )

    # 12.5%: Mixed partial-body or root-only End Pose so soft End sliders work natively.
    part_groups = _sample_continuous_weights((batch_size, 6), device, free_prob=0.45, hard_prob=0.30)
    part_rot_w = (part_groups.unsqueeze(-1) * group_masks.float().unsqueeze(0)).max(dim=1).values
    part_root_w = torch.where(
        torch.rand(batch_size, device=device) < 0.75,
        torch.ones(batch_size, device=device),
        torch.empty(batch_size, device=device).uniform_(0.35, 0.90),
    )
    part_contact_w = ((part_root_w >= 0.999) & (part_rot_w.amin(dim=-1) >= 0.999)).float()
    partial_end_w = _pack_channel_weights(part_root_w, part_rot_w, part_contact_w, feat_dim)

    end_w = torch.ones((batch_size, feat_dim), device=device)
    end_w = torch.where(is_soft_legs.unsqueeze(-1), soft_leg_end_w, end_w)
    end_w = torch.where(is_partial.unsqueeze(-1), partial_end_w, end_w)
    return end_w, end_is_soft


def _sample_interior_keyframe_weights(
    batch_size: int,
    max_slots: int,
    num_joints: int,
    feat_dim: int,
    group_masks: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Samples interior keyframe slot weights (35% none, 25% full, 25% partial body-group, 15% root-only)."""
    mode_roll = torch.rand(batch_size, device=device)
    is_full = (mode_roll >= 0.35) & (mode_roll < 0.60)
    is_partial = (mode_roll >= 0.60) & (mode_roll < 0.85)
    is_root = mode_roll >= 0.85

    num_kfs = torch.zeros(batch_size, dtype=torch.long, device=device)
    num_kfs = torch.where(is_full | is_partial, torch.randint(1, 4, (batch_size,), device=device), num_kfs)
    num_kfs = torch.where(is_root, torch.randint(2, 5, (batch_size,), device=device), num_kfs)
    slot_active = torch.arange(max_slots, device=device).unsqueeze(0) < num_kfs.unsqueeze(1)

    # Full-body & root-only weights (mix of hard lock 1.0 and soft uniform [0.25, 0.92]).
    full_w = _sample_continuous_weights((batch_size, max_slots), device, free_prob=0.0, hard_prob=0.55)
    root_only_w = _sample_continuous_weights((batch_size, max_slots), device, free_prob=0.0, hard_prob=0.60)

    # Partial body-group weights matching the 6 Blender UI sliders + root slider.
    per_group_w = _sample_continuous_weights((batch_size, max_slots, 6), device, free_prob=0.35, hard_prob=0.30)
    part_rot_w = (per_group_w.unsqueeze(-1) * group_masks.float()[None, None, :, :]).max(dim=2).values
    part_root_w = _sample_continuous_weights((batch_size, max_slots), device, free_prob=0.30, hard_prob=0.35)
    empty_kf = (part_rot_w.amax(dim=-1) < 0.05) & (part_root_w < 0.05)
    fallback_group = group_masks[torch.randint(0, 6, (batch_size, max_slots), device=device)]
    part_rot_w = torch.where(empty_kf.unsqueeze(-1) & fallback_group, torch.ones_like(part_rot_w), part_rot_w)

    rot_w = torch.zeros((batch_size, max_slots, num_joints), device=device)
    rot_w = torch.where(is_full[:, None, None], full_w.unsqueeze(-1).expand(-1, -1, num_joints), rot_w)
    rot_w = torch.where(is_partial[:, None, None], part_rot_w, rot_w)

    root_w = torch.zeros((batch_size, max_slots), device=device)
    root_w = torch.where(is_full[:, None], full_w, root_w)
    root_w = torch.where(is_partial[:, None], part_root_w, root_w)
    root_w = torch.where(is_root[:, None], root_only_w, root_w)

    contact_w = ((root_w >= 0.999) & (rot_w.amin(dim=-1) >= 0.999)).float()
    cand_weights = _pack_channel_weights(root_w, rot_w, contact_w, feat_dim) * slot_active.unsqueeze(-1).float()
    return cand_weights, (is_full | is_partial)


def sample_training_masks_and_weights(
    batch_size: int,
    max_frames: int,
    num_joints: int,
    feat_dim: int,
    group_masks: torch.Tensor,            # (6, J) bool
    min_frames: int,
    device: torch.device,
    root_only_boundary_prob: float = 0.25,
    path_xz_prob: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized generator for variable clip lengths, boundary/interior weights, floor Path-XZ, and edit anchors.

    On `root_only_boundary_prob` of clips, Start/End lock ONLY Root XYZ (and no interior body
    rotations) so boundary poses cannot leak the clip's style, forcing FourierMotionStyleEncoder to
    strongly control crouch, energy, bounce, stiffness, sway, and step cadence.
    On `path_xz_prob` of clips, adds sparse/strided Root-XZ-only floor path constraints (keeping
    Root Y free so crouch and bounce stay fully controllable by Motion Feel).
    """
    low_len = min(max(min_frames, 12), max_frames)
    rand_lengths = torch.randint(low_len, max_frames + 1, (batch_size,), device=device)
    clip_lengths = torch.where(
        torch.rand(batch_size, device=device) < 0.25, torch.full_like(rand_lengths, max_frames), rand_lengths
    )
    frame_grid = torch.arange(max_frames, device=device).unsqueeze(0)
    frame_pad_mask = frame_grid >= clip_lengths.unsqueeze(1)

    # Sample Start/End lock spans and optional soft/partial End Pose weights.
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
    end_w, end_is_soft = _sample_end_pose_weights(batch_size, num_joints, feat_dim, group_masks, device)
    num_start_locked = torch.minimum(raw_start, max_end_lock)
    num_end_locked = torch.where(end_is_soft, torch.ones_like(raw_end), torch.minimum(raw_end, max_end_lock))

    start_mask = frame_grid < num_start_locked.unsqueeze(1)
    end_mask = (frame_grid >= (clip_lengths - num_end_locked).unsqueeze(1)) & (~frame_pad_mask)

    weight_mask = torch.zeros((batch_size, max_frames, feat_dim), device=device)
    weight_mask[start_mask] = 1.0
    weight_mask = torch.where(end_mask.unsqueeze(-1), end_w.unsqueeze(1).expand(-1, max_frames, -1), weight_mask)

    # Scatter up to 4 candidate interior keyframes per clip in one GPU pass.
    max_slots = 4
    interior_span = (clip_lengths - num_start_locked - num_end_locked).clamp(min=1)
    cand_frames = (
        num_start_locked.unsqueeze(1)
        + (torch.rand((batch_size, max_slots), device=device) * interior_span.unsqueeze(1)).long()
    ).clamp(max=max_frames - 1)
    cand_weights, has_pose_mid = _sample_interior_keyframe_weights(
        batch_size, max_slots, num_joints, feat_dim, group_masks, device
    )

    batch_arange = torch.arange(batch_size, device=device)
    for slot_idx in range(max_slots):
        frame_idx = cand_frames[:, slot_idx]
        weight_mask[batch_arange, frame_idx] = torch.maximum(
            weight_mask[batch_arange, frame_idx], cand_weights[:, slot_idx]
        )

    # Optional Floor Path-XZ conditioning (channels 0 & 2 only; Root Y stays free for crouch/bounce).
    if path_xz_prob > 0.0:
        is_path_xz = torch.rand(batch_size, device=device) < path_xz_prob
        if is_path_xz.any():
            stride_choices = torch.tensor([1, 4, 6, 8, 12], device=device)
            strides = stride_choices[torch.randint(0, len(stride_choices), (batch_size,), device=device)]
            on_stride = (frame_grid % strides.unsqueeze(1)) == 0
            interior_mask = (~start_mask) & (~end_mask) & (~frame_pad_mask)
            soft_path_w = torch.empty((batch_size, 1), device=device).uniform_(0.35, 0.85)
            # Dense paths (stride == 1) always stay soft so hip sway stays organic; sparser strides mix hard/soft.
            hard_ok = (strides >= 6).unsqueeze(1) & (torch.rand((batch_size, 1), device=device) < 0.35)
            path_w = torch.where(hard_ok, torch.ones_like(soft_path_w), soft_path_w)
            active_path_w = path_w * (is_path_xz.unsqueeze(1) & on_stride & interior_mask).float()
            weight_mask[:, :, 0] = torch.maximum(weight_mask[:, :, 0], active_path_w)
            weight_mask[:, :, 2] = torch.maximum(weight_mask[:, :, 2], active_path_w)

    # Root-only boundary regime: clear all body rotation & contact locks so style MUST drive motion.
    if root_only_boundary_prob > 0.0:
        is_root_only = torch.rand(batch_size, device=device) < root_only_boundary_prob
        if is_root_only.any():
            root_only_mask = torch.zeros_like(weight_mask)
            root_only_mask[:, 0, 0:3] = 1.0
            root_only_mask[batch_arange, clip_lengths - 1, 0:3] = 1.0
            # Keep only root-XYZ / path-XZ interior waypoints if any were sampled on these clips.
            root_only_mask[:, :, 0:3] = torch.maximum(root_only_mask[:, :, 0:3], weight_mask[:, :, 0:3])
            weight_mask = torch.where(is_root_only[:, None, None], root_only_mask, weight_mask)

    # Pick one constrained keyframe per clip so curriculum pose edits align directly with it.
    boundary_anchor = torch.where(
        torch.rand(batch_size, device=device) < 0.5,
        torch.zeros(batch_size, dtype=torch.long, device=device),
        clip_lengths - 1,
    )
    use_mid_anchor = has_pose_mid & (torch.rand(batch_size, device=device) < 0.65)
    anchor_frames = torch.where(use_mid_anchor, cand_frames[:, 0], boundary_anchor)

    weight_mask = weight_mask.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)
    return weight_mask, frame_pad_mask, clip_lengths, anchor_frames


def sample_effector_handles(
    gt_world_pos: torch.Tensor,           # (B, N, J, 3) post-aug canonical world positions (m)
    effector_indices: List[int],          # length E
    clip_lengths: torch.Tensor,           # (B,)
    frame_pad_mask: torch.Tensor,         # (B, N) bool
    handle_prob: float = 0.50,
    soft_handle_noise_m: float = 0.12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Samples diverse sparse 3D end-effector handles (point pins, hold spans, and 3D arcs).

    Returns:
        effector_targets: (B, N, E, 3) canonical meters (clean for w == 1, jittered for 0 < w < 1)
        effector_weights: (B, N, E) continuous weights in [0, 1]
    """
    batch_size, max_frames = gt_world_pos.shape[0], gt_world_pos.shape[1]
    num_eff = len(effector_indices)
    device = gt_world_pos.device

    clean_eff = gt_world_pos[:, :, effector_indices, :].float()  # (B, N, E, 3)
    if handle_prob <= 0.0 or num_eff == 0:
        return torch.zeros_like(clean_eff), torch.zeros((batch_size, max_frames, num_eff), device=device)

    frame_grid = torch.arange(max_frames, device=device).unsqueeze(0)  # (1, N)
    interior_ok = (frame_grid >= 1) & (frame_grid < (clip_lengths - 1).unsqueeze(1)) & (~frame_pad_mask)
    interior_span = (clip_lengths - 2).clamp(min=1)

    has_handles = torch.rand(batch_size, device=device) < handle_prob
    mode_roll = torch.rand(batch_size, device=device)
    is_point = mode_roll < 0.45
    is_span = (mode_roll >= 0.45) & (mode_roll < 0.75)
    is_traj = mode_roll >= 0.75

    # Helper: select k active effectors per clip uniformly at random.
    def _pick_effectors(max_k: int) -> torch.Tensor:
        scores = torch.rand((batch_size, num_eff), device=device)
        k = torch.randint(1, min(max_k, num_eff) + 1, (batch_size, 1), device=device)
        return scores.argsort(dim=1).argsort(dim=1) < k  # (B, E) bool

    # 1. Sparse Point Pins: 1-3 effectors x 1-3 interior frames each.
    pt_eff = _pick_effectors(3)
    pt_weights = torch.zeros((batch_size, max_frames, num_eff), device=device)
    batch_arange = torch.arange(batch_size, device=device)
    eff_arange = torch.arange(num_eff, device=device)
    num_pins = torch.randint(1, 4, (batch_size, num_eff), device=device)
    for slot in range(3):
        slot_on = pt_eff & (slot < num_pins)
        f_idx = (1 + (torch.rand((batch_size, num_eff), device=device) * interior_span.unsqueeze(1)).long()).clamp(
            max=max_frames - 1
        )
        w_val = _sample_continuous_weights((batch_size, num_eff), device, free_prob=0.0, hard_prob=0.65)
        w_val = w_val * slot_on.float()
        pt_weights[batch_arange[:, None], f_idx, eff_arange[None, :]] = torch.maximum(
            pt_weights[batch_arange[:, None], f_idx, eff_arange[None, :]], w_val
        )

    # 2. Contiguous Hold / Contact Spans: 1-2 effectors x 6..24 consecutive interior frames.
    span_eff = _pick_effectors(2)
    span_len = torch.randint(6, 25, (batch_size, num_eff), device=device)
    max_start = (clip_lengths.unsqueeze(1) - 1 - span_len).clamp(min=1)
    span_start = (1 + (torch.rand((batch_size, num_eff), device=device) * max_start.float()).long()).clamp(
        max=max_frames - 1
    )
    span_end = span_start + span_len
    in_span = (frame_grid.unsqueeze(-1) >= span_start.unsqueeze(1)) & (frame_grid.unsqueeze(-1) < span_end.unsqueeze(1))
    span_w_val = _sample_continuous_weights((batch_size, 1, num_eff), device, free_prob=0.0, hard_prob=0.65)
    span_weights = (in_span & span_eff.unsqueeze(1)).float() * span_w_val

    # 3. 3D Trajectory Arc: 1-2 effectors across 35-85% of clip, strided every {1, 2, 4, 6} frames.
    traj_eff = _pick_effectors(2)
    traj_frac = torch.empty((batch_size, num_eff), device=device).uniform_(0.35, 0.85)
    traj_len = (interior_span.unsqueeze(1).float() * traj_frac).long().clamp(min=4)
    traj_max_s = (clip_lengths.unsqueeze(1) - 1 - traj_len).clamp(min=1)
    traj_start = (1 + (torch.rand((batch_size, num_eff), device=device) * traj_max_s.float()).long()).clamp(
        max=max_frames - 1
    )
    traj_strides = torch.tensor([1, 2, 4, 6], device=device)[
        torch.randint(0, 4, (batch_size, num_eff), device=device)
    ]
    rel_f = frame_grid.unsqueeze(-1) - traj_start.unsqueeze(1)
    in_traj = (rel_f >= 0) & (rel_f < traj_len.unsqueeze(1)) & ((rel_f % traj_strides.unsqueeze(1)) == 0)
    traj_w_val = _sample_continuous_weights((batch_size, 1, num_eff), device, free_prob=0.0, hard_prob=0.50)
    traj_weights = (in_traj & traj_eff.unsqueeze(1)).float() * traj_w_val

    effector_weights = torch.where(is_point[:, None, None], pt_weights, span_weights)
    effector_weights = torch.where(is_traj[:, None, None], traj_weights, effector_weights)
    effector_weights = effector_weights * (has_handles.unsqueeze(1) & interior_ok).unsqueeze(-1).float()

    # Apply calibrated 3D noise strictly to soft handles (0 < w < 1); hard handles stay exact.
    hard_h = (effector_weights >= 0.999).float()
    soft_h = ((effector_weights > 1e-4) & (effector_weights < 0.999)).float()
    noise_std = (1.0 - effector_weights).unsqueeze(-1) * soft_handle_noise_m
    noisy_eff = clean_eff + noise_std * torch.randn_like(clean_eff)
    effector_targets = hard_h.unsqueeze(-1) * clean_eff + soft_h.unsqueeze(-1) * noisy_eff
    return effector_targets, effector_weights


def build_validation_effector_handles(
    gt_world_pos: torch.Tensor,           # (B, N, J, 3)
    effector_indices: List[int],          # length E (5: head, l_hand, r_hand, l_foot, r_foot)
    frame_pad_mask: torch.Tensor,         # (B, N) bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic validation 3D handle benchmark (sparse hand/foot/head pins at 1/3 and 2/3)."""
    batch_size, max_frames = gt_world_pos.shape[0], gt_world_pos.shape[1]
    num_eff = len(effector_indices)
    device = gt_world_pos.device

    clean_eff = gt_world_pos[:, :, effector_indices, :].float()
    effector_weights = torch.zeros((batch_size, max_frames, num_eff), device=device)
    clip_lengths = (~frame_pad_mask).sum(dim=1).clamp(min=6)
    f_one_third = (clip_lengths // 3).clamp(min=1, max=max_frames - 2)
    f_two_third = ((2 * clip_lengths) // 3).clamp(min=2, max=max_frames - 2)
    batch_arange = torch.arange(batch_size, device=device)

    # Pin RightHand (idx 2) at 1/3 and LeftFoot (idx 3) at 2/3 on even clips;
    # Head (idx 0) + LeftHand (idx 1) at 1/3 and RightFoot (idx 4) at 2/3 on odd clips.
    even = (batch_arange % 2) == 0
    odd = ~even
    if num_eff >= 5:
        effector_weights[batch_arange[even], f_one_third[even], 2] = 1.0
        effector_weights[batch_arange[even], f_two_third[even], 3] = 1.0
        effector_weights[batch_arange[odd], f_one_third[odd], 0] = 1.0
        effector_weights[batch_arange[odd], f_one_third[odd], 1] = 1.0
        effector_weights[batch_arange[odd], f_two_third[odd], 4] = 1.0
    else:
        effector_weights[batch_arange, f_one_third, 0] = 1.0

    effector_targets = clean_eff * (effector_weights > 1e-4).unsqueeze(-1).float()
    return effector_targets, effector_weights


def build_flow_matching_inputs(
    clean_clip: torch.Tensor,             # (B, N, D) normalized ground-truth clip
    weight_mask: torch.Tensor,            # (B, N, D) continuous weights in [0, 1]
    frame_pad_mask: torch.Tensor,         # (B, N) bool
    soft_noise_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds Flow Matching (denoise_progress, noisy_clip, target_poses) with noisy-guide soft hints."""
    batch_size = clean_clip.shape[0]
    device = clean_clip.device
    hard_mask = (weight_mask >= 0.999).float()
    soft_mask = (weight_mask > 1e-4).float() * (1.0 - hard_mask)

    # Only hard locks (w == 1) stay pinned; soft and unconstrained channels flow from Gaussian noise.
    # Mix 25% low-t [0, 0.30] (strong style control before noisy_clip leaks), 45% Uniform(0, 1),
    # and 30% high-t [0.75, 1.0] so Flow Matching gets ~2.4x more practice locking crisp foot contacts.
    t_roll = torch.rand(batch_size, device=device)
    u_low = torch.rand(batch_size, device=device) * 0.30
    u_full = torch.rand(batch_size, device=device)
    u_high = 0.75 + torch.rand(batch_size, device=device) * 0.25
    denoise_progress = torch.where(t_roll < 0.25, u_low, torch.where(t_roll < 0.70, u_full, u_high))
    flow_noise = torch.randn_like(clean_clip)
    interp_clip = (
        (1.0 - denoise_progress[:, None, None]) * flow_noise
        + denoise_progress[:, None, None] * clean_clip
    )
    noisy_clip = hard_mask * clean_clip + (1.0 - hard_mask) * interp_clip
    noisy_clip = noisy_clip.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)

    # Perturb soft target hints proportionally to (1 - w) so soft sliders blend without snapping.
    guide_noise_std = (1.0 - weight_mask) * soft_noise_scale
    noisy_guide = clean_clip + guide_noise_std * torch.randn_like(clean_clip)
    target_poses = hard_mask * clean_clip + soft_mask * noisy_guide
    target_poses = target_poses.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)
    return denoise_progress, noisy_clip, target_poses


def build_validation_masks(
    batch_size: int,
    max_frames: int,
    feat_dim: int,
    min_frames: int,
    upper_rot_cols: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds deterministic validation masks testing variable lengths and partial mid keyframes."""
    length_choices = torch.tensor(
        [max(min_frames, max_frames // 2), (max_frames * 3) // 4, max_frames],
        device=device,
    )
    clip_lengths = length_choices[torch.arange(batch_size, device=device) % len(length_choices)]
    frame_grid = torch.arange(max_frames, device=device).unsqueeze(0)
    frame_pad_mask = frame_grid >= clip_lengths.unsqueeze(1)

    weight_mask = torch.zeros((batch_size, max_frames, feat_dim), device=device)
    weight_mask[:, 0, :] = 1.0
    weight_mask[torch.arange(batch_size, device=device), clip_lengths - 1, :] = 1.0

    # Add a partial upper-body + soft-root mid-keyframe on every odd validation clip.
    odd_idx = torch.arange(1, batch_size, 2, device=device)
    if len(odd_idx) > 0:
        mid_frames = (clip_lengths[odd_idx] - 1) // 2
        weight_mask[odd_idx[:, None], mid_frames[:, None], upper_rot_cols[None, :]] = 1.0
        weight_mask[odd_idx, mid_frames, 0:3] = 0.5
    return weight_mask, frame_pad_mask


def build_root_only_validation_masks(
    batch_size: int,
    max_frames: int,
    feat_dim: int,
    min_frames: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Root-XYZ-only Start/End validation masks to directly measure style-following strength."""
    length_choices = torch.tensor(
        [max(min_frames, max_frames // 2), (max_frames * 3) // 4, max_frames],
        device=device,
    )
    clip_lengths = length_choices[torch.arange(batch_size, device=device) % len(length_choices)]
    frame_grid = torch.arange(max_frames, device=device).unsqueeze(0)
    frame_pad_mask = frame_grid >= clip_lengths.unsqueeze(1)

    weight_mask = torch.zeros((batch_size, max_frames, feat_dim), device=device)
    weight_mask[:, 0, 0:3] = 1.0
    weight_mask[torch.arange(batch_size, device=device), clip_lengths - 1, 0:3] = 1.0
    return weight_mask, frame_pad_mask
