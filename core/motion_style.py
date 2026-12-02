"""Continuous, animation-derived motion style representation.

Extracts 11 interpretable, physical motion style axes directly from 3D skeleton
kinematics (no arbitrary discrete style IDs):

Primary Animator Controls (7):
  0. body_energy  : Leg & torso angular drive (speed-residualized)
  1. arm_energy   : Arm swing / upper-limb activity (speed-residualized)
  2. bounce       : Vertical pelvis spring / oscillation (speed-residualized)
  3. stiffness    : Fluid/smooth <-> snappy/stiff dimensionless sharpness (speed-residualized)
  4. sway         : Straight/rigid <-> rolling hip & shoulder swagger (speed-residualized)
  5. crouch       : Low/sneaky <-> tall/upright hip height ratio (geometric posture)
  6. step_size    : Small/quick steps <-> long/loping strides (speed-residualized cadence)

Advanced Controls (4):
  7. torso_lean   : Leaned back <-> hunched/bent forward spine pitch (geometric posture)
  8. foot_lift    : Shuffling/dragging <-> high-knee foot clearance (speed-residualized)
  9. stance_width : Narrow/tightrope <-> wide/heavyset ankle separation (geometric posture)
 10. asymmetry    : Signed L/R limp (-1 favor left, 0 symmetric, +1 favor right)

Per-frame scalar signals are saved during preprocessing so variable-length
training crops [0 : clip_length] aggregate exact sub-clip statistics on GPU.
"""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

# Canonical 11-axis ordering shared across preprocessing, training, inference, and DCC UI.
STYLE_AXIS_NAMES: List[str] = [
    "body_energy",
    "arm_energy",
    "bounce",
    "stiffness",
    "sway",
    "crouch",
    "step_size",
    "torso_lean",
    "foot_lift",
    "stance_width",
    "asymmetry",
]

# Axes normalized relative to a smooth baseline curve f(speed) so walk <-> run
# gait switching is never blocked by style conditioning.
SPEED_RESIDUALIZED_AXES: Tuple[str, ...] = (
    "body_energy",
    "arm_energy",
    "bounce",
    "stiffness",
    "sway",
    "crouch",
    "step_size",
    "foot_lift",
)
SPEED_RESIDUALIZED_MASK: List[bool] = [name in SPEED_RESIDUALIZED_AXES for name in STYLE_AXIS_NAMES]

# Per-frame raw kinematic signals stored in .pt (float16) for exact sub-clip aggregation.
FRAME_SIGNAL_NAMES: List[str] = [
    "root_speed",          # 0: horizontal root speed (m/s)
    "body_ang_vel",        # 1: RMS leg + spine angular velocity (rad/s)
    "arm_ang_vel",         # 2: RMS arm angular velocity (rad/s)
    "root_y_norm",         # 3: pelvis Y / rest_leg_length
    "all_ang_vel",         # 4: RMS full-body angular velocity (rad/s)
    "all_ang_acc",         # 5: RMS full-body angular acceleration (rad/s^2)
    "pelvis_roll",         # 6: signed pelvis lateral roll in heading frame (rad)
    "chest_rel_yaw",       # 7: signed chest-vs-pelvis twist yaw (rad)
    "torso_pitch",         # 8: signed forward spine pitch (rad, + = bent forward)
    "swing_foot_clear",    # 9: max(L_ankle_y, R_ankle_y) - floor_y (m)
    "stance_width",        # 10: lateral ankle separation |(L-R) . right| (m)
    "left_touchdown",      # 11: debounced left foot touchdown impulse (0 or 1)
    "right_touchdown",     # 12: debounced right foot touchdown impulse (0 or 1)
    "lr_asym_vel",         # 13: (L_leg_vel - R_leg_vel) / (L_leg_vel + R_leg_vel + 0.5)
    "lr_asym_height",      # 14: (L_ankle_y - R_ankle_y) (m)
]

NUM_STYLE_AXES = len(STYLE_AXIS_NAMES)
NUM_FRAME_SIGNALS = len(FRAME_SIGNAL_NAMES)
STYLE_CLIP_Z = 3.0

# Curated 32-style expressive locomotion subset spanning all 11 axes cleanly
# (excludes purely theatrical non-locomotion gimmicks like SpinClock/TwoFootJump/Chicken).
FAST_FORWARD_STYLES: List[str] = [
    "Neutral",
    "Angry",
    "Rushed",
    "Depressed",
    "Old",
    "Elated",
    "Proud",
    "Strutting",
    "Crouched",
    "BentKnees",
    "BentForward",
    "LeanBack",
    "Tiptoe",
    "Skip",
    "Robot",
    "Stiff",
    "March",
    "GracefulArms",
    "Drunk",
    "WiggleHips",
    "BigSteps",
    "Quail",
    "HighKnees",
    "SlideFeet",
    "WideLegs",
    "Heavyset",
    "ArmsBySide",
    "WildArms",
    "LimpLeft",
    "LimpRight",
    "DragLeftLeg",
    "DragRightLeg",
]


def resolve_skeleton_groups(joint_names: Sequence[str]) -> Dict[str, object]:
    """Identifies semantic joint indices from standard BVH joint naming (100STYLE / Mixamo)."""
    low_names = [n.lower() for n in joint_names]

    arm_idx: List[int] = []
    left_leg_idx: List[int] = []
    right_leg_idx: List[int] = []
    spine_idx: List[int] = []

    for i, low in enumerate(low_names):
        is_left = "left" in low
        is_right = "right" in low
        is_arm = any(k in low for k in ("collar", "shoulder", "arm", "elbow", "wrist", "hand"))
        is_leg = any(k in low for k in ("hip", "thigh", "upleg", "knee", "ankle", "foot", "toe")) and low != "hips"
        is_head = "neck" in low or "head" in low
        if is_arm:
            arm_idx.append(i)
        elif is_leg and is_left:
            left_leg_idx.append(i)
        elif is_leg and is_right:
            right_leg_idx.append(i)
        elif not is_head:
            spine_idx.append(i)

    body_idx = sorted(set(spine_idx + left_leg_idx + right_leg_idx))
    if not arm_idx:
        arm_idx = [0]
    if not body_idx:
        body_idx = list(range(len(joint_names)))

    def _first_match(cond_fn, fallback: int) -> int:
        for i, low in enumerate(low_names):
            if cond_fn(low):
                return i
        return fallback

    left_hip = _first_match(lambda s: "left" in s and ("hip" in s or "upleg" in s), 0)
    right_hip = _first_match(lambda s: "right" in s and ("hip" in s or "upleg" in s), 0)
    left_ankle = _first_match(lambda s: "left" in s and ("ankle" in s or "foot" in s), left_hip)
    right_ankle = _first_match(lambda s: "right" in s and ("ankle" in s or "foot" in s), right_hip)

    # Topmost chest/spine joint before neck/head for torso pitch & twist measurement.
    chest_candidates = [i for i, s in enumerate(low_names) if "chest" in s or "spine" in s]
    chest_top = chest_candidates[-1] if chest_candidates else min(1, len(joint_names) - 1)

    return {
        "arm_idx": arm_idx,
        "body_idx": body_idx,
        "left_leg_idx": left_leg_idx or [left_hip],
        "right_leg_idx": right_leg_idx or [right_hip],
        "left_hip": left_hip,
        "right_hip": right_hip,
        "left_ankle": left_ankle,
        "right_ankle": right_ankle,
        "chest_top": chest_top,
    }


def compute_rest_leg_length(
    parents: Sequence[int],
    offsets_m: np.ndarray,
    joint_names: Sequence[str],
    include_toe: bool = True,
) -> float:
    """Computes approximate standing pelvis-to-floor leg length (m) from skeleton rest offsets."""
    ankle_idx = int(resolve_skeleton_groups(joint_names)["left_ankle"])
    leg_len = 0.0
    cur = ankle_idx
    while cur > 0 and parents[cur] >= 0:
        leg_len += float(np.linalg.norm(offsets_m[cur]))
        cur = int(parents[cur])
    if include_toe:
        for j, p in enumerate(parents):
            if int(p) == ankle_idx and "toe" in joint_names[j].lower():
                leg_len += abs(float(offsets_m[j, 1]))
                break
    return max(leg_len, 0.4)


def _rotation_angular_vectors(local_rots: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Computes per-frame 3D angular velocity (rad/s) and angular acceleration (rad/s^2) on SO(3)."""
    num_frames, num_joints = local_rots.shape[0], local_rots.shape[1]
    omega = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
    if num_frames >= 2:
        r_rel = np.einsum("fjki,fjkq->fjiq", local_rots[:-1], local_rots[1:])
        omega[1:] = (
            Rotation.from_matrix(r_rel.reshape(-1, 3, 3)).as_rotvec().reshape(num_frames - 1, num_joints, 3) * fps
        ).astype(np.float32)
        omega[0] = omega[1]
    alpha = np.zeros_like(omega)
    if num_frames >= 2:
        alpha[1:] = (omega[1:] - omega[:-1]) * fps
        alpha[0] = alpha[1]
    return omega, alpha


def _debounced_touchdowns(planted: np.ndarray, min_gap_frames: int) -> np.ndarray:
    """Extracts clean binary touchdown impulses (rising edges 0 -> 1) with debounce gap."""
    num_frames = len(planted)
    out = np.zeros(num_frames, dtype=np.float32)
    if num_frames < 2:
        return out
    rising = np.where(planted[1:] & (~planted[:-1]))[0] + 1
    last_td = -min_gap_frames - 1
    for f in rising:
        if (int(f) - last_td) >= min_gap_frames:
            out[int(f)] = 1.0
            last_td = int(f)
    return out


def extract_clip_frame_signals(
    root_pos_m: np.ndarray,       # (F, 3) meters, Y-up
    local_rots: np.ndarray,       # (F, J, 3, 3)
    world_pos_m: np.ndarray,      # (F, J, 3) meters
    world_rots: np.ndarray,       # (F, J, 3, 3)
    contacts: np.ndarray,         # (F, C) binary foot contacts
    joint_names: Sequence[str],
    foot_indices: Sequence[int],
    rest_leg_length: float,
    fps: float = 30.0,
) -> np.ndarray:
    """Computes yaw/translation-invariant per-frame kinematic signals (F, NUM_FRAME_SIGNALS)."""
    num_frames = root_pos_m.shape[0]
    groups = resolve_skeleton_groups(joint_names)
    arm_idx = groups["arm_idx"]
    body_idx = groups["body_idx"]
    left_leg_idx = groups["left_leg_idx"]
    right_leg_idx = groups["right_leg_idx"]
    left_hip = int(groups["left_hip"])
    right_hip = int(groups["right_hip"])
    left_ankle = int(groups["left_ankle"])
    right_ankle = int(groups["right_ankle"])
    chest_top = int(groups["chest_top"])

    # 1. Horizontal root speed (m/s).
    root_speed = np.zeros(num_frames, dtype=np.float32)
    if num_frames >= 2:
        root_speed[1:] = np.linalg.norm(root_pos_m[1:, [0, 2]] - root_pos_m[:-1, [0, 2]], axis=-1) * fps
        root_speed[0] = root_speed[1]

    # 2. Exact SO(3) per-joint angular velocities & accelerations.
    omega, alpha = _rotation_angular_vectors(local_rots, fps=fps)
    ang_speed = np.linalg.norm(omega, axis=-1)   # (F, J)
    ang_acc = np.linalg.norm(alpha, axis=-1)     # (F, J)

    body_ang_vel = np.sqrt(np.mean(ang_speed[:, body_idx] ** 2, axis=-1))
    arm_ang_vel = np.sqrt(np.mean(ang_speed[:, arm_idx] ** 2, axis=-1))
    all_ang_vel = np.sqrt(np.mean(ang_speed ** 2, axis=-1))
    all_ang_acc = np.sqrt(np.mean(ang_acc ** 2, axis=-1))

    # 3. Per-frame local heading basis (right, up, forward) from hip line (yaw-invariant).
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    hip_left_vec = world_pos_m[:, left_hip] - world_pos_m[:, right_hip]  # points toward character's +left
    fwd = np.cross(hip_left_vec, up)
    fwd[:, 1] = 0.0
    fwd_norm = np.linalg.norm(fwd, axis=-1, keepdims=True)
    fwd = np.where(fwd_norm > 1e-5, fwd / np.maximum(fwd_norm, 1e-5), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    # Right-handed Y-up: right_vec = cross(up, fwd) points toward character's +left (or -right); sign is consistent.
    left_horiz = np.cross(up, fwd)

    # 4. Pelvis height ratio (crouch/height) and torso forward pitch.
    root_y_norm = root_pos_m[:, 1] / max(rest_leg_length, 0.5)
    spine_vec = world_pos_m[:, chest_top] - world_pos_m[:, 0]
    spine_fwd = np.sum(spine_vec * fwd, axis=-1)
    spine_up = np.maximum(spine_vec[:, 1], 1e-4)
    torso_pitch = np.arctan2(spine_fwd, spine_up)  # + = bent forward, - = leaned back

    # 5. Dynamic pelvis roll & chest-vs-pelvis relative twist yaw (for swagger/sway).
    pelvis_up = world_rots[:, 0, :, 1]  # local +Y axis of hips in world space
    pelvis_roll = np.arcsin(np.clip(np.sum(pelvis_up * left_horiz, axis=-1), -1.0, 1.0))

    # Relative rotation from Hips to top Chest in horizontal plane gives torso counter-twist.
    chest_fwd = world_rots[:, chest_top, :, 2].copy()
    chest_fwd[:, 1] = 0.0
    cf_norm = np.linalg.norm(chest_fwd, axis=-1, keepdims=True)
    chest_fwd = np.where(cf_norm > 1e-5, chest_fwd / np.maximum(cf_norm, 1e-5), fwd)
    pelvis_fwd = world_rots[:, 0, :, 2].copy()
    pelvis_fwd[:, 1] = 0.0
    pf_norm = np.linalg.norm(pelvis_fwd, axis=-1, keepdims=True)
    pelvis_fwd = np.where(pf_norm > 1e-5, pelvis_fwd / np.maximum(pf_norm, 1e-5), fwd)
    # Signed angle from pelvis_fwd to chest_fwd around +Y.
    cross_y = pelvis_fwd[:, 2] * chest_fwd[:, 0] - pelvis_fwd[:, 0] * chest_fwd[:, 2]
    dot_xz = np.sum(pelvis_fwd * chest_fwd, axis=-1)
    chest_rel_yaw = np.arctan2(cross_y, np.clip(dot_xz, -1.0, 1.0))

    # 6. Foot clearance & lateral stance width.
    left_ankle_pos = world_pos_m[:, left_ankle]
    right_ankle_pos = world_pos_m[:, right_ankle]
    floor_y = float(np.percentile(np.concatenate([left_ankle_pos[:, 1], right_ankle_pos[:, 1]]), 2.0))
    swing_foot_clear = np.maximum(left_ankle_pos[:, 1], right_ankle_pos[:, 1]) - floor_y
    stance_width = np.abs(np.sum((left_ankle_pos - right_ankle_pos) * left_horiz, axis=-1))

    # 7. Left & right foot contacts + debounced touchdown impulses.
    left_cols = [c for c, j in enumerate(foot_indices) if "left" in joint_names[j].lower()]
    right_cols = [c for c, j in enumerate(foot_indices) if "right" in joint_names[j].lower()]
    left_ankle_cols = [c for c in left_cols if "ankle" in joint_names[foot_indices[c]].lower() or "foot" in joint_names[foot_indices[c]].lower()] or left_cols
    right_ankle_cols = [c for c in right_cols if "ankle" in joint_names[foot_indices[c]].lower() or "foot" in joint_names[foot_indices[c]].lower()] or right_cols

    left_planted = (contacts[:, left_ankle_cols].max(axis=-1) > 0.5) if left_ankle_cols else np.zeros(num_frames, dtype=bool)
    right_planted = (contacts[:, right_ankle_cols].max(axis=-1) > 0.5) if right_ankle_cols else np.zeros(num_frames, dtype=bool)
    min_gap = max(2, int(round(0.25 * fps)))
    left_td = _debounced_touchdowns(left_planted, min_gap)
    right_td = _debounced_touchdowns(right_planted, min_gap)

    # 8. Signed L/R asymmetry signals (- = left leg slower/lower/dragged, + = right leg slower/lower/dragged).
    left_leg_vel = np.sqrt(np.mean(ang_speed[:, left_leg_idx] ** 2, axis=-1))
    right_leg_vel = np.sqrt(np.mean(ang_speed[:, right_leg_idx] ** 2, axis=-1))
    lr_asym_vel = (left_leg_vel - right_leg_vel) / (left_leg_vel + right_leg_vel + 0.5)
    lr_asym_height = left_ankle_pos[:, 1] - right_ankle_pos[:, 1]

    signals = np.stack(
        [
            root_speed,
            body_ang_vel,
            arm_ang_vel,
            root_y_norm,
            all_ang_vel,
            all_ang_acc,
            pelvis_roll,
            chest_rel_yaw,
            torso_pitch,
            swing_foot_clear,
            stance_width,
            left_td,
            right_td,
            lr_asym_vel,
            lr_asym_height,
        ],
        axis=-1,
    ).astype(np.float32)
    return signals


def _assemble_style_axes(mean_fn, std_fn, sig: torch.Tensor, cadence_hz: torch.Tensor) -> torch.Tensor:
    """Packs the 11 raw motion style axes from per-frame signals using clip-level or local reduction fns."""
    body_energy = mean_fn(sig[..., 1])
    arm_energy = mean_fn(sig[..., 2])
    crouch = mean_fn(sig[..., 3])
    bounce = std_fn(sig[..., 3])
    stiffness = mean_fn(sig[..., 5]) / (mean_fn(sig[..., 4]) + 0.05)
    sway = torch.sqrt(std_fn(sig[..., 6]) ** 2 + std_fn(sig[..., 7]) ** 2 + 1e-8)
    torso_lean = mean_fn(sig[..., 8])
    foot_lift = mean_fn(sig[..., 9])
    stance_width = mean_fn(sig[..., 10])
    step_size_raw = -cadence_hz  # Negated so + = longer / fewer steps at the same speed.
    asymmetry = mean_fn(sig[..., 13]) + mean_fn(sig[..., 14])
    return torch.stack(
        [
            body_energy,
            arm_energy,
            bounce,
            stiffness,
            sway,
            crouch,
            step_size_raw,
            torso_lean,
            foot_lift,
            stance_width,
            asymmetry,
        ],
        dim=-1,
    )


def aggregate_raw_style_features(
    frame_signals: torch.Tensor,            # (B, N, NUM_FRAME_SIGNALS) float
    frame_pad_mask: Optional[torch.Tensor] = None,  # (B, N) True = padded
    fps: float = 30.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregates per-frame signals over active unpadded frames into clip-level raw 11D features."""
    sig = frame_signals.float()
    batch_size, num_frames, _ = sig.shape
    valid_f = torch.ones((batch_size, num_frames), dtype=torch.float32, device=sig.device) if frame_pad_mask is None else (~frame_pad_mask).float()
    count = valid_f.sum(dim=1).clamp(min=1.0)

    def _wmean(x: torch.Tensor) -> torch.Tensor:
        return (x * valid_f).sum(dim=1) / count

    def _wstd(x: torch.Tensor) -> torch.Tensor:
        mu = _wmean(x)
        var = (((x - mu.unsqueeze(1)) ** 2) * valid_f).sum(dim=1) / count
        return torch.sqrt(var.clamp(min=1e-8))

    mean_speed = _wmean(sig[..., 0])
    total_steps = ((sig[..., 11] + sig[..., 12]) * valid_f).sum(dim=1)
    cadence_hz = total_steps / (count / fps).clamp(min=1e-3)
    raw_feats = _assemble_style_axes(_wmean, _wstd, sig, cadence_hz)

    valid_mask = torch.ones((batch_size, NUM_STYLE_AXES), dtype=torch.bool, device=sig.device)
    valid_mask[:, 6] = (mean_speed >= 0.25) & (total_steps >= 1.0)
    valid_mask[:, 8] = mean_speed >= 0.20
    return raw_feats, valid_mask, mean_speed


def aggregate_per_frame_style_features(
    frame_signals: torch.Tensor,                    # (B, N, NUM_FRAME_SIGNALS) float
    frame_pad_mask: Optional[torch.Tensor] = None,  # (B, N) True = padded
    fps: float = 30.0,
    smooth_sigma_frames: float = 10.0,
    kernel_size: int = 31,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes ~1-second locally-smoothed per-frame 11D raw style curves (B, N, 11)."""
    sig = frame_signals.float()
    batch_size, num_frames, _ = sig.shape
    device = sig.device
    valid_f = torch.ones((batch_size, num_frames), dtype=torch.float32, device=device) if frame_pad_mask is None else (~frame_pad_mask).float()

    half_k = kernel_size // 2
    grid = torch.arange(-half_k, half_k + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (grid / max(smooth_sigma_frames, 1.0)) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, kernel_size)
    w_sum = F.conv1d(valid_f.unsqueeze(1), kernel, padding=half_k).squeeze(1).clamp(min=1e-6)

    def _lmean(x: torch.Tensor) -> torch.Tensor:
        return F.conv1d((x * valid_f).unsqueeze(1), kernel, padding=half_k).squeeze(1) / w_sum

    def _lstd(x: torch.Tensor) -> torch.Tensor:
        mu = _lmean(x)
        ex2 = F.conv1d(((x * x) * valid_f).unsqueeze(1), kernel, padding=half_k).squeeze(1) / w_sum
        return torch.sqrt((ex2 - mu * mu).clamp(min=1e-8))

    local_speed = _lmean(sig[..., 0])
    cadence_hz = _lmean(sig[..., 11] + sig[..., 12]) * fps
    raw_feats = _assemble_style_axes(_lmean, _lstd, sig, cadence_hz)

    active_b = valid_f > 0.5
    valid_mask = active_b.unsqueeze(-1).expand(batch_size, num_frames, NUM_STYLE_AXES).clone()
    valid_mask[..., 6] = active_b & (local_speed >= 0.25) & (cadence_hz >= 0.40)
    valid_mask[..., 8] = active_b & (local_speed >= 0.20)
    return raw_feats, valid_mask, local_speed


def fit_style_norm_stats(
    train_raw_feats: torch.Tensor,    # (M_train, 11)
    train_valid_mask: torch.Tensor,   # (M_train, 11) bool
    train_speeds: torch.Tensor,       # (M_train,) m/s
    num_knots: int = 16,
    kernel_sigma_mps: float = 0.16,
) -> Dict[str, object]:
    """Fits smooth local-linear speed-residualization curves and global geometric stats."""
    feats_np = train_raw_feats.cpu().numpy().astype(np.float64)
    valid_np = train_valid_mask.cpu().numpy().astype(bool)
    speeds_np = train_speeds.cpu().numpy().astype(np.float64)

    v_low = float(np.percentile(speeds_np, 0.5))
    v_high = float(np.percentile(speeds_np, 99.5))
    if v_high - v_low < 0.25:
        v_low, v_high = max(0.0, v_low - 0.25), v_high + 0.50
    speed_knots = np.linspace(v_low, v_high, num_knots, dtype=np.float64)

    baseline_mean = np.zeros((num_knots, NUM_STYLE_AXES), dtype=np.float64)
    baseline_std = np.ones((num_knots, NUM_STYLE_AXES), dtype=np.float64)

    for axis_idx in range(NUM_STYLE_AXES):
        v_ok = valid_np[:, axis_idx]
        vals = feats_np[v_ok, axis_idx]
        spds = speeds_np[v_ok]
        if len(vals) < 4:
            continue

        g_med = float(np.median(vals))
        g_mad = float(np.median(np.abs(vals - g_med))) * 1.4826
        g_sd = max(g_mad if g_mad > 1e-5 else float(np.std(vals)), 1e-4)
        # Keep signed asymmetry centered exactly at 0.0 so 0 always means symmetric.
        g_mean = 0.0 if STYLE_AXIS_NAMES[axis_idx] == "asymmetry" else g_med

        if not SPEED_RESIDUALIZED_MASK[axis_idx]:
            baseline_mean[:, axis_idx] = g_mean
            baseline_std[:, axis_idx] = g_sd
            continue

        # Local-linear regression (LOESS) at each speed knot removes boundary slope bias cleanly.
        for k_idx, knot_v in enumerate(speed_knots):
            dv = spds - knot_v
            sigma = kernel_sigma_mps
            w = np.exp(-0.5 * (dv / sigma) ** 2)
            while float(w.sum()) < 25.0 and sigma < 1.0:
                sigma *= 1.5
                w = np.exp(-0.5 * (dv / sigma) ** 2)

            s0 = float(w.sum())
            if s0 > 1e-6 and float(np.sum(w * dv * dv)) > 1e-8:
                slope, intercept = np.polyfit(dv, vals, deg=1, w=np.sqrt(w))
                resid = vals - (intercept + slope * dv)
            elif s0 > 1e-6:
                intercept = float(np.sum(w * vals)) / s0
                resid = vals - intercept
            else:
                intercept, resid = g_med, vals - g_med

            local_var = float(np.sum((w / max(s0, 1e-8)) * (resid ** 2)))
            baseline_mean[k_idx, axis_idx] = intercept
            baseline_std[k_idx, axis_idx] = max(float(np.sqrt(max(local_var, 0.0))), 0.25 * g_sd, 1e-4)

    return {
        "axis_names": list(STYLE_AXIS_NAMES),
        "speed_residualized_mask": list(SPEED_RESIDUALIZED_MASK),
        "speed_knots": torch.from_numpy(speed_knots.astype(np.float32)),
        "baseline_mean": torch.from_numpy(baseline_mean.astype(np.float32)),
        "baseline_std": torch.from_numpy(baseline_std.astype(np.float32)),
        "clip_z": float(STYLE_CLIP_Z),
    }


def _interp_speed_curves(
    speeds: torch.Tensor,             # (*,) arbitrary leading shape
    speed_knots: torch.Tensor,        # (K,)
    knot_values: torch.Tensor,        # (K, A)
) -> torch.Tensor:
    """Vectorized piecewise-linear interpolation of (K, A) curves at speeds (*,) -> (*, A)."""
    orig_shape = speeds.shape
    flat = speeds.reshape(-1)
    knots = speed_knots.to(device=flat.device, dtype=flat.dtype)
    vals = knot_values.to(device=flat.device, dtype=flat.dtype)
    num_knots = knots.shape[0]
    clamped = flat.clamp(min=knots[0], max=knots[-1])
    hi_idx = torch.searchsorted(knots, clamped).clamp(min=1, max=num_knots - 1)
    lo_idx = hi_idx - 1
    v_lo, v_hi = knots[lo_idx], knots[hi_idx]
    alpha = ((clamped - v_lo) / (v_hi - v_lo).clamp(min=1e-6)).unsqueeze(-1)
    out = (1.0 - alpha) * vals[lo_idx] + alpha * vals[hi_idx]
    return out.reshape(*orig_shape, vals.shape[-1])


def normalize_style_features(
    raw_feats: torch.Tensor,          # (B, 11)
    valid_mask: torch.Tensor,         # (B, 11) bool
    mean_speed: torch.Tensor,         # (B,)
    norm_stats: Dict[str, object],
) -> torch.Tensor:
    """Applies speed-residualized (or global) normalization and clamps z-scores to [-3, +3]."""
    mu = _interp_speed_curves(mean_speed, norm_stats["speed_knots"], norm_stats["baseline_mean"])
    sd = _interp_speed_curves(mean_speed, norm_stats["speed_knots"], norm_stats["baseline_std"])
    clip_z = float(norm_stats.get("clip_z", STYLE_CLIP_Z))
    z = ((raw_feats - mu) / sd.clamp(min=1e-4)).clamp(-clip_z, clip_z)
    return torch.where(valid_mask, z, torch.zeros_like(z))


def target_steps_to_step_size_z(
    target_steps: float,
    path_dist_m: float,
    duration_sec: float,
    norm_stats: Dict[str, object],
) -> float:
    """Converts an animator's explicit target step count into the normalized step_size axis."""
    step_axis_idx = STYLE_AXIS_NAMES.index("step_size")
    speed = torch.tensor([path_dist_m / max(duration_sec, 1e-3)], dtype=torch.float32)
    mu = _interp_speed_curves(speed, norm_stats["speed_knots"], norm_stats["baseline_mean"])[0, step_axis_idx].item()
    sd = _interp_speed_curves(speed, norm_stats["speed_knots"], norm_stats["baseline_std"])[0, step_axis_idx].item()
    raw_step_size = -(float(target_steps) / max(duration_sec, 1e-3))
    clip_z = float(norm_stats.get("clip_z", STYLE_CLIP_Z))
    return float(np.clip((raw_step_size - mu) / max(sd, 1e-4), -clip_z, clip_z))


def compute_style_presets(
    window_style_vecs: torch.Tensor,  # (M, 11)
    window_style_valid: torch.Tensor, # (M, 11) bool
    style_ids: torch.Tensor,          # (M,)
    style_to_id: Dict[str, int],
) -> Dict[str, Dict[str, float]]:
    """Computes per-style median coordinates in the 11D motion space for UI presets."""
    presets: Dict[str, Dict[str, float]] = {}
    vecs_np = window_style_vecs.cpu().numpy()
    valid_np = window_style_valid.cpu().numpy()
    ids_np = style_ids.cpu().numpy()

    for style_name, sid in sorted(style_to_id.items()):
        rows = ids_np == sid
        if not np.any(rows):
            continue
        coords: Dict[str, float] = {}
        for axis_idx, axis_name in enumerate(STYLE_AXIS_NAMES):
            ok = rows & valid_np[:, axis_idx]
            coords[axis_name] = round(float(np.median(vecs_np[ok, axis_idx])), 3) if np.any(ok) else 0.0
        presets[style_name] = coords
    return presets


def norm_stats_to_device(norm_stats: Dict[str, object], device: torch.device) -> Dict[str, object]:
    """Moves tensor entries in style_norm_stats onto the target device once for fast GPU training."""
    out: Dict[str, object] = {}
    for key, val in norm_stats.items():
        out[key] = val.to(device) if isinstance(val, torch.Tensor) else val
    return out


def sample_style_conditioning_mask(
    valid_mask: torch.Tensor,         # (B, K) bool
    cfg_drop_prob: float = 0.15,
    sparse_prob: float = 0.30,
    subset_prob: float = 0.35,
) -> torch.Tensor:
    """Samples per-axis binary conditioning masks (B, K) float in {0, 1} for masked style training.

    Regimes:
      - cfg_drop_prob : all axes 0 (unconditional CFG null + pure keyframe/speed-driven Auto mode)
      - sparse_prob   : 1-2 random valid axes active (single-slider / Target-Steps overrides)
      - subset_prob   : random subset of axes kept with per-clip keep rate U(0.20, 0.70)
      - remainder     : all valid axes active (full style preset fidelity)
    """
    batch_size, num_axes = valid_mask.shape
    device = valid_mask.device
    valid_f = valid_mask.float()

    roll = torch.rand(batch_size, device=device)
    is_uncond = roll < cfg_drop_prob
    is_sparse = (roll >= cfg_drop_prob) & (roll < cfg_drop_prob + sparse_prob)
    is_subset = (roll >= cfg_drop_prob + sparse_prob) & (roll < cfg_drop_prob + sparse_prob + subset_prob)

    # Sparse regime: pick 1 or 2 valid axes per clip.
    scores = torch.rand((batch_size, num_axes), device=device) + valid_f
    num_pick = torch.randint(1, 3, (batch_size, 1), device=device)
    ranks = scores.argsort(dim=1, descending=True).argsort(dim=1)
    sparse_mask = (ranks < num_pick).float() * valid_f

    # Random subset regime: per-clip keep probability in [0.20, 0.70].
    keep_p = torch.empty((batch_size, 1), device=device).uniform_(0.20, 0.70)
    subset_mask = (torch.rand((batch_size, num_axes), device=device) < keep_p).float() * valid_f

    mask = valid_f.clone()
    mask = torch.where(is_subset.unsqueeze(-1), subset_mask, mask)
    mask = torch.where(is_sparse.unsqueeze(-1), sparse_mask, mask)
    mask = torch.where(is_uncond.unsqueeze(-1), torch.zeros_like(mask), mask)
    return mask


def sample_per_frame_style_mask(
    valid_mask: torch.Tensor,         # (B, N, K) bool
    cfg_drop_prob: float = 0.15,
    sparse_prob: float = 0.25,
    subset_prob: float = 0.30,
) -> torch.Tensor:
    """Samples per-frame active conditioning masks (B, N, K) float in {0, 1}.

    Chooses active axes consistently across each clip's frames (matching Blender slider pins),
    masked cleanly wherever an axis is locally invalid (e.g. step_size during standing pauses).
    """
    clip_valid = valid_mask.any(dim=1)  # (B, K)
    axis_mask = sample_style_conditioning_mask(
        clip_valid,
        cfg_drop_prob=cfg_drop_prob,
        sparse_prob=sparse_prob,
        subset_prob=subset_prob,
    )  # (B, K)
    return axis_mask.unsqueeze(1) * valid_mask.float()


def _fit_curve_length(values: Sequence[float], target_len: int) -> np.ndarray:
    """Slices or edge-pads a 1D per-frame curve to match `target_len` frames."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(arr) >= target_len:
        return arr[:target_len]
    pad = np.full(target_len - len(arr), float(arr[-1]), dtype=np.float32)
    return np.concatenate([arr, pad], axis=0)


def build_style_tensors_from_controls(
    axis_names: Sequence[str],
    norm_stats: Optional[Dict[str, object]],
    presets: Optional[Dict[str, Dict[str, float]]],
    preset_name: Optional[str] = None,
    style_controls: Optional[Dict[str, dict]] = None,
    step_mode: str = "auto",
    step_size_val: float = 0.0,
    target_steps: int = 0,
    path_dist_m: float = 0.0,
    duration_sec: float = 1.0,
    num_frames: int = 0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Builds (style_vec, style_mask, summary_str) as (1, K) or time-varying (1, N, K).

    Precedence:
      1. If style_controls is provided (e.g. from Blender UI), each axis's {enabled, value}
         and optional per-frame {values, enabled_values} curves are read directly.
      2. Otherwise, if preset_name matches a known preset, all axes load that preset's coordinates.
      3. Explicit step_mode ('auto' | 'size' | 'count') overrides the step_size axis cleanly.
    """
    num_axes = len(axis_names)
    clip_z = float(norm_stats.get("clip_z", STYLE_CLIP_Z)) if norm_stats else float(STYLE_CLIP_Z)
    vec = np.zeros(num_axes, dtype=np.float32)
    mask = np.zeros(num_axes, dtype=np.float32)
    curve_vecs: Dict[int, np.ndarray] = {}
    curve_masks: Dict[int, np.ndarray] = {}

    resolved_preset: Optional[str] = None
    if style_controls is not None:
        for idx, name in enumerate(axis_names):
            ctrl = style_controls.get(name)
            if not isinstance(ctrl, dict):
                continue
            has_en_curve = num_frames > 0 and isinstance(ctrl.get("enabled_values"), (list, tuple)) and len(ctrl["enabled_values"]) >= 2
            enabled = bool(ctrl.get("enabled", False))
            if not enabled and not has_en_curve:
                continue
            vec[idx] = float(np.clip(float(ctrl.get("value", 0.0)), -clip_z, clip_z))
            mask[idx] = 1.0
            if num_frames > 0 and isinstance(ctrl.get("values"), (list, tuple)) and len(ctrl["values"]) >= 2:
                curve_vecs[idx] = np.clip(_fit_curve_length(ctrl["values"], num_frames), -clip_z, clip_z)
            if has_en_curve:
                curve_masks[idx] = (np.asarray(_fit_curve_length(ctrl["enabled_values"], num_frames)) > 0.5).astype(np.float32)
    elif preset_name and preset_name.lower() not in ("none", "auto", "custom"):
        preset_map = presets or {}
        # Case-insensitive lookup for convenience.
        match_key = next((k for k in preset_map if k.lower() == preset_name.lower()), None)
        if match_key is not None:
            resolved_preset = match_key
            coords = preset_map[match_key]
            for idx, name in enumerate(axis_names):
                if name in coords:
                    vec[idx] = float(np.clip(float(coords[name]), -clip_z, clip_z))
                    mask[idx] = 1.0

    # Handle explicit step_mode override ('auto' | 'size' | 'count').
    if "step_size" in axis_names:
        step_idx = list(axis_names).index("step_size")
        mode_low = (step_mode or "auto").lower()
        if mode_low == "auto" and style_controls is not None:
            vec[step_idx] = 0.0
            mask[step_idx] = 0.0
            curve_vecs.pop(step_idx, None)
            curve_masks.pop(step_idx, None)
        elif mode_low == "size":
            vec[step_idx] = float(np.clip(float(step_size_val), -clip_z, clip_z))
            mask[step_idx] = 1.0
            step_ctrl = style_controls.get("step_size") if isinstance(style_controls, dict) else None
            if num_frames > 0 and isinstance(step_ctrl, dict) and isinstance(step_ctrl.get("values"), (list, tuple)) and len(step_ctrl["values"]) >= 2:
                curve_vecs[step_idx] = np.clip(_fit_curve_length(step_ctrl["values"], num_frames), -clip_z, clip_z)
        elif mode_low == "count" and target_steps > 0 and norm_stats is not None:
            vec[step_idx] = target_steps_to_step_size_z(
                target_steps=float(target_steps),
                path_dist_m=max(float(path_dist_m), 0.1),
                duration_sec=max(float(duration_sec), 0.1),
                norm_stats=norm_stats,
            )
            mask[step_idx] = 1.0
            curve_vecs.pop(step_idx, None)
            curve_masks.pop(step_idx, None)

    is_time_varying = num_frames > 0 and (bool(curve_vecs) or bool(curve_masks))
    if is_time_varying:
        vec_seq = np.repeat(vec[None, :], num_frames, axis=0)
        mask_seq = np.repeat(mask[None, :], num_frames, axis=0)
        for idx, arr in curve_vecs.items():
            vec_seq[:, idx] = arr
        for idx, arr in curve_masks.items():
            mask_seq[:, idx] = arr
        vec_t = torch.from_numpy(vec_seq).unsqueeze(0).to(device=device)
        mask_t = torch.from_numpy(mask_seq).unsqueeze(0).to(device=device)
        active_axes = [
            f"{name}{'*' if (i in curve_vecs or i in curve_masks) else ''}"
            for i, name in enumerate(axis_names)
            if mask_seq[:, i].max() > 0.5
        ]
        summary = (
            "Auto (unconditional)"
            if not active_axes
            else f"Curves: {', '.join(active_axes[:4])}" + (f" (+{len(active_axes) - 4})" if len(active_axes) > 4 else "")
        )
        return vec_t, mask_t, summary

    active_parts = [f"{name}={vec[i]:+.2f}" for i, name in enumerate(axis_names) if mask[i] > 0.5]
    if not active_parts:
        summary = "Auto (unconditional)"
    elif resolved_preset:
        summary = f"Preset:{resolved_preset} ({len(active_parts)} axes)"
    else:
        summary = ", ".join(active_parts[:4]) + (f" (+{len(active_parts) - 4} more)" if len(active_parts) > 4 else "")

    vec_t = torch.from_numpy(vec).unsqueeze(0).to(device=device)
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device=device)
    return vec_t, mask_t, summary
