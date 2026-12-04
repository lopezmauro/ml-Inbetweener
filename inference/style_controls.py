"""Pure-NumPy inference subset of ``core/motion_style.py`` (zero PyTorch / SciPy imports)."""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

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
    "arm_spread",
]
STYLE_CLIP_Z = 3.0


def resolve_skeleton_groups(joint_names: Sequence[str]) -> Dict[str, object]:
    """Identifies semantic joint indices from standard BVH joint naming (100STYLE / Mixamo)."""
    low_names = [n.lower() for n in joint_names]

    def _first_match(cond_fn, fallback: int) -> int:
        for i, low in enumerate(low_names):
            if cond_fn(low):
                return i
        return fallback

    left_hip = _first_match(lambda s: "left" in s and ("hip" in s or "upleg" in s), 0)
    right_hip = _first_match(lambda s: "right" in s and ("hip" in s or "upleg" in s), 0)
    left_ankle = _first_match(lambda s: "left" in s and ("ankle" in s or "foot" in s), left_hip)
    right_ankle = _first_match(lambda s: "right" in s and ("ankle" in s or "foot" in s), right_hip)
    return {
        "left_hip": left_hip,
        "right_hip": right_hip,
        "left_ankle": left_ankle,
        "right_ankle": right_ankle,
    }


def _interp_speed_curves_np(
    speeds: np.ndarray,
    speed_knots: np.ndarray,
    knot_values: np.ndarray,
) -> np.ndarray:
    """Vectorized piecewise-linear interpolation of (K, A) curves at speeds (*,) -> (*, A)."""
    orig_shape = speeds.shape
    flat = np.asarray(speeds, dtype=np.float32).reshape(-1)
    knots = np.asarray(speed_knots, dtype=np.float32)
    vals = np.asarray(knot_values, dtype=np.float32)
    num_knots = knots.shape[0]
    clamped = np.clip(flat, knots[0], knots[-1])
    hi_idx = np.clip(np.searchsorted(knots, clamped), 1, num_knots - 1)
    lo_idx = hi_idx - 1
    v_lo, v_hi = knots[lo_idx], knots[hi_idx]
    alpha = ((clamped - v_lo) / np.maximum(v_hi - v_lo, 1e-6))[:, None]
    out = (1.0 - alpha) * vals[lo_idx] + alpha * vals[hi_idx]
    return out.reshape(*orig_shape, vals.shape[-1])


def target_steps_to_step_size_z(
    target_steps: float,
    path_dist_m: float,
    duration_sec: float,
    norm_stats: Dict[str, object],
) -> float:
    """Converts an animator's explicit target step count into the normalized step_size axis."""
    axis_names = list(norm_stats.get("axis_names", STYLE_AXIS_NAMES))
    step_axis_idx = axis_names.index("step_size")
    speed = np.array([path_dist_m / max(duration_sec, 1e-3)], dtype=np.float32)
    mu = float(_interp_speed_curves_np(speed, norm_stats["speed_knots"], norm_stats["baseline_mean"])[0, step_axis_idx])
    sd = float(_interp_speed_curves_np(speed, norm_stats["speed_knots"], norm_stats["baseline_std"])[0, step_axis_idx])
    raw_step_size = -(float(target_steps) / max(duration_sec, 1e-3))
    clip_z = float(norm_stats.get("clip_z", STYLE_CLIP_Z))
    return float(np.clip((raw_step_size - mu) / max(sd, 1e-4), -clip_z, clip_z))


def _fit_curve_length(values: Sequence[float], target_len: int) -> np.ndarray:
    """Slices or edge-pads a 1D per-frame curve to match `target_len` frames."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(arr) >= target_len:
        return arr[:target_len]
    pad = np.full(target_len - len(arr), float(arr[-1]), dtype=np.float32)
    return np.concatenate([arr, pad], axis=0)


def build_style_arrays_from_controls(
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
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Pure-NumPy mirror of ``core.motion_style.build_style_tensors_from_controls``."""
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
            has_en_curve = (
                num_frames > 0
                and isinstance(ctrl.get("enabled_values"), (list, tuple))
                and len(ctrl["enabled_values"]) >= 2
            )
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
        match_key = next((k for k in preset_map if k.lower() == preset_name.lower()), None)
        if match_key is not None:
            resolved_preset = match_key
            coords = preset_map[match_key]
            for idx, name in enumerate(axis_names):
                if name in coords:
                    vec[idx] = float(np.clip(float(coords[name]), -clip_z, clip_z))
                    mask[idx] = 1.0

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
            if (
                num_frames > 0
                and isinstance(step_ctrl, dict)
                and isinstance(step_ctrl.get("values"), (list, tuple))
                and len(step_ctrl["values"]) >= 2
            ):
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
        return vec_seq[None, :, :].astype(np.float32), mask_seq[None, :, :].astype(np.float32), summary

    active_parts = [f"{name}={vec[i]:+.2f}" for i, name in enumerate(axis_names) if mask[i] > 0.5]
    if not active_parts:
        summary = "Auto (unconditional)"
    elif resolved_preset:
        summary = f"Preset:{resolved_preset} ({len(active_parts)} axes)"
    else:
        summary = ", ".join(active_parts[:4]) + (f" (+{len(active_parts) - 4})" if len(active_parts) > 4 else "")
    return vec[None, :].astype(np.float32), mask[None, :].astype(np.float32), summary
