"""Unified DCC-agnostic inference pipeline supporting both standalone ONNX bundles and PyTorch checkpoints.

- **ONNX mode (plug-and-play):** pass ``model_dir`` (containing ``model.onnx`` + ``model_meta.json``)
  or explicit ``model_onnx`` + ``meta_json``. Never imports ``torch`` or ``scipy``.
- **PyTorch mode (dev / training):** pass ``ckpt_pt`` (``.pt``) + ``data_pt`` (``.pt``).
  Lazy-imports ``torch`` only when a ``.pt`` file is loaded.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.backends import OnnxBackend, TorchBackend
from inference.chaining import (
    build_pose_weight_vector,
    compute_polyline_arc_length,
    generate_chained_motion,
    resolve_inbetween_frames,
)
from inference.foot_ik import _normalize_foot_ik_weights, apply_foot_lock_ik
from inference.math_utils import (
    EFFECTOR_NAMES,
    matrix_to_quat_xyzw,
    matrix_to_rotvec,
    rotvec_to_matrix,
    slerp_rotation_matrix,
    write_bvh_np,
)
from inference.sampler import estimate_transition_frames
from inference.style_controls import (
    STYLE_AXIS_NAMES,
    build_style_arrays_from_controls,
    resolve_skeleton_groups,
)

MAX_CHAINED_FRAMES = 1200

_DATASET_META_KEYS = (
    "joint_names",
    "parents",
    "offsets_m",
    "foot_indices",
    "fps",
    "window",
    "mean",
    "std",
    "scale_to_m",
    "header_text",
    "channels",
    "rot_orders",
    "style_stats",
    "style_axis_names",
    "style_norm_stats",
    "style_presets",
)


def _to_numpy_f32(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy().astype(np.float32)
    return np.asarray(val, dtype=np.float32)


def _normalize_meta_dict(raw_meta: dict) -> dict:
    """Converts tensor/list fields in metadata (.json or stripped .pt) into uniform float32 NumPy arrays."""
    meta = dict(raw_meta)
    for key in ("mean", "std", "offsets_m"):
        if key in meta:
            meta[key] = _to_numpy_f32(meta[key])
    if "parents" in meta:
        meta["parents"] = [int(p) for p in meta["parents"]]
    if "foot_indices" in meta:
        meta["foot_indices"] = [int(i) for i in meta["foot_indices"]]
    if isinstance(meta.get("style_norm_stats"), dict):
        sns = dict(meta["style_norm_stats"])
        for key in ("speed_knots", "baseline_mean", "baseline_std"):
            if key in sns:
                sns[key] = _to_numpy_f32(sns[key])
        meta["style_norm_stats"] = sns
    return meta


def _load_metadata_file(path: Path) -> dict:
    """Loads compact metadata from either ``model_meta.json`` or a ``.pt`` dataset (lazy-importing torch)."""
    if path.suffix.lower() == ".json":
        return _normalize_meta_dict(json.loads(path.read_text(encoding="utf-8")))
    import torch

    raw_pkg = torch.load(path, map_location="cpu", weights_only=False)
    stripped = {k: raw_pkg[k] for k in _DATASET_META_KEYS if k in raw_pkg}
    del raw_pkg
    return _normalize_meta_dict(stripped)


def resolve_model_sources(req_or_msg: dict) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolves ``(model_path, meta_path)`` for either ONNX bundles or PyTorch checkpoints."""
    model_path: Optional[Path] = None
    meta_path: Optional[Path] = None

    if req_or_msg.get("model_dir"):
        mdir = Path(req_or_msg["model_dir"])
        model_path = mdir / "model.onnx"
        meta_path = mdir / "model_meta.json"

    if req_or_msg.get("model_onnx"):
        model_path = Path(req_or_msg["model_onnx"])
    elif model_path is None and req_or_msg.get("ckpt_pt"):
        model_path = Path(req_or_msg["ckpt_pt"])

    if req_or_msg.get("meta_json"):
        meta_path = Path(req_or_msg["meta_json"])
    elif meta_path is None and req_or_msg.get("data_pt"):
        meta_path = Path(req_or_msg["data_pt"])
    elif meta_path is None and model_path is not None and model_path.suffix.lower() == ".onnx":
        sibling = model_path.parent / "model_meta.json"
        if sibling.exists():
            meta_path = sibling

    return model_path, meta_path


class InferenceCache:
    """Keeps metadata and the active model backend (ONNX or PyTorch) hot across DCC requests."""

    def __init__(self, device_pref: str = "auto"):
        self.device_pref = device_pref
        self._meta_key: Optional[Tuple[str, int]] = None
        self._meta: Optional[dict] = None
        self._model_key: Optional[Tuple[str, int, str]] = None
        self._backend: Optional[Any] = None
        self._ckpt_meta: Dict[str, Any] = {}

    def resolve_device_label(self, override: Optional[str] = None, backend_hint: str = "onnx") -> str:
        pref = (override or self.device_pref or "auto").lower()
        if pref == "cpu":
            return "cpu"
        if backend_hint == "onnx":
            try:
                import onnxruntime as ort

                return "dml" if "DmlExecutionProvider" in ort.get_available_providers() else "cpu"
            except ImportError:
                return "cpu"
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def get_metadata(self, meta_path: Path) -> dict:
        resolved = meta_path.resolve()
        mtime = resolved.stat().st_mtime_ns
        key = (str(resolved), mtime)
        if self._meta_key != key or self._meta is None:
            self._meta = _load_metadata_file(resolved)
            self._meta_key = key
        return self._meta

    # Backward-compatible alias for earlier callers.
    get_dataset = get_metadata

    def get_backend(
        self,
        model_path: Path,
        meta: Optional[dict] = None,
        device_override: Optional[str] = None,
    ) -> Tuple[Any, dict]:
        resolved = model_path.resolve()
        mtime = resolved.stat().st_mtime_ns
        is_onnx = resolved.suffix.lower() == ".onnx"
        pref = (device_override or self.device_pref or "auto").lower()
        key = (str(resolved), mtime, pref)

        if self._model_key != key or self._backend is None:
            if is_onnx:
                style_dim = int((meta or {}).get("style_dim", 12))
                self._backend = OnnxBackend(resolved, style_dim=style_dim, device_pref=pref)
                self._ckpt_meta = dict(meta or {})
            else:
                self._backend = TorchBackend.from_checkpoint_path(resolved, device_pref=pref)
                self._ckpt_meta = _normalize_meta_dict(self._backend.ckpt_meta)
            self._model_key = key

        return self._backend, self._ckpt_meta


def list_dataset_metadata(meta_path: Path, cache: Optional[InferenceCache] = None) -> dict:
    """Returns sorted preset names, joint names, continuous style metadata, and effector handle names."""
    pkg = cache.get_metadata(meta_path) if cache is not None else _load_metadata_file(meta_path)
    style_presets = pkg.get("style_presets", {})
    return {
        "styles": ["None"] + sorted(style_presets.keys()),
        "joint_names": list(pkg["joint_names"]),
        "style_axis_names": list(pkg.get("style_axis_names", STYLE_AXIS_NAMES)),
        "style_presets": style_presets,
        "effector_names": list(EFFECTOR_NAMES),
    }


def pose_dict_to_arrays(pose_dict: dict, joint_names: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts root_pos_m (3,) and local_rots (J, 3, 3) ordered by skeleton joint_names."""
    root_pos_m = np.array(pose_dict["root_pos_m"], dtype=np.float32)
    bone_mats: Dict[str, list] = pose_dict["local_rots"]
    num_joints = len(joint_names)
    local_rots = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_joints, axis=0)
    for joint_idx, name in enumerate(joint_names):
        if name in bone_mats:
            local_rots[joint_idx] = np.array(bone_mats[name], dtype=np.float32)
    return root_pos_m, local_rots


def apply_smooth_boundary_easing(
    world_root_m: np.ndarray,
    world_rots: np.ndarray,
    weight_mask: np.ndarray,
    ease_frames: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Spreads any leftover seam residual at hard-locked (w == 1) frames smoothly over +-ease_frames."""
    num_frames, num_joints = world_rots.shape[0], world_rots.shape[1]
    if ease_frames <= 0 or num_frames < 4:
        return world_root_m, world_rots

    out_root = world_root_m.copy()
    out_rots = world_rots.copy()

    root_hard_frames = np.where(weight_mask[:, :3].min(axis=-1) >= 0.999)[0].tolist()
    root_delta_accum = np.zeros_like(out_root)
    for idx_pos, lock_f in enumerate(root_hard_frames):
        if lock_f == 0:
            est_pos = world_root_m[1] - (world_root_m[2] - world_root_m[1])
        elif lock_f == num_frames - 1:
            est_pos = world_root_m[-2] + (world_root_m[-2] - world_root_m[-3])
        else:
            est_pos = 0.5 * (world_root_m[lock_f - 1] + world_root_m[lock_f + 1])

        residual = world_root_m[lock_f] - est_pos
        if float(np.linalg.norm(residual)) < 1e-4:
            continue

        prev_lock = root_hard_frames[idx_pos - 1] if idx_pos > 0 else -1
        next_lock = root_hard_frames[idx_pos + 1] if idx_pos + 1 < len(root_hard_frames) else num_frames
        left_span = min(ease_frames, (lock_f - prev_lock - 1) // 2) if prev_lock >= 0 else min(ease_frames, lock_f)
        right_span = min(ease_frames, (next_lock - lock_f - 1) // 2) if next_lock < num_frames else min(ease_frames, num_frames - 1 - lock_f)

        for offset in range(1, left_span + 1):
            alpha = 0.5 * (1.0 + math.cos(math.pi * offset / (left_span + 1)))
            root_delta_accum[lock_f - offset] += alpha * residual
        for offset in range(1, right_span + 1):
            alpha = 0.5 * (1.0 + math.cos(math.pi * offset / (right_span + 1)))
            root_delta_accum[lock_f + offset] += alpha * residual
    out_root = out_root + root_delta_accum

    for joint_idx in range(num_joints):
        col_start = 3 + 6 * joint_idx
        bone_hard_frames = np.where(weight_mask[:, col_start : col_start + 6].min(axis=-1) >= 0.999)[0].tolist()
        if not bone_hard_frames:
            continue

        rotvec_accum = np.zeros((num_frames, 3), dtype=np.float32)
        for idx_pos, lock_f in enumerate(bone_hard_frames):
            if lock_f == 0:
                est_rot = world_rots[1, joint_idx]
            elif lock_f == num_frames - 1:
                est_rot = world_rots[num_frames - 2, joint_idx]
            else:
                est_rot = slerp_rotation_matrix(world_rots[lock_f - 1, joint_idx], world_rots[lock_f + 1, joint_idx], 0.5)

            delta_rotvec = matrix_to_rotvec(world_rots[lock_f, joint_idx] @ est_rot.T)
            if float(np.linalg.norm(delta_rotvec)) < 1e-4:
                continue

            prev_lock = bone_hard_frames[idx_pos - 1] if idx_pos > 0 else -1
            next_lock = bone_hard_frames[idx_pos + 1] if idx_pos + 1 < len(bone_hard_frames) else num_frames
            left_span = min(ease_frames, (lock_f - prev_lock - 1) // 2) if prev_lock >= 0 else min(ease_frames, lock_f)
            right_span = min(ease_frames, (next_lock - lock_f - 1) // 2) if next_lock < num_frames else min(ease_frames, num_frames - 1 - lock_f)

            for offset in range(1, left_span + 1):
                alpha = 0.5 * (1.0 + math.cos(math.pi * offset / (left_span + 1)))
                rotvec_accum[lock_f - offset] += alpha * delta_rotvec
            for offset in range(1, right_span + 1):
                alpha = 0.5 * (1.0 + math.cos(math.pi * offset / (right_span + 1)))
                rotvec_accum[lock_f + offset] += alpha * delta_rotvec

        for frame_idx in range(num_frames):
            if float(np.linalg.norm(rotvec_accum[frame_idx])) > 1e-5:
                delta_m = rotvec_to_matrix(rotvec_accum[frame_idx])
                out_rots[frame_idx, joint_idx] = delta_m @ out_rots[frame_idx, joint_idx]

    return out_root.astype(np.float32), out_rots.astype(np.float32)


def _pack_motion_payload(
    world_root_m: np.ndarray,
    local_rots: np.ndarray,
    joint_names: List[str],
    fps: float,
) -> dict:
    """Packs compact motion arrays (root XYZ + per-bone WXYZ quaternions) for direct DCC keyframe bake."""
    num_frames, num_joints = local_rots.shape[0], local_rots.shape[1]
    quats_xyzw = matrix_to_quat_xyzw(local_rots.reshape(-1, 3, 3)).reshape(num_frames, num_joints, 4)
    quats_wxyz = np.concatenate([quats_xyzw[..., 3:4], quats_xyzw[..., 0:3]], axis=-1).astype(np.float32)
    return {
        "fps": float(fps),
        "joint_names": list(joint_names),
        "root_pos_m": np.round(world_root_m, 5).tolist(),
        "local_quats_wxyz": np.round(quats_wxyz, 5).tolist(),
    }


def run_inference_request(
    req: dict,
    cache: Optional[InferenceCache] = None,
    window_noises: Optional[List[np.ndarray]] = None,
) -> dict:
    """Executes one DCC-agnostic motion in-betweening request via ONNX Runtime or PyTorch."""
    t_start = time.perf_counter()
    model_path, meta_path = resolve_model_sources(req)
    if model_path is None or meta_path is None:
        raise ValueError("Request must provide 'model_dir', ('model_onnx'+'meta_json'), or ('ckpt_pt'+'data_pt').")

    out_bvh = Path(req["out_bvh"]) if req.get("out_bvh") else None
    write_bvh_file = out_bvh is not None and bool(req.get("write_bvh", True))
    device_pref = str(req.get("device", "auto")).lower()

    if cache is not None:
        dataset_meta = cache.get_metadata(meta_path)
        inbetweener, ckpt_meta = cache.get_backend(model_path, meta=dataset_meta, device_override=device_pref)
    else:
        dataset_meta = _load_metadata_file(meta_path)
        if model_path.suffix.lower() == ".onnx":
            inbetweener = OnnxBackend(model_path, style_dim=int(dataset_meta["style_dim"]), device_pref=device_pref)
            ckpt_meta = dataset_meta
        else:
            inbetweener = TorchBackend.from_checkpoint_path(model_path, device_pref=device_pref)
            ckpt_meta = _normalize_meta_dict(inbetweener.ckpt_meta)

    joint_names: List[str] = list(dataset_meta["joint_names"])
    parents: List[int] = list(dataset_meta["parents"])
    offsets_m: np.ndarray = dataset_meta["offsets_m"]
    foot_indices: List[int] = list(dataset_meta["foot_indices"])
    fps = float(dataset_meta.get("fps", 30.0))
    feat_dim = int(ckpt_meta.get("feat_dim", dataset_meta["mean"].shape[0]))
    model_max_frames = int(ckpt_meta.get("max_frames", dataset_meta.get("window", 120)))
    min_frames = int(ckpt_meta.get("min_frames", 24))
    skel = resolve_skeleton_groups(joint_names)
    left_hip_idx, right_hip_idx = int(skel["left_hip"]), int(skel["right_hip"])

    start_root, start_rots = pose_dict_to_arrays(req["start_pose"], joint_names)
    end_root, end_rots = pose_dict_to_arrays(req["end_pose"], joint_names)
    end_weight_vec, end_all_hard = build_pose_weight_vector(
        float(req.get("end_root_weight", 1.0)), req.get("end_bone_weights", None), joint_names, feat_dim
    )

    parsed_inbetweens: List[dict] = []
    waypoint_roots: List[np.ndarray] = []
    for inb in req.get("inbetweens", []):
        inb_root, inb_rots = pose_dict_to_arrays(inb["pose"], joint_names)
        root_w = float(np.clip(inb.get("root_weight", 1.0), 0.0, 1.0))
        weight_vec, all_hard = build_pose_weight_vector(root_w, inb.get("bone_weights", {}), joint_names, feat_dim)
        parsed_inbetweens.append({
            "world_root": inb_root,
            "world_rots": inb_rots,
            "auto_frame": bool(inb.get("auto_frame", False)),
            "frame": int(inb.get("frame", -1)),
            "root_weight": root_w,
            "weight_vec": weight_vec,
            "all_hard": all_hard,
        })
        if root_w > 0.1:
            waypoint_roots.append(inb_root)

    raw_path_curve = req.get("path_curve")
    path_curve = (
        raw_path_curve
        if (
            isinstance(raw_path_curve, dict)
            and len(raw_path_curve.get("points_xz_m", ())) >= 2
            and float(raw_path_curve.get("strength", 0.75)) > 1e-4
        )
        else None
    )
    curve_dist_m = (
        compute_polyline_arc_length(np.asarray(path_curve["points_xz_m"], dtype=np.float64))[1]
        if path_curve is not None
        else None
    )

    style_name = req.get("style", "None")
    resolved_style = style_name if style_name in dataset_meta.get("style_stats", {}) else None
    enable_chaining = bool(req.get("enable_chaining", True))
    max_total_frames = MAX_CHAINED_FRAMES if enable_chaining else model_max_frames
    requested_frames = int(req.get("frames", 0))
    duration_scale = float(np.clip(req.get("duration_scale", 1.0), 0.5, 1.5))

    if requested_frames > 0:
        num_frames = max(12, min(max_total_frames, requested_frames))
    else:
        num_frames = estimate_transition_frames(
            start_root,
            end_root,
            resolved_style,
            dataset_meta,
            min_frames=min_frames,
            max_frames=max_total_frames,
            fps=fps,
            duration_buffer=duration_scale,
            waypoint_poses=waypoint_roots,
            path_dist_override_m=curve_dist_m,
        )
        if isinstance(path_curve, dict):
            extra_hold = max(0, int(path_curve.get("extra_hold_frames", 0)))
            min_marker_f = max(0, int(path_curve.get("min_frames_for_markers", 0)))
            if extra_hold > 0:
                num_frames = min(max_total_frames, num_frames + extra_hold)
            if min_marker_f > 0:
                num_frames = min(max_total_frames, max(num_frames, min_marker_f))

    path_points = [start_root] + waypoint_roots + [end_root]
    path_dist_m = (
        float(curve_dist_m)
        if curve_dist_m is not None
        else sum(math.hypot(float(b[0] - a[0]), float(b[2] - a[2])) for a, b in zip(path_points[:-1], path_points[1:]))
    )
    axis_names = ckpt_meta.get("style_axis_names", dataset_meta.get("style_axis_names", STYLE_AXIS_NAMES))
    norm_stats = ckpt_meta.get("style_norm_stats") or dataset_meta.get("style_norm_stats")
    presets = ckpt_meta.get("style_presets") or dataset_meta.get("style_presets", {})
    style_vec, style_mask, style_summary = build_style_arrays_from_controls(
        axis_names=axis_names,
        norm_stats=norm_stats,
        presets=presets,
        preset_name=style_name,
        style_controls=req.get("style_controls", None),
        step_mode=str(req.get("step_mode", "auto")),
        step_size_val=float(req.get("step_size", 0.0)),
        target_steps=int(req.get("target_steps", 0)),
        path_dist_m=path_dist_m,
        duration_sec=float(num_frames) / fps,
        num_frames=num_frames,
    )
    print(f"[DCC MotionStyle] {style_summary}")

    resolved_frames = resolve_inbetween_frames(start_root, end_root, parsed_inbetweens, num_frames, path_curve=path_curve)
    hard_locked_frames = [0]
    if end_all_hard:
        hard_locked_frames.append(num_frames - 1)
    for item, target_f in zip(parsed_inbetweens, resolved_frames):
        item["target_f"] = target_f
        if item["all_hard"]:
            hard_locked_frames.append(target_f)

    effector_names = [n.lower() for n in EFFECTOR_NAMES]
    effector_name_to_idx = {name: idx for idx, name in enumerate(effector_names)}
    resolved_handles: List[dict] = []
    for hdl in req.get("handles", []):
        eff_key = str(hdl.get("effector", "")).lower()
        if eff_key not in effector_name_to_idx:
            continue
        raw_f0 = int(hdl.get("frame_start", hdl.get("frame", 2))) - 1
        raw_f1 = max(raw_f0, int(hdl.get("frame_end", hdl.get("frame", raw_f0 + 1))) - 1)
        if raw_f1 < 1 or raw_f0 > num_frames - 2:
            continue
        f_start = max(1, raw_f0)
        f_end = min(num_frames - 2, raw_f1)
        lo = f_start - raw_f0
        hi = f_end - raw_f0 + 1
        world_pos = np.asarray(hdl["world_pos_m"], dtype=np.float32)
        if world_pos.ndim == 2:
            world_pos = world_pos[lo:hi]
            if len(world_pos) == 0:
                continue
        raw_weights = hdl.get("weights")
        if raw_weights is not None:
            weights_arr = np.clip(np.asarray(raw_weights, dtype=np.float32)[lo:hi], 0.0, 1.0)
            if len(weights_arr) != (f_end - f_start + 1):
                weights_arr = None
        else:
            weights_arr = None
        resolved_handles.append({
            "effector_idx": effector_name_to_idx[eff_key],
            "frame_start": f_start,
            "frame_end": f_end,
            "world_pos_m": world_pos,
            "weight": float(np.clip(hdl.get("weight", 1.0), 0.0, 1.0)),
            "weights": weights_arr,
        })

    mean = ckpt_meta.get("mean", dataset_meta["mean"])
    std = ckpt_meta.get("std", dataset_meta["std"])
    chain_overlap = int(np.clip(req.get("chain_overlap", 4), 2, 8))
    chain_lookahead = int(np.clip(req.get("chain_lookahead", 24), 0, 40))
    auto_turn_path = bool(req.get("auto_turn_path", True))

    foot_ik_enabled = bool(req.get("foot_ik", True))
    foot_ik_weights: Optional[np.ndarray] = None
    if foot_ik_enabled:
        raw_ik_w = req.get("foot_ik_weights")
        if raw_ik_w is not None:
            foot_ik_weights = _normalize_foot_ik_weights(raw_ik_w, num_frames)
        elif "foot_ik_weight" in req:
            scalar_w = float(np.clip(req.get("foot_ik_weight", 1.0), 0.0, 1.0))
            if scalar_w < 0.9999:
                foot_ik_weights = np.full(num_frames, scalar_w, dtype=np.float32)
    has_foot_ik = foot_ik_enabled and (foot_ik_weights is None or float(foot_ik_weights.max()) > 1e-4)

    world_root_m, world_rots, pred_contacts, user_weight_mask, num_windows = generate_chained_motion(
        inbetweener=inbetweener,
        start_root=start_root,
        start_rots=start_rots,
        end_root=end_root,
        end_rots=end_rots,
        end_weight_vec=end_weight_vec,
        resolved_inbetweens=parsed_inbetweens,
        total_frames=num_frames,
        mean=mean,
        std=std,
        parents=parents,
        offsets_m=offsets_m,
        foot_indices=foot_indices,
        left_hip_idx=left_hip_idx,
        right_hip_idx=right_hip_idx,
        window_size=model_max_frames,
        overlap=chain_overlap,
        lookahead=chain_lookahead,
        min_frames=min_frames,
        auto_turn_path=auto_turn_path,
        cfg_scale=float(req.get("cfg", 1.75)),
        steps=int(req.get("steps", 20)),
        seed=int(req.get("seed", 42)),
        style_vec=style_vec,
        style_mask=style_mask,
        resolved_handles=resolved_handles,
        path_curve=path_curve,
        joint_names=joint_names,
        window_noises=window_noises,
        foot_lock_guide=has_foot_ik,
        foot_ik_weights=foot_ik_weights,
    )

    if bool(req.get("boundary_ease", True)):
        world_root_m, world_rots = apply_smooth_boundary_easing(
            world_root_m=world_root_m,
            world_rots=world_rots,
            weight_mask=user_weight_mask,
            ease_frames=int(req.get("ease_frames", 6)),
        )

    if has_foot_ik and num_frames >= 4:
        world_root_m, world_rots = apply_foot_lock_ik(
            root_pos_m=world_root_m,
            local_rots=world_rots,
            pred_contacts=pred_contacts,
            joint_names=joint_names,
            parents=parents,
            offsets_m=offsets_m,
            foot_indices=foot_indices,
            locked_frames=tuple(sorted(set(hard_locked_frames))),
            blend_frames=4,
            fps=fps,
            foot_ik_weights=foot_ik_weights,
        )

    if write_bvh_file and out_bvh is not None:
        write_bvh_np(
            out_bvh,
            dataset_meta["header_text"],
            dataset_meta["channels"],
            dataset_meta["rot_orders"],
            world_root_m / float(dataset_meta["scale_to_m"]),
            world_rots,
            frame_time=1.0 / fps,
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    resp = {
        "status": "ok",
        "out_bvh": str(out_bvh.resolve()) if (write_bvh_file and out_bvh is not None) else None,
        "frames": num_frames,
        "num_windows": num_windows,
        "style": style_summary,
        "num_inbetweens": len(parsed_inbetweens),
        "num_handles": len(resolved_handles),
        "backend": inbetweener.backend_name,
        "device": inbetweener.device_label,
        "provider": inbetweener.provider,
        "elapsed_ms": round(elapsed_ms, 1),
    }
    if bool(req.get("return_motion_data", False)):
        resp["motion"] = _pack_motion_payload(world_root_m, world_rots, joint_names, fps)
    print(f"[DCC Infer] Generated {num_frames}f ({num_windows} window(s), style={style_summary}, {inbetweener.provider}) in {elapsed_ms:.0f}ms")
    return resp


def run_inference_from_json(request_path: Path) -> dict:
    """Loads a JSON request file, runs inference, and writes response_json if provided."""
    req = json.loads(request_path.read_text(encoding="utf-8"))
    resp = run_inference_request(req)
    if req.get("response_json"):
        response_path = Path(req["response_json"])
        response_path.parent.mkdir(parents=True, exist_ok=True)
        response_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
    return resp


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified DCC-agnostic inference CLI (ONNX Runtime or PyTorch).")
    parser.add_argument("--request", type=Path, default=None, help="JSON request exported by a DCC UI")
    parser.add_argument("--model_dir", type=Path, default=None, help="Override folder containing model.onnx & model_meta.json")
    parser.add_argument("--device", choices=("auto", "cpu", "dml", "cuda"), default=None, help="Override execution device")
    parser.add_argument("--list_styles", action="store_true", help="Print JSON list of styles & joints")
    parser.add_argument("--data_pt", type=Path, default=None, help="Dataset .pt or model_meta.json for --list_styles")
    args = parser.parse_args()

    if args.list_styles:
        meta_src = args.data_pt or (args.model_dir / "model_meta.json" if args.model_dir else None)
        assert meta_src is not None, "Provide --model_dir or --data_pt with --list_styles"
        print(json.dumps(list_dataset_metadata(meta_src)))
        return

    assert args.request is not None, "Provide --request <path.json>"
    req = json.loads(args.request.read_text(encoding="utf-8"))
    if args.model_dir is not None:
        req["model_dir"] = str(args.model_dir)
    if args.device is not None:
        req["device"] = args.device
    resp = run_inference_request(req)
    if req.get("response_json"):
        response_path = Path(req["response_json"])
        response_path.parent.mkdir(parents=True, exist_ok=True)
        response_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
