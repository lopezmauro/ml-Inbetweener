import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import EFFECTOR_NAMES, slerp_rotation_matrix, write_bvh
from core.motion_style import STYLE_AXIS_NAMES, build_style_tensors_from_controls, resolve_skeleton_groups
from inference.chaining import (
    build_pose_weight_vector,
    compute_polyline_arc_length,
    generate_chained_motion,
    resolve_inbetween_frames,
)
from inference.foot_ik import apply_foot_lock_ik
from inference.sampler import estimate_transition_frames, load_inbetweener_from_checkpoint

MAX_CHAINED_FRAMES = 1200


def pose_dict_to_arrays(
    pose_dict: dict, joint_names: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts root_pos_m (3,) and local_rots (J, 3, 3) ordered by dataset joint_names."""
    root_pos_m = np.array(pose_dict["root_pos_m"], dtype=np.float32)
    bone_mats: Dict[str, list] = pose_dict["local_rots"]
    num_joints = len(joint_names)
    local_rots = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_joints, axis=0)
    for joint_idx, name in enumerate(joint_names):
        if name in bone_mats:
            local_rots[joint_idx] = np.array(bone_mats[name], dtype=np.float32)
    return root_pos_m, local_rots


def apply_smooth_boundary_easing(
    world_root_m: np.ndarray,    # (N, 3)
    world_rots: np.ndarray,      # (N, J, 3, 3)
    weight_mask: np.ndarray,     # (N, D) continuous weights in [0, 1]
    ease_frames: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Spreads any leftover seam residual at hard-locked (w == 1) frames smoothly over +-ease_frames
    using a raised-cosine curve so custom OOD poses never 1-frame pop."""
    num_frames, num_joints = world_rots.shape[0], world_rots.shape[1]
    if ease_frames <= 0 or num_frames < 4:
        return world_root_m, world_rots

    out_root = world_root_m.copy()
    out_rots = world_rots.copy()

    # 1. Smoothly ease any leftover root position residual at hard-locked root frames.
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

    # 2. Smoothly ease any leftover per-bone rotation seam residual in shortest-arc axis-angle space.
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

            delta_rotvec = Rotation.from_matrix(world_rots[lock_f, joint_idx] @ est_rot.T).as_rotvec().astype(np.float32)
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
                delta_m = Rotation.from_rotvec(rotvec_accum[frame_idx]).as_matrix().astype(np.float32)
                out_rots[frame_idx, joint_idx] = delta_m @ out_rots[frame_idx, joint_idx]

    return out_root.astype(np.float32), out_rots.astype(np.float32)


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


def _strip_dataset_to_metadata(pkg: dict) -> dict:
    """Drops multi-GB training tensors, keeping only compact inference metadata (~1 MB)."""
    return {k: pkg[k] for k in _DATASET_META_KEYS if k in pkg}


class InferenceCache:
    """Keeps stripped dataset metadata and model weights warm across DCC requests,
    auto-reloading whenever a file's mtime changes (e.g. updated best.pt during training)."""

    def __init__(self, device_pref: str = "auto"):
        self.device_pref = device_pref
        self._dataset_key: Optional[Tuple[str, int]] = None
        self._dataset_meta: Optional[dict] = None
        self._ckpt_key: Optional[Tuple[str, int, str]] = None
        self._ckpt_meta: Optional[dict] = None
        self._model = None

    def resolve_device(self, override: Optional[str] = None) -> torch.device:
        pref = (override or self.device_pref or "auto").lower()
        if pref == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_dataset(self, data_pt: Path) -> dict:
        resolved = data_pt.resolve()
        mtime = resolved.stat().st_mtime_ns
        key = (str(resolved), mtime)
        if self._dataset_key != key or self._dataset_meta is None:
            raw_pkg = torch.load(resolved, weights_only=False)
            self._dataset_meta = _strip_dataset_to_metadata(raw_pkg)
            self._dataset_key = key
            del raw_pkg
        return self._dataset_meta

    def get_model(self, ckpt_pt: Path, device: torch.device):
        resolved = ckpt_pt.resolve()
        mtime = resolved.stat().st_mtime_ns
        key = (str(resolved), mtime, str(device))
        if self._ckpt_key != key or self._model is None or self._ckpt_meta is None:
            raw_ckpt = torch.load(resolved, map_location=device, weights_only=False)
            self._model = load_inbetweener_from_checkpoint(raw_ckpt, device)
            self._ckpt_meta = {k: v for k, v in raw_ckpt.items() if k != "model"}
            self._ckpt_key = key
            del raw_ckpt
        return self._model, self._ckpt_meta


def list_dataset_metadata(data_pt: Path, cache: Optional[InferenceCache] = None) -> dict:
    """Returns sorted preset names, joint names, continuous style metadata, and effector handle names."""
    pkg = cache.get_dataset(data_pt) if cache is not None else _strip_dataset_to_metadata(torch.load(data_pt, weights_only=False))
    style_presets = pkg.get("style_presets", {})
    return {
        "styles": ["None"] + sorted(style_presets.keys()),
        "joint_names": pkg["joint_names"],
        "style_axis_names": list(pkg.get("style_axis_names", STYLE_AXIS_NAMES)),
        "style_presets": style_presets,
        "effector_names": list(EFFECTOR_NAMES),
    }


def _pack_motion_payload(
    world_root_m: np.ndarray,   # (N, 3) BVH Y-up meters
    local_rots: np.ndarray,     # (N, J, 3, 3) BVH local rotation matrices
    joint_names: List[str],
    fps: float,
) -> dict:
    """Packs compact motion arrays (root XYZ + per-bone WXYZ quaternions) for direct DCC keyframe bake."""
    num_frames, num_joints = local_rots.shape[0], local_rots.shape[1]
    quats_xyzw = Rotation.from_matrix(local_rots.reshape(-1, 3, 3)).as_quat().reshape(num_frames, num_joints, 4)
    quats_wxyz = np.concatenate([quats_xyzw[..., 3:4], quats_xyzw[..., 0:3]], axis=-1).astype(np.float32)
    return {
        "fps": float(fps),
        "joint_names": list(joint_names),
        "root_pos_m": np.round(world_root_m, 5).tolist(),
        "local_quats_wxyz": np.round(quats_wxyz, 5).tolist(),
    }


def run_inference_request(req: dict, cache: Optional[InferenceCache] = None) -> dict:
    """Executes one DCC-agnostic motion in-betweening request (single-window or chained) and exports BVH/motion."""
    t_start = time.perf_counter()
    data_pt = Path(req["data_pt"])
    ckpt_pt = Path(req["ckpt_pt"])
    out_bvh = Path(req["out_bvh"]) if req.get("out_bvh") else None
    write_bvh_file = out_bvh is not None and bool(req.get("write_bvh", True))

    if cache is not None:
        device = cache.resolve_device(req.get("device"))
        dataset_pkg = cache.get_dataset(data_pt)
        inbetweener, checkpoint = cache.get_model(ckpt_pt, device)
    else:
        dev_pref = str(req.get("device", "auto")).lower()
        device = torch.device("cpu") if dev_pref == "cpu" else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset_pkg = torch.load(data_pt, weights_only=False)
        checkpoint = torch.load(ckpt_pt, map_location=device, weights_only=False)
        inbetweener = load_inbetweener_from_checkpoint(checkpoint, device)

    joint_names: List[str] = dataset_pkg["joint_names"]
    parents: List[int] = dataset_pkg["parents"]
    offsets_m: torch.Tensor = dataset_pkg["offsets_m"]
    foot_indices: List[int] = dataset_pkg["foot_indices"]
    fps = float(dataset_pkg.get("fps", 30.0))
    feat_dim = int(checkpoint["feat_dim"])
    model_max_frames = int(checkpoint.get("max_frames", dataset_pkg.get("window", 120)))
    min_frames = int(checkpoint.get("min_frames", 24))
    skel = resolve_skeleton_groups(joint_names)
    left_hip_idx, right_hip_idx = int(skel["left_hip"]), int(skel["right_hip"])

    # 1. Parse Start, End, and all In-Between world poses (Y-up meters) and constraint weights.
    start_root, start_rots = pose_dict_to_arrays(req["start_pose"], joint_names)
    end_root, end_rots = pose_dict_to_arrays(req["end_pose"], joint_names)
    end_weight_vec, end_all_hard = build_pose_weight_vector(
        float(req.get("end_root_weight", 1.0)), req.get("end_bone_weights", None), joint_names, feat_dim
    )

    parsed_inbetweens: List[dict] = []
    waypoint_roots: List[torch.Tensor] = []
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
            waypoint_roots.append(torch.from_numpy(inb_root))

    # 2. Parse optional floor path curve and determine total clip length.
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
    resolved_style = style_name if style_name in dataset_pkg.get("style_stats", {}) else None
    enable_chaining = bool(req.get("enable_chaining", True))
    max_total_frames = MAX_CHAINED_FRAMES if enable_chaining else model_max_frames
    requested_frames = int(req.get("frames", 0))
    duration_scale = float(np.clip(req.get("duration_scale", 1.0), 0.5, 1.5))

    if requested_frames > 0:
        num_frames = max(12, min(max_total_frames, requested_frames))
    else:
        num_frames = estimate_transition_frames(
            torch.from_numpy(start_root),
            torch.from_numpy(end_root),
            resolved_style,
            dataset_pkg,
            min_frames=min_frames,
            max_frames=max_total_frames,
            fps=fps,
            duration_buffer=duration_scale,
            waypoint_poses=waypoint_roots,
            path_dist_override_m=curve_dist_m,
        )

    # 3. Resolve continuous masked motion style conditioning.
    path_points = [start_root] + [w.numpy() for w in waypoint_roots] + [end_root]
    path_dist_m = (
        float(curve_dist_m)
        if curve_dist_m is not None
        else sum(math.hypot(float(b[0] - a[0]), float(b[2] - a[2])) for a, b in zip(path_points[:-1], path_points[1:]))
    )
    axis_names = checkpoint.get("style_axis_names", dataset_pkg.get("style_axis_names", STYLE_AXIS_NAMES))
    norm_stats = checkpoint.get("style_norm_stats") or dataset_pkg.get("style_norm_stats")
    presets = checkpoint.get("style_presets") or dataset_pkg.get("style_presets", {})
    style_vec, style_mask, style_summary = build_style_tensors_from_controls(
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
        device=device,
    )
    print(f"[DCC MotionStyle] {style_summary}")

    # 4. Resolve arc-length in-between frames and track hard-locked keyframes for Foot-Lock IK.
    resolved_frames = resolve_inbetween_frames(start_root, end_root, parsed_inbetweens, num_frames, path_curve=path_curve)
    hard_locked_frames = [0]
    if end_all_hard:
        hard_locked_frames.append(num_frames - 1)
    for item, target_f in zip(parsed_inbetweens, resolved_frames):
        item["target_f"] = target_f
        if item["all_hard"]:
            hard_locked_frames.append(target_f)

    # 4b. Parse optional sparse 3D end-effector handles (1-based Blender frames -> 0-based [1, num_frames - 2]).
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

    # 5. Generate single-window (<= 120f) or lookahead-chained motion (> 120f).
    mean = checkpoint.get("mean", dataset_pkg["mean"]).to(device)
    std = checkpoint.get("std", dataset_pkg["std"]).to(device)
    chain_overlap = int(np.clip(req.get("chain_overlap", 4), 2, 8))
    chain_lookahead = int(np.clip(req.get("chain_lookahead", 24), 0, 40))
    auto_turn_path = bool(req.get("auto_turn_path", True))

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
    )

    # 6. Run global Smooth Boundary Easing + Foot-Lock IK once across the full stitched timeline.
    if bool(req.get("boundary_ease", True)):
        world_root_m, world_rots = apply_smooth_boundary_easing(
            world_root_m=world_root_m,
            world_rots=world_rots,
            weight_mask=user_weight_mask,
            ease_frames=int(req.get("ease_frames", 6)),
        )

    if bool(req.get("foot_ik", True)) and num_frames >= 4:
        world_root_m, world_rots = apply_foot_lock_ik(
            root_pos_m=world_root_m,
            local_rots=world_rots,
            pred_contacts=pred_contacts,
            joint_names=joint_names,
            parents=parents,
            offsets_m=offsets_m.cpu().numpy(),
            foot_indices=foot_indices,
            locked_frames=tuple(sorted(set(hard_locked_frames))),
            blend_frames=4,
            fps=fps,
        )

    # 7. Export BVH (optional when direct DCC keyframe baking is active).
    if write_bvh_file and out_bvh is not None:
        write_bvh(
            out_bvh,
            dataset_pkg["header_text"],
            dataset_pkg["channels"],
            dataset_pkg["rot_orders"],
            world_root_m / float(dataset_pkg["scale_to_m"]),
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
        "device": device.type,
        "elapsed_ms": round(elapsed_ms, 1),
    }
    if bool(req.get("return_motion_data", False)):
        resp["motion"] = _pack_motion_payload(world_root_m, world_rots, joint_names, fps)
    print(f"[DCC Infer] Generated {num_frames}f ({num_windows} window(s), style={style_summary}) in {elapsed_ms:.0f}ms")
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
    parser = argparse.ArgumentParser(description="DCC-agnostic inference CLI for Blender, Maya, etc.")
    parser.add_argument("--request", type=Path, default=None, help="JSON request exported by a DCC UI")
    parser.add_argument("--list_styles", action="store_true", help="Print JSON list of styles & joints in --data_pt")
    parser.add_argument("--data_pt", type=Path, default=None, help="Preprocessed dataset .pt for --list_styles")
    args = parser.parse_args()

    if args.list_styles:
        assert args.data_pt is not None, "--data_pt required with --list_styles"
        print(json.dumps(list_dataset_metadata(args.data_pt)))
        return

    assert args.request is not None, "Provide --request <path.json>"
    run_inference_from_json(args.request)


if __name__ == "__main__":
    main()
