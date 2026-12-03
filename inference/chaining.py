import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from core.bvh_io import (
    EFFECTOR_NAMES,
    compute_canonical_transform,
    forward_kinematics,
    mat_to_rot6d,
    rot6d_to_mat,
    slerp_rotation_matrix,
    yaw_matrix,
)
from core.model import KeyframeInbetweener
from inference.sampler import sample_inbetween_clip


def apply_canonical_to_pose(
    root_pos_m: np.ndarray,
    local_rots: np.ndarray,
    xz0: np.ndarray,
    rot_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transforms one world-space pose into a canonical (+Z facing, origin XZ) coordinate frame."""
    canon_root = (root_pos_m - xz0) @ rot_y.T
    canon_rots = local_rots.copy()
    canon_rots[0] = rot_y @ local_rots[0]
    return canon_root.astype(np.float32), canon_rots.astype(np.float32)


def uncanonicalize_clip(
    root_pos_m: np.ndarray,      # (N, 3)
    local_rots: np.ndarray,      # (N, J, 3, 3)
    xz0: np.ndarray,             # (3,)
    rot_y: np.ndarray,           # (3, 3)
) -> Tuple[np.ndarray, np.ndarray]:
    """Transforms a canonical-space generated clip back into global Blender world XZ and yaw."""
    rot_y_inv = rot_y.T
    world_root = (root_pos_m @ rot_y_inv.T) + xz0
    world_rots = local_rots.copy()
    world_rots[:, 0] = np.einsum("ij,njk->nik", rot_y_inv, local_rots[:, 0])
    return world_root.astype(np.float32), world_rots.astype(np.float32)


def pack_canonical_pose(
    canon_root: np.ndarray,
    canon_rots: np.ndarray,
    parents: List[int],
    offsets_m: torch.Tensor,
    foot_indices: List[int],
    contacts_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Packs one canonical pose into [root_pos(3), rot6d(6J), contacts(C)]."""
    if contacts_override is not None:
        contacts = np.clip(contacts_override, 0.0, 1.0).astype(np.float32)
    else:
        with torch.no_grad():
            world_pos, _ = forward_kinematics(
                torch.from_numpy(canon_root[None]),
                torch.from_numpy(canon_rots[None]),
                parents,
                offsets_m,
            )
        foot_y = world_pos[0, foot_indices, 1].numpy()
        min_y = float(foot_y.min())
        contacts = ((foot_y < 0.16) & ((foot_y - min_y) < 0.06)).astype(np.float32)

    rot6d_flat = mat_to_rot6d(torch.from_numpy(canon_rots)).numpy().reshape(-1)
    return np.concatenate([canon_root, rot6d_flat, contacts], axis=-1).astype(np.float32)


def build_pose_weight_vector(
    root_w: float,
    bone_weights_map: Optional[Dict[str, float]],
    joint_names: List[str],
    feat_dim: int,
) -> Tuple[np.ndarray, bool]:
    """Builds a flat (D,) weight vector and returns whether the entire pose is hard-locked (w == 1)."""
    num_joints = len(joint_names)
    weights = np.zeros(feat_dim, dtype=np.float32)
    clamped_root = float(np.clip(root_w, 0.0, 1.0))
    if bone_weights_map is None and clamped_root >= 0.999:
        weights[:] = 1.0
        return weights, True

    weights[:3] = clamped_root
    all_hard = clamped_root >= 0.999
    bone_map = bone_weights_map or {}
    for joint_idx, joint_name in enumerate(joint_names):
        bone_w = float(np.clip(bone_map.get(joint_name, 1.0), 0.0, 1.0))
        weights[3 + 6 * joint_idx : 3 + 6 * (joint_idx + 1)] = bone_w
        if bone_w < 0.999:
            all_hard = False

    # Lock foot contact channels only when the entire pose is hard-locked (matches training contract).
    weights[3 + 6 * num_joints :] = 1.0 if all_hard else 0.0
    return weights, all_hard


def plan_chaining_windows(
    total_frames: int,
    window_size: int = 100,
    overlap: int = 4,
    min_frames: int = 30,
) -> List[Tuple[int, int]]:
    """Partitions [0, total_frames - 1] into balanced overlapping windows (start_f, end_f)."""
    if total_frames <= window_size:
        return [(0, total_frames - 1)]

    safe_overlap = max(2, min(overlap, window_size // 4))
    max_stride = max(1, window_size - safe_overlap)
    num_windows = max(2, math.ceil((total_frames - safe_overlap) / max_stride))

    # Spread non-overlapping step advances evenly so every window stays balanced (no stub tail).
    total_advance = total_frames - safe_overlap
    base_step = total_advance // num_windows
    remainder = total_advance % num_windows

    windows: List[Tuple[int, int]] = []
    cursor = 0
    for idx in range(num_windows):
        step = base_step + (1 if idx < remainder else 0)
        win_start = cursor
        win_end = min(total_frames - 1, win_start + step + safe_overlap - 1)
        if win_end - win_start + 1 < min_frames and windows:
            prev_s, _ = windows[-1]
            windows[-1] = (prev_s, win_end)
            break
        windows.append((win_start, win_end))
        cursor += step
    return windows


def _project_point_onto_polyline_arc(
    point_xz: np.ndarray,
    poly_xz: np.ndarray,
    cum_s: np.ndarray,
) -> float:
    """Projects one XZ point onto a polyline and returns its cumulative arc-length position."""
    best_dist2 = float("inf")
    best_s = 0.0
    for idx in range(len(poly_xz) - 1):
        seg = poly_xz[idx + 1] - poly_xz[idx]
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 <= 1e-10:
            t = 0.0
            proj = poly_xz[idx]
        else:
            t = float(np.clip(np.dot(point_xz - poly_xz[idx], seg) / seg_len2, 0.0, 1.0))
            proj = poly_xz[idx] + t * seg
        d2 = float(np.sum((point_xz - proj) ** 2))
        if d2 < best_dist2:
            best_dist2 = d2
            best_s = float(cum_s[idx] + t * (cum_s[idx + 1] - cum_s[idx]))
    return best_s


def compute_polyline_arc_length(points_xz: np.ndarray) -> Tuple[np.ndarray, float]:
    """Computes cumulative XZ arc length along a (M, 2) polyline."""
    if len(points_xz) < 2:
        return np.zeros(len(points_xz), dtype=np.float64), 0.0
    segs = np.linalg.norm(points_xz[1:] - points_xz[:-1], axis=-1)
    cum_s = np.concatenate([[0.0], np.cumsum(segs)])
    return cum_s, float(cum_s[-1])


def resolve_inbetween_frames(
    start_root: np.ndarray,
    end_root: np.ndarray,
    inbetween_items: Sequence[dict],
    total_frames: int,
    path_curve: Optional[dict] = None,
) -> List[int]:
    """Places auto_frame in-betweens proportionally by cumulative XZ arc length along the path or curve."""
    num_inb = len(inbetween_items)
    if num_inb == 0:
        return []

    curve_pts = (
        np.asarray(path_curve["points_xz_m"], dtype=np.float64)
        if (path_curve and len(path_curve.get("points_xz_m", ())) >= 2)
        else None
    )
    if curve_pts is not None:
        cum_s, total_s = compute_polyline_arc_length(curve_pts)
        prog_raw = np.asarray(path_curve.get("progress", ()), dtype=np.float64)
    else:
        total_s = 0.0
        prog_raw = np.empty(0, dtype=np.float64)

    path_roots = [start_root] + [item["world_root"] for item in inbetween_items] + [end_root]
    cum_dist = [0.0]
    for prev_r, next_r in zip(path_roots[:-1], path_roots[1:]):
        cum_dist.append(cum_dist[-1] + math.hypot(float(next_r[0] - prev_r[0]), float(next_r[2] - prev_r[2])))
    total_dist = cum_dist[-1]

    resolved: List[int] = []
    for idx, item in enumerate(inbetween_items):
        if item.get("auto_frame", False) or int(item.get("frame", -1)) < 0:
            if curve_pts is not None and total_s > 0.1:
                s_proj = _project_point_onto_polyline_arc(item["world_root"][[0, 2]].astype(np.float64), curve_pts, cum_s)
                u_arc = float(np.clip(s_proj / total_s, 0.0, 1.0))
                if len(prog_raw) >= 2:
                    prog_u = np.clip(prog_raw, 0.0, 1.0)
                    hit = np.where(prog_u >= u_arc)[0]
                    frac = float(hit[0]) / float(len(prog_u) - 1) if len(hit) > 0 else 1.0
                else:
                    frac = u_arc
            else:
                frac = (cum_dist[idx + 1] / total_dist) if total_dist > 0.1 else ((idx + 1) / float(num_inb + 1))
            target_f = int(round(frac * (total_frames - 1)))
        else:
            # Blender frames are 1-based; map cleanly into [1, total_frames - 2].
            target_f = int(item["frame"]) - 1
        resolved.append(max(1, min(total_frames - 2, target_f)))
    return resolved


def _tangents_to_yaws(path_roots: np.ndarray, fallback_yaw: float) -> np.ndarray:
    """Computes smooth horizontal heading yaws along path tangents, holding last valid yaw when stationary."""
    tangents = np.gradient(path_roots, axis=0)
    yaws = np.full(len(path_roots), fallback_yaw, dtype=np.float32)
    last_yaw = fallback_yaw
    for f in range(len(path_roots)):
        dx, dz = float(tangents[f, 0]), float(tangents[f, 2])
        if math.hypot(dx, dz) > 1e-4:
            last_yaw = float(math.atan2(dx, dz))
        yaws[f] = last_yaw
    return yaws


def build_global_path_spline(
    start_root: np.ndarray,
    end_root: np.ndarray,
    waypoints: Sequence[Tuple[int, np.ndarray]],
    total_frames: int,
    fallback_yaw: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits a monotone cubic (PCHIP) world root path and computes smooth travel tangent yaws."""
    # Deduplicate and sort strictly increasing anchor frame indices for PCHIP interpolation.
    anchor_map: Dict[int, np.ndarray] = {0: start_root.astype(np.float64), total_frames - 1: end_root.astype(np.float64)}
    for frame_idx, root_pos in waypoints:
        if 0 < frame_idx < total_frames - 1:
            anchor_map[int(frame_idx)] = root_pos.astype(np.float64)

    xs = np.array(sorted(anchor_map.keys()), dtype=np.float64)
    ys = np.stack([anchor_map[int(k)] for k in xs], axis=0)  # (K, 3)
    grid = np.arange(total_frames, dtype=np.float64)

    if len(xs) >= 3:
        path_roots = np.stack([PchipInterpolator(xs, ys[:, axis])(grid) for axis in range(3)], axis=-1)
    else:
        frac = (grid / max(total_frames - 1, 1))[:, None]
        path_roots = (1.0 - frac) * ys[0:1] + frac * ys[-1:]

    return path_roots.astype(np.float32), _tangents_to_yaws(path_roots, fallback_yaw)


def resample_path_curve(
    start_root: np.ndarray,
    end_root: np.ndarray,
    waypoints: Sequence[Tuple[int, np.ndarray]],
    path_curve: dict,
    total_frames: int,
    fallback_yaw: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Resamples a Blender XZ curve + radii + Ctrl+T facing tilts + optional progress F-Curve onto [0, total_frames - 1]."""
    path_roots, _ = build_global_path_spline(start_root, end_root, waypoints, total_frames, fallback_yaw)

    pts_xz = np.asarray(path_curve["points_xz_m"], dtype=np.float64)
    radii_raw = np.asarray(path_curve.get("radii", np.ones(len(pts_xz))), dtype=np.float64)
    if len(radii_raw) != len(pts_xz):
        radii_raw = np.ones(len(pts_xz), dtype=np.float64)
    tilts_raw = np.asarray(path_curve.get("tilts_rad", np.zeros(len(pts_xz))), dtype=np.float64)
    if len(tilts_raw) != len(pts_xz):
        tilts_raw = np.zeros(len(pts_xz), dtype=np.float64)

    cum_s, total_s = compute_polyline_arc_length(pts_xz)
    u0, u1 = path_curve.get("u_range", (0.0, 1.0))
    prog_raw = np.asarray(path_curve.get("progress", ()), dtype=np.float64)
    if len(prog_raw) >= 2:
        u = np.interp(
            np.linspace(0.0, 1.0, total_frames),
            np.linspace(0.0, 1.0, len(prog_raw)),
            np.clip(prog_raw, 0.0, 1.0),
        )
    else:
        u = np.linspace(float(u0), float(u1), total_frames)

    if total_s > 1e-6:
        s_query = u * total_s
        curve_x = np.interp(s_query, cum_s, pts_xz[:, 0])
        curve_z = np.interp(s_query, cum_s, pts_xz[:, 1])
        curve_r = np.interp(s_query, cum_s, radii_raw)
        curve_tilt = np.interp(s_query, cum_s, tilts_raw)
    else:
        curve_x = np.full(total_frames, float(pts_xz[0, 0]), dtype=np.float64)
        curve_z = np.full(total_frames, float(pts_xz[0, 1]), dtype=np.float64)
        curve_r = np.full(total_frames, float(radii_raw[0]), dtype=np.float64)
        curve_tilt = np.full(total_frames, float(tilts_raw[0]), dtype=np.float64)

    # Blend out any small Start/End endpoint mismatch smoothly so hard-locked boundary poses never pop.
    blend_n = min(8, max(1, total_frames // 4))
    if total_frames >= 2:
        ramp_s = 0.5 * (1.0 + np.cos(math.pi * np.arange(blend_n, dtype=np.float64) / float(blend_n)))
        off_s_x, off_s_z = float(start_root[0]) - curve_x[0], float(start_root[2]) - curve_z[0]
        off_e_x, off_e_z = float(end_root[0]) - curve_x[-1], float(end_root[2]) - curve_z[-1]
        curve_x[:blend_n] += ramp_s * off_s_x
        curve_z[:blend_n] += ramp_s * off_s_z
        curve_x[-blend_n:] += ramp_s[::-1] * off_e_x
        curve_z[-blend_n:] += ramp_s[::-1] * off_e_z

    path_roots[:, 0] = curve_x.astype(np.float32)
    path_roots[:, 2] = curve_z.astype(np.float32)
    has_custom_tilt = bool(np.max(np.abs(curve_tilt)) > 0.02)
    desired_yaws = (_tangents_to_yaws(path_roots, fallback_yaw) + curve_tilt).astype(np.float32)
    return path_roots, desired_yaws, np.clip(curve_r, 0.1, 10.0).astype(np.float32), has_custom_tilt


def generate_chained_motion(
    inbetweener: KeyframeInbetweener,
    start_root: np.ndarray,
    start_rots: np.ndarray,
    end_root: np.ndarray,
    end_rots: np.ndarray,
    end_weight_vec: np.ndarray,
    resolved_inbetweens: Sequence[dict],
    total_frames: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    parents: List[int],
    offsets_m: torch.Tensor,
    foot_indices: List[int],
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
    window_size: int = 120,
    overlap: int = 4,
    lookahead: int = 24,
    min_frames: int = 30,
    auto_turn_path: bool = True,
    cfg_scale: float = 1.75,
    steps: int = 20,
    seed: int = 42,
    style_vec: Optional[torch.Tensor] = None,
    style_mask: Optional[torch.Tensor] = None,
    resolved_handles: Optional[Sequence[dict]] = None,
    path_curve: Optional[dict] = None,
    joint_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Generates arbitrary-length motion by chaining re-canonicalized overlapping ODE windows.

    Uses lookahead over-generation on non-final windows: each window generates `lookahead` frames
    past its handoff seam (`keep_end`) and discards the tail, so the overlap frames handed to the
    next window come from full-speed mid-window cruising rather than endpoint deceleration.
    """
    device = mean.device
    num_joints = len(parents)
    num_contacts = len(foot_indices)
    feat_dim = int(mean.shape[0])

    _, start_yaw, _ = compute_canonical_transform(
        start_root, start_rots, parents, offsets_m, left_hip_idx, right_hip_idx
    )
    waypoints = [
        (item["target_f"], item["world_root"])
        for item in resolved_inbetweens
        if float(item["root_weight"]) > 0.1
    ]
    if path_curve is not None and len(path_curve.get("points_xz_m", ())) >= 2:
        path_roots, path_yaws, path_radii, has_custom_tilt = resample_path_curve(
            start_root, end_root, waypoints, path_curve, total_frames, start_yaw
        )
        path_strength = float(np.clip(path_curve.get("strength", 0.75), 0.0, 1.0))
        has_progress = len(path_curve.get("progress", ())) >= 2
    else:
        path_roots, path_yaws = build_global_path_spline(start_root, end_root, waypoints, total_frames, start_yaw)
        path_radii = None
        path_strength = 0.0
        has_progress = False
        has_custom_tilt = False

    # Reserve `lookahead` frames inside the model's max window_size when chaining (>1 window).
    if total_frames <= window_size:
        eff_lookahead = 0
        keep_window_size = window_size
    else:
        eff_lookahead = max(0, min(int(lookahead), max(0, window_size - min_frames - overlap)))
        keep_window_size = max(min_frames, window_size - eff_lookahead)

    windows = plan_chaining_windows(total_frames, window_size=keep_window_size, overlap=overlap, min_frames=min_frames)

    global_root = np.zeros((total_frames, 3), dtype=np.float32)
    global_rots = np.zeros((total_frames, num_joints, 3, 3), dtype=np.float32)
    global_contacts = np.zeros((total_frames, num_contacts), dtype=np.float32)
    global_user_weights = np.zeros((total_frames, feat_dim), dtype=np.float32)
    global_user_weights[0, :] = 1.0
    global_user_weights[-1, :] = end_weight_vec
    for item in resolved_inbetweens:
        global_user_weights[item["target_f"]] = np.maximum(global_user_weights[item["target_f"]], item["weight_vec"])

    print(f"[Chaining] Total={total_frames}f -> {len(windows)} windows (overlap={overlap}f, lookahead={eff_lookahead}f): {windows}")
    for win_idx, (win_start, keep_end) in enumerate(windows):
        is_last = win_idx == (len(windows) - 1)
        if is_last:
            gen_end = keep_end
        else:
            max_gen_end = min(total_frames - 1, win_start + window_size - 1)
            gen_end = min(total_frames - 1, keep_end + eff_lookahead)
            # Extend lookahead slightly (within model window_size) if a user in-between or 3D handle sits just past it,
            # so this window directly anticipates the upcoming constraint before handoff.
            for item in resolved_inbetweens:
                gf = int(item["target_f"])
                if gen_end < gf <= max_gen_end:
                    gen_end = gf
            for hdl in (resolved_handles or ()):
                gf = int(hdl["frame_start"])
                if gen_end < gf <= max_gen_end:
                    gen_end = gf
        gen_len = gen_end - win_start + 1
        keep_len = keep_end - win_start + 1

        ref_root = start_root if win_idx == 0 else global_root[win_start]
        ref_rots = start_rots if win_idx == 0 else global_rots[win_start]
        xz0, ref_yaw, rot_y = compute_canonical_transform(
            ref_root, ref_rots, parents, offsets_m, left_hip_idx, right_hip_idx
        )

        keyframe_poses = torch.zeros((1, gen_len, feat_dim), device=device)
        weight_mask = torch.zeros((1, gen_len, feat_dim), device=device)

        # 1. Start frame (window 0) or cruising overlap handoff (window k > 0).
        if win_idx == 0:
            c_root, c_rots = apply_canonical_to_pose(start_root, start_rots, xz0, rot_y)
            feat = pack_canonical_pose(c_root, c_rots, parents, offsets_m, foot_indices)
            keyframe_poses[0, 0] = torch.from_numpy(feat).to(device)
            weight_mask[0, 0, :] = 1.0
            min_inb_global = 1
        else:
            for offset in range(overlap):
                gf = win_start + offset
                c_root, c_rots = apply_canonical_to_pose(global_root[gf], global_rots[gf], xz0, rot_y)
                feat = pack_canonical_pose(
                    c_root, c_rots, parents, offsets_m, foot_indices, contacts_override=global_contacts[gf]
                )
                keyframe_poses[0, offset] = torch.from_numpy(feat).to(device)
                weight_mask[0, offset, :] = 1.0
            min_inb_global = win_start + overlap

        # 2. Place any user in-between keyframes falling inside [min_inb_global, gen_end] (incl. lookahead).
        end_has_user_inb = False
        for item in resolved_inbetweens:
            gf = int(item["target_f"])
            if min_inb_global <= gf <= gen_end:
                lf = gf - win_start
                c_root, c_rots = apply_canonical_to_pose(item["world_root"], item["world_rots"], xz0, rot_y)
                feat = pack_canonical_pose(c_root, c_rots, parents, offsets_m, foot_indices)
                keyframe_poses[0, lf] = torch.from_numpy(feat).to(device)
                weight_mask[0, lf] = torch.from_numpy(item["weight_vec"]).to(device)
                if lf == gen_len - 1:
                    end_has_user_inb = True

        # 3. Window End target: real End Pose if gen_end reaches total_frames - 1, else spline lookahead target.
        if gen_end == total_frames - 1:
            c_root, c_rots = apply_canonical_to_pose(end_root, end_rots, xz0, rot_y)
            feat = pack_canonical_pose(c_root, c_rots, parents, offsets_m, foot_indices)
            keyframe_poses[0, -1] = torch.from_numpy(feat).to(device)
            weight_mask[0, -1] = torch.from_numpy(end_weight_vec).to(device)
        elif not end_has_user_inb:
            # Preserve rig pelvis pitch from start_rots while rotating heading yaw onto the curve tangent.
            guide_rots = start_rots.copy()
            guide_rots[0] = yaw_matrix(float(path_yaws[gen_end] - start_yaw)) @ start_rots[0]
            c_root, c_rots = apply_canonical_to_pose(path_roots[gen_end], guide_rots, xz0, rot_y)
            feat = pack_canonical_pose(c_root, c_rots, parents, offsets_m, foot_indices)
            keyframe_poses[0, -1] = torch.from_numpy(feat).to(device)
            weight_mask[0, -1, 0:3] = 1.0
            if auto_turn_path:
                weight_mask[0, -1, 3:9] = 0.45
        else:
            # gen_end is a discarded lookahead frame that landed on a user in-between: ALWAYS hard-lock
            # root XYZ (w == 1.0) so this window never loses its destination when the user softened root_weight.
            # (The next window will still apply the user's exact soft root_weight at this frame.)
            if float(weight_mask[0, -1, 0].item()) < 0.1:
                c_root = ((path_roots[gen_end] - xz0) @ rot_y.T).astype(np.float32)
                keyframe_poses[0, -1, 0:3] = torch.from_numpy(c_root).to(device)
            weight_mask[0, -1, 0:3] = 1.0
            if auto_turn_path and float(weight_mask[0, -1, 3].item()) < 0.45:
                if float(weight_mask[0, -1, 3].item()) < 0.05:
                    guide_rots = start_rots.copy()
                    guide_rots[0] = yaw_matrix(float(path_yaws[gen_end] - start_yaw)) @ start_rots[0]
                    _, c_rots = apply_canonical_to_pose(path_roots[gen_end], guide_rots, xz0, rot_y)
                    keyframe_poses[0, -1, 3:9] = torch.from_numpy(
                        mat_to_rot6d(torch.from_numpy(c_rots[0])).numpy().astype(np.float32)
                    ).to(device)
                weight_mask[0, -1, 3:9] = 0.45

        # 3b. Build canonical XZ path polyline, native Floor Path-XZ weights, and pacing weights.
        win_path_world = path_roots[win_start : gen_end + 1].copy()
        if win_idx > 0:
            # Smoothly blend out any small overlap-start offset over the first 16 frames (no handoff kink).
            start_off_xz = global_root[win_start, [0, 2]] - path_roots[win_start, [0, 2]]
            blend_n = min(16, gen_len)
            ramp = np.linspace(1.0, 0.0, blend_n, dtype=np.float32)
            win_path_world[:blend_n, 0] += ramp * start_off_xz[0]
            win_path_world[:blend_n, 2] += ramp * start_off_xz[1]
        win_path_arc = float(
            np.linalg.norm(win_path_world[1:, [0, 2]] - win_path_world[:-1, [0, 2]], axis=-1).sum()
        ) if gen_len >= 2 else 0.0

        use_curve = path_radii is not None and path_strength > 1e-4
        if use_curve or win_path_arc > 0.25:
            canon_path_xyz = ((win_path_world - xz0) @ rot_y.T).astype(np.float32)
            canon_path_xz_t: Optional[torch.Tensor] = torch.from_numpy(canon_path_xyz[:, [0, 2]]).unsqueeze(0).to(device)

            # Native Floor Path-XZ conditioning (channels 0 & 2 only; Root Y stays free for crouch/bounce).
            if use_curve:
                lf_start = 1 if win_idx == 0 else overlap
                for lf in range(lf_start, gen_len - 1):
                    if (win_start + lf) % 4 != 0:
                        continue
                    if float(weight_mask[0, lf, 0]) > 0.05 or float(weight_mask[0, lf, 2]) > 0.05:
                        continue
                    w_xz = float(np.clip(0.85 * path_strength / max(float(path_radii[win_start + lf]), 0.5), 0.0, 0.90))
                    if w_xz > 0.05:
                        keyframe_poses[0, lf, 0] = float(canon_path_xyz[lf, 0])
                        keyframe_poses[0, lf, 2] = float(canon_path_xyz[lf, 2])
                        weight_mask[0, lf, 0] = w_xz
                        weight_mask[0, lf, 2] = w_xz

                win_r = np.clip(0.06 * path_radii[win_start : gen_end + 1] / max(path_strength, 0.25), 0.015, 0.60)
                corridor_r_arg = torch.from_numpy(win_r.astype(np.float32)).view(1, gen_len, 1).to(device)
                path_guide_str = 0.75 * path_strength
                pace_deadzone = 0.08 if has_progress else 0.15
                pace_guide_str = (0.75 if has_progress else 0.45) * path_strength
            else:
                corridor_r_arg = 0.06
                path_guide_str = 0.75
                pace_deadzone = 0.15
                pace_guide_str = 0.45

            # Relax along-path pacing gently around softened user waypoints (0.1 < root_w < 1.0).
            pace_w_np = np.ones(gen_len, dtype=np.float32)
            lf_grid = np.arange(gen_len, dtype=np.float32)
            for item in resolved_inbetweens:
                gf = int(item["target_f"])
                rw = float(item["root_weight"])
                if win_start <= gf <= gen_end and 0.1 < rw < 0.999:
                    lf_u = float(gf - win_start)
                    pace_w_np *= 1.0 - (1.0 - rw) * np.exp(-0.5 * ((lf_grid - lf_u) / 12.0) ** 2)
            pace_weights_t: Optional[torch.Tensor] = torch.from_numpy(pace_w_np).view(1, gen_len, 1).to(device)
        else:
            canon_path_xz_t = None
            pace_weights_t = None
            corridor_r_arg = 0.06
            path_guide_str = 0.75
            pace_deadzone = 0.15
            pace_guide_str = 0.45

        # Build optional canonical pelvis-yaw guidance when the user tilted the curve (Ctrl+T) or auto-turn is on.
        win_path_yaw_t: Optional[torch.Tensor] = None
        win_yaw_w_t: Optional[torch.Tensor] = None
        yaw_guide_str = 0.0
        if use_curve and (has_custom_tilt or auto_turn_path):
            canon_yaw_np = (path_yaws[win_start : gen_end + 1] - float(ref_yaw)).astype(np.float32)
            # Smoothly fade yaw guidance to 0 within +-6 frames of any hard-locked pelvis rotation frame.
            yaw_w_np = np.ones(gen_len, dtype=np.float32)
            hard_pelvis = (weight_mask[0, :, 3:9].amin(dim=-1).cpu().numpy() >= 0.999)
            hard_idx = np.where(hard_pelvis)[0]
            if len(hard_idx) > 0:
                fade_span = 6.0
                dist_to_lock = np.min(np.abs(np.arange(gen_len)[:, None] - hard_idx[None, :]), axis=1)
                yaw_w_np = np.clip(dist_to_lock / fade_span, 0.0, 1.0).astype(np.float32)
            win_path_yaw_t = torch.from_numpy(canon_yaw_np).unsqueeze(0).to(device)
            win_yaw_w_t = torch.from_numpy(yaw_w_np).view(1, gen_len, 1).to(device)
            yaw_guide_str = (0.85 if has_custom_tilt else 0.40) * path_strength

        # 3c. Pack canonical 3D end-effector handles and slice per-frame style curves for this window.
        win_eff_targets: Optional[torch.Tensor] = None
        win_eff_weights: Optional[torch.Tensor] = None
        if resolved_handles and joint_names is not None:
            num_eff = len(EFFECTOR_NAMES)
            eff_tgt_np = np.zeros((gen_len, num_eff, 3), dtype=np.float32)
            eff_w_np = np.zeros((gen_len, num_eff), dtype=np.float32)
            for hdl in resolved_handles:
                e_idx = int(hdl["effector_idx"])
                if not (0 <= e_idx < num_eff):
                    continue
                f0 = int(hdl["frame_start"])
                f1 = int(hdl.get("frame_end", f0))
                w_scalar = float(np.clip(hdl.get("weight", 1.0), 0.0, 1.0))
                w_arr = hdl.get("weights")
                if f1 < win_start or f0 > gen_end or (w_arr is None and w_scalar <= 1e-4):
                    continue
                world_pos = np.asarray(hdl["world_pos_m"], dtype=np.float32)
                for gf in range(max(f0, win_start), min(f1, gen_end) + 1):
                    w_val = float(w_arr[gf - f0]) if w_arr is not None else w_scalar
                    if w_val <= 1e-4:
                        continue
                    lf = gf - win_start
                    p_world = world_pos[gf - f0] if world_pos.ndim == 2 else world_pos
                    if w_val >= eff_w_np[lf, e_idx]:
                        eff_tgt_np[lf, e_idx] = ((p_world - xz0) @ rot_y.T).astype(np.float32)
                        eff_w_np[lf, e_idx] = w_val
            if float(eff_w_np.max()) > 1e-4:
                win_eff_targets = torch.from_numpy(eff_tgt_np).unsqueeze(0).to(device)
                win_eff_weights = torch.from_numpy(eff_w_np).unsqueeze(0).to(device)

        win_style_vec = (
            style_vec[:, win_start : gen_end + 1, :]
            if (style_vec is not None and style_vec.ndim == 3)
            else style_vec
        )
        win_style_mask = (
            style_mask[:, win_start : gen_end + 1, :]
            if (style_mask is not None and style_mask.ndim == 3)
            else style_mask
        )

        # 4. Integrate Flow Matching ODE in this window's canonical frame and discard lookahead tail.
        pred_norm = sample_inbetween_clip(
            inbetweener=inbetweener,
            target_poses_norm=(keyframe_poses - mean) / std,
            weight_mask=weight_mask,
            cfg_scale=cfg_scale,
            steps=steps,
            seed=seed + win_idx,
            style_vec=win_style_vec,
            style_mask=win_style_mask,
            path_xz_m=canon_path_xz_t,
            mean_xz=mean[[0, 2]],
            std_xz=std[[0, 2]],
            corridor_radius_m=corridor_r_arg,
            path_guide_strength=path_guide_str,
            pace_deadzone_m=pace_deadzone,
            pace_guide_strength=pace_guide_str,
            pace_weights=pace_weights_t,
            path_yaw_rad=win_path_yaw_t,
            path_yaw_weights=win_yaw_w_t,
            yaw_guide_strength=yaw_guide_str,
            effector_targets=win_eff_targets,
            effector_weights=win_eff_weights,
            joint_names=joint_names,
            parents=parents,
            offsets_m=offsets_m,
            mean=mean,
            std=std,
        )
        pred_clip = (pred_norm * std + mean)[0, :keep_len]
        c_root_out = pred_clip[:, :3].cpu().numpy()
        c_rots_out = rot6d_to_mat(pred_clip[:, 3 : 3 + 6 * num_joints].reshape(-1, num_joints, 6)).cpu().numpy()
        w_contacts = pred_clip[:, 3 + 6 * num_joints :].clamp(0.0, 1.0).cpu().numpy()
        w_root, w_rots = uncanonicalize_clip(c_root_out, c_rots_out, xz0, rot_y)

        # 5. Stitch kept segment [win_start, keep_end] with cosine + SLERP cross-fade across overlap.
        if win_idx == 0:
            global_root[win_start : keep_end + 1] = w_root
            global_rots[win_start : keep_end + 1] = w_rots
            global_contacts[win_start : keep_end + 1] = w_contacts
        else:
            for offset in range(overlap):
                gf = win_start + offset
                alpha = 0.5 * (1.0 - math.cos(math.pi * (offset + 1) / float(overlap + 1)))
                global_root[gf] = (1.0 - alpha) * global_root[gf] + alpha * w_root[offset]
                global_contacts[gf] = (1.0 - alpha) * global_contacts[gf] + alpha * w_contacts[offset]
                for joint_idx in range(num_joints):
                    global_rots[gf, joint_idx] = slerp_rotation_matrix(
                        global_rots[gf, joint_idx], w_rots[offset, joint_idx], alpha
                    )
            global_root[win_start + overlap : keep_end + 1] = w_root[overlap:]
            global_rots[win_start + overlap : keep_end + 1] = w_rots[overlap:]
            global_contacts[win_start + overlap : keep_end + 1] = w_contacts[overlap:]

    return global_root, global_rots, global_contacts, global_user_weights, len(windows)
