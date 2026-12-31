"""pure-NumPy multi-window lookahead chaining (zero PyTorch / SciPy imports)."""

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from inference.math_utils import (
    EFFECTOR_NAMES,
    compute_canonical_transform_np,
    forward_kinematics_np,
    mat_to_rot6d_np,
    pchip_interpolate,
    rot6d_to_mat_np,
    slerp_rotation_matrix,
    yaw_matrix,
)
from inference.sampler import sample_inbetween_clip


def apply_canonical_to_pose(
    root_pos_m: np.ndarray,
    local_rots: np.ndarray,
    xz0: np.ndarray,
    rot_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    canon_root = (root_pos_m - xz0) @ rot_y.T
    canon_rots = local_rots.copy()
    canon_rots[0] = rot_y @ local_rots[0]
    return canon_root.astype(np.float32), canon_rots.astype(np.float32)


def uncanonicalize_clip(
    root_pos_m: np.ndarray,
    local_rots: np.ndarray,
    xz0: np.ndarray,
    rot_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    rot_y_inv = rot_y.T
    world_root = (root_pos_m @ rot_y_inv.T) + xz0
    world_rots = local_rots.copy()
    world_rots[:, 0] = np.einsum("ij,njk->nik", rot_y_inv, local_rots[:, 0])
    return world_root.astype(np.float32), world_rots.astype(np.float32)


def pack_canonical_pose(
    canon_root: np.ndarray,
    canon_rots: np.ndarray,
    parents: List[int],
    offsets_m: np.ndarray,
    foot_indices: List[int],
    contacts_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    if contacts_override is not None:
        contacts = np.clip(contacts_override, 0.0, 1.0).astype(np.float32)
    else:
        world_pos, _ = forward_kinematics_np(canon_root[None], canon_rots[None], parents, offsets_m)
        foot_y = world_pos[0, foot_indices, 1]
        min_y = float(foot_y.min())
        contacts = ((foot_y < 0.16) & ((foot_y - min_y) < 0.06)).astype(np.float32)

    rot6d_flat = mat_to_rot6d_np(canon_rots).reshape(-1)
    return np.concatenate([canon_root, rot6d_flat, contacts], axis=-1).astype(np.float32)


def build_pose_weight_vector(
    root_w: float,
    bone_weights_map: Optional[Dict[str, float]],
    joint_names: List[str],
    feat_dim: int,
) -> Tuple[np.ndarray, bool]:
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

    weights[3 + 6 * num_joints :] = 1.0 if all_hard else 0.0
    return weights, all_hard


def plan_chaining_windows(
    total_frames: int,
    window_size: int = 100,
    overlap: int = 4,
    min_frames: int = 30,
) -> List[Tuple[int, int]]:
    if total_frames <= window_size:
        return [(0, total_frames - 1)]

    safe_overlap = max(2, min(overlap, window_size // 4))
    max_stride = max(1, window_size - safe_overlap)
    num_windows = max(2, math.ceil((total_frames - safe_overlap) / max_stride))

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
            target_f = int(item["frame"]) - 1
        resolved.append(max(1, min(total_frames - 2, target_f)))
    return resolved


def _tangents_to_yaws(path_roots: np.ndarray, fallback_yaw: float) -> np.ndarray:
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
    """Fits a monotone cubic (PCHIP) world root path using pure-NumPy ``pchip_interpolate``."""
    anchor_map: Dict[int, np.ndarray] = {
        0: start_root.astype(np.float64),
        total_frames - 1: end_root.astype(np.float64),
    }
    for frame_idx, root_pos in waypoints:
        if 0 < frame_idx < total_frames - 1:
            anchor_map[int(frame_idx)] = root_pos.astype(np.float64)

    xs = np.array(sorted(anchor_map.keys()), dtype=np.float64)
    ys = np.stack([anchor_map[int(k)] for k in xs], axis=0)
    grid = np.arange(total_frames, dtype=np.float64)

    if len(xs) >= 3:
        path_roots = pchip_interpolate(xs, ys, grid)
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

    if total_s > 1e-6 and waypoints:
        # Warp u(t) piecewise-monotonically through fixed-frame In-Between waypoints so path timing
        # never overshoots an In-Between (preventing backward walking and post-waypoint velocity snaps).
        wp_anchors = []
        for f_wp, wp_pos in sorted(waypoints, key=lambda item: int(item[0])):
            f_i = int(f_wp)
            if 0 < f_i < total_frames - 1:
                s_wp = _project_point_onto_polyline_arc(wp_pos[[0, 2]].astype(np.float64), pts_xz, cum_s)
                u_wp = float(np.clip(s_wp / total_s, 0.0, 1.0))
                wp_anchors.append((f_i, u_wp))

        anchors: List[Tuple[int, float]] = [(0, float(u[0]))]
        valid_wp_count = 0
        for f_i, u_wp in wp_anchors:
            if f_i > anchors[-1][0] and anchors[-1][1] + 1e-4 <= u_wp <= float(u[-1]) - 1e-4:
                anchors.append((f_i, u_wp))
                valid_wp_count += 1
        anchors.append((total_frames - 1, float(u[-1])))

        if valid_wp_count > 0 and max(abs(u_wp - float(u[f_i])) for f_i, u_wp in anchors[1:-1]) > 0.015:
            # Preserve any flat hold plateaus in raw u(t) (e.g., Path Timing Hold markers) where monotone.
            du = np.diff(u)
            is_flat = np.abs(du) < 1e-5
            holds: List[Tuple[int, int, float]] = []
            i = 0
            while i < len(is_flat):
                if is_flat[i]:
                    j = i
                    while j < len(is_flat) and is_flat[j]:
                        j += 1
                    if (j - i) >= 3 and i > 0 and j < total_frames - 1:
                        holds.append((i, j, float(u[i])))
                    i = j
                else:
                    i += 1
            if holds:
                merged = list(anchors)
                for h0, h1, u_h in holds:
                    for k in range(len(merged) - 1):
                        fa, ua = merged[k]
                        fb, ub = merged[k + 1]
                        if fa < h0 and h1 < fb and ua + 1e-4 < u_h < ub - 1e-4:
                            merged = merged[: k + 1] + [(h0, u_h), (h1, u_h)] + merged[k + 1 :]
                            break
                anchors = merged

            # Fit a C1-smooth monotone PCHIP timing curve through all anchors & holds (no velocity kinks!).
            ax = np.array([float(fa) for fa, _ in anchors], dtype=np.float64)
            ay = np.array([[float(ua)] for _, ua in anchors], dtype=np.float64)
            u_pchip = pchip_interpolate(ax, ay, np.arange(total_frames, dtype=np.float64))[:, 0]
            # Keep original u(t) on segments completely unaffected by the waypoint shift (preserves distant markers).
            u_new = u_pchip.copy()
            for k in range(len(anchors) - 1):
                fa, ua = anchors[k]
                fb, ub = anchors[k + 1]
                if fb > fa and abs(float(u[fa]) - ua) < 1e-4 and abs(float(u[fb]) - ub) < 1e-4:
                    u_new[fa : fb + 1] = u[fa : fb + 1]
            u = np.clip(u_new, 0.0, 1.0)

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

    # Smoothly blend Start, End, and any fixed-frame In-Between lateral offsets into the sampled path curve.
    blend_anchors: List[Tuple[int, float, float]] = [(0, float(start_root[0]), float(start_root[2]))]
    for f_i, wp_pos in sorted(waypoints, key=lambda item: int(item[0])):
        if 0 < int(f_i) < total_frames - 1:
            blend_anchors.append((int(f_i), float(wp_pos[0]), float(wp_pos[2])))
    blend_anchors.append((total_frames - 1, float(end_root[0]), float(end_root[2])))

    if total_frames >= 2:
        dx_corr = np.zeros(total_frames, dtype=np.float64)
        dz_corr = np.zeros(total_frames, dtype=np.float64)
        for idx_a, (f_a, tx, tz) in enumerate(blend_anchors):
            ox = tx - float(curve_x[f_a])
            oz = tz - float(curve_z[f_a])
            if abs(ox) < 1e-6 and abs(oz) < 1e-6:
                continue
            max_span = (
                min(16, max(1, total_frames // 4))
                if (0 < f_a < total_frames - 1)
                else min(8, max(1, total_frames // 4))
            )
            l_gap = (f_a - blend_anchors[idx_a - 1][0]) // 2 if idx_a > 0 else 0
            r_gap = (blend_anchors[idx_a + 1][0] - f_a) // 2 if idx_a + 1 < len(blend_anchors) else 0
            l_span = min(max_span, l_gap)
            r_span = min(max_span, r_gap)
            dx_corr[f_a] += ox
            dz_corr[f_a] += oz
            if l_span > 0:
                ramp_l = 0.5 * (1.0 + np.cos(math.pi * np.arange(1, l_span + 1, dtype=np.float64) / float(l_span)))
                dx_corr[f_a - l_span : f_a] += ramp_l[::-1] * ox
                dz_corr[f_a - l_span : f_a] += ramp_l[::-1] * oz
            if r_span > 0:
                ramp_r = 0.5 * (1.0 + np.cos(math.pi * np.arange(1, r_span + 1, dtype=np.float64) / float(r_span)))
                dx_corr[f_a + 1 : f_a + 1 + r_span] += ramp_r * ox
                dz_corr[f_a + 1 : f_a + 1 + r_span] += ramp_r * oz
        curve_x = curve_x + dx_corr
        curve_z = curve_z + dz_corr

    path_roots[:, 0] = curve_x.astype(np.float32)
    path_roots[:, 2] = curve_z.astype(np.float32)
    has_custom_tilt = bool(np.max(np.abs(curve_tilt)) > 0.02)
    desired_yaws = (_tangents_to_yaws(path_roots, fallback_yaw) + curve_tilt).astype(np.float32)
    return path_roots, desired_yaws, np.clip(curve_r, 0.1, 10.0).astype(np.float32), has_custom_tilt


def generate_chained_motion(
    inbetweener,
    start_root: np.ndarray,
    start_rots: np.ndarray,
    end_root: np.ndarray,
    end_rots: np.ndarray,
    end_weight_vec: np.ndarray,
    resolved_inbetweens: Sequence[dict],
    total_frames: int,
    mean: np.ndarray,
    std: np.ndarray,
    parents: List[int],
    offsets_m: np.ndarray,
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
    style_vec: Optional[np.ndarray] = None,
    style_mask: Optional[np.ndarray] = None,
    resolved_handles: Optional[Sequence[dict]] = None,
    path_curve: Optional[dict] = None,
    joint_names: Optional[List[str]] = None,
    window_noises: Optional[Sequence[np.ndarray]] = None,
    foot_lock_guide: bool = False,
    foot_ik_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Generates arbitrary-length motion by chaining re-canonicalized overlapping ODE windows."""
    num_joints = len(parents)
    num_contacts = len(foot_indices)
    feat_dim = int(mean.shape[0])

    _, start_yaw, _ = compute_canonical_transform_np(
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
        xz0, ref_yaw, rot_y = compute_canonical_transform_np(
            ref_root, ref_rots, parents, offsets_m, left_hip_idx, right_hip_idx
        )

        keyframe_poses = np.zeros((1, gen_len, feat_dim), dtype=np.float32)
        weight_mask = np.zeros((1, gen_len, feat_dim), dtype=np.float32)

        if win_idx == 0:
            c_root, c_rots = apply_canonical_to_pose(start_root, start_rots, xz0, rot_y)
            keyframe_poses[0, 0] = pack_canonical_pose(c_root, c_rots, parents, offsets_m, foot_indices)
            weight_mask[0, 0, :] = 1.0
            min_inb_global = 1
        else:
            for offset in range(overlap):
                gf = win_start + offset
                c_root, c_rots = apply_canonical_to_pose(global_root[gf], global_rots[gf], xz0, rot_y)
                keyframe_poses[0, offset] = pack_canonical_pose(
                    c_root, c_rots, parents, offsets_m, foot_indices, contacts_override=global_contacts[gf]
                )
                weight_mask[0, offset, :] = 1.0
            min_inb_global = win_start + overlap

        end_has_user_inb = False
        for item in resolved_inbetweens:
            gf = int(item["target_f"])
            if min_inb_global <= gf <= gen_end:
                lf = gf - win_start
                c_root, c_rots = apply_canonical_to_pose(item["world_root"], item["world_rots"], xz0, rot_y)
                keyframe_poses[0, lf] = pack_canonical_pose(c_root, c_rots, parents, offsets_m, foot_indices)
                weight_mask[0, lf] = item["weight_vec"]
                if lf == gen_len - 1:
                    end_has_user_inb = True

        if gen_end == total_frames - 1:
            c_root, c_rots = apply_canonical_to_pose(end_root, end_rots, xz0, rot_y)
            keyframe_poses[0, -1] = pack_canonical_pose(c_root, c_rots, parents, offsets_m, foot_indices)
            weight_mask[0, -1] = end_weight_vec
        elif not end_has_user_inb:
            guide_rots = start_rots.copy()
            guide_rots[0] = yaw_matrix(float(path_yaws[gen_end] - start_yaw)) @ start_rots[0]
            c_root, c_rots = apply_canonical_to_pose(path_roots[gen_end], guide_rots, xz0, rot_y)
            keyframe_poses[0, -1] = pack_canonical_pose(c_root, c_rots, parents, offsets_m, foot_indices)
            weight_mask[0, -1, 0:3] = 1.0
            if auto_turn_path:
                weight_mask[0, -1, 3:9] = 0.45
        else:
            if float(weight_mask[0, -1, 0]) < 0.1:
                keyframe_poses[0, -1, 0:3] = ((path_roots[gen_end] - xz0) @ rot_y.T).astype(np.float32)
            weight_mask[0, -1, 0:3] = 1.0
            if auto_turn_path and float(weight_mask[0, -1, 3]) < 0.45:
                if float(weight_mask[0, -1, 3]) < 0.05:
                    guide_rots = start_rots.copy()
                    guide_rots[0] = yaw_matrix(float(path_yaws[gen_end] - start_yaw)) @ start_rots[0]
                    _, c_rots = apply_canonical_to_pose(path_roots[gen_end], guide_rots, xz0, rot_y)
                    keyframe_poses[0, -1, 3:9] = mat_to_rot6d_np(c_rots[0]).astype(np.float32)
                weight_mask[0, -1, 3:9] = 0.45

        win_path_world = path_roots[win_start : gen_end + 1].copy()
        if win_idx > 0:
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
            canon_path_xz: Optional[np.ndarray] = canon_path_xyz[None, :, [0, 2]]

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
                corridor_r_arg: object = win_r.astype(np.float32).reshape(1, gen_len, 1)
                path_guide_str = 0.75 * path_strength
                pace_deadzone = 0.08 if has_progress else 0.15
                pace_guide_str = (0.75 if has_progress else 0.45) * path_strength
            else:
                corridor_r_arg = 0.06
                path_guide_str = 0.75
                pace_deadzone = 0.15
                pace_guide_str = 0.45

            pace_w_np = np.ones(gen_len, dtype=np.float32)
            lf_grid = np.arange(gen_len, dtype=np.float32)
            for item in resolved_inbetweens:
                gf = int(item["target_f"])
                rw = float(item["root_weight"])
                if win_start <= gf <= gen_end and 0.1 < rw < 0.999:
                    lf_u = float(gf - win_start)
                    pace_w_np *= 1.0 - (1.0 - rw) * np.exp(-0.5 * ((lf_grid - lf_u) / 12.0) ** 2)
            pace_weights_arr: Optional[np.ndarray] = pace_w_np.reshape(1, gen_len, 1)
        else:
            canon_path_xz = None
            pace_weights_arr = None
            corridor_r_arg = 0.06
            path_guide_str = 0.75
            pace_deadzone = 0.15
            pace_guide_str = 0.45

        win_path_yaw: Optional[np.ndarray] = None
        win_yaw_w: Optional[np.ndarray] = None
        yaw_guide_str = 0.0
        if use_curve and (has_custom_tilt or auto_turn_path):
            canon_yaw_np = (path_yaws[win_start : gen_end + 1] - float(ref_yaw)).astype(np.float32)
            yaw_w_np = np.ones(gen_len, dtype=np.float32)
            hard_pelvis = np.min(weight_mask[0, :, 3:9], axis=-1) >= 0.999
            hard_idx = np.where(hard_pelvis)[0]
            if len(hard_idx) > 0:
                dist_to_lock = np.min(np.abs(np.arange(gen_len)[:, None] - hard_idx[None, :]), axis=1)
                yaw_w_np = np.clip(dist_to_lock / 6.0, 0.0, 1.0).astype(np.float32)
            win_path_yaw = canon_yaw_np[None, :]
            win_yaw_w = yaw_w_np.reshape(1, gen_len, 1)
            yaw_guide_str = (0.85 if has_custom_tilt else 0.40) * path_strength

        win_eff_targets: Optional[np.ndarray] = None
        win_eff_weights: Optional[np.ndarray] = None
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
                win_eff_targets = eff_tgt_np[None, :, :, :]
                win_eff_weights = eff_w_np[None, :, :]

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

        win_foot_ik_w = None
        if foot_ik_weights is not None:
            sl = np.asarray(foot_ik_weights[win_start : min(total_frames, gen_end + 1)], dtype=np.float32)
            if sl.size < gen_len:
                pad_val = float(sl[-1]) if sl.size > 0 else 1.0
                sl = np.pad(sl, (0, gen_len - sl.size), mode="constant", constant_values=pad_val)
            win_foot_ik_w = sl

        init_noise = window_noises[win_idx] if (window_noises is not None and win_idx < len(window_noises)) else None
        pred_norm = sample_inbetween_clip(
            inbetweener=inbetweener,
            target_poses_norm=(keyframe_poses - mean) / std,
            weight_mask=weight_mask,
            cfg_scale=cfg_scale,
            steps=steps,
            seed=seed + win_idx,
            style_vec=win_style_vec,
            style_mask=win_style_mask,
            path_xz_m=canon_path_xz,
            mean_xz=mean[[0, 2]],
            std_xz=std[[0, 2]],
            corridor_radius_m=corridor_r_arg,
            path_guide_strength=path_guide_str,
            pace_deadzone_m=pace_deadzone,
            pace_guide_strength=pace_guide_str,
            pace_weights=pace_weights_arr,
            path_yaw_rad=win_path_yaw,
            path_yaw_weights=win_yaw_w,
            yaw_guide_strength=yaw_guide_str,
            effector_targets=win_eff_targets,
            effector_weights=win_eff_weights,
            joint_names=joint_names,
            parents=parents,
            offsets_m=offsets_m,
            foot_indices=foot_indices,
            foot_lock_guide=foot_lock_guide,
            foot_ik_weights=win_foot_ik_w,
            mean=mean,
            std=std,
            init_noise=init_noise,
        )
        pred_clip = (pred_norm * std + mean)[0, :keep_len]
        c_root_out = pred_clip[:, :3]
        c_rots_out = rot6d_to_mat_np(pred_clip[:, 3 : 3 + 6 * num_joints].reshape(-1, num_joints, 6))
        w_contacts = np.clip(pred_clip[:, 3 + 6 * num_joints :], 0.0, 1.0)
        w_root, w_rots = uncanonicalize_clip(c_root_out, c_rots_out, xz0, rot_y)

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
