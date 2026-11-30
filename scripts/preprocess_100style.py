import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import BVHData, forward_kinematics, mat_to_rot6d, read_bvh, rot6d_to_mat, write_bvh

DEFAULT_STYLES = [
    "Neutral", "Crouched", "Heavy", "Depressed", "Drunk", "Zombie",
    "Angry", "Proud", "Old", "BentForward", "Strutting",
]


def load_frame_cuts(csv_path: Path) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """Parses 100STYLE Frame_Cuts.csv into {(style_lower, movement_upper): (start, stop)}."""
    cuts: Dict[Tuple[str, str], Tuple[int, int]] = {}
    if not csv_path.exists():
        print(f"[WARN] {csv_path} not found. Clips will NOT be trimmed.")
        return cuts

    with csv_path.open("r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        column_names = reader.fieldnames or []
        style_col = next((col for col in column_names if "style" in col.lower()), column_names[0])

        # Detect movement prefixes like FW_START / FW_STOP (or _END)
        movement_col_pairs: Dict[str, Tuple[str, str]] = {}
        for col_name in column_names:
            col_upper = col_name.strip().upper()
            if col_upper.endswith("_START"):
                movement = col_upper[:-6]
                stop_col = next(
                    (
                        candidate
                        for candidate in column_names
                        if candidate.strip().upper() in (f"{movement}_STOP", f"{movement}_END")
                    ),
                    None,
                )
                if stop_col:
                    movement_col_pairs[movement] = (col_name, stop_col)

        print(f"[Frame_Cuts] Style column: '{style_col}', Movements found: {sorted(movement_col_pairs.keys())}")
        for row in reader:
            style_key = row[style_col].strip().lower()
            for movement, (start_col, end_col) in movement_col_pairs.items():
                start_str, end_str = row.get(start_col, "").strip(), row.get(end_col, "").strip()
                if start_str and end_str and start_str.upper() != "N/A" and end_str.upper() != "N/A":
                    try:
                        start_frame, end_frame = int(float(start_str)), int(float(end_str))
                        if end_frame > start_frame:
                            cuts[(style_key, movement)] = (start_frame, end_frame)
                    except ValueError:
                        pass
    return cuts


def find_joint_indices(joint_names: List[str], keywords: Tuple[str, ...]) -> List[int]:
    return [
        joint_idx
        for joint_idx, joint_name in enumerate(joint_names)
        if any(keyword in joint_name.lower() for keyword in keywords)
    ]


def canonicalize_window(
    root_pos_m: np.ndarray,      # (N, 3) meters, Y-up
    local_rots: np.ndarray,      # (N, J, 3, 3)
    world_pos_m: np.ndarray,     # (N, J, 3) meters
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Moves frame-0 root XZ to (0, 0) and rotates yaw so frame-0 faces +Z."""
    # Compute horizontal forward vector at frame 0 (Y-up right-handed: cross(left_vec, up) = +Z)
    if left_hip_idx is not None and right_hip_idx is not None:
        hip_across_vec = world_pos_m[0, left_hip_idx] - world_pos_m[0, right_hip_idx]
        forward_vec = np.cross(hip_across_vec, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    else:
        forward_vec = local_rots[0, 0] @ np.array([0.0, 0.0, 1.0], dtype=np.float32)

    forward_vec[1] = 0.0
    forward_norm = np.linalg.norm(forward_vec)
    yaw_rad = float(np.arctan2(forward_vec[0], forward_vec[2])) if forward_norm > 1e-5 else 0.0

    # Rotation by -yaw around Y maps (fx, 0, fz) -> (0, 0, +r)
    cos_yaw, sin_yaw = np.cos(-yaw_rad), np.sin(-yaw_rad)
    rot_y = np.array([[cos_yaw, 0.0, sin_yaw], [0.0, 1.0, 0.0], [-sin_yaw, 0.0, cos_yaw]], dtype=np.float32)

    frame0_root_xz = np.array([root_pos_m[0, 0], 0.0, root_pos_m[0, 2]], dtype=np.float32)
    canonical_root_pos = (root_pos_m - frame0_root_xz) @ rot_y.T
    canonical_local_rots = local_rots.copy()
    canonical_local_rots[:, 0] = np.einsum("ij,njk->nik", rot_y, local_rots[:, 0])
    return canonical_root_pos.astype(np.float32), canonical_local_rots.astype(np.float32)


def compute_foot_contacts(
    world_pos_m: np.ndarray,   # (N, J, 3)
    foot_indices: List[int],
    fps: float = 30.0,
    vel_thresh: float = 0.15,  # m/s horizontal speed
    height_margin: float = 0.06,  # meters above per-clip minimum foot height
) -> np.ndarray:
    """Returns binary foot contact flags (N, len(foot_indices))."""
    foot_pos = world_pos_m[:, foot_indices, :]  # (N, C, 3)
    floor_height_y = np.percentile(foot_pos[:, :, 1], 2.0, axis=0, keepdims=True)  # robust ground floor
    horiz_speed_xz = np.zeros_like(foot_pos[:, :, 0])
    horiz_speed_xz[1:] = np.linalg.norm(foot_pos[1:, :, [0, 2]] - foot_pos[:-1, :, [0, 2]], axis=-1) * fps
    horiz_speed_xz[0] = horiz_speed_xz[1]
    contacts = (horiz_speed_xz < vel_thresh) & ((foot_pos[:, :, 1] - floor_height_y) < height_margin)
    return contacts.astype(np.float32)


def run_fk_and_roundtrip_check(bvh: BVHData, scale_to_m: float, debug_out: Path) -> None:
    """Phase 1 Verification: checks 6D->Mat->FK accuracy and BVH export round-trip."""
    sample_root_pos_m = torch.from_numpy(bvh.root_pos[:60] * scale_to_m)
    sample_local_rots = torch.from_numpy(bvh.local_rots[:60])
    offsets_m = torch.from_numpy(bvh.offsets * scale_to_m)
    parents = bvh.parents.tolist()

    # 1. Exact FK vs 6D round-trip FK
    world_pos_ref, _ = forward_kinematics(sample_root_pos_m, sample_local_rots, parents, offsets_m)
    local_rots_roundtrip = rot6d_to_mat(mat_to_rot6d(sample_local_rots))
    world_pos_roundtrip, _ = forward_kinematics(sample_root_pos_m, local_rots_roundtrip, parents, offsets_m)
    max_err_mm = (world_pos_ref - world_pos_roundtrip).abs().max().item() * 1000.0
    height_m = (world_pos_ref[0, :, 1].max() - world_pos_ref[0, :, 1].min()).item()
    print(f"[Phase 1 Check] Joints: {len(bvh.joint_names)} | Est. skeleton height: {height_m:.2f} m")
    print(f"[Phase 1 Check] 6D->Mat->FK max position error: {max_err_mm:.4f} mm")
    assert max_err_mm < 0.1, f"FK round-trip error too high: {max_err_mm} mm"

    # 2. Export a round-trip BVH and re-read it to verify Euler conversion
    write_bvh(
        debug_out,
        bvh.header_text,
        bvh.channels,
        bvh.rot_orders,
        (sample_root_pos_m.numpy() / scale_to_m),
        local_rots_roundtrip.numpy(),
        frame_time=bvh.frame_time,
    )
    bvh_back = read_bvh(debug_out)
    world_pos_bvh, _ = forward_kinematics(
        torch.from_numpy(bvh_back.root_pos * scale_to_m),
        torch.from_numpy(bvh_back.local_rots),
        parents,
        offsets_m,
    )
    bvh_err_mm = (world_pos_ref - world_pos_bvh).abs().max().item() * 1000.0
    print(f"[Phase 1 Check] BVH write/read round-trip max FK error: {bvh_err_mm:.4f} mm -> saved {debug_out}")
    assert bvh_err_mm < 1.0, f"BVH round-trip error too high: {bvh_err_mm} mm"


def estimate_clip_stride_metrics(
    root_pos_m: np.ndarray,      # (F, 3)
    contacts: np.ndarray,        # (F, C)
    joint_names: List[str],
    foot_indices: List[int],
    fps: float = 30.0,
) -> Tuple[List[float], List[float], List[float]]:
    """Extracts moving root speeds (m/s), stride lengths (m), and stride durations (frames)."""
    # Horizontal root speed across actively moving frames (ignore idle/standing pauses).
    root_disp_xz = np.linalg.norm(root_pos_m[1:, [0, 2]] - root_pos_m[:-1, [0, 2]], axis=-1)
    root_speeds = root_disp_xz * fps
    moving_speeds = root_speeds[root_speeds > 0.25].tolist()

    stride_lengths: List[float] = []
    stride_frames: List[float] = []

    # Measure full stride cycles (consecutive touchdowns of the same ankle/foot).
    ankle_cols = [
        col_idx
        for col_idx, joint_idx in enumerate(foot_indices)
        if "ankle" in joint_names[joint_idx].lower() or "foot" in joint_names[joint_idx].lower()
    ]
    if not ankle_cols:
        ankle_cols = list(range(contacts.shape[1]))

    for col_idx in ankle_cols:
        planted = contacts[:, col_idx] > 0.5
        # Rising edges (0 -> 1) mark heel-strike / foot touchdown frames.
        touchdowns = np.where(planted[1:] & (~planted[:-1]))[0] + 1
        # Filter out rapid flicker touchdowns (< 0.35s apart).
        clean_td: List[int] = []
        for frame_idx in touchdowns:
            if not clean_td or (frame_idx - clean_td[-1]) >= int(0.35 * fps):
                clean_td.append(int(frame_idx))
        for prev_td, next_td in zip(clean_td[:-1], clean_td[1:]):
            dt_frames = next_td - prev_td
            # Plausible human locomotion stride lasts 0.4s to 2.2s.
            if int(0.4 * fps) <= dt_frames <= int(2.2 * fps):
                dist_m = float(np.linalg.norm(root_pos_m[next_td, [0, 2]] - root_pos_m[prev_td, [0, 2]]))
                if 0.3 <= dist_m <= 4.0:
                    stride_lengths.append(dist_m)
                    stride_frames.append(float(dt_frames))

    return moving_speeds, stride_lengths, stride_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True, help="Root folder containing 100STYLE BVHs & Frame_Cuts.csv")
    parser.add_argument("--out_pt", type=Path, default=Path("data/100style_poc.pt"))
    parser.add_argument(
        "--styles",
        nargs="+",
        default=DEFAULT_STYLES,
        help="Styles to include (e.g., --styles Neutral Angry, or --styles ALL for all styles)",
    )
    parser.add_argument("--movements", nargs="+", default=None, help="Optional movement filter (e.g., FW SW TR1)")
    parser.add_argument("--window", type=int, default=120, help="Max window length at 30 fps (120 = 4s)")
    parser.add_argument("--stride", type=int, default=30, help="Sliding window stride at 30 fps")
    parser.add_argument("--scale_to_m", type=float, default=0.01, help="0.01 for cm->m (100STYLE default)")
    args = parser.parse_args()

    cuts = load_frame_cuts(args.data_dir / "Frame_Cuts.csv")
    include_all_styles = any(style.lower() in ("all", "*") for style in args.styles)
    style_lookup = {style.lower(): style for style in args.styles}
    movement_filter = {mov.upper() for mov in args.movements} if args.movements else None
    bvh_files = sorted(args.data_dir.rglob("*.bvh"))
    assert bvh_files, f"No .bvh files found under {args.data_dir}"

    selected_files: List[Tuple[Path, str, str]] = []
    available_styles = set()
    for bvh_path in bvh_files:
        stem_parts = bvh_path.stem.rsplit("_", 1)
        if len(stem_parts) != 2:
            continue
        style_raw, movement = stem_parts[0], stem_parts[1].upper()
        available_styles.add(style_raw)
        if include_all_styles or style_raw.lower() in style_lookup:
            if movement_filter is None or movement in movement_filter:
                resolved_style = style_raw if include_all_styles else style_lookup[style_raw.lower()]
                selected_files.append((bvh_path, resolved_style, movement))

    if not selected_files:
        raise RuntimeError(f"No matching BVHs for styles={args.styles}, movements={args.movements}. Found styles sample: {sorted(available_styles)[:15]}")
    print(f"[Discovery] Matched {len(selected_files)} BVH files across {len({s for _, s, _ in selected_files})} styles.")

    ref_bvh = read_bvh(selected_files[0][0])
    run_fk_and_roundtrip_check(ref_bvh, args.scale_to_m, args.out_pt.parent / "phase1_roundtrip_check.bvh")

    parents = ref_bvh.parents.tolist()
    offsets_m = torch.from_numpy(ref_bvh.offsets * args.scale_to_m)
    left_hips = [
        idx
        for idx, name in enumerate(ref_bvh.joint_names)
        if "left" in name.lower() and ("hip" in name.lower() or "upleg" in name.lower())
    ]
    right_hips = [
        idx
        for idx, name in enumerate(ref_bvh.joint_names)
        if "right" in name.lower() and ("hip" in name.lower() or "upleg" in name.lower())
    ]
    left_hip_idx = left_hips[0] if left_hips else None
    right_hip_idx = right_hips[0] if right_hips else None
    foot_indices = find_joint_indices(ref_bvh.joint_names, ("ankle", "foot", "toe"))
    print(f"[Skeleton] Foot joints ({len(foot_indices)}): {[ref_bvh.joint_names[idx] for idx in foot_indices]}")

    style_to_id = {
        style: idx for idx, style in enumerate(sorted({style for _, style, _ in selected_files}))
    }
    raw_style_metrics: Dict[str, Dict[str, List[float]]] = {
        style: {"speeds": [], "stride_lengths": [], "stride_frames": []} for style in style_to_id
    }
    fw_style_metrics: Dict[str, Dict[str, List[float]]] = {
        style: {"speeds": [], "stride_lengths": [], "stride_frames": []} for style in style_to_id
    }
    windows_list: List[np.ndarray] = []
    style_ids: List[int] = []
    val_mask: List[bool] = []  # Hold out last 10% of each clip (non-overlapping) for validation

    for path, style_name, movement in tqdm(selected_files, desc="Preprocessing BVHs"):
        bvh = read_bvh(path)
        if len(bvh.joint_names) != len(ref_bvh.joint_names):
            print(f"[WARN] Skipping {path.name}: joint count {len(bvh.joint_names)} != {len(ref_bvh.joint_names)}")
            continue
        start_frame, end_frame = cuts.get((style_name.lower(), movement), (0, len(bvh.root_pos)))
        # Trim at 60 fps then downsample 2x -> 30 fps
        root_pos_m = (bvh.root_pos[start_frame:end_frame:2] * args.scale_to_m).astype(np.float32)
        local_rots = bvh.local_rots[start_frame:end_frame:2].astype(np.float32)
        if len(root_pos_m) < args.window:
            continue

        with torch.no_grad():
            world_pos_m, _ = forward_kinematics(
                torch.from_numpy(root_pos_m), torch.from_numpy(local_rots), parents, offsets_m
            )
        world_pos_np = world_pos_m.numpy()
        contacts = compute_foot_contacts(world_pos_np, foot_indices, fps=30.0)

        # Track FW (forward walk) stride stats separately so slower SW sideways steps don't skew estimates.
        speeds, s_lens, s_frames = estimate_clip_stride_metrics(
            root_pos_m, contacts, ref_bvh.joint_names, foot_indices, fps=30.0
        )
        raw_style_metrics[style_name]["speeds"].extend(speeds)
        raw_style_metrics[style_name]["stride_lengths"].extend(s_lens)
        raw_style_metrics[style_name]["stride_frames"].extend(s_frames)
        if movement == "FW":
            fw_style_metrics[style_name]["speeds"].extend(speeds)
            fw_style_metrics[style_name]["stride_lengths"].extend(s_lens)
            fw_style_metrics[style_name]["stride_frames"].extend(s_frames)

        window_starts = list(range(0, len(root_pos_m) - args.window + 1, args.stride))
        val_split_idx = max(1, int(len(window_starts) * 0.9))

        for win_idx, win_start in enumerate(window_starts):
            win_end = win_start + args.window
            canon_root_pos, canon_local_rots = canonicalize_window(
                root_pos_m[win_start:win_end],
                local_rots[win_start:win_end],
                world_pos_np[win_start:win_end],
                left_hip_idx,
                right_hip_idx,
            )
            rot6d_flat = mat_to_rot6d(torch.from_numpy(canon_local_rots)).numpy().reshape(args.window, -1)
            window_features = np.concatenate([canon_root_pos, rot6d_flat, contacts[win_start:win_end]], axis=-1)  # (N, 3 + 6J + C)
            windows_list.append(window_features)
            style_ids.append(style_to_id[style_name])
            val_mask.append(win_idx >= val_split_idx)

    # Summarize per-style average stride length, cadence, and speed (preferring FW clips if present).
    style_stats: Dict[str, Dict[str, float]] = {}
    for style_name, all_m in raw_style_metrics.items():
        fw_m = fw_style_metrics[style_name]
        src = fw_m if fw_m["stride_lengths"] else all_m
        avg_speed = float(np.median(src["speeds"])) if src["speeds"] else 1.25
        avg_stride_m = float(np.median(src["stride_lengths"])) if src["stride_lengths"] else 1.30
        avg_stride_f = float(np.median(src["stride_frames"])) if src["stride_frames"] else (avg_stride_m / max(avg_speed, 0.2)) * 30.0
        style_stats[style_name] = {
            "avg_speed_mps": avg_speed,
            "avg_stride_length_m": avg_stride_m,
            "avg_stride_frames": avg_stride_f,
        }
        print(
            f"[Style Stats] {style_name}: speed={avg_speed:.2f} m/s | "
            f"stride={avg_stride_m:.2f} m ({avg_stride_f:.1f} frames)"
        )

    motions = torch.from_numpy(np.stack(windows_list, axis=0))  # (M, N, D)
    style_ids_tensor = torch.tensor(style_ids, dtype=torch.long)
    is_val = torch.tensor(val_mask, dtype=torch.bool)

    train_motions = motions[~is_val]
    mean = train_motions.mean(dim=(0, 1))
    std = train_motions.std(dim=(0, 1))
    # Floor rigid-joint stds so hand-posed edits and augmentation never explode in z-score space.
    contact_start = 3 + 6 * len(parents)
    std[:3] = std[:3].clamp(min=0.05)
    std[3:contact_start] = std[3:contact_start].clamp(min=0.05)
    # Map binary foot contacts [0, 1] cleanly to [-1, +1] instead of empirical z-scoring.
    mean[contact_start:] = 0.5
    std[contact_start:] = 0.5

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "motions": motions,
            "style_ids": style_ids_tensor,
            "is_val": is_val,
            "mean": mean,
            "std": std,
            "style_to_id": style_to_id,
            "style_stats": style_stats,
            "header_text": ref_bvh.header_text,
            "joint_names": ref_bvh.joint_names,
            "parents": parents,
            "offsets_m": offsets_m,
            "channels": ref_bvh.channels,
            "rot_orders": ref_bvh.rot_orders,
            "foot_indices": foot_indices,
            "scale_to_m": args.scale_to_m,
            "window": args.window,
            "fps": 30.0,
        },
        args.out_pt,
    )
    print(f"[Done] Saved {len(motions)} windows ({int((~is_val).sum())} train / {int(is_val.sum())} val), shape={tuple(motions.shape)} -> {args.out_pt}")


if __name__ == "__main__":
    main()