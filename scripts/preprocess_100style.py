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
from core.motion_style import (
    FAST_FORWARD_STYLES,
    FRAME_SIGNAL_NAMES,
    STYLE_AXIS_NAMES,
    aggregate_per_frame_style_features,
    aggregate_raw_style_features,
    compute_rest_leg_length,
    compute_style_presets,
    extract_clip_frame_signals,
    fit_style_norm_stats,
    normalize_style_features,
    resolve_skeleton_groups,
)
from core.retarget_lafan import (
    is_lafan_locomotion_file,
    is_lafan_skeleton,
    retarget_lafan_to_100style,
)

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
        help="Styles to include (e.g., Neutral Angry, FAST_FORWARD for curated 32-style locomotion subset, or ALL)",
    )
    parser.add_argument("--movements", nargs="+", default=None, help="Optional movement filter (e.g., FW SW TR1)")
    parser.add_argument(
        "--lafan_dir",
        type=Path,
        default=None,
        help="Optional LAFAN1 BVH folder (auto-detects <data_dir>/LAFAN1 if present)",
    )
    parser.add_argument(
        "--lafan_mode",
        choices=["locomotion", "all", "none"],
        default="locomotion",
        help="Which LAFAN1 clips to include when LAFAN1 folder is present (default: locomotion)",
    )
    parser.add_argument("--window", type=int, default=120, help="Max window length at 30 fps (120 = 4s)")
    parser.add_argument("--stride", type=int, default=30, help="Sliding window stride at 30 fps")
    parser.add_argument("--scale_to_m", type=float, default=0.01, help="0.01 for cm->m (100STYLE default)")
    args = parser.parse_args()

    cuts = load_frame_cuts(args.data_dir / "Frame_Cuts.csv")
    include_all_styles = any(style.lower() in ("all", "*") for style in args.styles)
    expanded_styles: List[str] = []
    for style in args.styles:
        if style.lower() in ("fast_forward", "fast"):
            expanded_styles.extend(FAST_FORWARD_STYLES)
        else:
            expanded_styles.append(style)
    style_lookup = {style.lower(): style for style in expanded_styles}
    movement_filter = {mov.upper() for mov in args.movements} if args.movements else None

    # Resolve optional LAFAN1 directory (default: <data_dir>/LAFAN1 if it exists).
    lafan_dir: Optional[Path] = None
    if args.lafan_mode != "none":
        cand_lafan = args.lafan_dir if args.lafan_dir is not None else (args.data_dir / "LAFAN1")
        if cand_lafan.exists() and cand_lafan.is_dir():
            lafan_dir = cand_lafan.resolve()

    bvh_files = sorted(args.data_dir.rglob("*.bvh"))
    assert bvh_files, f"No .bvh files found under {args.data_dir}"

    selected_files: List[Tuple[Path, str, str, bool]] = []  # (path, style_name, movement, is_lafan)
    available_styles = set()
    for bvh_path in bvh_files:
        # Exclude LAFAN1 folder from 100STYLE discovery (handled separately with exact retargeting).
        if any(part.lower() == "lafan1" for part in bvh_path.parts):
            continue
        stem_parts = bvh_path.stem.rsplit("_", 1)
        if len(stem_parts) != 2:
            continue
        style_raw, movement = stem_parts[0], stem_parts[1].upper()
        available_styles.add(style_raw)
        if include_all_styles or style_raw.lower() in style_lookup:
            if movement_filter is None or movement in movement_filter:
                resolved_style = style_raw if include_all_styles else style_lookup[style_raw.lower()]
                selected_files.append((bvh_path, resolved_style, movement, False))

    if not selected_files:
        raise RuntimeError(f"No matching 100STYLE BVHs for styles={args.styles}, movements={args.movements}. Found styles sample: {sorted(available_styles)[:15]}")

    num_100style = len(selected_files)
    num_lafan = 0
    if lafan_dir is not None:
        lafan_files = sorted(lafan_dir.rglob("*.bvh"))
        for lf_path in lafan_files:
            if args.lafan_mode == "locomotion" and not is_lafan_locomotion_file(lf_path):
                continue
            stem_low = lf_path.stem.lower()
            action_prefix = "".join(ch for ch in stem_low.split("_")[0] if not ch.isdigit())
            style_label = f"LAFAN_{action_prefix.capitalize()}"
            mov_label = "LAFAN_RUN" if action_prefix in ("run", "sprint") else "LAFAN_LOCO"
            selected_files.append((lf_path, style_label, mov_label, True))
            num_lafan += 1

    print(
        f"[Discovery] Matched {num_100style} 100STYLE + {num_lafan} LAFAN1 ({args.lafan_mode}) = "
        f"{len(selected_files)} BVH files across {len({s for _, s, _, _ in selected_files})} styles."
    )

    ref_bvh = read_bvh(selected_files[0][0])
    run_fk_and_roundtrip_check(ref_bvh, args.scale_to_m, args.out_pt.parent / "phase1_roundtrip_check.bvh")

    parents = ref_bvh.parents.tolist()
    offsets_m = torch.from_numpy(ref_bvh.offsets * args.scale_to_m)
    skel = resolve_skeleton_groups(ref_bvh.joint_names)
    left_hip_idx, right_hip_idx = int(skel["left_hip"]), int(skel["right_hip"])
    foot_indices = find_joint_indices(ref_bvh.joint_names, ("ankle", "foot", "toe"))
    print(f"[Skeleton] Foot joints ({len(foot_indices)}): {[ref_bvh.joint_names[idx] for idx in foot_indices]}")

    style_to_id = {
        style: idx for idx, style in enumerate(sorted({style for _, style, _, _ in selected_files}))
    }
    movement_to_id = {
        mov: idx for idx, mov in enumerate(sorted({mov for _, _, mov, _ in selected_files}))
    }
    rest_leg_length = compute_rest_leg_length(parents, offsets_m.numpy(), ref_bvh.joint_names)
    print(f"[MotionStyle] Rest leg length: {rest_leg_length:.3f} m | Movements: {movement_to_id}")
    raw_style_metrics: Dict[str, Dict[str, List[float]]] = {
        style: {"speeds": [], "stride_lengths": [], "stride_frames": []} for style in style_to_id
    }
    fw_style_metrics: Dict[str, Dict[str, List[float]]] = {
        style: {"speeds": [], "stride_lengths": [], "stride_frames": []} for style in style_to_id
    }
    windows_list: List[np.ndarray] = []
    frame_signals_list: List[np.ndarray] = []
    style_ids: List[int] = []
    movement_ids: List[int] = []
    val_mask: List[bool] = []  # Hold out last 10% of each clip (non-overlapping) for validation
    lafan_skipped_windows = 0

    for path, style_name, movement, is_lafan in tqdm(selected_files, desc="Preprocessing BVHs"):
        bvh = read_bvh(path)
        if is_lafan or is_lafan_skeleton(bvh.joint_names):
            # LAFAN1 is already 30 fps; retarget 22-joint +X-bone rig -> 100STYLE 23-joint T-pose rig.
            root_pos_m, local_rots = retarget_lafan_to_100style(
                bvh, ref_bvh, scale_to_m=args.scale_to_m, trim_tpose=True
            )
            if bvh.frame_time < 0.022:  # Safety check if a 60fps LAFAN variant is ever supplied.
                root_pos_m = root_pos_m[::2]
                local_rots = local_rots[::2]
        else:
            if len(bvh.joint_names) != len(ref_bvh.joint_names):
                print(f"[WARN] Skipping {path.name}: joint count {len(bvh.joint_names)} != {len(ref_bvh.joint_names)}")
                continue
            start_frame, end_frame = cuts.get((style_name.lower(), movement), (0, len(bvh.root_pos)))
            # Trim at 60 fps then downsample 2x -> 30 fps (or keep 1x if already 30 fps).
            step = 2 if bvh.frame_time < 0.025 else 1
            root_pos_m = (bvh.root_pos[start_frame:end_frame:step] * args.scale_to_m).astype(np.float32)
            local_rots = bvh.local_rots[start_frame:end_frame:step].astype(np.float32)

        if len(root_pos_m) < args.window:
            continue

        with torch.no_grad():
            world_pos_m, world_rots_m = forward_kinematics(
                torch.from_numpy(root_pos_m), torch.from_numpy(local_rots), parents, offsets_m
            )
        world_pos_np = world_pos_m.numpy()
        world_rots_np = world_rots_m.numpy()
        contacts = compute_foot_contacts(world_pos_np, foot_indices, fps=30.0)
        clip_frame_signals = extract_clip_frame_signals(
            root_pos_m=root_pos_m,
            local_rots=local_rots,
            world_pos_m=world_pos_np,
            world_rots=world_rots_np,
            contacts=contacts,
            joint_names=ref_bvh.joint_names,
            foot_indices=foot_indices,
            rest_leg_length=rest_leg_length,
            fps=30.0,
        )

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
        valid_starts: List[int] = []
        for win_start in window_starts:
            win_end = win_start + args.window
            if is_lafan:
                # Keep flat-ground locomotion, deep crouches (>=0.42m), & ground jumps (<=1.35m);
                # reject stairs/platforms where the lowest foot stays elevated (>0.15m) over any 1s slice.
                win_y = root_pos_m[win_start:win_end, 1]
                if float(win_y.min()) < 0.42 or float(win_y.max()) > 1.35:
                    lafan_skipped_windows += 1
                    continue
                win_foot_y = world_pos_np[win_start:win_end, foot_indices, 1].min(axis=-1)  # (N,)
                # Check 4 equal slices (~1s each): every slice must touch flat ground (< 0.15m).
                slice_mins = [float(s.min()) for s in np.array_split(win_foot_y, 4)]
                if max(slice_mins) > 0.15:
                    lafan_skipped_windows += 1
                    continue
            valid_starts.append(win_start)

        if not valid_starts:
            continue
        val_split_idx = max(1, int(len(valid_starts) * 0.9))

        for win_idx, win_start in enumerate(valid_starts):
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
            frame_signals_list.append(clip_frame_signals[win_start:win_end].astype(np.float16))
            style_ids.append(style_to_id[style_name])
            movement_ids.append(movement_to_id[movement])
            val_mask.append(win_idx >= val_split_idx)

    if lafan_skipped_windows > 0:
        print(f"[LAFAN1 Filter] Skipped {lafan_skipped_windows} elevated-platform / floor-crawl windows (kept HipY in [0.42, 1.45]m).")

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
    frame_style_signals = torch.from_numpy(np.stack(frame_signals_list, axis=0))  # (M, N, S) float16
    style_ids_tensor = torch.tensor(style_ids, dtype=torch.long)
    movement_ids_tensor = torch.tensor(movement_ids, dtype=torch.long)
    is_val = torch.tensor(val_mask, dtype=torch.bool)

    # Fit continuous speed-residualized style curves on ~1s locally-smoothed training frames
    # (batched + subsampled to <= 60k frames so full 100STYLE + LAFAN1 fits in < 2 seconds).
    train_sig_all = frame_style_signals[~is_val]
    fit_raw_chunks: List[torch.Tensor] = []
    fit_val_chunks: List[torch.Tensor] = []
    fit_spd_chunks: List[torch.Tensor] = []
    sample_step = max(1, (len(train_sig_all) * 8) // 60000)
    with torch.no_grad():
        for i in range(0, len(train_sig_all), 512):
            rf_b, vm_b, sp_b = aggregate_per_frame_style_features(train_sig_all[i : i + 512], fps=30.0)
            # Sample every 15th frame (0.5s) across windows to capture transitions cleanly without redundancy.
            fit_raw_chunks.append(rf_b[:, ::15].reshape(-1, rf_b.shape[-1])[::sample_step])
            fit_val_chunks.append(vm_b[:, ::15].reshape(-1, vm_b.shape[-1])[::sample_step])
            fit_spd_chunks.append(sp_b[:, ::15].reshape(-1)[::sample_step])
    style_norm_stats = fit_style_norm_stats(
        torch.cat(fit_raw_chunks, dim=0),
        torch.cat(fit_val_chunks, dim=0),
        torch.cat(fit_spd_chunks, dim=0),
        num_knots=20,
        kernel_sigma_mps=0.22,
    )

    # Precompute clip-level normalized summaries in chunks (keeps peak RAM tiny on full 100STYLE+LAFAN1).
    raw_chunks, valid_chunks, spd_chunks = [], [], []
    with torch.no_grad():
        for i in range(0, len(frame_style_signals), 4096):
            rc, vc, sc = aggregate_raw_style_features(frame_style_signals[i : i + 4096], frame_pad_mask=None, fps=30.0)
            raw_chunks.append(rc)
            valid_chunks.append(vc)
            spd_chunks.append(sc)
    raw_style_feats = torch.cat(raw_chunks, dim=0)
    window_style_valid = torch.cat(valid_chunks, dim=0)
    window_speeds = torch.cat(spd_chunks, dim=0)
    window_style_vecs = normalize_style_features(
        raw_style_feats, window_style_valid, window_speeds, style_norm_stats
    )
    style_presets = compute_style_presets(
        window_style_vecs[~is_val], window_style_valid[~is_val], style_ids_tensor[~is_val], style_to_id
    )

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
            "movement_ids": movement_ids_tensor,
            "movement_to_id": movement_to_id,
            "is_val": is_val,
            "mean": mean,
            "std": std,
            "style_to_id": style_to_id,
            "style_stats": style_stats,
            "frame_style_signals": frame_style_signals,
            "frame_signal_names": list(FRAME_SIGNAL_NAMES),
            "style_axis_names": list(STYLE_AXIS_NAMES),
            "style_norm_stats": style_norm_stats,
            "window_style_vecs": window_style_vecs,
            "window_style_valid": window_style_valid,
            "window_speeds": window_speeds,
            "style_presets": style_presets,
            "rest_leg_length": rest_leg_length,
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
    mem_mb = (motions.numel() * 4 + frame_style_signals.numel() * 2) / (1024 ** 2)
    print(
        f"[Done] Saved {len(motions)} windows ({int((~is_val).sum())} train / {int(is_val.sum())} val), "
        f"motions={tuple(motions.shape)}, signals={tuple(frame_style_signals.shape)}, "
        f"RAM~{mem_mb:.1f} MB -> {args.out_pt}"
    )


if __name__ == "__main__":
    main()