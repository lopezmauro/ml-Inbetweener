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

from core.bvh_io import (
    BVHData,
    canonicalize_clip,
    compute_foot_contacts,
    forward_kinematics,
    mat_to_rot6d,
    read_bvh,
    rot6d_to_mat,
    write_bvh,
)
from core.motion_style import (
    FAST_FORWARD_STYLES,
    FRAME_SIGNAL_NAMES,
    STYLE_AXIS_NAMES,
    THEATRICAL_OUTLIER_STYLES,
    aggregate_per_frame_style_features,
    aggregate_raw_style_features,
    compute_rest_leg_length,
    compute_style_presets,
    extract_clip_frame_signals,
    fit_style_norm_stats,
    normalize_style_features,
    resolve_skeleton_groups,
)
from dataset.retarget_lafan import (
    is_lafan_locomotion_file,
    is_lafan_skeleton,
    retarget_lafan_to_100style,
)
from dataset.retarget_sfu import (
    is_sfu_skeleton,
    retarget_sfu_to_100style,
)
from dataset.retarget_cmu import (
    classify_cmu_clip,
    is_cmu_skeleton,
    load_cmu_descriptions,
    retarget_cmu_to_100style,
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


def build_lr_swap_indices(joint_names: List[str]) -> np.ndarray:
    """Returns index permutation swapping every Left* joint with its matching Right* joint."""
    name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
    swap = np.arange(len(joint_names), dtype=np.int64)
    for idx, name in enumerate(joint_names):
        if name.startswith("Left"):
            partner = "Right" + name[4:]
        elif name.startswith("Right"):
            partner = "Left" + name[5:]
        else:
            continue
        if partner in name_to_idx:
            swap[idx] = name_to_idx[partner]
    return swap


def mirror_clip_x(
    root_pos_m: np.ndarray,
    local_rots: np.ndarray,
    lr_swap: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact YZ-plane reflection (x -> -x) for mirror-symmetric Y-up +Z-facing +X-left rigs."""
    m_root = root_pos_m.copy()
    m_root[:, 0] *= -1.0
    m_rots = local_rots[:, lr_swap].copy()
    # M @ R @ M with M = diag(-1, 1, 1) negates off-diagonal row-0 and col-0 entries.
    m_rots[:, :, 0, 1] *= -1.0
    m_rots[:, :, 0, 2] *= -1.0
    m_rots[:, :, 1, 0] *= -1.0
    m_rots[:, :, 2, 0] *= -1.0
    return m_root, m_rots


def _classify_lafan_movement(action_prefix: str) -> str:
    """Buckets LAFAN1 clips into movement categories for balanced training sampling."""
    if action_prefix in ("run", "sprint"):
        return "LAFAN_RUN"
    if action_prefix in ("ground", "fallandgetup", "pushandfall"):
        return "LAFAN_FLOOR"
    if action_prefix in ("jumps", "fight", "fightandsports", "dance", "obstacles", "multipleactions"):
        return "LAFAN_ACTION"
    return "LAFAN_LOCO"


def _classify_sfu_clip(stem: str) -> Tuple[str, str]:
    """Extracts (style_label, movement_label) from an SFU filename like '0007_Crawling001'."""
    action_raw = stem.split("_", 1)[1] if "_" in stem else stem
    action_clean = action_raw.rstrip("0123456789") or action_raw
    action_low = action_clean.lower()
    style_label = f"SFU_{action_clean}"
    if any(k in action_low for k in ("crawl", "yoga", "bridge", "roll", "cartwheel")):
        return style_label, "SFU_FLOOR"
    if any(k in action_low for k in ("jump", "vault", "hop", "kendo", "kirikaeshi", "wushu", "dance", "chacha", "xinjiang", "moonwalk", "balance")):
        return style_label, "SFU_ACTION"
    return style_label, "SFU_LOCO"


def _window_has_elevated_terrain(
    win_wp: np.ndarray,
    foot_indices: List[int],
    fps: float = 30.0,
    elev_thresh_m: float = 0.15,
    static_speed_mps: float = 0.25,
    min_static_frames: int = 6,
    max_airborne_frames: int = 25,
) -> bool:
    """Detects elevated terrain (stairs, boxes, benches) without rejecting low floor poses or flat-ground jumps.

    Returns True if:
      - The entire body is elevated (> elev_thresh_m) while a foot is stationary (< static_speed_mps)
        for at least min_static_frames (standing/stepping on a box, bench, or stairs), OR
      - The entire body stays elevated (> elev_thresh_m) for >= max_airborne_frames consecutively
        (> 0.83s at 30fps, longer than a flat-ground human jump — catches running across benches/platforms).
    """
    min_body_y = win_wp[:, :, 1].min(axis=-1)
    elevated = min_body_y > elev_thresh_m
    if not np.any(elevated):
        return False

    # Condition B: sustained elevation longer than flat-ground human hang-time.
    longest_run = 0
    cur_run = 0
    for is_elev in elevated:
        if is_elev:
            cur_run += 1
            if cur_run > longest_run:
                longest_run = cur_run
        else:
            cur_run = 0
    if longest_run >= max_airborne_frames:
        return True

    # Condition A: stationary foot support while entire body is elevated above the floor.
    foot_pos = win_wp[:, foot_indices, :]
    foot_speed = np.zeros(foot_pos.shape[:2], dtype=np.float32)
    foot_speed[1:] = np.linalg.norm(foot_pos[1:] - foot_pos[:-1], axis=-1) * fps
    foot_speed[0] = foot_speed[1]
    min_foot_speed = foot_speed.min(axis=-1)
    static_elevated_frames = int(np.sum(elevated & (min_foot_speed < static_speed_mps)))
    return static_elevated_frames >= min_static_frames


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
        default="all",
        help="Which LAFAN1 clips to include when LAFAN1 folder is present (default: all)",
    )
    parser.add_argument(
        "--sfu_dir",
        type=Path,
        default=None,
        help="Optional SFU Mocap BVH folder (auto-detects <data_dir>/SFU if present)",
    )
    parser.add_argument(
        "--sfu_mode",
        choices=["all", "none"],
        default="all",
        help="Whether to include SFU Mocap BVH clips when SFU folder is present (default: all)",
    )
    parser.add_argument(
        "--cmu_dir",
        type=Path,
        default=None,
        help="Optional CMU BVH folder (auto-detects <data_dir>/CMU if present)",
    )
    parser.add_argument(
        "--cmu_mode",
        choices=["clean", "acrobatic", "all", "none"],
        default="clean",
        help="Which CMU clips to include: clean (flat-ground), acrobatic (floor/jump/action only), all, or none (default: clean)",
    )
    parser.add_argument("--window", type=int, default=120, help="Max window length at 30 fps (120 = 4s)")
    parser.add_argument("--stride", type=int, default=30, help="Sliding window stride at 30 fps")
    parser.add_argument(
        "--rare_stride",
        type=int,
        default=10,
        help="Denser sliding window stride at 30 fps for rare floor/getup and SFU clips (default: 10)",
    )
    parser.add_argument(
        "--no_mirror_rare",
        action="store_true",
        help="Disable Left/Right X-mirroring of LAFAN floor/action and SFU training windows",
    )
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

    # Resolve optional LAFAN1 and SFU directories (default: <data_dir>/LAFAN1 and <data_dir>/SFU if present).
    lafan_dir: Optional[Path] = None
    if args.lafan_mode != "none":
        cand_lafan = args.lafan_dir if args.lafan_dir is not None else (args.data_dir / "LAFAN1")
        if cand_lafan.exists() and cand_lafan.is_dir():
            lafan_dir = cand_lafan.resolve()

    sfu_dir: Optional[Path] = None
    if args.sfu_mode != "none":
        cand_sfu = args.sfu_dir if args.sfu_dir is not None else (args.data_dir / "SFU")
        if cand_sfu.exists() and cand_sfu.is_dir():
            sfu_dir = cand_sfu.resolve()

    cmu_dir: Optional[Path] = None
    if args.cmu_mode != "none":
        cand_cmu = args.cmu_dir if args.cmu_dir is not None else (args.data_dir / "CMU")
        if cand_cmu.exists() and cand_cmu.is_dir():
            cmu_dir = cand_cmu.resolve()

    bvh_files = sorted(args.data_dir.rglob("*.bvh"))
    assert bvh_files, f"No .bvh files found under {args.data_dir}"

    selected_files: List[Tuple[Path, str, str, str]] = []  # (path, style_name, movement, source_kind)
    available_styles = set()
    for bvh_path in bvh_files:
        # Exclude LAFAN1, SFU & CMU folders from 100STYLE discovery (handled separately with exact retargeting).
        if any(part.lower() in ("lafan1", "sfu", "cmu") for part in bvh_path.parts):
            continue
        stem_parts = bvh_path.stem.rsplit("_", 1)
        if len(stem_parts) != 2:
            continue
        style_raw, movement = stem_parts[0], stem_parts[1].upper()
        available_styles.add(style_raw)
        if include_all_styles or style_raw.lower() in style_lookup:
            if movement_filter is None or movement in movement_filter:
                resolved_style = style_raw if include_all_styles else style_lookup[style_raw.lower()]
                selected_files.append((bvh_path, resolved_style, movement, "100style"))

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
            mov_label = (
                ("LAFAN_RUN" if action_prefix in ("run", "sprint") else "LAFAN_LOCO")
                if args.lafan_mode == "locomotion"
                else _classify_lafan_movement(action_prefix)
            )
            selected_files.append((lf_path, style_label, mov_label, "lafan"))
            num_lafan += 1

    num_sfu = 0
    if sfu_dir is not None:
        sfu_files = sorted(sfu_dir.rglob("*.bvh"))
        for sfu_path in sfu_files:
            style_label, mov_label = _classify_sfu_clip(sfu_path.stem)
            selected_files.append((sfu_path, style_label, mov_label, "sfu"))
            num_sfu += 1

    num_cmu = 0
    if cmu_dir is not None:
        cmu_descs = load_cmu_descriptions(cmu_dir)
        cmu_files = sorted(cmu_dir.rglob("*.bvh"))
        for cmu_path in cmu_files:
            style_label, mov_label, is_excl = classify_cmu_clip(cmu_path.stem, cmu_descs.get(cmu_path.stem, ""))
            if args.cmu_mode in ("clean", "acrobatic") and is_excl:
                continue
            if args.cmu_mode == "acrobatic" and mov_label not in ("CMU_FLOOR", "CMU_JUMP", "CMU_ACTION"):
                continue
            selected_files.append((cmu_path, style_label, mov_label, "cmu"))
            num_cmu += 1

    print(
        f"[Discovery] Matched {num_100style} 100STYLE + {num_lafan} LAFAN1 ({args.lafan_mode}) "
        f"+ {num_sfu} SFU ({args.sfu_mode}) + {num_cmu} CMU ({args.cmu_mode}) = {len(selected_files)} BVH files across "
        f"{len({s for _, s, _, _ in selected_files})} styles."
    )

    ref_bvh = read_bvh(selected_files[0][0])
    run_fk_and_roundtrip_check(ref_bvh, args.scale_to_m, args.out_pt.parent / "phase1_roundtrip_check.bvh")

    parents = ref_bvh.parents.tolist()
    offsets_m = torch.from_numpy(ref_bvh.offsets * args.scale_to_m)
    skel = resolve_skeleton_groups(ref_bvh.joint_names)
    left_hip_idx, right_hip_idx = int(skel["left_hip"]), int(skel["right_hip"])
    lr_swap = build_lr_swap_indices(ref_bvh.joint_names)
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
    windows_list: List[np.ndarray] = []
    frame_signals_list: List[np.ndarray] = []
    style_ids: List[int] = []
    movement_ids: List[int] = []
    val_mask: List[bool] = []  # Hold out last 10% of each clip (non-overlapping) for validation
    terrain_skipped_windows = 0

    for path, style_name, movement, source_kind in tqdm(selected_files, desc="Preprocessing BVHs"):
        bvh = read_bvh(path)
        if source_kind == "lafan" or is_lafan_skeleton(bvh.joint_names):
            # LAFAN1 is already 30 fps; retarget 22-joint +X-bone rig -> 100STYLE 23-joint T-pose rig.
            root_pos_m, local_rots = retarget_lafan_to_100style(
                bvh, ref_bvh, scale_to_m=args.scale_to_m, trim_tpose=True
            )
            if bvh.frame_time < 0.022:  # Safety check if a 60fps LAFAN variant is ever supplied.
                root_pos_m = root_pos_m[::2]
                local_rots = local_rots[::2]
        elif source_kind == "sfu" or is_sfu_skeleton(bvh.joint_names):
            # SFU is 120 fps; retarget 25-joint T-pose rig -> 100STYLE 23-joint T-pose rig at 30 fps.
            root_pos_m, local_rots = retarget_sfu_to_100style(
                bvh, ref_bvh, scale_to_m=args.scale_to_m, target_fps=30.0
            )
        elif source_kind == "cmu" or is_cmu_skeleton(bvh.joint_names):
            # CMU is 120 fps with Frame-0 T-pose; retarget 31-joint rig -> 100STYLE 23-joint rig at 30 fps.
            root_pos_m, local_rots = retarget_cmu_to_100style(
                bvh, ref_bvh, scale_to_m=args.scale_to_m, target_fps=30.0
            )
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
        contacts = compute_foot_contacts(world_pos_np, foot_indices, fps=30.0, joint_names=ref_bvh.joint_names)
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

        clip_stride = (
            args.rare_stride
            if (source_kind == "sfu" or movement in ("LAFAN_FLOOR", "CMU_FLOOR", "CMU_JUMP"))
            else args.stride
        )
        mirror_this_clip = (not args.no_mirror_rare) and (
            source_kind == "sfu"
            or movement in ("LAFAN_FLOOR", "LAFAN_ACTION", "CMU_FLOOR", "CMU_JUMP", "CMU_ACTION")
        )
        window_starts = list(range(0, len(root_pos_m) - args.window + 1, clip_stride))
        valid_windows: List[Tuple[int, float]] = []  # (win_start, floor_y_shift)
        for win_start in window_starts:
            win_end = win_start + args.window
            y_shift = 0.0
            if source_kind == "lafan" and args.lafan_mode == "locomotion":
                # Legacy locomotion-only filter: flat-ground upright/crouch locomotion.
                win_foot_y = world_pos_np[win_start:win_end, foot_indices, 1].min(axis=-1)
                slice_mins = [float(s.min()) for s in np.array_split(win_foot_y, 4)]
                if (max(slice_mins) - min(slice_mins)) > 0.12:
                    terrain_skipped_windows += 1
                    continue
                win_floor_y = float(np.percentile(win_foot_y, 2.0))
                rel_hip_y = root_pos_m[win_start:win_end, 1] - win_floor_y
                if float(rel_hip_y.min()) < 0.40 or float(rel_hip_y.max()) > 1.35:
                    terrain_skipped_windows += 1
                    continue
                if abs(win_floor_y - 0.015) > 0.02:
                    y_shift = win_floor_y - 0.015
            elif source_kind in ("lafan", "sfu", "cmu"):
                # Terrain-elevation filter only (rejects stairs/boxes/benches; keeps crawls, lying down & jumps).
                if _window_has_elevated_terrain(world_pos_np[win_start:win_end], foot_indices, fps=30.0):
                    terrain_skipped_windows += 1
                    continue
            valid_windows.append((win_start, y_shift))

        if not valid_windows:
            continue
        val_split_idx = max(1, int(len(valid_windows) * 0.9))

        def _append_windows(
            c_root: np.ndarray,
            c_rots: np.ndarray,
            c_wp: np.ndarray,
            c_contacts: np.ndarray,
            c_signals: np.ndarray,
            train_only: bool,
        ) -> None:
            for win_idx, (win_start, y_shift) in enumerate(valid_windows):
                is_val_win = win_idx >= val_split_idx
                if train_only and is_val_win:
                    continue
                win_end = win_start + args.window
                win_root = c_root[win_start:win_end].copy()
                win_wp = c_wp[win_start:win_end]
                win_contacts = c_contacts[win_start:win_end]
                win_signals = c_signals[win_start:win_end]
                if y_shift != 0.0:
                    win_root[:, 1] -= y_shift
                    win_wp = win_wp.copy()
                    win_wp[:, :, 1] -= y_shift
                    win_contacts = compute_foot_contacts(win_wp, foot_indices, fps=30.0, joint_names=ref_bvh.joint_names)
                    win_signals = win_signals.copy()
                    win_signals[:, 3] = win_root[:, 1] / max(rest_leg_length, 0.5)
                    win_la_y = win_wp[:, int(skel["left_ankle"]), 1]
                    win_ra_y = win_wp[:, int(skel["right_ankle"]), 1]
                    win_ank_floor = float(np.percentile(np.concatenate([win_la_y, win_ra_y]), 2.0))
                    win_signals[:, 9] = np.maximum(win_la_y, win_ra_y) - win_ank_floor

                canon_root_pos, canon_local_rots = canonicalize_clip(
                    win_root,
                    c_rots[win_start:win_end],
                    win_wp,
                    left_hip_idx,
                    right_hip_idx,
                )
                rot6d_flat = mat_to_rot6d(torch.from_numpy(canon_local_rots)).numpy().reshape(args.window, -1)
                window_features = np.concatenate([canon_root_pos, rot6d_flat, win_contacts], axis=-1)
                windows_list.append(window_features)
                frame_signals_list.append(win_signals.astype(np.float16))
                style_ids.append(style_to_id[style_name])
                movement_ids.append(movement_to_id[movement])
                val_mask.append(is_val_win)

        _append_windows(root_pos_m, local_rots, world_pos_np, contacts, clip_frame_signals, train_only=False)

        if mirror_this_clip:
            m_root, m_rots = mirror_clip_x(root_pos_m, local_rots, lr_swap)
            with torch.no_grad():
                m_wp_t, m_wr_t = forward_kinematics(
                    torch.from_numpy(m_root), torch.from_numpy(m_rots), parents, offsets_m
                )
            m_wp_np = m_wp_t.numpy()
            m_wr_np = m_wr_t.numpy()
            m_contacts = compute_foot_contacts(m_wp_np, foot_indices, fps=30.0, joint_names=ref_bvh.joint_names)
            m_signals = extract_clip_frame_signals(
                root_pos_m=m_root,
                local_rots=m_rots,
                world_pos_m=m_wp_np,
                world_rots=m_wr_np,
                contacts=m_contacts,
                joint_names=ref_bvh.joint_names,
                foot_indices=foot_indices,
                rest_leg_length=rest_leg_length,
                fps=30.0,
            )
            _append_windows(m_root, m_rots, m_wp_np, m_contacts, m_signals, train_only=True)

    if terrain_skipped_windows > 0:
        print(f"[Terrain Filter] Skipped {terrain_skipped_windows} elevated-terrain (stairs/boxes/benches) windows.")

    motions = torch.from_numpy(np.stack(windows_list, axis=0))  # (M, N, D)
    frame_style_signals = torch.from_numpy(np.stack(frame_signals_list, axis=0))  # (M, N, S) float16
    style_ids_tensor = torch.tensor(style_ids, dtype=torch.long)
    movement_ids_tensor = torch.tensor(movement_ids, dtype=torch.long)
    is_val = torch.tensor(val_mask, dtype=torch.bool)

    # Fit continuous speed-residualized style curves on ~1s locally-smoothed training frames,
    # excluding theatrical 100STYLE gimmicks and non-locomotion floor/action clips from baseline stats
    # (while keeping all of them in training).
    outlier_style_ids = {
        sid for name, sid in style_to_id.items() if name in THEATRICAL_OUTLIER_STYLES
    }
    non_loco_mov_ids = {
        mid
        for mov, mid in movement_to_id.items()
        if mov in ("LAFAN_FLOOR", "LAFAN_ACTION", "SFU_FLOOR", "SFU_ACTION", "CMU_FLOOR", "CMU_JUMP", "CMU_ACTION")
    }
    train_sig_all = frame_style_signals[~is_val]
    train_sids_all = style_ids_tensor[~is_val]
    train_mids_all = movement_ids_tensor[~is_val]
    train_clean_win = torch.tensor(
        [
            (int(sid) not in outlier_style_ids) and (int(mid) not in non_loco_mov_ids)
            for sid, mid in zip(train_sids_all.tolist(), train_mids_all.tolist())
        ],
        dtype=torch.bool,
    )
    fit_raw_chunks: List[torch.Tensor] = []
    fit_val_chunks: List[torch.Tensor] = []
    fit_spd_chunks: List[torch.Tensor] = []
    fit_clean_chunks: List[torch.Tensor] = []
    sample_step = max(1, (len(train_sig_all) * 8) // 60000)
    with torch.no_grad():
        for i in range(0, len(train_sig_all), 512):
            rf_b, vm_b, sp_b = aggregate_per_frame_style_features(train_sig_all[i : i + 512], fps=30.0)
            cl_b = train_clean_win[i : i + 512].unsqueeze(1).expand(rf_b.shape[0], rf_b.shape[1])
            fit_raw_chunks.append(rf_b[:, ::15].reshape(-1, rf_b.shape[-1])[::sample_step])
            fit_val_chunks.append(vm_b[:, ::15].reshape(-1, vm_b.shape[-1])[::sample_step])
            fit_spd_chunks.append(sp_b[:, ::15].reshape(-1)[::sample_step])
            fit_clean_chunks.append(cl_b[:, ::15].reshape(-1)[::sample_step])
    fit_clean_mask = torch.cat(fit_clean_chunks, dim=0)
    print(
        f"[Style Stats Fit] Using {int(fit_clean_mask.sum())}/{len(fit_clean_mask)} non-theatrical train slices "
        f"(excluded {len(outlier_style_ids)} theatrical outlier styles from normalization baselines)."
    )
    style_norm_stats = fit_style_norm_stats(
        torch.cat(fit_raw_chunks, dim=0),
        torch.cat(fit_val_chunks, dim=0),
        torch.cat(fit_spd_chunks, dim=0),
        num_knots=20,
        kernel_sigma_mps=0.22,
        sample_mask=fit_clean_mask,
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

    # Compute per-style median moving speed directly from window_speeds (preferring FW walk clips if present).
    fw_id = movement_to_id.get("FW", -1)
    speeds_np = window_speeds.numpy()
    sids_np, mids_np = style_ids_tensor.numpy(), movement_ids_tensor.numpy()
    style_stats: Dict[str, Dict[str, float]] = {}
    for style_name, sid in sorted(style_to_id.items()):
        moving = (sids_np == sid) & (speeds_np > 0.25)
        fw_moving = moving & (mids_np == fw_id)
        sel = fw_moving if np.any(fw_moving) else moving
        avg_speed = float(np.median(speeds_np[sel])) if np.any(sel) else 1.15
        style_stats[style_name] = {"avg_speed_mps": avg_speed}
        print(f"[Style Stats] {style_name}: speed={avg_speed:.2f} m/s")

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