import argparse
import json
import sys
from pathlib import Path
from typing import Optional
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import forward_kinematics, mat_to_rot6d, read_bvh
from core.motion_style import (
    STYLE_AXIS_NAMES,
    aggregate_per_frame_style_features,
    build_style_tensors_from_controls,
    normalize_style_features,
    resolve_skeleton_groups,
)
from core.sampler import (
    estimate_transition_frames,
    export_tensor_to_bvh,
    load_inbetweener_from_checkpoint,
    sample_inbetween_clip,
)
from scripts.preprocess_100style import canonicalize_window, compute_foot_contacts


def load_canonical_pose_from_bvh(
    bvh_path: Path,
    bvh_frame: int,
    dataset_pkg: dict,
    target_x: float,
    target_z: float,
    device: torch.device,
) -> torch.Tensor:
    """Extracts a single canonical (+Z facing) pose feature vector from any BVH file."""
    bvh = read_bvh(bvh_path)
    scale_to_m = float(dataset_pkg["scale_to_m"])
    fps = float(dataset_pkg.get("fps", 30.0))
    parents = dataset_pkg["parents"]
    offsets_m = dataset_pkg["offsets_m"]
    foot_indices = dataset_pkg["foot_indices"]

    # Downsample 60 -> 30 fps to match preprocessed dataset; default to clip midpoint (avoids intro T-pose).
    root_pos_m = (bvh.root_pos[::2] * scale_to_m).astype(np.float32)
    local_rots = bvh.local_rots[::2].astype(np.float32)
    frame_idx = (len(root_pos_m) // 2) if bvh_frame < 0 else min(bvh_frame, len(root_pos_m) - 1)

    with torch.no_grad():
        world_pos_m, _ = forward_kinematics(
            torch.from_numpy(root_pos_m), torch.from_numpy(local_rots), parents, offsets_m
        )
    world_pos_np = world_pos_m.numpy()
    contacts = compute_foot_contacts(world_pos_np, foot_indices, fps=fps)

    skel = resolve_skeleton_groups(bvh.joint_names)
    canon_root, canon_rots = canonicalize_window(
        root_pos_m[frame_idx : frame_idx + 1],
        local_rots[frame_idx : frame_idx + 1],
        world_pos_np[frame_idx : frame_idx + 1],
        int(skel["left_hip"]),
        int(skel["right_hip"]),
    )
    canon_root[0, 0] = target_x
    canon_root[0, 2] = target_z
    rot6d_flat = mat_to_rot6d(torch.from_numpy(canon_rots)).numpy().reshape(1, -1)
    feat = np.concatenate([canon_root, rot6d_flat, contacts[frame_idx : frame_idx + 1]], axis=-1)[0]
    print(f"[Mid Pose] Loaded {bvh_path.name} @ 30fps frame {frame_idx} | hip_y={canon_root[0, 1]:.2f}m -> ({target_x:.2f}, {target_z:.2f})")
    return torch.from_numpy(feat.astype(np.float32)).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_pt", type=Path, default=Path("data/forward_style_v2.pt"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/forward_style_v2/best.pt"))
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--mode", choices=["eval", "custom"], default="eval")
    parser.add_argument("--val_index", type=int, default=0)
    parser.add_argument("--style", type=str, default="None", help="Style preset name (or 'None' for Auto/unconditional)")
    parser.add_argument("--target_steps", type=int, default=0, help="Explicit target step count override (0 = Auto)")
    for axis_name in STYLE_AXIS_NAMES:
        parser.add_argument(f"--{axis_name}", type=float, default=None, help=f"Override continuous '{axis_name}' axis in [-3, +3]")
    parser.add_argument("--distance_m", type=float, default=3.0, help="Pose B +Z offset in meters (custom mode)")
    parser.add_argument("--frames", type=int, default=0, help="Override transition frame count (0 = auto-estimate in custom mode)")
    parser.add_argument("--cfg", type=float, default=1.75, help="CFG scale when continuous style axes are active")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_foot_ik", action="store_true", help="Disable post-processing 2-bone leg IK foot locking")
    parser.add_argument("--mid_pose_bvh", type=Path, default=None, help="Optional BVH to extract a 3rd middle keyframe (custom mode)")
    parser.add_argument("--mid_bvh_frame", type=int, default=-1, help="30fps frame index inside --mid_pose_bvh (-1 = clip midpoint)")
    parser.add_argument("--mid_frame", type=int, default=-1, help="Target timeline frame for mid keyframe (-1 = halfway)")
    parser.add_argument("--mid_x", type=float, default=0.0, help="X position (meters) for optional mid keyframe")
    parser.add_argument("--mid_z", type=float, default=None, help="Z position (meters) for optional mid keyframe (default: distance_m / 2)")
    parser.add_argument("--mid_weight", type=float, default=1.0, help="Continuous weight in [0, 1] for optional mid keyframe")
    parser.add_argument("--mid_root_only", action="store_true", help="Constrain only root XYZ (not body pose) at the mid frame")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_pkg = torch.load(args.data_pt, weights_only=False)
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    inbetweener = load_inbetweener_from_checkpoint(checkpoint, device)

    num_joints = len(dataset_pkg["parents"])
    mean = checkpoint.get("mean", dataset_pkg["mean"]).to(device)
    std = checkpoint.get("std", dataset_pkg["std"]).to(device)
    val_motions = dataset_pkg["motions"][dataset_pkg["is_val"]]
    val_styles = dataset_pkg["style_ids"][dataset_pkg["is_val"]]
    val_signals = dataset_pkg["frame_style_signals"][dataset_pkg["is_val"]]
    max_frames, feat_dim = val_motions.shape[1], val_motions.shape[2]
    min_frames = int(checkpoint.get("min_frames", 24))
    fps = float(dataset_pkg.get("fps", 30.0))
    id_to_style = {idx: name for name, idx in dataset_pkg["style_to_id"].items()}
    axis_names = checkpoint.get("style_axis_names", dataset_pkg.get("style_axis_names", STYLE_AXIS_NAMES))
    norm_stats = checkpoint.get("style_norm_stats") or dataset_pkg["style_norm_stats"]
    style_presets = checkpoint.get("style_presets") or dataset_pkg.get("style_presets", {})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cli_axis_overrides = {
        name: {"enabled": True, "value": float(getattr(args, name))}
        for name in axis_names
        if getattr(args, name, None) is not None
    }

    if args.mode == "eval":
        num_frames = max(12, min(max_frames, args.frames if args.frames > 0 else max_frames))
        gt_clip = val_motions[args.val_index, :num_frames].to(device)
        keyframe_poses = gt_clip.unsqueeze(0)
        export_tensor_to_bvh(gt_clip, dataset_pkg, args.out_dir / "gt.bvh", apply_ik=False)

        sig = val_signals[args.val_index : args.val_index + 1, :num_frames].to(device)
        raw_f, valid_m, spd = aggregate_per_frame_style_features(sig, frame_pad_mask=None, fps=fps)
        style_vec = normalize_style_features(raw_f, valid_m, spd, norm_stats)
        style_mask = valid_m.float()
        style_summary = f"GT({id_to_style.get(int(val_styles[args.val_index].item()), 'val')})"
        pose_mid = None
    else:
        resolved_style_name: Optional[str] = None
        if args.style.lower() != "none":
            resolved_style_name = next((k for k in style_presets if k.lower() == args.style.lower()), None)
            if resolved_style_name is None:
                raise KeyError(f"Unknown style '{args.style}'. Available: {sorted(style_presets.keys())}")

        pose_a = val_motions[args.val_index, 0].clone().to(device)
        pose_b = val_motions[(args.val_index + 1) % len(val_motions), 0].clone().to(device)
        pose_b[0] = 0.0
        pose_b[2] = args.distance_m

        pose_mid: Optional[torch.Tensor] = None
        if args.mid_pose_bvh is not None:
            mid_z = (args.distance_m * 0.5) if args.mid_z is None else args.mid_z
            pose_mid = load_canonical_pose_from_bvh(
                args.mid_pose_bvh, args.mid_bvh_frame, dataset_pkg, args.mid_x, mid_z, device
            )

        if args.frames > 0:
            num_frames = max(12, min(max_frames, args.frames))
        else:
            num_frames = estimate_transition_frames(
                pose_a, pose_b, resolved_style_name, dataset_pkg,
                min_frames=min_frames, max_frames=max_frames, fps=fps,
                waypoint_poses=[pose_mid] if pose_mid is not None else None,
            )

        keyframe_poses = torch.zeros((1, num_frames, feat_dim), device=device)
        keyframe_poses[0, 0] = pose_a
        keyframe_poses[0, -1] = pose_b

        step_mode = "count" if args.target_steps > 0 else ("size" if args.step_size is not None else "auto")
        controls = None
        if cli_axis_overrides:
            controls = {k: {"enabled": True, "value": v} for k, v in style_presets.get(resolved_style_name or "", {}).items()}
            controls.update(cli_axis_overrides)
        style_vec, style_mask, style_summary = build_style_tensors_from_controls(
            axis_names=axis_names,
            norm_stats=norm_stats,
            presets=style_presets,
            preset_name=resolved_style_name if controls is None else None,
            style_controls=controls,
            step_mode=step_mode,
            step_size_val=float(args.step_size or 0.0),
            target_steps=int(args.target_steps),
            path_dist_m=float(args.distance_m),
            duration_sec=float(num_frames) / fps,
            device=device,
        )
        print(f"[MotionStyle] {style_summary}")

    weight_mask = torch.zeros((1, num_frames, feat_dim), device=device)
    weight_mask[:, 0, :] = 1.0
    weight_mask[:, -1, :] = 1.0
    locked_frame_list = [0, num_frames - 1]
    mid_idx: Optional[int] = None

    if args.mode == "custom" and pose_mid is not None:
        mid_idx = (num_frames // 2) if args.mid_frame < 0 else max(1, min(num_frames - 2, args.mid_frame))
        keyframe_poses[0, mid_idx] = pose_mid
        mid_w = float(np.clip(args.mid_weight, 0.0, 1.0))
        if args.mid_root_only:
            weight_mask[:, mid_idx, :3] = mid_w
        else:
            rot6d_end = 3 + 6 * num_joints
            weight_mask[:, mid_idx, :rot6d_end] = mid_w
            weight_mask[:, mid_idx, rot6d_end:] = 1.0 if mid_w >= 0.999 else 0.0
        if mid_w >= 0.999 and not args.mid_root_only:
            locked_frame_list.append(mid_idx)
        print(f"[Mid Pose] Weight={mid_w:.2f} ({'root XYZ only' if args.mid_root_only else 'full pose'}) at frame {mid_idx} / {num_frames - 1}")

    pred_clip_norm = sample_inbetween_clip(
        inbetweener=inbetweener,
        target_poses_norm=(keyframe_poses - mean) / std,
        weight_mask=weight_mask,
        cfg_scale=args.cfg,
        steps=args.steps,
        seed=args.seed,
        style_vec=style_vec,
        style_mask=style_mask,
    )
    pred_clip = (pred_clip_norm * std + mean)[0]

    pred_path = args.out_dir / f"pred_{args.mode}.bvh"
    export_tensor_to_bvh(
        pred_clip, dataset_pkg, pred_path,
        apply_ik=(not args.no_foot_ik),
        locked_frames=tuple(sorted(locked_frame_list)),
    )

    pose_a_path = args.out_dir / "pose_a.bvh"
    pose_b_path = args.out_dir / "pose_b.bvh"
    export_tensor_to_bvh(keyframe_poses[0, 0:1].repeat(2, 1), dataset_pkg, pose_a_path, apply_ik=False)
    export_tensor_to_bvh(keyframe_poses[0, -1:].repeat(2, 1), dataset_pkg, pose_b_path, apply_ik=False)

    pose_mid_path: Optional[Path] = None
    if mid_idx is not None:
        pose_mid_path = args.out_dir / "pose_mid.bvh"
        export_tensor_to_bvh(keyframe_poses[0, mid_idx : mid_idx + 1].repeat(2, 1), dataset_pkg, pose_mid_path, apply_ik=False)

    meta = {
        "pred_bvh": str(pred_path.resolve()),
        "gt_bvh": str((args.out_dir / "gt.bvh").resolve()) if args.mode == "eval" else None,
        "pose_a_bvh": str(pose_a_path.resolve()),
        "pose_mid_bvh": str(pose_mid_path.resolve()) if pose_mid_path is not None else None,
        "pose_b_bvh": str(pose_b_path.resolve()),
        "pose_a_m": keyframe_poses[0, 0, :3].cpu().tolist(),
        "pose_mid_m": keyframe_poses[0, mid_idx, :3].cpu().tolist() if mid_idx is not None else None,
        "pose_b_m": keyframe_poses[0, -1, :3].cpu().tolist(),
        "frames": num_frames,
        "style": style_summary,
        "foot_ik": not args.no_foot_ik,
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Saved] {pred_path} ({num_frames} frames, CFG={args.cfg}, steps={args.steps}, foot_ik={not args.no_foot_ik})")


if __name__ == "__main__":
    main()
