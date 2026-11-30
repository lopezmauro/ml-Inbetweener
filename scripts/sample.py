import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import forward_kinematics, mat_to_rot6d, read_bvh, rot6d_to_mat, write_bvh
from core.foot_ik import apply_foot_lock_ik
from core.model import KeyframeInbetweener
from scripts.preprocess_100style import canonicalize_window, compute_foot_contacts


def load_inbetweener_from_checkpoint(checkpoint: dict, device: torch.device) -> KeyframeInbetweener:
    """Instantiates and loads a Flat Temporal v2 KeyframeInbetweener from a saved checkpoint."""
    if checkpoint.get("arch") != "flat_temporal_v2":
        raise RuntimeError(
            f"Incompatible checkpoint arch='{checkpoint.get('arch', 'legacy')}'. "
            "Please retrain with scripts/train.py to create a flat_temporal_v2 checkpoint."
        )
    model = KeyframeInbetweener(
        feat_dim=int(checkpoint["feat_dim"]),
        num_styles=int(checkpoint["num_styles"]),
        d_model=int(checkpoint.get("d_model", 384)),
        n_layers=int(checkpoint.get("n_layers", 6)),
        n_heads=int(checkpoint.get("n_heads", 6)),
        mlp_ratio=float(checkpoint.get("mlp_ratio", 4.0)),
        max_time_dist=int(checkpoint.get("max_time_dist", 16)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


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

    left_hips = [
        i for i, n in enumerate(bvh.joint_names) if "left" in n.lower() and ("hip" in n.lower() or "upleg" in n.lower())
    ]
    right_hips = [
        i for i, n in enumerate(bvh.joint_names) if "right" in n.lower() and ("hip" in n.lower() or "upleg" in n.lower())
    ]
    canon_root, canon_rots = canonicalize_window(
        root_pos_m[frame_idx : frame_idx + 1],
        local_rots[frame_idx : frame_idx + 1],
        world_pos_np[frame_idx : frame_idx + 1],
        left_hips[0] if left_hips else None,
        right_hips[0] if right_hips else None,
    )
    canon_root[0, 0] = target_x
    canon_root[0, 2] = target_z
    rot6d_flat = mat_to_rot6d(torch.from_numpy(canon_rots)).numpy().reshape(1, -1)
    feat = np.concatenate([canon_root, rot6d_flat, contacts[frame_idx : frame_idx + 1]], axis=-1)[0]
    print(f"[Mid Pose] Loaded {bvh_path.name} @ 30fps frame {frame_idx} | hip_y={canon_root[0, 1]:.2f}m -> placed at ({target_x:.2f}, {target_z:.2f})")
    return torch.from_numpy(feat.astype(np.float32)).to(device)


def estimate_transition_frames(
    pose_a: torch.Tensor,
    pose_b: torch.Tensor,
    style_name: Optional[str],
    dataset_pkg: dict,
    min_frames: int = 24,
    max_frames: Optional[int] = 120,
    fps: float = 30.0,
    duration_buffer: float = 1.00,
    waypoint_poses: Optional[Sequence[torch.Tensor]] = None,
) -> int:
    """Estimates natural frame count from total XZ path length (including waypoints) and style stride."""
    path_points = [pose_a] + list(waypoint_poses or []) + [pose_b]
    dist_m = 0.0
    for prev_pose, next_pose in zip(path_points[:-1], path_points[1:]):
        dx = float(next_pose[0].item() - prev_pose[0].item())
        dz = float(next_pose[2].item() - prev_pose[2].item())
        dist_m += math.hypot(dx, dz)

    style_stats = dataset_pkg.get("style_stats", {})
    if style_name and style_name in style_stats:
        stats = style_stats[style_name]
    elif style_stats:
        all_stats = list(style_stats.values())
        stats = {
            "avg_stride_length_m": sum(s["avg_stride_length_m"] for s in all_stats) / len(all_stats),
            "avg_stride_frames": sum(s["avg_stride_frames"] for s in all_stats) / len(all_stats),
            "avg_speed_mps": sum(s["avg_speed_mps"] for s in all_stats) / len(all_stats),
        }
    else:
        stats = {"avg_stride_length_m": 1.30, "avg_stride_frames": 31.0, "avg_speed_mps": 1.25}

    avg_stride_m = max(float(stats["avg_stride_length_m"]), 0.25)
    avg_stride_frames = max(float(stats["avg_stride_frames"]), 10.0)
    avg_speed_mps = max(float(stats["avg_speed_mps"]), 0.20)

    est_strides = dist_m / avg_stride_m
    raw_frames = int(round(est_strides * avg_stride_frames * duration_buffer))
    chosen_frames = max(min_frames, raw_frames) if max_frames is None else max(min_frames, min(max_frames, raw_frames))
    print(
        f"[Duration Est] Style='{style_name or 'Uncond'}' | path_dist={dist_m:.2f}m | "
        f"avg_stride={avg_stride_m:.2f}m ({avg_stride_frames:.1f} f/stride, {avg_speed_mps:.2f} m/s) "
        f"-> {est_strides:.2f} strides (+{int((duration_buffer - 1.0) * 100)}%) -> {chosen_frames} frames ({chosen_frames / fps:.2f}s)"
    )
    return chosen_frames


@torch.no_grad()
def sample_inbetween_clip(
    inbetweener: KeyframeInbetweener,
    target_poses_norm: torch.Tensor,    # (1, N, D)
    weight_mask: torch.Tensor,          # (1, N, D) continuous weights in [0, 1]
    style_id: int,
    cfg_scale: float = 1.75,
    steps: int = 20,
    seed: int = 42,
) -> torch.Tensor:
    """Integrates the Flow Matching ODE with native continuous per-channel weights (no SDEdit hacks)."""
    device = target_poses_norm.device
    rng = torch.Generator(device=device).manual_seed(seed)

    # Pin only hard-locked channels (w == 1); let soft-guided (0 < w < 1) and free channels flow from noise.
    hard_mask = (weight_mask >= 0.999).float()
    noise = torch.randn(target_poses_norm.shape, generator=rng, device=device)
    current_clip = hard_mask * target_poses_norm + (1.0 - hard_mask) * noise

    styled_id = torch.tensor([style_id], dtype=torch.long, device=device)
    uncond_style_id = torch.tensor([inbetweener.null_style_id], dtype=torch.long, device=device)
    use_cfg = (
        inbetweener.num_styles > 1
        and abs(cfg_scale - 1.0) > 1e-4
        and style_id != inbetweener.null_style_id
    )
    step_size = 1.0 / steps

    for step_idx in range(steps):
        progress_scalar = step_idx * step_size
        progress_tensor = torch.tensor([progress_scalar], dtype=torch.float32, device=device)

        if use_cfg:
            batched_clip = torch.cat([current_clip, current_clip], dim=0)
            batched_targets = torch.cat([target_poses_norm, target_poses_norm], dim=0)
            batched_weights = torch.cat([weight_mask, weight_mask], dim=0)
            batched_progress = torch.cat([progress_tensor, progress_tensor], dim=0)
            batched_style = torch.cat([styled_id, uncond_style_id], dim=0)

            batched_pred = inbetweener(
                noisy_clip=batched_clip,
                target_poses=batched_targets,
                weight_mask=batched_weights,
                denoise_progress=batched_progress,
                style_id=batched_style,
            )
            pred_styled, pred_unstyled = batched_pred[0:1], batched_pred[1:2]
            pred_clean = pred_unstyled + cfg_scale * (pred_styled - pred_unstyled)
        else:
            pred_clean = inbetweener(
                noisy_clip=current_clip,
                target_poses=target_poses_norm,
                weight_mask=weight_mask,
                denoise_progress=progress_tensor,
                style_id=styled_id,
            )

        # Hard-clamp only w == 1 channels so soft weights blend naturally across neighboring frames.
        pred_clean = hard_mask * target_poses_norm + (1.0 - hard_mask) * pred_clean
        flow_velocity = (pred_clean - current_clip) / max(1.0 - progress_scalar, 1e-5)
        current_clip = current_clip + step_size * flow_velocity
        current_clip = hard_mask * target_poses_norm + (1.0 - hard_mask) * current_clip

    return current_clip


def export_tensor_to_bvh(
    motion_features: torch.Tensor,
    dataset_pkg: dict,
    out_path: Path,
    apply_ik: bool = False,
    locked_frames: tuple = (0, -1),
) -> None:
    """Converts un-normalized (N, D) tensor back to BVH, optionally applying 2-bone foot-lock IK."""
    num_joints = len(dataset_pkg["parents"])
    fps = float(dataset_pkg.get("fps", 30.0))
    root_pos_m = motion_features[:, :3].cpu().numpy()
    rot6d = motion_features[:, 3 : 3 + 6 * num_joints].reshape(-1, num_joints, 6)
    local_rots = rot6d_to_mat(rot6d).cpu().numpy()

    if apply_ik and motion_features.shape[0] >= 4:
        pred_contacts = motion_features[:, 3 + 6 * num_joints :].clamp(0.0, 1.0).cpu().numpy()
        local_rots = apply_foot_lock_ik(
            root_pos_m=root_pos_m,
            local_rots=local_rots,
            pred_contacts=pred_contacts,
            joint_names=dataset_pkg["joint_names"],
            parents=dataset_pkg["parents"],
            offsets_m=dataset_pkg["offsets_m"].cpu().numpy(),
            foot_indices=dataset_pkg["foot_indices"],
            locked_frames=locked_frames,
            blend_frames=4,
            fps=fps,
        )

    root_pos_raw = root_pos_m / dataset_pkg["scale_to_m"]
    write_bvh(
        out_path,
        dataset_pkg["header_text"],
        dataset_pkg["channels"],
        dataset_pkg["rot_orders"],
        root_pos_raw,
        local_rots,
        frame_time=1.0 / fps,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_pt", type=Path, default=Path("data/multistyle_poc.pt"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/multistyle_poc/best.pt"))
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--mode", choices=["eval", "custom"], default="eval")
    parser.add_argument("--val_index", type=int, default=0)
    parser.add_argument("--style", type=str, default="Neutral", help="Style name (or 'None' for unconditional)")
    parser.add_argument("--distance_m", type=float, default=3.0, help="Pose B +Z offset in meters (custom mode)")
    parser.add_argument("--frames", type=int, default=0, help="Override transition frame count (0 = auto-estimate in custom mode)")
    parser.add_argument("--cfg", type=float, default=1.75, help="CFG scale (auto-disabled for single-style models)")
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
    max_frames, feat_dim = val_motions.shape[1], val_motions.shape[2]
    min_frames = int(checkpoint.get("min_frames", 24))
    fps = float(dataset_pkg.get("fps", 30.0))
    id_to_style = {idx: name for name, idx in dataset_pkg["style_to_id"].items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "eval":
        num_frames = args.frames if args.frames > 0 else max_frames
        num_frames = max(12, min(max_frames, num_frames))
        gt_clip = val_motions[args.val_index, :num_frames].to(device)
        style_id = int(val_styles[args.val_index].item())
        keyframe_poses = gt_clip.unsqueeze(0)
        export_tensor_to_bvh(gt_clip, dataset_pkg, args.out_dir / "gt.bvh", apply_ik=False)
    else:
        if args.style.lower() == "none":
            style_id = inbetweener.null_style_id
            resolved_style_name = None
        elif args.style in dataset_pkg["style_to_id"]:
            style_id = dataset_pkg["style_to_id"][args.style]
            resolved_style_name = args.style
        elif len(dataset_pkg["style_to_id"]) == 1:
            resolved_style_name, style_id = next(iter(dataset_pkg["style_to_id"].items()))
            print(f"[Style] Requested '{args.style}' not in single-style dataset -> using '{resolved_style_name}'.")
        else:
            raise KeyError(f"Unknown style '{args.style}'. Available: {list(dataset_pkg['style_to_id'].keys())}")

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
                pose_a,
                pose_b,
                resolved_style_name,
                dataset_pkg,
                min_frames=min_frames,
                max_frames=max_frames,
                fps=fps,
                waypoint_poses=[pose_mid] if pose_mid is not None else None,
            )

        keyframe_poses = torch.zeros((1, num_frames, feat_dim), device=device)
        keyframe_poses[0, 0] = pose_a
        keyframe_poses[0, -1] = pose_b

    weight_mask = torch.zeros((1, num_frames, feat_dim), device=device)
    weight_mask[:, 0, :] = 1.0
    weight_mask[:, -1, :] = 1.0
    locked_frame_list = [0, num_frames - 1]
    mid_idx: Optional[int] = None

    if args.mode == "custom" and args.mid_pose_bvh is not None and pose_mid is not None:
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

    target_poses_norm = (keyframe_poses - mean) / std
    pred_clip_norm = sample_inbetween_clip(
        inbetweener=inbetweener,
        target_poses_norm=target_poses_norm,
        weight_mask=weight_mask,
        style_id=style_id,
        cfg_scale=args.cfg,
        steps=args.steps,
        seed=args.seed,
    )
    pred_clip = (pred_clip_norm * std + mean)[0]

    pred_path = args.out_dir / f"pred_{args.mode}.bvh"
    export_tensor_to_bvh(
        pred_clip,
        dataset_pkg,
        pred_path,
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
        export_tensor_to_bvh(
            keyframe_poses[0, mid_idx : mid_idx + 1].repeat(2, 1), dataset_pkg, pose_mid_path, apply_ik=False
        )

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
        "style": id_to_style.get(style_id, "None"),
        "foot_ik": not args.no_foot_ik,
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Saved] {pred_path} ({num_frames} frames, CFG={args.cfg}, steps={args.steps}, foot_ik={not args.no_foot_ik})")


if __name__ == "__main__":
    main()
