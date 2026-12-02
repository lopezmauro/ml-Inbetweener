import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import EFFECTOR_NAMES, forward_kinematics, resolve_effector_indices, rot6d_to_mat
from core.model import KeyframeInbetweener
from core.motion_style import (
    STYLE_AXIS_NAMES,
    aggregate_per_frame_style_features,
    norm_stats_to_device,
    normalize_style_features,
    sample_per_frame_style_mask,
)
from training.losses import compute_losses, unpack_features
from training.synthetic_data import (
    augment_clips_with_smooth_pose_edits,
    build_body_group_masks,
    build_flow_matching_inputs,
    build_root_only_validation_masks,
    build_validation_effector_handles,
    build_validation_masks,
    compute_aug_curriculum,
    sample_effector_handles,
    sample_training_masks_and_weights,
)


def _build_movement_sample_weights(
    movement_ids: Optional[torch.Tensor],
    movement_to_id: Optional[dict],
    power: float = 0.75,
    max_upsample: float = 2.5,
) -> Optional[torch.Tensor]:
    """Computes capped inverse-frequency sampling weights so runs/idles balance cleanly without overfitting."""
    if movement_ids is None or len(movement_ids) == 0:
        return None
    unique_m, counts = torch.unique(movement_ids, return_counts=True)
    if len(unique_m) <= 1:
        return None
    max_cnt = float(counts.max().item())
    weight_per_mov = torch.zeros(int(unique_m.max().item()) + 1, dtype=torch.float64)
    for m_id, cnt in zip(unique_m.tolist(), counts.tolist()):
        raw_mult = (max_cnt / max(cnt, 1)) ** power
        weight_per_mov[m_id] = min(raw_mult, max_upsample)
    weights = weight_per_mov[movement_ids.cpu()]
    weights = weights / weights.sum()
    if movement_to_id:
        id_to_mov = {v: k for k, v in movement_to_id.items()}
        eff_shares = []
        for m_id in unique_m.tolist():
            share = float(weights[movement_ids.cpu() == m_id].sum().item()) * 100.0
            eff_shares.append(f"{id_to_mov.get(m_id, str(m_id))}={share:.1f}%")
        print(f"[Movement Balance] Effective epoch mix (power={power:.2f}): {', '.join(eff_shares)}")
    return weights.float()


def load_training_dataset(data_pt: Path, device: torch.device, balance_movements: bool = True) -> dict:
    """Loads preprocessed continuous-style .pt, applies safe 0.05 std floor, splits train/val, and preloads if small."""
    pkg = torch.load(data_pt, weights_only=False)
    motions, is_val = pkg["motions"], pkg["is_val"]
    num_joints = len(pkg["parents"])

    # Floor only ultra-rigid spine/collar stds (0.05) so legs & shoulders keep full variance.
    mean_cpu = pkg["mean"].clone()
    std_cpu = pkg["std"].clone()
    std_cpu[:3] = std_cpu[:3].clamp(min=0.05)
    std_cpu[3 : 3 + 6 * num_joints] = std_cpu[3 : 3 + 6 * num_joints].clamp(min=0.05)

    train_motions_raw = motions[~is_val]
    val_motions_norm = (motions[is_val] - mean_cpu) / std_cpu
    train_frame_signals = pkg["frame_style_signals"][~is_val]
    val_frame_signals = pkg["frame_style_signals"][is_val]
    style_norm_stats_cpu = pkg["style_norm_stats"]
    style_norm_stats = norm_stats_to_device(style_norm_stats_cpu, device)
    style_axis_names = list(pkg.get("style_axis_names", STYLE_AXIS_NAMES))

    train_mov_ids = pkg["movement_ids"][~is_val] if "movement_ids" in pkg else None
    train_sample_weights = (
        _build_movement_sample_weights(train_mov_ids, pkg.get("movement_to_id", None))
        if balance_movements
        else None
    )

    # Preload onto GPU whenever dataset fits comfortably (< 25% of total VRAM, min 1 GB cap).
    vram_budget = (
        max(1024 ** 3, int(0.25 * torch.cuda.get_device_properties(0).total_memory))
        if device.type == "cuda"
        else 0
    )
    dataset_bytes = motions.numel() * 4 + (train_frame_signals.numel() + val_frame_signals.numel()) * 2
    if device.type == "cuda" and dataset_bytes < vram_budget:
        train_motions_raw = train_motions_raw.to(device)
        val_motions_norm = val_motions_norm.to(device)
        train_frame_signals = train_frame_signals.to(device)
        val_frame_signals = val_frame_signals.to(device)
        if train_sample_weights is not None:
            train_sample_weights = train_sample_weights.to(device)
        print(f"[FastPath] Preloaded {len(train_motions_raw)} train / {len(val_motions_norm)} val clips on GPU ({dataset_bytes / (1024**2):.0f} MB).")
    else:
        print(f"[Dataset] Streaming {len(train_motions_raw)} train / {len(val_motions_norm)} val clips from CPU RAM.")

    effector_indices = resolve_effector_indices(pkg["joint_names"])

    return {
        "train_motions_raw": train_motions_raw,
        "train_frame_signals": train_frame_signals,
        "train_sample_weights": train_sample_weights,
        "val_motions_norm": val_motions_norm,
        "val_frame_signals": val_frame_signals,
        "style_dim": len(style_axis_names),
        "style_axis_names": style_axis_names,
        "style_norm_stats": style_norm_stats,
        "style_norm_stats_cpu": style_norm_stats_cpu,
        "style_presets": pkg.get("style_presets", {}),
        "mean_cpu": mean_cpu,
        "std_cpu": std_cpu,
        "mean": mean_cpu.to(device),
        "std": std_cpu.to(device),
        "parents": pkg["parents"],
        "joint_names": pkg["joint_names"],
        "offsets_m": pkg["offsets_m"].to(device),
        "foot_indices": pkg["foot_indices"],
        "effector_names": list(EFFECTOR_NAMES),
        "effector_indices": effector_indices,
        "fps": float(pkg.get("fps", 30.0)),
        "max_frames": motions.shape[1],
        "feat_dim": motions.shape[-1],
    }


def train_one_epoch(
    inbetweener: KeyframeInbetweener,
    optimizer: torch.optim.Optimizer,
    data: dict,
    body_groups: tuple,
    args: argparse.Namespace,
    epoch: int,
    effective_cfg_drop: float,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    """Runs one epoch of synthetic mask/pose augmentation + Flow Matching optimization."""
    inbetweener.train()
    group_masks, upper_indices, upper_max_rad, shoulder_indices = body_groups
    train_raw = data["train_motions_raw"]
    train_signals = data["train_frame_signals"]
    num_train = len(train_raw)
    num_joints = len(data["parents"])
    eff_batch_size = min(args.batch_size, num_train)
    steps_per_epoch = max(num_train // eff_batch_size, 1)

    cur_aug_prob, cur_angle_scale = compute_aug_curriculum(epoch, args.epochs, args.aug_prob)
    if data["train_sample_weights"] is not None:
        perm = torch.multinomial(data["train_sample_weights"], num_samples=num_train, replacement=True)
    else:
        perm = torch.randperm(num_train, device=train_raw.device)

    arm_axis_idx = data["style_axis_names"].index("arm_energy") if "arm_energy" in data["style_axis_names"] else -1
    lean_axis_idx = data["style_axis_names"].index("torso_lean") if "torso_lean" in data["style_axis_names"] else -1
    clip_z = float(data["style_norm_stats"].get("clip_z", 3.0))
    epoch_loss = 0.0

    for batch_idx in tqdm(range(steps_per_epoch), desc=f"Epoch {epoch}/{args.epochs}", leave=False):
        batch_ids = perm[batch_idx * eff_batch_size : (batch_idx + 1) * eff_batch_size]
        clean_raw_orig = train_raw[batch_ids].to(device, non_blocking=True)
        batch_size = clean_raw_orig.shape[0]

        weight_mask, frame_pad_mask, clip_lengths, anchor_frames = sample_training_masks_and_weights(
            batch_size,
            data["max_frames"],
            num_joints,
            data["feat_dim"],
            group_masks,
            args.min_frames,
            device,
            root_only_boundary_prob=args.root_only_prob,
            path_xz_prob=args.path_xz_prob,
        )
        clean_raw = augment_clips_with_smooth_pose_edits(
            clean_raw_orig, weight_mask, num_joints, anchor_frames,
            upper_indices, upper_max_rad, shoulder_indices, cur_aug_prob, cur_angle_scale,
        )
        clean_clip = (clean_raw - data["mean"]) / data["std"]

        # Compute post-augmentation GT FK once per batch so 3D handles & losses share exact world positions.
        with torch.no_grad():
            gt_root_m, gt_rot6d_m, _ = unpack_features(clean_raw.float(), num_joints)
            gt_world_pos, _ = forward_kinematics(gt_root_m, rot6d_to_mat(gt_rot6d_m), data["parents"], data["offsets_m"])

        if inbetweener.num_effectors > 0:
            effector_targets, effector_weights = sample_effector_handles(
                gt_world_pos=gt_world_pos,
                effector_indices=data["effector_indices"],
                clip_lengths=clip_lengths,
                frame_pad_mask=frame_pad_mask,
                handle_prob=args.handle_prob,
                soft_handle_noise_m=args.soft_handle_noise,
            )
        else:
            effector_targets, effector_weights = None, None

        denoise_progress, noisy_clip, target_poses = build_flow_matching_inputs(
            clean_clip, weight_mask, frame_pad_mask, args.soft_noise_scale
        )

        optimizer.zero_grad(set_to_none=True)
        batch_signals = train_signals[batch_ids].to(device, non_blocking=True)
        # ~1s locally-smoothed per-frame style curves (B, N, K) so transitions (walk->crouch->sprint) stay crisp.
        raw_feats, valid_mask, local_speed = aggregate_per_frame_style_features(
            batch_signals, frame_pad_mask=frame_pad_mask, fps=data["fps"]
        )
        style_vec = normalize_style_features(raw_feats, valid_mask, local_speed, data["style_norm_stats"])

        # Mask upper-body style axes whenever synthetic pose augmentation edited upper-body joints.
        if cur_aug_prob > 0.0 and (arm_axis_idx >= 0 or lean_axis_idx >= 0):
            was_aug = (clean_raw - clean_raw_orig).abs().amax(dim=(1, 2)) > 1e-5
            if was_aug.any():
                valid_mask = valid_mask.clone()
                if arm_axis_idx >= 0:
                    valid_mask[was_aug, :, arm_axis_idx] = False
                if lean_axis_idx >= 0:
                    valid_mask[was_aug, :, lean_axis_idx] = False

        style_mask = sample_per_frame_style_mask(
            valid_mask, cfg_drop_prob=effective_cfg_drop, sparse_prob=0.25, subset_prob=0.30
        )
        if args.style_jitter > 0.0:
            jitter = torch.randn((batch_size, 1, style_vec.shape[-1]), device=device) * args.style_jitter
            style_vec = (style_vec + jitter).clamp(-clip_z, clip_z)
        style_vec = style_vec * style_mask

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred_clean_clip = inbetweener(
                noisy_clip=noisy_clip,
                target_poses=target_poses,
                weight_mask=weight_mask,
                denoise_progress=denoise_progress,
                frame_pad_mask=frame_pad_mask,
                style_vec=style_vec,
                style_mask=style_mask,
                effector_targets=effector_targets,
                effector_weights=effector_weights,
            )

        loss, _ = compute_losses(
            pred_clean_clip, clean_clip, weight_mask, denoise_progress, frame_pad_mask,
            data["mean"], data["std"], data["parents"], data["offsets_m"], data["foot_indices"], data["fps"],
            effector_weights=effector_weights,
            effector_indices=data["effector_indices"] if inbetweener.num_effectors > 0 else None,
            gt_world_pos=gt_world_pos,
        )
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(inbetweener.parameters(), 1.0)):
            optimizer.step()
        epoch_loss += loss.item()

    return epoch_loss / steps_per_epoch, cur_aug_prob


@torch.no_grad()
def evaluate_validation(
    inbetweener: KeyframeInbetweener,
    data: dict,
    upper_rot_cols: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluates deterministic t=0.5 validation loss (conditioned + unconditional Auto mode)."""
    inbetweener.eval()
    val_totals = {
        "total": 0.0, "uncond": 0.0, "root_cond": 0.0, "root_uncond": 0.0,
        "hdl_loss": 0.0, "hdl_cm": 0.0,
        "rec": 0.0, "fk": 0.0, "vel": 0.0, "acc": 0.0, "rvel": 0.0, "foot": 0.0, "contact": 0.0, "snap": 0.0,
    }
    val_batches = 0
    val_rng = torch.Generator(device=device).manual_seed(1234)
    val_motions = data["val_motions_norm"]
    val_signals = data["val_frame_signals"]
    num_joints = len(data["parents"])

    for start_i in range(0, len(val_motions), args.batch_size):
        clean_clip = val_motions[start_i : start_i + args.batch_size].to(device, non_blocking=True)
        batch_size = clean_clip.shape[0]

        weight_mask, frame_pad_mask = build_validation_masks(
            batch_size, data["max_frames"], data["feat_dim"], args.min_frames, upper_rot_cols, device
        )
        hard_mask = (weight_mask >= 0.999).float()
        denoise_progress = torch.full((batch_size,), 0.5, device=device)
        val_noise = torch.randn(clean_clip.shape, generator=val_rng, device=device)
        noisy_clip = (hard_mask * clean_clip + (1.0 - hard_mask) * (0.5 * val_noise + 0.5 * clean_clip)).masked_fill(
            frame_pad_mask.unsqueeze(-1), 0.0
        )

        batch_signals = val_signals[start_i : start_i + args.batch_size].to(device, non_blocking=True)
        raw_feats, valid_mask, local_speed = aggregate_per_frame_style_features(
            batch_signals, frame_pad_mask=frame_pad_mask, fps=data["fps"]
        )
        style_vec = normalize_style_features(raw_feats, valid_mask, local_speed, data["style_norm_stats"])
        style_mask = valid_mask.float()
        zeros = torch.zeros_like(style_vec)

        gt_unnorm = clean_clip.float() * data["std"] + data["mean"]
        gt_root_v, gt_rot6d_v, _ = unpack_features(gt_unnorm, num_joints)
        gt_world_pos, _ = forward_kinematics(gt_root_v, rot6d_to_mat(gt_rot6d_v), data["parents"], data["offsets_m"])

        pred_clean_clip = inbetweener(
            noisy_clip=noisy_clip, target_poses=clean_clip, weight_mask=weight_mask,
            denoise_progress=denoise_progress, frame_pad_mask=frame_pad_mask,
            style_vec=style_vec, style_mask=style_mask,
        )
        pred_uncond = inbetweener(
            noisy_clip=noisy_clip, target_poses=clean_clip, weight_mask=weight_mask,
            denoise_progress=denoise_progress, frame_pad_mask=frame_pad_mask,
            style_vec=zeros, style_mask=zeros,
        )
        uncond_loss, _ = compute_losses(
            pred_uncond, clean_clip, weight_mask, denoise_progress, frame_pad_mask,
            data["mean"], data["std"], data["parents"], data["offsets_m"], data["foot_indices"], data["fps"],
            gt_world_pos=gt_world_pos,
        )
        val_totals["uncond"] += uncond_loss.item()

        # Sparse 3D end-effector handle benchmark (measures exact 3D tracking error in cm at t=0.5).
        if inbetweener.num_effectors > 0:
            eff_tgt, eff_w = build_validation_effector_handles(gt_world_pos, data["effector_indices"], frame_pad_mask)
            pred_hdl = inbetweener(
                noisy_clip=noisy_clip, target_poses=clean_clip, weight_mask=weight_mask,
                denoise_progress=denoise_progress, frame_pad_mask=frame_pad_mask,
                style_vec=style_vec, style_mask=style_mask,
                effector_targets=eff_tgt, effector_weights=eff_w,
            )
            _, hdl_parts = compute_losses(
                pred_hdl, clean_clip, weight_mask, denoise_progress, frame_pad_mask,
                data["mean"], data["std"], data["parents"], data["offsets_m"], data["foot_indices"], data["fps"],
                effector_weights=eff_w, effector_indices=data["effector_indices"], gt_world_pos=gt_world_pos,
            )
            val_totals["hdl_loss"] += hdl_parts["handle"]
            pred_hdl_unnorm = (hard_mask * clean_clip.float() + (1.0 - hard_mask) * pred_hdl.float()) * data["std"] + data["mean"]
            p_root_h, p_rot6d_h, _ = unpack_features(pred_hdl_unnorm, num_joints)
            p_world_h, _ = forward_kinematics(p_root_h, rot6d_to_mat(p_rot6d_h), data["parents"], data["offsets_m"])
            eff_err_m = torch.linalg.norm(
                p_world_h[:, :, data["effector_indices"], :] - gt_world_pos[:, :, data["effector_indices"], :], dim=-1
            )
            eff_active = eff_w * (~frame_pad_mask).float().unsqueeze(-1)
            mean_err_cm = float(((eff_err_m * eff_active).sum() / eff_active.sum().clamp(min=1.0)).item()) * 100.0
            val_totals["hdl_cm"] += mean_err_cm

        # Root-only boundary check at high noise (t=0.05) to measure true noise-to-motion style control.
        ro_wm, ro_pad = build_root_only_validation_masks(
            batch_size, data["max_frames"], data["feat_dim"], args.min_frames, device
        )
        ro_hard = (ro_wm >= 0.999).float()
        ro_t = torch.full((batch_size,), 0.05, device=device)
        ro_noisy = (ro_hard * clean_clip + (1.0 - ro_hard) * (0.95 * val_noise + 0.05 * clean_clip)).masked_fill(
            ro_pad.unsqueeze(-1), 0.0
        )
        ro_pred_c = inbetweener(
            noisy_clip=ro_noisy, target_poses=clean_clip, weight_mask=ro_wm,
            denoise_progress=ro_t, frame_pad_mask=ro_pad, style_vec=style_vec, style_mask=style_mask,
        )
        ro_pred_u = inbetweener(
            noisy_clip=ro_noisy, target_poses=clean_clip, weight_mask=ro_wm,
            denoise_progress=ro_t, frame_pad_mask=ro_pad, style_vec=zeros, style_mask=zeros,
        )
        ro_lc, _ = compute_losses(
            ro_pred_c, clean_clip, ro_wm, ro_t, ro_pad,
            data["mean"], data["std"], data["parents"], data["offsets_m"], data["foot_indices"], data["fps"],
            gt_world_pos=gt_world_pos,
        )
        ro_lu, _ = compute_losses(
            ro_pred_u, clean_clip, ro_wm, ro_t, ro_pad,
            data["mean"], data["std"], data["parents"], data["offsets_m"], data["foot_indices"], data["fps"],
            gt_world_pos=gt_world_pos,
        )
        val_totals["root_cond"] += ro_lc.item()
        val_totals["root_uncond"] += ro_lu.item()

        loss, parts = compute_losses(
            pred_clean_clip, clean_clip, weight_mask, denoise_progress, frame_pad_mask,
            data["mean"], data["std"], data["parents"], data["offsets_m"], data["foot_indices"], data["fps"],
            gt_world_pos=gt_world_pos,
        )
        val_totals["total"] += loss.item()
        for key, val in parts.items():
            if key in val_totals:
                val_totals[key] += val
        val_batches += 1

    for key in val_totals:
        val_totals[key] /= max(val_batches, 1)
    return val_totals


def save_checkpoint(
    inbetweener: KeyframeInbetweener,
    data: dict,
    args: argparse.Namespace,
    epoch: int,
    is_best: bool,
) -> None:
    """Saves latest.pt (and best.pt on new validation minimum) with normalization stats embedded."""
    has_handles = inbetweener.num_effectors > 0
    checkpoint = {
        "arch": "flat_temporal_v4_handles" if has_handles else "flat_temporal_v3_fourier",
        "model": inbetweener.state_dict(),
        "mean": data["mean_cpu"],
        "std": data["std_cpu"],
        "epoch": epoch,
        "feat_dim": data["feat_dim"],
        "style_dim": data["style_dim"],
        "style_axis_names": data["style_axis_names"],
        "style_norm_stats": data["style_norm_stats_cpu"],
        "style_presets": data["style_presets"],
        "num_effectors": inbetweener.num_effectors,
        "effector_names": data["effector_names"] if has_handles else [],
        "effector_indices": data["effector_indices"] if has_handles else [],
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "mlp_ratio": args.mlp_ratio,
        "max_time_dist": 16,
        "min_frames": args.min_frames,
        "max_frames": data["max_frames"],
    }
    torch.save(checkpoint, args.out_dir / "latest.pt")
    if is_best:
        torch.save(checkpoint, args.out_dir / "best.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_pt", type=Path, default=Path("data/forward_style_v2.pt"))
    parser.add_argument("--out_dir", type=Path, default=Path("checkpoints/forward_style_v2"))
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--mlp_ratio", type=float, default=4.0)
    parser.add_argument("--cfg_drop", type=float, default=0.15)
    parser.add_argument("--style_jitter", type=float, default=0.05, help="Mild Gaussian jitter on active continuous style coords")
    parser.add_argument("--root_only_prob", type=float, default=0.25, help="Fraction of clips with Root-XYZ-only boundaries to prevent style leakage")
    parser.add_argument("--path_xz_prob", type=float, default=0.15, help="Fraction of clips with strided/soft Floor Path-XZ conditioning (Root Y free)")
    parser.add_argument("--handle_prob", type=float, default=0.50, help="Fraction of clips with sparse 3D end-effector handles")
    parser.add_argument("--soft_handle_noise", type=float, default=0.12, help="3D guide jitter (m) as soft handle weight w -> 0")
    parser.add_argument("--no_handles", action="store_true", help="Disable sparse 3D effector handle encoder (pure v3 architecture)")
    parser.add_argument("--no_balance_movements", action="store_true", help="Disable inverse-frequency movement balancing")
    parser.add_argument("--aug_prob", type=float, default=0.35, help="Target probability of scheduled keyframe-gated pose edits")
    parser.add_argument("--soft_noise_scale", type=float, default=1.5, help="Normalized guide noise scale as soft weight w -> 0")
    parser.add_argument("--min_frames", type=int, default=30, help="Minimum active clip length for variable-length training")
    parser.add_argument("--val_every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU"

    data = load_training_dataset(args.data_pt, device, balance_movements=(not args.no_balance_movements))
    num_effectors = 0 if args.no_handles else len(data["effector_indices"])
    arch_name = "flat_temporal_v4_handles" if num_effectors > 0 else "flat_temporal_v3_fourier"
    print(f"[Device] {gpu_name} | arch={arch_name} | amp={'bfloat16' if use_amp else 'off'}")

    body_groups = build_body_group_masks(data["joint_names"], device)
    group_masks = body_groups[0]
    upper_group = group_masks[1] | group_masks[2] | group_masks[3]
    upper_rot_cols = torch.cat(
        [torch.arange(3 + 6 * j, 3 + 6 * (j + 1), device=device) for j in upper_group.nonzero(as_tuple=True)[0].tolist()]
    )

    inbetweener = KeyframeInbetweener(
        feat_dim=data["feat_dim"],
        style_dim=data["style_dim"],
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        max_time_dist=16,
        num_effectors=num_effectors,
    ).to(device)
    num_params_m = sum(p.numel() for p in inbetweener.parameters()) / 1e6
    eff_desc = f" | handles={num_effectors} ({', '.join(data['effector_names'])})" if num_effectors > 0 else ""
    print(
        f"[Model] Flat Temporal d_model={args.d_model}, layers={args.n_layers}, heads={args.n_heads} | "
        f"style_dim={data['style_dim']}{eff_desc} ({num_params_m:.2f}M params)"
    )

    optimizer = torch.optim.AdamW(inbetweener.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    num_train = len(data["train_motions_raw"])
    eff_batch_size = min(args.batch_size, num_train)
    steps_per_epoch = max(num_train // eff_batch_size, 1)
    print(f"[Schedule] batch_size={eff_batch_size} | {steps_per_epoch} steps/epoch | {steps_per_epoch * args.epochs} total steps")

    best_val_loss = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        train_loss, cur_aug_prob = train_one_epoch(
            inbetweener, optimizer, data, body_groups, args, epoch, args.cfg_drop, device, use_amp
        )
        scheduler.step()
        ep_sec = time.time() - ep_start

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_metrics = evaluate_validation(inbetweener, data, upper_rot_cols, args, device)
            hdl_str = f" | hdl={val_metrics['hdl_cm']:.1f}cm" if num_effectors > 0 else ""
            print(
                f"Epoch {epoch:03d} ({ep_sec:.1f}s/ep, aug={cur_aug_prob:.2f}) | train={train_loss:.4f} | "
                f"val={val_metrics['total']:.4f} | uncond={val_metrics['uncond']:.4f} | "
                f"root_style={val_metrics['root_cond']:.3f}/{val_metrics['root_uncond']:.3f}{hdl_str} "
                f"(rec={val_metrics['rec']:.4f}, fk={val_metrics['fk']:.4f}, vel={val_metrics['vel']:.4f}, "
                f"acc={val_metrics['acc']:.4f}, rvel={val_metrics['rvel']:.4f}, foot={val_metrics['foot']:.4f}, "
                f"ct={val_metrics['contact']:.4f}, snap={val_metrics['snap']:.4f})"
            )
            selection_score = val_metrics["total"] + (0.5 * val_metrics["hdl_loss"] if num_effectors > 0 else 0.0)
            is_best = selection_score < best_val_loss
            if is_best:
                best_val_loss = selection_score
            save_checkpoint(inbetweener, data, args, epoch, is_best)
    print(f"[Done] Finished {args.epochs} epochs in {(time.time() - t0) / 60.0:.1f} min | best_val={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
