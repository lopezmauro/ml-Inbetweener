import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.losses import compute_losses
from core.model import KeyframeInbetweener
from core.synthetic_data import (
    augment_clips_with_smooth_pose_edits,
    build_body_group_masks,
    build_flow_matching_inputs,
    build_validation_masks,
    compute_aug_curriculum,
    sample_training_masks_and_weights,
)


def load_training_dataset(data_pt: Path, device: torch.device) -> dict:
    """Loads preprocessed .pt, applies safe 0.05 std floor, splits train/val, and preloads if small."""
    pkg = torch.load(data_pt, weights_only=False)
    motions, style_ids, is_val = pkg["motions"], pkg["style_ids"], pkg["is_val"]
    num_joints = len(pkg["parents"])

    # Floor only ultra-rigid spine/collar stds (0.05) so legs & shoulders keep full variance.
    mean_cpu = pkg["mean"].clone()
    std_cpu = pkg["std"].clone()
    std_cpu[:3] = std_cpu[:3].clamp(min=0.05)
    std_cpu[3 : 3 + 6 * num_joints] = std_cpu[3 : 3 + 6 * num_joints].clamp(min=0.05)

    train_motions_raw = motions[~is_val]
    train_style_ids = style_ids[~is_val]
    val_motions_norm = (motions[is_val] - mean_cpu) / std_cpu
    val_style_ids = style_ids[is_val]

    if device.type == "cuda" and (motions.numel() * 4) < (1024 ** 3):
        train_motions_raw = train_motions_raw.to(device)
        train_style_ids = train_style_ids.to(device)
        val_motions_norm = val_motions_norm.to(device)
        val_style_ids = val_style_ids.to(device)
        print(f"[FastPath] Preloaded {len(train_motions_raw)} train / {len(val_motions_norm)} val clips on GPU.")
    else:
        print(f"[Dataset] Streaming {len(train_motions_raw)} train / {len(val_motions_norm)} val clips from CPU RAM.")

    return {
        "train_motions_raw": train_motions_raw,
        "train_style_ids": train_style_ids,
        "val_motions_norm": val_motions_norm,
        "val_style_ids": val_style_ids,
        "mean_cpu": mean_cpu,
        "std_cpu": std_cpu,
        "mean": mean_cpu.to(device),
        "std": std_cpu.to(device),
        "parents": pkg["parents"],
        "joint_names": pkg["joint_names"],
        "offsets_m": pkg["offsets_m"].to(device),
        "foot_indices": pkg["foot_indices"],
        "fps": float(pkg.get("fps", 30.0)),
        "num_styles": len(pkg["style_to_id"]),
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
    train_styles = data["train_style_ids"]
    num_train = len(train_raw)
    num_joints = len(data["parents"])
    eff_batch_size = min(args.batch_size, num_train)
    steps_per_epoch = max(num_train // eff_batch_size, 1)

    cur_aug_prob, cur_angle_scale = compute_aug_curriculum(epoch, args.epochs, args.aug_prob)
    perm = torch.randperm(num_train, device=train_raw.device)
    epoch_loss = 0.0

    for batch_idx in tqdm(range(steps_per_epoch), desc=f"Epoch {epoch}/{args.epochs}", leave=False):
        batch_ids = perm[batch_idx * eff_batch_size : (batch_idx + 1) * eff_batch_size]
        clean_raw = train_raw[batch_ids].to(device, non_blocking=True)
        style_id = train_styles[batch_ids].to(device, non_blocking=True)
        batch_size = clean_raw.shape[0]

        weight_mask, frame_pad_mask, _, anchor_frames = sample_training_masks_and_weights(
            batch_size, data["max_frames"], num_joints, data["feat_dim"], group_masks, args.min_frames, device
        )
        clean_raw = augment_clips_with_smooth_pose_edits(
            clean_raw, weight_mask, num_joints, anchor_frames,
            upper_indices, upper_max_rad, shoulder_indices, cur_aug_prob, cur_angle_scale,
        )
        clean_clip = (clean_raw - data["mean"]) / data["std"]

        denoise_progress, noisy_clip, target_poses = build_flow_matching_inputs(
            clean_clip, weight_mask, frame_pad_mask, args.soft_noise_scale
        )
        drop_style = torch.rand(batch_size, device=device) < effective_cfg_drop
        cond_style_id = torch.where(drop_style, torch.full_like(style_id, inbetweener.null_style_id), style_id)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred_clean_clip = inbetweener(
                noisy_clip, target_poses, weight_mask, denoise_progress, cond_style_id, frame_pad_mask
            )
        loss, _ = compute_losses(
            pred_clean_clip, clean_clip, weight_mask, denoise_progress, frame_pad_mask,
            data["mean"], data["std"], data["parents"], data["offsets_m"], data["foot_indices"], data["fps"],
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
    """Evaluates deterministic t=0.5 validation loss across variable clip lengths and partial mid poses."""
    inbetweener.eval()
    val_totals = {"total": 0.0, "rec": 0.0, "fk": 0.0, "vel": 0.0, "acc": 0.0, "rvel": 0.0, "foot": 0.0, "snap": 0.0}
    val_batches = 0
    val_rng = torch.Generator(device=device).manual_seed(1234)
    val_motions = data["val_motions_norm"]
    val_styles = data["val_style_ids"]

    for start_i in range(0, len(val_motions), args.batch_size):
        clean_clip = val_motions[start_i : start_i + args.batch_size].to(device, non_blocking=True)
        style_id = val_styles[start_i : start_i + args.batch_size].to(device, non_blocking=True)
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

        pred_clean_clip = inbetweener(
            noisy_clip, clean_clip, weight_mask, denoise_progress, style_id, frame_pad_mask
        )
        loss, parts = compute_losses(
            pred_clean_clip, clean_clip, weight_mask, denoise_progress, frame_pad_mask,
            data["mean"], data["std"], data["parents"], data["offsets_m"], data["foot_indices"], data["fps"],
        )
        val_totals["total"] += loss.item()
        for key, val in parts.items():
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
    checkpoint = {
        "arch": "flat_temporal_v2",
        "model": inbetweener.state_dict(),
        "mean": data["mean_cpu"],
        "std": data["std_cpu"],
        "epoch": epoch,
        "feat_dim": data["feat_dim"],
        "num_styles": data["num_styles"],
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
    parser.add_argument("--data_pt", type=Path, default=Path("data/multistyle_poc.pt"))
    parser.add_argument("--out_dir", type=Path, default=Path("checkpoints/multistyle_poc"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--mlp_ratio", type=float, default=4.0)
    parser.add_argument("--cfg_drop", type=float, default=0.15)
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
    print(f"[Device] {gpu_name} | arch=flat_temporal_v2 | amp={'bfloat16' if use_amp else 'off'}")

    data = load_training_dataset(args.data_pt, device)
    body_groups = build_body_group_masks(data["joint_names"], device)
    group_masks = body_groups[0]
    upper_group = group_masks[1] | group_masks[2] | group_masks[3]
    upper_rot_cols = torch.cat(
        [torch.arange(3 + 6 * j, 3 + 6 * (j + 1), device=device) for j in upper_group.nonzero(as_tuple=True)[0].tolist()]
    )

    inbetweener = KeyframeInbetweener(
        feat_dim=data["feat_dim"],
        num_styles=data["num_styles"],
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        max_time_dist=16,
    ).to(device)
    num_params_m = sum(p.numel() for p in inbetweener.parameters()) / 1e6
    print(f"[Model] Flat Temporal d_model={args.d_model}, layers={args.n_layers}, heads={args.n_heads} ({num_params_m:.2f}M params)")

    optimizer = torch.optim.AdamW(inbetweener.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    num_train = len(data["train_motions_raw"])
    eff_batch_size = min(args.batch_size, num_train)
    steps_per_epoch = max(num_train // eff_batch_size, 1)
    effective_cfg_drop = 0.0 if data["num_styles"] <= 1 else args.cfg_drop
    print(f"[Schedule] batch_size={eff_batch_size} | {steps_per_epoch} steps/epoch | {steps_per_epoch * args.epochs} total steps")

    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss, cur_aug_prob = train_one_epoch(
            inbetweener, optimizer, data, body_groups, args, epoch, effective_cfg_drop, device, use_amp
        )
        scheduler.step()

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_metrics = evaluate_validation(inbetweener, data, upper_rot_cols, args, device)
            print(
                f"Epoch {epoch:03d} (aug={cur_aug_prob:.2f}) | train={train_loss:.4f} | val={val_metrics['total']:.4f} "
                f"(rec={val_metrics['rec']:.4f}, fk={val_metrics['fk']:.4f}, vel={val_metrics['vel']:.4f}, "
                f"acc={val_metrics['acc']:.4f}, rvel={val_metrics['rvel']:.4f}, foot={val_metrics['foot']:.4f}, snap={val_metrics['snap']:.4f})"
            )
            is_best = val_metrics["total"] < best_val_loss
            if is_best:
                best_val_loss = val_metrics["total"]
            save_checkpoint(inbetweener, data, args, epoch, is_best)


if __name__ == "__main__":
    main()
