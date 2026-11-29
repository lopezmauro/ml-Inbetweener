import argparse
import sys
from pathlib import Path
from typing import Tuple
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import forward_kinematics, rot6d_to_mat
from core.model import KeyframeInbetweener


def sample_training_masks_and_lengths(
    batch_size: int,
    max_frames: int,
    feat_dim: int,
    min_frames: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized variable-length padding + keyframe lock mask generator:
      - Clip length: 25% full max_frames, 75% uniform in [min_frames, max_frames]
      - 50%: Pose A (start) + Pose B (active clip end), 1..5 locked frames each side
      - 30%: Start + End + 1..3 random interior full keyframes
      - 20%: Start + End + 2..4 interior root-position-only (XYZ) sparse handles
    Returns:
      locked_mask:    (B, N, D) float (1 = locked keyframe channel, 0 = generate)
      frame_pad_mask: (B, N)    bool  (True = padded/ignored frame beyond clip end)
    """
    low_len = min(max(min_frames, 12), max_frames)
    rand_lengths = torch.randint(low_len, max_frames + 1, (batch_size,), device=device)
    use_full = torch.rand(batch_size, device=device) < 0.25
    clip_lengths = torch.where(use_full, torch.full_like(rand_lengths, max_frames), rand_lengths)

    frame_grid = torch.arange(max_frames, device=device).unsqueeze(0)  # (1, N)
    frame_pad_mask = frame_grid >= clip_lengths.unsqueeze(1)           # (B, N)

    # Lock 1 frame (60%) or 2..5 frames (40%) at both start and active clip end.
    max_end_lock = (clip_lengths // 4).clamp(min=1, max=5)
    raw_start = torch.where(
        torch.rand(batch_size, device=device) < 0.6,
        torch.ones(batch_size, dtype=torch.long, device=device),
        torch.randint(2, 6, (batch_size,), device=device),
    )
    raw_end = torch.where(
        torch.rand(batch_size, device=device) < 0.6,
        torch.ones(batch_size, dtype=torch.long, device=device),
        torch.randint(2, 6, (batch_size,), device=device),
    )
    num_start_locked = torch.minimum(raw_start, max_end_lock)
    num_end_locked = torch.minimum(raw_end, max_end_lock)

    start_mask = frame_grid < num_start_locked.unsqueeze(1)
    end_mask = (frame_grid >= (clip_lengths - num_end_locked).unsqueeze(1)) & (~frame_pad_mask)
    full_frame_lock = start_mask | end_mask

    # Vectorized interior keyframe and sparse root-XYZ handle sampling.
    mode_roll = torch.rand(batch_size, device=device)
    interior_span = (clip_lengths - num_start_locked - num_end_locked).clamp(min=1)

    mid_full_active = (mode_roll >= 0.5) & (mode_roll < 0.8)
    num_mid_full = torch.randint(1, 4, (batch_size,), device=device)
    mid_full_idx = num_start_locked.unsqueeze(1) + (
        torch.rand(batch_size, 3, device=device) * interior_span.unsqueeze(1)
    ).long()
    mid_full_valid = mid_full_active.unsqueeze(1) & (
        torch.arange(3, device=device).unsqueeze(0) < num_mid_full.unsqueeze(1)
    )
    mid_full_hits = torch.zeros((batch_size, max_frames), dtype=torch.long, device=device)
    mid_full_hits.scatter_add_(1, mid_full_idx.clamp(max=max_frames - 1), mid_full_valid.long())
    full_frame_lock = full_frame_lock | (mid_full_hits > 0)

    mid_root_active = mode_roll >= 0.8
    num_mid_root = torch.randint(2, 5, (batch_size,), device=device)
    mid_root_idx = num_start_locked.unsqueeze(1) + (
        torch.rand(batch_size, 4, device=device) * interior_span.unsqueeze(1)
    ).long()
    mid_root_valid = mid_root_active.unsqueeze(1) & (
        torch.arange(4, device=device).unsqueeze(0) < num_mid_root.unsqueeze(1)
    )
    mid_root_hits = torch.zeros((batch_size, max_frames), dtype=torch.long, device=device)
    mid_root_hits.scatter_add_(1, mid_root_idx.clamp(max=max_frames - 1), mid_root_valid.long())
    root_only_lock = mid_root_hits > 0

    locked_mask = full_frame_lock.unsqueeze(-1).expand(batch_size, max_frames, feat_dim).clone().float()
    locked_mask[:, :, :3] = torch.maximum(locked_mask[:, :, :3], root_only_lock.unsqueeze(-1).float())
    locked_mask = locked_mask.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)
    return locked_mask, frame_pad_mask


def unpack_features(features: torch.Tensor, num_joints: int):
    root_pos = features[..., :3]
    rot6d = features[..., 3 : 3 + 6 * num_joints].reshape(*features.shape[:-1], num_joints, 6)
    contacts = features[..., 3 + 6 * num_joints :]
    return root_pos, rot6d, contacts


def compute_losses(
    pred_norm: torch.Tensor,
    gt_norm: torch.Tensor,
    locked_mask: torch.Tensor,
    frame_pad_mask: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    parents: list,
    offsets_m: torch.Tensor,
    foot_indices: list,
    fps: float = 30.0,
):
    valid_frames = (~frame_pad_mask).float()                          # (B, N)
    valid_pairs = valid_frames[:, 1:] * valid_frames[:, :-1]          # (B, N-1)
    valid_triples = valid_pairs[:, 1:] * valid_pairs[:, :-1]          # (B, N-2)
    num_valid = valid_frames.sum().clamp(min=1.0)
    feat_dim = pred_norm.shape[-1]

    # Masked normalized feature reconstruction MSE over active frames only.
    loss_rec = ((pred_norm.float() - gt_norm.float()).pow(2) * valid_frames.unsqueeze(-1)).sum() / (
        num_valid * feat_dim
    )

    # Clamp locked keyframes before kinematic losses so any start/end snap is directly penalized.
    pred_clamped_norm = locked_mask * gt_norm.float() + (1.0 - locked_mask) * pred_norm.float()
    pred_unnorm = pred_clamped_norm * std + mean
    gt_unnorm = gt_norm.float() * std + mean
    num_joints = len(parents)

    pred_root_pos, pred_rot6d, _ = unpack_features(pred_unnorm, num_joints)
    gt_root_pos, gt_rot6d, gt_contacts = unpack_features(gt_unnorm, num_joints)

    pred_world_pos, _ = forward_kinematics(pred_root_pos, rot6d_to_mat(pred_rot6d), parents, offsets_m)
    # Ground-truth FK needs no gradients; skipping autograd cuts FK work roughly in half.
    with torch.no_grad():
        gt_world_pos, _ = forward_kinematics(gt_root_pos, rot6d_to_mat(gt_rot6d), parents, offsets_m)

    # Boost velocity/acceleration weight within +-4 frames of any locked keyframe to eliminate boundary snaps.
    any_locked = (locked_mask.max(dim=-1).values > 0.5).float()
    near_locked = F.max_pool1d(any_locked.unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
    pair_near_locked = torch.maximum(near_locked[:, 1:], near_locked[:, :-1])
    vel_weights = (1.0 + 4.0 * pair_near_locked) * valid_pairs
    acc_weights = (1.0 + 4.0 * near_locked[:, 1:-1]) * valid_triples

    # 1. Global FK joint position loss (m^2) on active frames.
    fk_sq_err = (pred_world_pos - gt_world_pos).pow(2) * valid_frames[:, :, None, None]
    loss_fk = fk_sq_err.sum() / (num_valid * num_joints * 3.0)

    # 2. Boundary-weighted joint velocity loss in (m/s)^2.
    pred_vel_mps = (pred_world_pos[:, 1:] - pred_world_pos[:, :-1]) * fps
    gt_vel_mps = (gt_world_pos[:, 1:] - gt_world_pos[:, :-1]) * fps
    vel_sq_err = (pred_vel_mps - gt_vel_mps).pow(2) * vel_weights[:, :, None, None]
    loss_vel = vel_sq_err.sum() / (vel_weights.sum().clamp(min=1.0) * num_joints * 3.0)

    # 3. Boundary-weighted velocity-change (acceleration) loss for smooth entry/exit curves.
    pred_acc = pred_vel_mps[:, 1:] - pred_vel_mps[:, :-1]
    gt_acc = gt_vel_mps[:, 1:] - gt_vel_mps[:, :-1]
    acc_sq_err = (pred_acc - gt_acc).pow(2) * acc_weights[:, :, None, None]
    loss_acc = acc_sq_err.sum() / (acc_weights.sum().clamp(min=1.0) * num_joints * 3.0)

    # 4. Boundary-weighted 6D rotation-velocity loss (eliminates 1-frame hip/limb rotation pops).
    pred_rot_vel = (pred_rot6d[:, 1:] - pred_rot6d[:, :-1]) * fps
    gt_rot_vel = (gt_rot6d[:, 1:] - gt_rot6d[:, :-1]) * fps
    rot_vel_sq_err = (pred_rot_vel - gt_rot_vel).pow(2) * vel_weights[:, :, None, None]
    loss_rot_vel = rot_vel_sq_err.sum() / (vel_weights.sum().clamp(min=1.0) * num_joints * 6.0)

    # 5. Foot-skating loss in (m/s)^2, averaged strictly over planted valid foot frames.
    foot_vel_xz_mps = (
        pred_world_pos[:, 1:, foot_indices, :][:, :, :, [0, 2]]
        - pred_world_pos[:, :-1, foot_indices, :][:, :, :, [0, 2]]
    ) * fps
    planted = (
        (gt_contacts[:, 1:] > 0.5).float()
        * (gt_contacts[:, :-1] > 0.5).float()
        * valid_pairs.unsqueeze(-1)
    )
    loss_foot = (foot_vel_xz_mps.pow(2).sum(dim=-1) * planted).sum() / planted.sum().clamp(min=1.0)

    total_loss = (
        loss_rec
        + 2.0 * loss_fk
        + 1.0 * loss_vel
        + 0.5 * loss_acc
        + 0.5 * loss_rot_vel
        + 2.0 * loss_foot
    )
    return total_loss, {
        "rec": loss_rec.item(),
        "fk": loss_fk.item(),
        "vel": loss_vel.item(),
        "acc": loss_acc.item(),
        "rvel": loss_rot_vel.item(),
        "foot": loss_foot.item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_pt", type=Path, default=Path("data/100style_poc.pt"))
    parser.add_argument("--out_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--cfg_drop", type=float, default=0.15)
    parser.add_argument("--min_frames", type=int, default=30, help="Minimum active clip length for variable-length training")
    parser.add_argument("--val_every", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    print(f"[Device] {gpu_name} | amp={'bfloat16' if use_amp else 'off'}")

    dataset_pkg = torch.load(args.data_pt, weights_only=False)
    motions, style_ids, is_val = dataset_pkg["motions"], dataset_pkg["style_ids"], dataset_pkg["is_val"]
    mean = dataset_pkg["mean"].to(device)
    std = dataset_pkg["std"].to(device)
    offsets_m = dataset_pkg["offsets_m"].to(device)
    parents = dataset_pkg["parents"]
    foot_indices = dataset_pkg["foot_indices"]
    fps = float(dataset_pkg.get("fps", 30.0))

    train_motions_norm = (motions[~is_val] - dataset_pkg["mean"]) / dataset_pkg["std"]
    train_style_ids = style_ids[~is_val]
    val_motions_norm = (motions[is_val] - dataset_pkg["mean"]) / dataset_pkg["std"]
    val_style_ids = style_ids[is_val]

    # Preload dataset directly on GPU when it fits (<1 GB) to eliminate DataLoader overhead.
    preload_gpu = device.type == "cuda" and (motions.numel() * 4) < (1024 ** 3)
    if preload_gpu:
        train_motions_norm = train_motions_norm.to(device)
        train_style_ids = train_style_ids.to(device)
        val_motions_norm = val_motions_norm.to(device)
        val_style_ids = val_style_ids.to(device)
        print(f"[FastPath] Preloaded {len(train_motions_norm)} train / {len(val_motions_norm)} val clips on GPU.")

    num_styles = len(dataset_pkg["style_to_id"])
    max_frames = motions.shape[1]
    feat_dim = motions.shape[-1]
    # Disable CFG style dropout automatically during single-style PoC runs.
    effective_cfg_drop = 0.0 if num_styles <= 1 else args.cfg_drop
    if num_styles <= 1 and args.cfg_drop > 0.0:
        print("[PoC Mode] Single style detected -> disabling CFG style dropout (cfg_drop=0.0).")

    inbetweener = KeyframeInbetweener(feat_dim=feat_dim, num_styles=num_styles).to(device)
    optimizer = torch.optim.AdamW(inbetweener.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    num_train = len(train_motions_norm)
    num_val = len(val_motions_norm)
    eff_batch_size = min(args.batch_size, num_train)
    steps_per_epoch = max(num_train // eff_batch_size, 1)
    print(f"[Schedule] batch_size={eff_batch_size} | {steps_per_epoch} steps/epoch | {steps_per_epoch * args.epochs} total steps")

    for epoch in range(1, args.epochs + 1):
        inbetweener.train()
        epoch_train_loss = 0.0
        perm = torch.randperm(num_train, device=train_motions_norm.device)
        num_batches = steps_per_epoch

        for batch_idx in tqdm(range(num_batches), desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            batch_ids = perm[batch_idx * eff_batch_size : (batch_idx + 1) * eff_batch_size]
            clean_clip = train_motions_norm[batch_ids].to(device, non_blocking=True)
            style_id = train_style_ids[batch_ids].to(device, non_blocking=True)
            batch_size = clean_clip.shape[0]

            # Sample variable clip lengths and keyframe lock masks cleanly on GPU.
            locked_mask, frame_pad_mask = sample_training_masks_and_lengths(
                batch_size, max_frames, feat_dim, args.min_frames, device
            )

            # Flow Matching inpainting: only noise unlocked channels; keep locked keyframes exact.
            denoise_progress = torch.rand(batch_size, device=device)
            gaussian_noise = torch.randn_like(clean_clip)
            interp_clip = (
                (1.0 - denoise_progress[:, None, None]) * gaussian_noise
                + denoise_progress[:, None, None] * clean_clip
            )
            noisy_clip = locked_mask * clean_clip + (1.0 - locked_mask) * interp_clip
            noisy_clip = noisy_clip.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)

            drop_style_mask = torch.rand(batch_size, device=device) < effective_cfg_drop
            cond_style_id = torch.where(
                drop_style_mask, torch.full_like(style_id, inbetweener.null_style_id), style_id
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred_clean_clip = inbetweener(
                    noisy_clip,
                    clean_clip,
                    locked_mask,
                    denoise_progress,
                    cond_style_id,
                    frame_pad_mask=frame_pad_mask,
                )
            loss, _ = compute_losses(
                pred_clean_clip,
                clean_clip,
                locked_mask,
                frame_pad_mask,
                mean,
                std,
                parents,
                offsets_m,
                foot_indices,
                fps=fps,
            )

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(inbetweener.parameters(), 1.0)
            if torch.isfinite(grad_norm):
                optimizer.step()
            epoch_train_loss += loss.item()

        scheduler.step()
        epoch_train_loss /= num_batches

        if epoch % args.val_every == 0 or epoch == args.epochs:
            inbetweener.eval()
            val_totals = {"total": 0.0, "rec": 0.0, "fk": 0.0, "vel": 0.0, "acc": 0.0, "rvel": 0.0, "foot": 0.0}
            val_batches = 0
            # Deterministic generator so validation loss is directly comparable across epochs.
            val_rng = torch.Generator(device=device).manual_seed(1234)
            with torch.no_grad():
                for start_i in range(0, num_val, args.batch_size):
                    clean_clip = val_motions_norm[start_i : start_i + args.batch_size].to(device, non_blocking=True)
                    style_id = val_style_ids[start_i : start_i + args.batch_size].to(device, non_blocking=True)
                    batch_size = clean_clip.shape[0]

                    # Cycle across short/medium/full lengths so best.pt tracks variable-length quality.
                    length_choices = torch.tensor(
                        [max(args.min_frames, max_frames // 2), (max_frames * 3) // 4, max_frames],
                        device=device,
                    )
                    clip_lengths = length_choices[torch.arange(batch_size, device=device) % len(length_choices)]
                    frame_grid = torch.arange(max_frames, device=device).unsqueeze(0)
                    frame_pad_mask = frame_grid >= clip_lengths.unsqueeze(1)

                    locked_mask = torch.zeros_like(clean_clip)
                    locked_mask[:, 0, :] = 1.0
                    locked_mask[torch.arange(batch_size, device=device), clip_lengths - 1, :] = 1.0

                    denoise_progress = torch.full((batch_size,), 0.5, device=device)
                    val_noise = torch.randn(clean_clip.shape, generator=val_rng, device=device)
                    interp_clip = 0.5 * val_noise + 0.5 * clean_clip
                    noisy_clip = locked_mask * clean_clip + (1.0 - locked_mask) * interp_clip
                    noisy_clip = noisy_clip.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)

                    pred_clean_clip = inbetweener(
                        noisy_clip,
                        clean_clip,
                        locked_mask,
                        denoise_progress,
                        style_id,
                        frame_pad_mask=frame_pad_mask,
                    )
                    loss, parts = compute_losses(
                        pred_clean_clip,
                        clean_clip,
                        locked_mask,
                        frame_pad_mask,
                        mean,
                        std,
                        parents,
                        offsets_m,
                        foot_indices,
                        fps=fps,
                    )
                    val_totals["total"] += loss.item()
                    for key, val in parts.items():
                        val_totals[key] += val
                    val_batches += 1

            for key in val_totals:
                val_totals[key] /= max(val_batches, 1)

            print(
                f"Epoch {epoch:03d} | train={epoch_train_loss:.4f} | val={val_totals['total']:.4f} "
                f"(rec={val_totals['rec']:.4f}, fk={val_totals['fk']:.4f}, vel={val_totals['vel']:.4f}, "
                f"acc={val_totals['acc']:.4f}, rvel={val_totals['rvel']:.4f}, foot={val_totals['foot']:.4f})"
            )

            checkpoint = {
                "model": inbetweener.state_dict(),
                "epoch": epoch,
                "feat_dim": feat_dim,
                "num_styles": num_styles,
                "min_frames": args.min_frames,
                "max_frames": max_frames,
            }
            torch.save(checkpoint, args.out_dir / "latest.pt")
            if val_totals["total"] < best_val_loss:
                best_val_loss = val_totals["total"]
                torch.save(checkpoint, args.out_dir / "best.pt")


if __name__ == "__main__":
    main()