import argparse
import sys
from pathlib import Path
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.motion_style import aggregate_per_frame_style_features, normalize_style_features
from inference.backends import TorchBackend, load_inbetweener_from_checkpoint
from inference.sampler import export_motion_to_bvh, sample_inbetween_clip


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick CLI validation-clip reconstruction check.")
    parser.add_argument("--data_pt", type=Path, default=Path("data/forward_style_v2.pt"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/forward_style_v2/best.pt"))
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--val_index", type=int, default=0)
    parser.add_argument("--frames", type=int, default=0, help="0 = full validation window")
    parser.add_argument("--cfg", type=float, default=1.75)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_foot_ik", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_pkg = torch.load(args.data_pt, weights_only=False)
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = load_inbetweener_from_checkpoint(checkpoint, device)
    inbetweener = TorchBackend(model=model, device=device, ckpt_meta=checkpoint)

    mean_t = checkpoint.get("mean", dataset_pkg["mean"]).to(device)
    std_t = checkpoint.get("std", dataset_pkg["std"]).to(device)
    val_motions = dataset_pkg["motions"][dataset_pkg["is_val"]]
    val_signals = dataset_pkg["frame_style_signals"][dataset_pkg["is_val"]]
    fps = float(dataset_pkg.get("fps", 30.0))
    max_frames, feat_dim = val_motions.shape[1], val_motions.shape[2]
    num_frames = max(12, min(max_frames, args.frames if args.frames > 0 else max_frames))

    gt_clip = val_motions[args.val_index, :num_frames].to(device)
    sig = val_signals[args.val_index : args.val_index + 1, :num_frames].to(device)
    norm_stats = checkpoint.get("style_norm_stats") or dataset_pkg["style_norm_stats"]
    raw_f, valid_m, spd = aggregate_per_frame_style_features(sig, frame_pad_mask=None, fps=fps)
    style_vec = normalize_style_features(raw_f, valid_m, spd, norm_stats).cpu().numpy()
    style_mask = valid_m.float().cpu().numpy()

    mean_np = mean_t.cpu().numpy()
    std_np = std_t.cpu().numpy()
    gt_np = gt_clip.cpu().numpy()

    weight_mask = np.zeros((1, num_frames, feat_dim), dtype=np.float32)
    weight_mask[:, 0, :] = 1.0
    weight_mask[:, -1, :] = 1.0

    pred_norm = sample_inbetween_clip(
        inbetweener=inbetweener,
        target_poses_norm=(gt_np[None, :, :] - mean_np) / std_np,
        weight_mask=weight_mask,
        cfg_scale=args.cfg,
        steps=args.steps,
        seed=args.seed,
        style_vec=style_vec,
        style_mask=style_mask,
    )
    pred_clip = (pred_norm * std_np + mean_np)[0]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_motion_to_bvh(gt_np, dataset_pkg, args.out_dir / "gt.bvh", apply_ik=False)
    pred_path = args.out_dir / "pred_eval.bvh"
    export_motion_to_bvh(
        pred_clip, dataset_pkg, pred_path, apply_ik=(not args.no_foot_ik), locked_frames=(0, num_frames - 1)
    )
    print(f"[Saved] {pred_path} ({num_frames}f, CFG={args.cfg}, steps={args.steps}, foot_ik={not args.no_foot_ik})")


if __name__ == "__main__":
    main()
