"""CLI to export a trained KeyframeInbetweener checkpoint into a self-contained ONNX bundle.

Produces two files in ``--out_dir`` (no 5 GB dataset .pt required at inference time):
  - ``model.onnx``       : Dynamic-length Flow Matching Transformer (supports fp32 or mixed fp16)
  - ``model_meta.json``  : Compact (~25 KB) skeleton, normalization, BVH header, and style metadata

Runs strictly on CPU so it is safe to execute while another training run is using the GPU.

Examples:
    # First export (extracts skeleton & style metadata from dataset .pt):
    python -m packaging.export_onnx ^
        --ckpt checkpoints/full_100style_lafan_v2/best.pt ^
        --data_pt data/full_100style_lafan_v2.pt ^
        --out_dir dist/model ^
        --precision fp16

    # Subsequent re-exports after retraining on the same skeleton (skips loading 5 GB data .pt):
    python -m packaging.export_onnx ^
        --ckpt checkpoints/new_run/best.pt ^
        --meta_json dist/model/model_meta.json ^
        --out_dir dist/model_v2 ^
        --precision fp16
"""

import os

# Keep GPU 100% untouched (safe to run alongside active CUDA training).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.model import KeyframeInbetweener
from inference.backends import load_inbetweener_from_checkpoint

# Metadata keys copied from dataset .pt (matches inference/pipeline.py _DATASET_META_KEYS).
DATASET_META_KEYS = (
    "joint_names",
    "parents",
    "offsets_m",
    "foot_indices",
    "fps",
    "window",
    "mean",
    "std",
    "scale_to_m",
    "header_text",
    "channels",
    "rot_orders",
    "style_stats",
    "style_axis_names",
    "style_norm_stats",
    "style_presets",
)


def _to_jsonable(obj: Any) -> Any:
    """Recursively converts PyTorch tensors and NumPy arrays/scalars into plain JSON types."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


class _ExportableTemporalSelfAttention(nn.Module):
    """ONNX-friendly mirror of TemporalSelfAttention using explicit matmul+softmax attention.

    Avoids PyTorch's ``sdpa_kernel`` context manager so the exported graph uses only
    standard ONNX operators (MatMul, Add, Softmax) supported by DirectML, CPU, and CUDA.
    """

    def __init__(self, src_attn: nn.Module, use_fp16: bool = False):
        super().__init__()
        self.n_heads = int(src_attn.n_heads)
        self.head_dim = int(src_attn.head_dim)
        self.max_time_dist = int(src_attn.max_time_dist)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_fp16 = use_fp16
        self.qkv_proj = src_attn.qkv_proj
        self.out_proj = src_attn.out_proj
        self.rel_time_bias = src_attn.rel_time_bias

    def forward(self, frame_tokens: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, d_model = frame_tokens.shape
        x_in = frame_tokens.half() if self.use_fp16 else frame_tokens
        qkv = self.qkv_proj(x_in).reshape(batch_size, num_frames, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv[0], qkv[1], qkv[2]

        # Build (1, H, N, N) relative frame-distance bias dynamically for any clip length N.
        frame_idx = torch.arange(num_frames, device=frame_tokens.device, dtype=torch.long)
        rel_delta = (frame_idx.unsqueeze(0) - frame_idx.unsqueeze(1)).clamp(
            -self.max_time_dist, self.max_time_dist
        )
        attn_bias = self.rel_time_bias(rel_delta + self.max_time_dist).permute(2, 0, 1).unsqueeze(0)

        # Keep attention scores & softmax in float32 for numerical stability in fp16 mode.
        scores = torch.matmul(queries.float(), keys.float().transpose(-2, -1)) * self.scale + attn_bias.float()
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs.to(values.dtype), values)
        merged = context.transpose(1, 2).reshape(batch_size, num_frames, d_model)
        out = self.out_proj(merged)
        return out.float() if self.use_fp16 else out


class _ExportableStyledTemporalBlock(nn.Module):
    """ONNX-friendly mirror of StyledTemporalBlock with fp32 LayerNorm for fp16 safety."""

    def __init__(self, src_block: nn.Module, use_fp16: bool = False):
        super().__init__()
        self.use_fp16 = use_fp16
        self.norm1 = src_block.norm1
        self.attn = _ExportableTemporalSelfAttention(src_block.attn, use_fp16=use_fp16)
        self.norm2 = src_block.norm2
        self.mlp = src_block.mlp
        self.ada = src_block.ada

    def forward(self, frame_tokens: torch.Tensor, style_time_cond: torch.Tensor) -> torch.Tensor:
        ada_in = style_time_cond.half() if self.use_fp16 else style_time_cond
        ada_out = self.ada(ada_in).float() if self.use_fp16 else self.ada(ada_in)
        (
            temporal_attn_scale,
            temporal_attn_shift,
            temporal_attn_gate,
            pose_mlp_scale,
            pose_mlp_shift,
            pose_mlp_gate,
        ) = torch.chunk(ada_out, 6, dim=-1)

        styled_for_attn = self.norm1(frame_tokens) * (1.0 + temporal_attn_scale) + temporal_attn_shift
        cross_frame_context = self.attn(styled_for_attn)
        frame_tokens = frame_tokens + temporal_attn_gate * cross_frame_context

        styled_for_pose = self.norm2(frame_tokens) * (1.0 + pose_mlp_scale) + pose_mlp_shift
        mlp_in = styled_for_pose.half() if self.use_fp16 else styled_for_pose
        mlp_out = self.mlp(mlp_in).float() if self.use_fp16 else self.mlp(mlp_in)
        frame_tokens = frame_tokens + pose_mlp_gate * mlp_out
        return frame_tokens


class OnnxExportableInbetweener(nn.Module):
    """Wraps KeyframeInbetweener with fixed-rank inference inputs for portable ONNX export.

    Inputs (all float32):
      - noisy_clip       : (B, N, D)
      - target_poses     : (B, N, D)
      - weight_mask      : (B, N, D)
      - denoise_progress : (B,)
      - style_vec        : (B, N, K)  (clip-level styles are broadcast across N by the caller)
      - style_mask       : (B, N, K)

    When ``use_fp16=True``, all large Linear/Embedding weight matrices are stored in float16
    (~33 MB ONNX file) while LayerNorm, Softmax, residual stream, and Sinusoidal wave encodings
    stay in float32 for near-lossless numerical fidelity on both DirectML and CPU.
    """

    def __init__(self, src_model: KeyframeInbetweener, use_fp16: bool = False):
        super().__init__()
        self.feat_dim = int(src_model.feat_dim)
        self.style_dim = int(src_model.style_dim)
        self.d_model = int(src_model.d_model)
        self.use_fp16 = use_fp16

        # Precompute fixed sinusoidal frequency tables as buffers (avoids dynamic log/exp overhead).
        half_dim = self.d_model // 2
        sin_freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32) / max(half_dim - 1, 1)
        )
        self.register_buffer("sin_freqs", sin_freqs, persistent=True)

        self.in_proj = src_model.in_proj
        self.time_fc1 = src_model.time_embed[1]
        self.time_act = src_model.time_embed[2]
        self.time_fc2 = src_model.time_embed[3]

        self.style_freqs = src_model.style_encoder.freqs.float()
        self.style_net = src_model.style_encoder.net
        self.style_out_scale = src_model.style_encoder.out_scale

        self.blocks = nn.ModuleList(
            [_ExportableStyledTemporalBlock(blk, use_fp16=use_fp16) for blk in src_model.blocks]
        )
        self.out_norm = src_model.out_norm
        self.out_proj = src_model.out_proj

        if use_fp16:
            self._cast_heavy_weights_fp16()

    def _cast_heavy_weights_fp16(self) -> None:
        """Casts large Linear weights to fp16 while preserving LayerNorm & small conditioning nets in fp32."""
        self.in_proj.half()
        self.out_proj.half()
        for blk in self.blocks:
            blk.attn.qkv_proj.half()
            blk.attn.out_proj.half()
            blk.mlp.half()
            blk.ada.half()

    def _sinusoidal_encode(self, scalar_values: torch.Tensor) -> torch.Tensor:
        wave_angles = scalar_values.unsqueeze(-1) * self.sin_freqs
        return torch.cat([torch.sin(wave_angles), torch.cos(wave_angles)], dim=-1)

    def _encode_style(self, style_vec: torch.Tensor, style_mask: torch.Tensor) -> torch.Tensor:
        masked_vec = style_vec * style_mask
        angles = masked_vec.unsqueeze(-1) * self.style_freqs
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        batch_size, num_frames, _ = style_vec.shape
        fourier = (fourier * style_mask.unsqueeze(-1)).reshape(batch_size, num_frames, -1)
        features = torch.cat([masked_vec, fourier, style_mask], dim=-1)
        return self.style_net(features) * self.style_out_scale

    def forward(
        self,
        noisy_clip: torch.Tensor,
        target_poses: torch.Tensor,
        weight_mask: torch.Tensor,
        denoise_progress: torch.Tensor,
        style_vec: torch.Tensor,
        style_mask: torch.Tensor,
    ) -> torch.Tensor:
        num_frames = noisy_clip.shape[1]

        has_constraint = (weight_mask > 1e-4).to(torch.float32)
        frame_inputs = torch.cat([noisy_clip, target_poses * has_constraint, weight_mask], dim=-1)
        frame_tokens = self.in_proj(frame_inputs.half()).float() if self.use_fp16 else self.in_proj(frame_inputs)

        timeline_indices = torch.arange(num_frames, device=noisy_clip.device, dtype=torch.float32)
        frame_tokens = frame_tokens + self._sinusoidal_encode(timeline_indices).unsqueeze(0)

        style_cond = self._encode_style(style_vec, style_mask)
        time_wave = self._sinusoidal_encode(denoise_progress * 1000.0)
        time_cond = self.time_fc2(self.time_act(self.time_fc1(time_wave)))
        style_time_cond = time_cond.unsqueeze(1) + style_cond

        for blk in self.blocks:
            frame_tokens = blk(frame_tokens, style_time_cond)

        normed = self.out_norm(frame_tokens)
        pred_clip = self.out_proj(normed.half()).float() if self.use_fp16 else self.out_proj(normed)
        return pred_clip


def _load_metadata_source(
    ckpt: dict,
    data_pt: Optional[Path],
    meta_json: Optional[Path],
) -> dict:
    """Assembles the complete inference metadata dictionary from checkpoint + dataset/meta_json."""
    meta: Dict[str, Any] = {}

    if meta_json is not None:
        meta.update(json.loads(meta_json.read_text(encoding="utf-8")))
    elif data_pt is not None:
        print(f"[Export] Reading skeleton & style metadata from {data_pt} (CPU)...")
        raw_pkg = torch.load(data_pt, map_location="cpu", weights_only=False)
        for key in DATASET_META_KEYS:
            if key in raw_pkg:
                meta[key] = _to_jsonable(raw_pkg[key])
        del raw_pkg

    # Checkpoint values take precedence for model-specific stats & architecture config.
    ckpt_keys = (
        "arch",
        "epoch",
        "feat_dim",
        "style_dim",
        "d_model",
        "n_layers",
        "n_heads",
        "mlp_ratio",
        "max_time_dist",
        "min_frames",
        "max_frames",
        "mean",
        "std",
        "style_axis_names",
        "style_norm_stats",
        "style_presets",
    )
    for key in ckpt_keys:
        if key in ckpt:
            meta[key] = _to_jsonable(ckpt[key])

    # Validate required skeleton keys so the exported bundle is guaranteed self-contained.
    required = ("joint_names", "parents", "offsets_m", "foot_indices", "mean", "std", "feat_dim", "style_dim")
    missing = [k for k in required if k not in meta]
    if missing:
        raise ValueError(
            f"Exported metadata is missing required keys {missing}. "
            f"Pass --data_pt <dataset.pt> or --meta_json <existing model_meta.json>."
        )
    return meta


def _verify_onnx_parity(
    src_model: KeyframeInbetweener,
    onnx_path: Path,
    feat_dim: int,
    style_dim: int,
    precision: str,
) -> Tuple[float, float]:
    """Verifies ONNX Runtime (CPU) output parity against PyTorch across multiple dynamic shapes."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(12345)
    test_shapes = [(1, 30), (2, 60), (2, 120)]

    worst_max = 0.0
    worst_mean = 0.0
    print(f"[Verify] Comparing PyTorch (fp32) vs ONNX Runtime ({precision}) across {len(test_shapes)} dynamic shapes...")
    for batch_size, num_frames in test_shapes:
        noisy = rng.standard_normal((batch_size, num_frames, feat_dim)).astype(np.float32)
        target = rng.standard_normal((batch_size, num_frames, feat_dim)).astype(np.float32)
        wmask = np.zeros((batch_size, num_frames, feat_dim), dtype=np.float32)
        wmask[:, 0, :] = 1.0
        wmask[:, -1, :] = 1.0
        wmask[:, num_frames // 2, :3] = 0.6
        prog = np.linspace(0.1, 0.85, batch_size, dtype=np.float32)
        s_vec = rng.uniform(-2.0, 2.0, size=(batch_size, num_frames, style_dim)).astype(np.float32)
        s_mask = (rng.uniform(0.0, 1.0, size=(batch_size, num_frames, style_dim)) > 0.5).astype(np.float32)

        with torch.no_grad():
            pt_out = src_model(
                noisy_clip=torch.from_numpy(noisy),
                target_poses=torch.from_numpy(target),
                weight_mask=torch.from_numpy(wmask),
                denoise_progress=torch.from_numpy(prog),
                style_vec=torch.from_numpy(s_vec),
                style_mask=torch.from_numpy(s_mask),
            ).numpy()

        ort_out = sess.run(
            ["pred_clip"],
            {
                "noisy_clip": noisy,
                "target_poses": target,
                "weight_mask": wmask,
                "denoise_progress": prog,
                "style_vec": s_vec,
                "style_mask": s_mask,
            },
        )[0]

        diff = np.abs(pt_out - ort_out)
        max_err = float(diff.max())
        mean_err = float(diff.mean())
        worst_max = max(worst_max, max_err)
        worst_mean = max(worst_mean, mean_err)
        print(f"  shape=(B={batch_size}, N={num_frames:3d}) -> max_abs_diff={max_err:.6f}, mean_abs_diff={mean_err:.6f}")

    tol = 5e-3 if precision == "fp16" else 1e-4
    if worst_max > tol:
        raise RuntimeError(
            f"ONNX parity check exceeded tolerance ({tol}): worst_max={worst_max:.6f}, worst_mean={worst_mean:.6f}"
        )
    print(f"[Verify] PASS (worst_max={worst_max:.6f} <= {tol})")
    return worst_max, worst_mean


def export_checkpoint_to_onnx(
    ckpt_path: Path,
    out_dir: Path,
    data_pt: Optional[Path] = None,
    meta_json: Optional[Path] = None,
    precision: str = "fp16",
    opset: int = 17,
    verify: bool = True,
) -> Tuple[Path, Path]:
    """Exports a checkpoint into ``out_dir/model.onnx`` and ``out_dir/model_meta.json``."""
    t0 = time.perf_counter()
    device = torch.device("cpu")
    use_fp16 = precision.lower() == "fp16"

    print(f"[Export] Loading checkpoint {ckpt_path} on CPU...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta = _load_metadata_source(ckpt, data_pt=data_pt, meta_json=meta_json)

    # Load one untouched fp32 reference copy for verification, and one wrapper copy for export.
    ref_model = load_inbetweener_from_checkpoint(ckpt, device)
    export_src = load_inbetweener_from_checkpoint(ckpt, device)
    export_model = OnnxExportableInbetweener(export_src, use_fp16=use_fp16).eval()

    feat_dim = int(ckpt["feat_dim"])
    style_dim = int(ckpt["style_dim"])

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    meta_path = out_dir / "model_meta.json"

    dummy_b, dummy_n = 2, 48
    dummy_inputs = (
        torch.zeros((dummy_b, dummy_n, feat_dim), dtype=torch.float32),
        torch.zeros((dummy_b, dummy_n, feat_dim), dtype=torch.float32),
        torch.zeros((dummy_b, dummy_n, feat_dim), dtype=torch.float32),
        torch.full((dummy_b,), 0.5, dtype=torch.float32),
        torch.zeros((dummy_b, dummy_n, style_dim), dtype=torch.float32),
        torch.zeros((dummy_b, dummy_n, style_dim), dtype=torch.float32),
    )

    input_names = [
        "noisy_clip",
        "target_poses",
        "weight_mask",
        "denoise_progress",
        "style_vec",
        "style_mask",
    ]
    output_names = ["pred_clip"]
    dynamic_axes = {
        "noisy_clip": {0: "batch", 1: "frames"},
        "target_poses": {0: "batch", 1: "frames"},
        "weight_mask": {0: "batch", 1: "frames"},
        "denoise_progress": {0: "batch"},
        "style_vec": {0: "batch", 1: "frames"},
        "style_mask": {0: "batch", 1: "frames"},
        "pred_clip": {0: "batch", 1: "frames"},
    }

    print(f"[Export] Tracing ONNX graph (precision={precision}, opset={opset}) -> {onnx_path}")
    export_kwargs: Dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset,
        "do_constant_folding": True,
    }
    # PyTorch 2.6+ defaults to dynamo=True (which needs onnxscript); use portable TorchScript exporter.
    try:
        torch.onnx.export(export_model, dummy_inputs, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(export_model, dummy_inputs, str(onnx_path), **export_kwargs)

    # Ensure single self-contained ONNX file (no external .data sidecar) and validate graph structure.
    import onnx

    proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
    for sidecar in (onnx_path.with_suffix(".onnx.data"), Path(str(onnx_path) + ".data")):
        if sidecar.exists():
            sidecar.unlink()

    meta["export_format"] = "onnx_v1"
    meta["export_precision"] = precision.lower()
    meta["onnx_opset"] = int(opset)
    meta["source_ckpt"] = ckpt_path.name
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Emit a tiny 1-frame neutral rest-pose BVH so plug-and-play DCC plugins can spawn a reference rig offline.
    if "header_text" in meta and "channels" in meta:
        total_ch = sum(len(ch) for ch in meta["channels"])
        fps = float(meta.get("fps", 30.0))
        ref_bvh_path = out_dir / "reference_rig.bvh"
        zero_row = " ".join("0.00000" for _ in range(total_ch))
        ref_bvh_path.write_text(
            meta["header_text"].rstrip() + f"\nMOTION\nFrames: 1\nFrame Time: {1.0 / fps:.7f}\n{zero_row}\n",
            encoding="utf-8",
        )

    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)
    meta_kb = meta_path.stat().st_size / 1024
    print(f"[Export] Wrote {onnx_path} ({onnx_mb:.2f} MB) and {meta_path} ({meta_kb:.1f} KB) in {time.perf_counter() - t0:.1f}s")

    if verify:
        _verify_onnx_parity(ref_model, onnx_path, feat_dim=feat_dim, style_dim=style_dim, precision=precision.lower())

    return onnx_path, meta_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a trained KeyframeInbetweener checkpoint into a self-contained ONNX bundle (CPU-only)."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to trained checkpoint (.pt)")
    parser.add_argument(
        "--data_pt",
        type=Path,
        default=None,
        help="Path to preprocessed dataset (.pt) to extract compact skeleton/style metadata (~25 KB)",
    )
    parser.add_argument(
        "--meta_json",
        type=Path,
        default=None,
        help="Existing model_meta.json to reuse skeleton metadata (avoids loading multi-GB data_pt)",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("dist/model"),
        help="Output folder for model.onnx and model_meta.json",
    )
    parser.add_argument(
        "--precision",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Weight storage precision: fp16 (~33 MB mixed-precision, default) or fp32 (~67 MB)",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument("--no_verify", action="store_true", help="Skip CPU PyTorch-vs-ONNX parity check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_checkpoint_to_onnx(
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        data_pt=args.data_pt,
        meta_json=args.meta_json,
        precision=args.precision,
        opset=args.opset,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
