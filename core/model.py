import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class SinusoidalWaveEncoder(nn.Module):
    """Encodes scalar values (frame index or denoising progress) into sine/cosine waves."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, scalar_values: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=scalar_values.device) / max(half_dim - 1, 1)
        )
        wave_angles = scalar_values.unsqueeze(-1) * frequencies
        return torch.cat([torch.sin(wave_angles), torch.cos(wave_angles)], dim=-1)


class TemporalSelfAttention(nn.Module):
    """Multi-head full-body attention across frames with signed relative time-distance bias
    so neighboring frames lock smoothly into keyframes without snapping."""

    def __init__(self, d_model: int, n_heads: int, max_time_dist: int = 16):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_time_dist = max_time_dist

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # Signed relative bias [-max_time_dist, +max_time_dist] lets heads separate anticipation & follow-through.
        self.rel_time_bias = nn.Embedding(2 * max_time_dist + 1, n_heads)

    def forward(
        self,
        frame_tokens: torch.Tensor,                      # (B, N, d_model)
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B, N) True = padded/ignored frame
    ) -> torch.Tensor:
        batch_size, num_frames, d_model = frame_tokens.shape
        qkv = self.qkv_proj(frame_tokens).reshape(batch_size, num_frames, 3, self.n_heads, self.head_dim)
        queries, keys, values = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Build (1, H, N, N) relative frame-distance bias so t-1 and t+1 strongly read keyframe t.
        frame_idx = torch.arange(num_frames, device=frame_tokens.device)
        rel_delta = (frame_idx[None, :] - frame_idx[:, None]).clamp(-self.max_time_dist, self.max_time_dist)
        attn_bias = self.rel_time_bias(rel_delta + self.max_time_dist).permute(2, 0, 1).unsqueeze(0).to(queries.dtype)

        if frame_pad_mask is not None:
            pad_bias = torch.zeros(
                (batch_size, 1, 1, num_frames), dtype=queries.dtype, device=queries.device
            ).masked_fill(frame_pad_mask[:, None, None, :], float("-inf"))
            attn_bias = attn_bias + pad_bias

        # Force exact MATH SDPA to avoid the Windows PyTorch cu128 Flash/Efficient backward inf-grad bug.
        with sdpa_kernel(SDPBackend.MATH):
            context = F.scaled_dot_product_attention(queries, keys, values, attn_mask=attn_bias)
        merged = context.transpose(1, 2).reshape(batch_size, num_frames, d_model)
        return self.out_proj(merged)


class StyledTemporalBlock(nn.Module):
    """Refines full-body frame tokens via cross-frame attention and per-frame pose MLP,
    dynamically modulated by motion style and denoising progress (AdaLN-Zero)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        max_time_dist: int = 16,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = TemporalSelfAttention(d_model, n_heads, max_time_dist=max_time_dist)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        pose_mlp_hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, pose_mlp_hidden), nn.GELU(), nn.Linear(pose_mlp_hidden, d_model)
        )

        # Style + progress produce 6 modulation controls (scale/shift/gate x 2); zero-init starts as identity.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        frame_tokens: torch.Tensor,                      # (B, N, d_model)
        style_time_cond: torch.Tensor,                   # (B, d_model)
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B, N)
    ) -> torch.Tensor:
        (
            temporal_attn_scale,
            temporal_attn_shift,
            temporal_attn_gate,
            pose_mlp_scale,
            pose_mlp_shift,
            pose_mlp_gate,
        ) = self.ada(style_time_cond).unsqueeze(1).chunk(6, dim=-1)

        # 1. Cross-frame temporal pass: coordinate whole-body walk phase and keyframe curves.
        styled_for_attn = self.norm1(frame_tokens) * (1.0 + temporal_attn_scale) + temporal_attn_shift
        cross_frame_context = self.attn(styled_for_attn, frame_pad_mask=frame_pad_mask)
        frame_tokens = frame_tokens + temporal_attn_gate * cross_frame_context

        # 2. Per-frame pose MLP: coordinate all 23 joints coherently within each frame.
        styled_for_pose = self.norm2(frame_tokens) * (1.0 + pose_mlp_scale) + pose_mlp_shift
        frame_tokens = frame_tokens + pose_mlp_gate * self.mlp(styled_for_pose)
        if frame_pad_mask is not None:
            frame_tokens = frame_tokens.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)
        return frame_tokens


class KeyframeInbetweener(nn.Module):
    """Flat Temporal Flow Matching Transformer over (B, N, D_flat) full-body tokens
    with native continuous per-channel constraint weights and relative temporal attention."""

    def __init__(
        self,
        feat_dim: int,
        num_styles: int,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        mlp_ratio: float = 4.0,
        max_time_dist: int = 16,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_styles = num_styles
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.max_time_dist = max_time_dist
        # Extra style slot used as "unconditional / no style" for Classifier-Free Guidance.
        self.null_style_id = num_styles

        # Packs [noisy_clip, active_target_poses, continuous_weights] per frame into one pose token.
        self.in_proj = nn.Linear(feat_dim * 3, d_model)
        self.pos_embed = SinusoidalWaveEncoder(d_model)
        self.time_embed = nn.Sequential(
            SinusoidalWaveEncoder(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.style_embed = nn.Embedding(num_styles + 1, d_model)
        self.blocks = nn.ModuleList(
            [
                StyledTemporalBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_ratio=mlp_ratio,
                    max_time_dist=max_time_dist,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, feat_dim)

    def forward(
        self,
        noisy_clip: torch.Tensor,                        # (B, N, D) current flow state
        target_poses: torch.Tensor,                      # (B, N, D) keyframe/guide poses
        weight_mask: torch.Tensor,                       # (B, N, D) continuous weights in [0, 1]
        denoise_progress: torch.Tensor,                  # (B,) flow progress in [0, 1]
        style_id: torch.Tensor,                          # (B,) style index (or null_style_id)
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B, N) True = padded/ignored frame
    ) -> torch.Tensor:
        _, num_frames, _ = noisy_clip.shape

        # Keep target pose undistorted whenever w > 0 so soft weights don't shrink rotation vectors.
        has_constraint = (weight_mask > 1e-4).to(noisy_clip.dtype)
        frame_inputs = torch.cat([noisy_clip, target_poses * has_constraint, weight_mask], dim=-1)
        frame_tokens = self.in_proj(frame_inputs)

        timeline_indices = torch.arange(num_frames, device=noisy_clip.device, dtype=noisy_clip.dtype)
        frame_tokens = frame_tokens + self.pos_embed(timeline_indices).unsqueeze(0)
        if frame_pad_mask is not None:
            frame_tokens = frame_tokens.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)

        # Combine denoising stage and locomotion style into one AdaLN-Zero control vector per clip.
        style_time_cond = self.time_embed(denoise_progress * 1000.0) + self.style_embed(style_id)
        for temporal_block in self.blocks:
            frame_tokens = temporal_block(frame_tokens, style_time_cond, frame_pad_mask=frame_pad_mask)

        pred_clip = self.out_proj(self.out_norm(frame_tokens))
        if frame_pad_mask is not None:
            pred_clip = pred_clip.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)
        return pred_clip
