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
        style_time_cond: torch.Tensor,                   # (B, d_model) or (B, N, d_model)
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B, N)
    ) -> torch.Tensor:
        cond = style_time_cond.unsqueeze(1) if style_time_cond.ndim == 2 else style_time_cond
        (
            temporal_attn_scale,
            temporal_attn_shift,
            temporal_attn_gate,
            pose_mlp_scale,
            pose_mlp_shift,
            pose_mlp_gate,
        ) = self.ada(cond).chunk(6, dim=-1)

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


class FourierMotionStyleEncoder(nn.Module):
    """Multi-frequency Fourier + LayerNorm motion style encoder matched in scale to time_embed.

    Encodes each continuous axis z_k with [z_k, sin(w*z_k), cos(w*z_k)] (strictly zeroed when
    mask_k == 0) alongside the active mask indicator, then normalizes and scales output so style
    conditioning carries equal weight to denoising time inside AdaLN-Zero from epoch 1.
    """

    def __init__(self, style_dim: int, d_model: int, num_freqs: int = 4):
        super().__init__()
        self.style_dim = style_dim
        self.num_freqs = num_freqs
        freqs = torch.tensor([0.5 * (2.0 ** i) for i in range(num_freqs)], dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = style_dim * (2 + 2 * num_freqs)
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # LayerNorm(384) has norm ~19.6; scale=0.45 yields norm ~8.8 matching time_embed (~7-10).
        self.out_scale = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))

    def forward(self, style_vec: torch.Tensor, style_mask: torch.Tensor) -> torch.Tensor:
        masked_vec = style_vec * style_mask
        angles = masked_vec.unsqueeze(-1) * self.freqs.to(dtype=masked_vec.dtype)
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        # Zero Fourier cos(0)=1 terms on inactive/auto axes so mask==0 contributes zero signal.
        fourier = (fourier * style_mask.unsqueeze(-1)).reshape(*style_vec.shape[:-1], -1)
        features = torch.cat([masked_vec, fourier, style_mask], dim=-1)
        return self.net(features) * self.out_scale


class FourierEffectorEncoder(nn.Module):
    """Multi-frequency Fourier spatial encoder for sparse 3D world-space end-effector handles.

    Encodes each canonical 3D handle target (x, y - 1.0, z) with [pos, sin(w*pos), cos(w*pos)]
    (strictly zeroed when weight <= 1e-4) alongside its continuous weight w in [0, 1].
    Frames with no active handles output exact 0.0 so pure pose in-betweening is unaffected.
    """

    def __init__(self, num_effectors: int, d_model: int, num_freqs: int = 3):
        super().__init__()
        self.num_effectors = num_effectors
        self.num_freqs = num_freqs
        freqs = torch.tensor([0.5 * (3.0 ** i) for i in range(num_freqs)], dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("y_center", torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32), persistent=False)
        per_eff_dim = 3 * (1 + 2 * num_freqs) + 1
        self.net = nn.Sequential(
            nn.Linear(num_effectors * per_eff_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.out_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(
        self,
        effector_targets: torch.Tensor,   # (B, N, E, 3) canonical meters
        effector_weights: torch.Tensor,   # (B, N, E) continuous weights in [0, 1]
    ) -> torch.Tensor:
        dtype = effector_targets.dtype
        active = (effector_weights > 1e-4).to(dtype)
        centered = effector_targets - self.y_center.to(dtype=dtype)
        masked_pos = centered * active.unsqueeze(-1)

        angles = masked_pos.unsqueeze(-1) * self.freqs.to(dtype=dtype)
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        fourier = (fourier * active.unsqueeze(-1).unsqueeze(-1)).reshape(*effector_targets.shape[:-1], -1)

        per_eff = torch.cat([masked_pos, fourier, effector_weights.unsqueeze(-1)], dim=-1)
        flat = per_eff.reshape(*effector_targets.shape[:-2], -1)
        has_any = (active.amax(dim=-1, keepdim=True) > 0.5).to(dtype)
        return self.net(flat) * self.out_scale * has_any


class KeyframeInbetweener(nn.Module):
    """Flat Temporal Flow Matching Transformer over (B, N, D_flat) full-body tokens
    with native continuous per-channel constraint weights, relative temporal attention,
    continuous masked Fourier motion-style conditioning, and optional sparse 3D effector handles."""

    def __init__(
        self,
        feat_dim: int,
        style_dim: int = 11,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        mlp_ratio: float = 4.0,
        max_time_dist: int = 16,
        num_effectors: int = 0,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.style_dim = style_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.max_time_dist = max_time_dist
        self.num_effectors = int(num_effectors)

        # Packs [noisy_clip, active_target_poses, continuous_weights] per frame into one pose token.
        self.in_proj = nn.Linear(feat_dim * 3, d_model)
        self.effector_encoder = (
            FourierEffectorEncoder(self.num_effectors, d_model) if self.num_effectors > 0 else None
        )
        self.pos_embed = SinusoidalWaveEncoder(d_model)
        self.time_embed = nn.Sequential(
            SinusoidalWaveEncoder(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.style_encoder = FourierMotionStyleEncoder(style_dim, d_model)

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
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B, N) True = padded/ignored frame
        style_vec: Optional[torch.Tensor] = None,        # (B, K) or (B, N, K) continuous motion style coords
        style_mask: Optional[torch.Tensor] = None,       # (B, K) or (B, N, K) active mask in [0, 1]
        effector_targets: Optional[torch.Tensor] = None, # (B, N, E, 3) canonical 3D handle coords (m)
        effector_weights: Optional[torch.Tensor] = None, # (B, N, E) continuous handle weights in [0, 1]
    ) -> torch.Tensor:
        batch_size, num_frames, _ = noisy_clip.shape

        # Keep target pose undistorted whenever w > 0 so soft weights don't shrink rotation vectors.
        has_constraint = (weight_mask > 1e-4).to(noisy_clip.dtype)
        frame_inputs = torch.cat([noisy_clip, target_poses * has_constraint, weight_mask], dim=-1)
        frame_tokens = self.in_proj(frame_inputs)

        if (
            self.effector_encoder is not None
            and effector_targets is not None
            and effector_weights is not None
        ):
            frame_tokens = frame_tokens + self.effector_encoder(
                effector_targets.to(noisy_clip.dtype), effector_weights.to(noisy_clip.dtype)
            )

        timeline_indices = torch.arange(num_frames, device=noisy_clip.device, dtype=noisy_clip.dtype)
        frame_tokens = frame_tokens + self.pos_embed(timeline_indices).unsqueeze(0)
        if frame_pad_mask is not None:
            frame_tokens = frame_tokens.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)

        # Combine denoising stage and motion style (clip-level or per-frame) into AdaLN-Zero control.
        if style_vec is None or style_mask is None:
            zeros = noisy_clip.new_zeros((batch_size, self.style_dim))
            style_vec = zeros if style_vec is None else style_vec
            style_mask = zeros if style_mask is None else style_mask
        style_cond = self.style_encoder(style_vec.to(noisy_clip.dtype), style_mask.to(noisy_clip.dtype))

        time_cond = self.time_embed(denoise_progress * 1000.0)
        style_time_cond = (time_cond.unsqueeze(1) + style_cond) if style_cond.ndim == 3 else (time_cond + style_cond)
        for temporal_block in self.blocks:
            frame_tokens = temporal_block(frame_tokens, style_time_cond, frame_pad_mask=frame_pad_mask)

        pred_clip = self.out_proj(self.out_norm(frame_tokens))
        if frame_pad_mask is not None:
            pred_clip = pred_clip.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)
        return pred_clip
