import math
from typing import Optional
import torch
import torch.nn as nn

"""
================================================================================
UPGRADE PROMPT — MIGRATING FROM OPTION B (FLAT) TO OPTION A (SKELETAL-TEMPORAL)
================================================================================
Copy/paste this prompt when ready to add body-part locking and quadruped support:

"Refactor model.py, preprocess_100style.py, and train.py from Option B (Flat
Temporal Transformer over [B, N, D_flat]) to Option A (Factorized
Skeletal-Temporal Transformer over [B, N, J, D_joint]):
1. Tokenize per joint: [root_rel_pos(3), rot6d(6), vel(3), contact(1),
   global_root_flag] + rest-pose offset embedding + optional joint-role text
   embedding.
2. Replace each AdaLNTransformerBlock with an alternating Spatial-Attention
   block (attending across J joints with a graph-distance bias matrix derived
   from the skeleton parent tree) followed by a Temporal-Attention block
   (attending across N frames per joint).
3. Update conditioning masks from [B, N, D_flat] to [B, N, J, D_joint] so
   animators can lock specific body parts (e.g., legs locked, upper body free)
   and batch variable-J skeletons (bipeds + quadrupeds) using joint padding masks."
================================================================================
"""


class SinusoidalWaveEncoder(nn.Module):
    """Encodes scalar values (frame index or denoising progress) into sine/cosine waves."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, scalar_values: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        # Geometric frequency bands let the network resolve both coarse and fine differences.
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=scalar_values.device) / max(half_dim - 1, 1)
        )
        wave_angles = scalar_values.unsqueeze(-1) * frequencies
        return torch.cat([torch.sin(wave_angles), torch.cos(wave_angles)], dim=-1)


class TemporalSelfAttention(nn.Module):
    """Explicit multi-head self-attention across animation frames (no hidden SDPA dispatch)."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        # Single linear layer projects each frame token into Query, Key, and Value vectors.
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        frame_tokens: torch.Tensor,                      # (B, N, d_model)
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B, N) True = padded/ignored frame
    ) -> torch.Tensor:
        batch_size, num_frames, d_model = frame_tokens.shape

        # Split projected Q, K, V across heads: each gets shape (B, n_heads, N, head_dim).
        qkv = self.qkv_proj(frame_tokens).reshape(batch_size, num_frames, 3, self.n_heads, self.head_dim)
        queries, keys, values = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Pairwise frame relevance scores: (B, n_heads, N_query, N_key).
        scores = torch.matmul(queries, keys.transpose(-2, -1)) * self.scale
        if frame_pad_mask is not None:
            # Block attention to padded frames beyond active clip length.
            scores = scores.masked_fill(frame_pad_mask[:, None, None, :], float("-inf"))

        # Softmax in FP32 for numerical stability, then blend Value vectors across frames.
        attn_weights = torch.softmax(scores.float(), dim=-1).to(values.dtype)
        context = torch.matmul(attn_weights, values)

        # Merge heads back into (B, N, d_model) and mix across heads via out_proj.
        merged = context.transpose(1, 2).reshape(batch_size, num_frames, d_model)
        return self.out_proj(merged)


class StyledTemporalBlock(nn.Module):
    """Refines frame tokens via cross-frame attention and per-frame pose MLP,
    both dynamically modulated by motion style and denoising progress (AdaLN-Zero)."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        # LayerNorm without fixed affine weights; scale/shift come dynamically from style + time.
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        # Bidirectional attention lets every frame read locked keyframes and neighboring poses.
        self.attn = TemporalSelfAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        # Per-frame MLP coordinates joints within a single pose (e.g., arms vs. legs).
        pose_mlp_hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, pose_mlp_hidden), nn.GELU(), nn.Linear(pose_mlp_hidden, d_model)
        )
        # Projects style + time into 6 modulation controls; zero-init starts block as identity.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        frame_tokens: torch.Tensor,
        style_time_cond: torch.Tensor,
        frame_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Unpack style/time scale, shift, and residual gate for attention and pose MLP.
        (
            temporal_attn_scale,
            temporal_attn_shift,
            temporal_attn_gate,
            pose_mlp_scale,
            pose_mlp_shift,
            pose_mlp_gate,
        ) = self.ada(style_time_cond).unsqueeze(1).chunk(6, dim=-1)

        # 1. Cross-frame temporal pass: ignore padded frames beyond active clip length.
        styled_for_attn = self.norm1(frame_tokens) * (1.0 + temporal_attn_scale) + temporal_attn_shift
        cross_frame_context = self.attn(styled_for_attn, frame_pad_mask=frame_pad_mask)
        frame_tokens = frame_tokens + temporal_attn_gate * cross_frame_context

        # 2. Per-frame pose pass: refine full-body joint coordination in the requested style.
        styled_for_pose = self.norm2(frame_tokens) * (1.0 + pose_mlp_scale) + pose_mlp_shift
        frame_tokens = frame_tokens + pose_mlp_gate * self.mlp(styled_for_pose)
        if frame_pad_mask is not None:
            frame_tokens = frame_tokens.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)
        return frame_tokens


class KeyframeInbetweener(nn.Module):
    """Generates clean in-betweened character animation from noisy clips,
    locked keyframes, and a motion style via Conditional Flow Matching."""

    def __init__(
        self,
        feat_dim: int,
        num_styles: int,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
    ):
        super().__init__()
        self.num_styles = num_styles
        # Extra style slot used as "unconditional / no style" for Classifier-Free Guidance.
        self.null_style_id = num_styles

        # Packs [noisy_clip, masked_keyframes, locked_mask] per frame into a d_model token.
        self.in_proj = nn.Linear(feat_dim * 3, d_model)
        # Stamps each frame token with its timeline index (0..num_frames-1).
        self.pos_embed = SinusoidalWaveEncoder(d_model)
        # Maps scalar denoising progress (0=noise -> 1=clean) into the shared conditioning space.
        self.time_embed = nn.Sequential(
            SinusoidalWaveEncoder(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Learnable vector per locomotion style (plus 1 null slot for CFG).
        self.style_embed = nn.Embedding(num_styles + 1, d_model)
        self.blocks = nn.ModuleList([StyledTemporalBlock(d_model, n_heads) for _ in range(n_layers)])
        # Final normalization and projection back to [root_pos, rot6d, foot_contacts].
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, feat_dim)

    def forward(
        self,
        noisy_clip: torch.Tensor,                      # (B, N, D) current noisy animation draft
        keyframe_poses: torch.Tensor,                  # (B, N, D) clean anchor poses (zeroed where unlocked)
        locked_mask: torch.Tensor,                     # (B, N, D) 1 = locked keyframe channel, 0 = generate
        denoise_progress: torch.Tensor,                # (B,)      flow progress in [0, 1] (0=noise, 1=clean)
        style_id: torch.Tensor,                        # (B,)      style index (or null_style_id for CFG)
        frame_pad_mask: Optional[torch.Tensor] = None, # (B, N)    True = padded/ignored frame beyond clip end
    ) -> torch.Tensor:
        _, num_frames, _ = noisy_clip.shape

        # Combine current noisy draft, masked keyframe targets, and lock indicators per frame.
        frame_inputs = torch.cat([noisy_clip, keyframe_poses * locked_mask, locked_mask], dim=-1)
        frame_tokens = self.in_proj(frame_inputs)

        # Inject timeline frame order so attention knows distances between keyframes.
        timeline_indices = torch.arange(num_frames, device=noisy_clip.device, dtype=noisy_clip.dtype)
        frame_tokens = frame_tokens + self.pos_embed(timeline_indices).unsqueeze(0)
        if frame_pad_mask is not None:
            frame_tokens = frame_tokens.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)

        # Build clip-wide conditioning from denoising stage (scaled 0..1000) and style.
        style_time_cond = self.time_embed(denoise_progress * 1000.0) + self.style_embed(style_id)
        for temporal_block in self.blocks:
            frame_tokens = temporal_block(frame_tokens, style_time_cond, frame_pad_mask=frame_pad_mask)

        # Decode refined frame tokens into the predicted clean normalized animation clip.
        pred_clip = self.out_proj(self.out_norm(frame_tokens))
        if frame_pad_mask is not None:
            pred_clip = pred_clip.masked_fill(frame_pad_mask.unsqueeze(-1), 0.0)
        return pred_clip