import math
from collections import deque
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# Per-joint feature layout: [rot6d(6), root_pos(3), contact(1)] = 10 channels.
JOINT_FEAT_DIM = 10
JOINT_META_DIM = 8  # [local_offset(3), rest_world_pos(3), is_root(1), is_foot(1)]


def compute_skeleton_graph_distances(
    parents: List[int], max_dist: int = 8
) -> torch.Tensor:
    """Computes (J, J) hop distances on the skeleton tree so nearby bones attend more strongly."""
    num_joints = len(parents)
    adjacency: List[List[int]] = [[] for _ in range(num_joints)]
    for joint_idx, parent_idx in enumerate(parents):
        if parent_idx >= 0:
            adjacency[joint_idx].append(parent_idx)
            adjacency[parent_idx].append(joint_idx)

    # Run BFS from each joint to measure kinematic chain distance between every bone pair.
    dist_matrix = torch.full((num_joints, num_joints), max_dist, dtype=torch.long)
    for start_joint in range(num_joints):
        dist_matrix[start_joint, start_joint] = 0
        queue = deque([(start_joint, 0)])
        while queue:
            cur_joint, cur_dist = queue.popleft()
            if cur_dist >= max_dist:
                continue
            for neighbor in adjacency[cur_joint]:
                if dist_matrix[start_joint, neighbor] > cur_dist + 1:
                    dist_matrix[start_joint, neighbor] = cur_dist + 1
                    queue.append((neighbor, cur_dist + 1))
    return dist_matrix


def build_joint_metadata(
    parents: List[int],
    offsets_m: torch.Tensor,      # (J, 3) meters
    foot_indices: List[int],
) -> torch.Tensor:
    """Builds skeleton-agnostic (J, 8) descriptors so the network knows each bone's role and side."""
    num_joints = len(parents)
    offsets_float = offsets_m.float()

    # Accumulate rest-pose offsets down the parent tree to separate left/right and upper/lower bones.
    rest_world_pos = torch.zeros((num_joints, 3), dtype=torch.float32, device=offsets_float.device)
    for joint_idx, parent_idx in enumerate(parents):
        if parent_idx >= 0:
            rest_world_pos[joint_idx] = rest_world_pos[parent_idx] + offsets_float[joint_idx]

    is_root = torch.zeros((num_joints, 1), dtype=torch.float32, device=offsets_float.device)
    for joint_idx, parent_idx in enumerate(parents):
        if parent_idx < 0:
            is_root[joint_idx, 0] = 1.0

    is_foot = torch.zeros((num_joints, 1), dtype=torch.float32, device=offsets_float.device)
    for foot_joint_idx in foot_indices:
        if 0 <= foot_joint_idx < num_joints:
            is_foot[foot_joint_idx, 0] = 1.0

    return torch.cat([offsets_float, rest_world_pos, is_root, is_foot], dim=-1)


def pack_flat_to_joint_tokens(
    flat_motion: torch.Tensor,    # (..., 3 + 6J + C)
    num_joints: int,
    foot_indices: List[int],
) -> torch.Tensor:
    """Reshapes flat frame vectors into per-joint tokens (..., J, 10) without losing information."""
    leading_shape = flat_motion.shape[:-1]
    joint_tokens = torch.zeros(
        (*leading_shape, num_joints, JOINT_FEAT_DIM),
        dtype=flat_motion.dtype,
        device=flat_motion.device,
    )

    # Place each joint's 6D rotation in channels 0..5, root XYZ on joint 0, and contacts on foot joints.
    rot6d_end = 3 + 6 * num_joints
    joint_tokens[..., :, 0:6] = flat_motion[..., 3:rot6d_end].reshape(*leading_shape, num_joints, 6)
    joint_tokens[..., 0, 6:9] = flat_motion[..., 0:3]
    for contact_col, foot_joint_idx in enumerate(foot_indices):
        joint_tokens[..., foot_joint_idx, 9] = flat_motion[..., rot6d_end + contact_col]
    return joint_tokens


def unpack_joint_tokens_to_flat(
    joint_tokens: torch.Tensor,   # (..., J, 10)
    foot_indices: List[int],
) -> torch.Tensor:
    """Converts per-joint tokens (..., J, 10) back to flat (..., 3 + 6J + C) for FK and BVH export."""
    leading_shape = joint_tokens.shape[:-2]
    num_joints = joint_tokens.shape[-2]
    root_pos = joint_tokens[..., 0, 6:9]
    rot6d_flat = joint_tokens[..., :, 0:6].reshape(*leading_shape, 6 * num_joints)
    contacts = torch.stack(
        [joint_tokens[..., foot_joint_idx, 9] for foot_joint_idx in foot_indices], dim=-1
    )
    return torch.cat([root_pos, rot6d_flat, contacts], dim=-1)


class SinusoidalWaveEncoder(nn.Module):
    """Encodes scalar values (frame index or denoising progress) into multi-frequency waves."""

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


class SpatialSelfAttention(nn.Module):
    """Lets all joints inside a single frame coordinate using skeleton tree distance bias."""

    def __init__(self, d_model: int, n_heads: int, max_graph_dist: int = 8):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.max_graph_dist = max_graph_dist

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # Learnable per-head bias by hop distance lets heads specialize in local chains or full-body balance.
        self.graph_dist_bias = nn.Embedding(max_graph_dist + 1, n_heads)

    def forward(
        self,
        joint_tokens: torch.Tensor,                      # (B*N, J, d_model)
        graph_dist_matrix: torch.Tensor,                 # (J, J) or (B, J, J) long hop distances
        joint_pad_mask: Optional[torch.Tensor] = None,   # (B*N, J) True = padded/unused joint
    ) -> torch.Tensor:
        batch_frames, num_joints, d_model = joint_tokens.shape
        qkv = self.qkv_proj(joint_tokens).reshape(batch_frames, num_joints, 3, self.n_heads, self.head_dim)
        queries, keys, values = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Build float additive bias from skeleton hop distances + optional padded-joint blocking.
        clamped_dist = graph_dist_matrix.clamp(0, self.max_graph_dist)
        if clamped_dist.ndim == 2:
            attn_bias = self.graph_dist_bias(clamped_dist).permute(2, 0, 1).unsqueeze(0).to(queries.dtype)
        else:
            # Broadcast per-clip graph distance across frames when batching mixed skeletons.
            frames_per_clip = batch_frames // clamped_dist.shape[0]
            attn_bias = self.graph_dist_bias(clamped_dist).permute(0, 3, 1, 2).to(queries.dtype)
            attn_bias = attn_bias.repeat_interleave(frames_per_clip, dim=0)

        if joint_pad_mask is not None:
            pad_bias = torch.zeros(
                (batch_frames, 1, 1, num_joints), dtype=queries.dtype, device=queries.device
            ).masked_fill(joint_pad_mask[:, None, None, :], float("-inf"))
            attn_bias = attn_bias + pad_bias

        # Force exact MATH SDPA to avoid the Windows PyTorch cu128 Flash/Efficient backward inf-grad bug.
        with sdpa_kernel(SDPBackend.MATH):
            context = F.scaled_dot_product_attention(queries, keys, values, attn_mask=attn_bias)
        merged = context.transpose(1, 2).reshape(batch_frames, num_joints, d_model)
        return self.out_proj(merged)


class TemporalSelfAttention(nn.Module):
    """Traces one joint across frames with a learnable relative time-distance bias so adjacent
    frames lock tightly onto keyframes and curve smoothly into them."""

    def __init__(self, d_model: int, n_heads: int, max_time_dist: int = 16):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.max_time_dist = max_time_dist

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # Signed relative bias [-max_time_dist, +max_time_dist] lets heads separate anticipation & follow-through.
        self.rel_time_bias = nn.Embedding(2 * max_time_dist + 1, n_heads)

    def forward(
        self,
        frame_tokens: torch.Tensor,                      # (B*J, N, d_model)
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B*J, N) True = padded/ignored frame
    ) -> torch.Tensor:
        batch_joints, num_frames, d_model = frame_tokens.shape
        qkv = self.qkv_proj(frame_tokens).reshape(batch_joints, num_frames, 3, self.n_heads, self.head_dim)
        queries, keys, values = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Build (1, H, N, N) relative frame-distance bias so t-1 and t+1 strongly read keyframe t.
        frame_idx = torch.arange(num_frames, device=frame_tokens.device)
        rel_delta = (frame_idx[None, :] - frame_idx[:, None]).clamp(-self.max_time_dist, self.max_time_dist)
        attn_bias = self.rel_time_bias(rel_delta + self.max_time_dist).permute(2, 0, 1).unsqueeze(0).to(queries.dtype)

        if frame_pad_mask is not None:
            pad_bias = torch.zeros(
                (batch_joints, 1, 1, num_frames), dtype=queries.dtype, device=queries.device
            ).masked_fill(frame_pad_mask[:, None, None, :], float("-inf"))
            attn_bias = attn_bias + pad_bias

        # Force exact MATH SDPA to avoid the Windows PyTorch cu128 Flash/Efficient backward inf-grad bug.
        with sdpa_kernel(SDPBackend.MATH):
            context = F.scaled_dot_product_attention(queries, keys, values, attn_mask=attn_bias)
        merged = context.transpose(1, 2).reshape(batch_joints, num_frames, d_model)
        return self.out_proj(merged)


class StyledSkeletalTemporalBlock(nn.Module):
    """Alternates Spatial Attention (across joints), Temporal Attention (across frames), and a joint MLP,
    all dynamically modulated by motion style and denoising progress (AdaLN-Zero)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 3.0,
        max_graph_dist: int = 8,
        max_time_dist: int = 16,
    ):
        super().__init__()
        self.spatial_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.spatial_attn = SpatialSelfAttention(d_model, n_heads, max_graph_dist=max_graph_dist)

        self.temporal_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.temporal_attn = TemporalSelfAttention(d_model, n_heads, max_time_dist=max_time_dist)

        self.mlp_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        mlp_hidden = int(d_model * mlp_ratio)
        self.joint_mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden), nn.GELU(), nn.Linear(mlp_hidden, d_model)
        )

        # Style + progress produce 9 modulation controls (scale/shift/gate x 3); zero-init starts as identity.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        tokens: torch.Tensor,                            # (B, N, J, d_model)
        style_time_cond: torch.Tensor,                   # (B, d_model)
        graph_dist_matrix: torch.Tensor,                 # (J, J) or (B, J, J)
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B, N)
        joint_pad_mask: Optional[torch.Tensor] = None,   # (B, J)
    ) -> torch.Tensor:
        batch_size, num_frames, num_joints, d_model = tokens.shape
        (
            spatial_scale,
            spatial_shift,
            spatial_gate,
            temporal_scale,
            temporal_shift,
            temporal_gate,
            mlp_scale,
            mlp_shift,
            mlp_gate,
        ) = self.ada(style_time_cond).view(batch_size, 1, 1, 9 * d_model).chunk(9, dim=-1)

        # 1. Spatial pass: coordinate joints within each frame along the skeleton hierarchy.
        spatial_in = self.spatial_norm(tokens) * (1.0 + spatial_scale) + spatial_shift
        spatial_flat = spatial_in.reshape(batch_size * num_frames, num_joints, d_model)
        joint_pad_flat = (
            joint_pad_mask.unsqueeze(1).expand(batch_size, num_frames, num_joints).reshape(batch_size * num_frames, num_joints)
            if joint_pad_mask is not None
            else None
        )
        spatial_ctx = self.spatial_attn(spatial_flat, graph_dist_matrix, joint_pad_mask=joint_pad_flat)
        tokens = tokens + spatial_gate * spatial_ctx.reshape(batch_size, num_frames, num_joints, d_model)

        # 2. Temporal pass: smooth each joint's trajectory across frames toward locked/guided keyframes.
        temporal_in = self.temporal_norm(tokens) * (1.0 + temporal_scale) + temporal_shift
        temporal_flat = temporal_in.transpose(1, 2).reshape(batch_size * num_joints, num_frames, d_model)
        frame_pad_flat = (
            frame_pad_mask.unsqueeze(1).expand(batch_size, num_joints, num_frames).reshape(batch_size * num_joints, num_frames)
            if frame_pad_mask is not None
            else None
        )
        temporal_ctx = self.temporal_attn(temporal_flat, frame_pad_mask=frame_pad_flat)
        temporal_ctx = temporal_ctx.reshape(batch_size, num_joints, num_frames, d_model).transpose(1, 2)
        tokens = tokens + temporal_gate * temporal_ctx

        # 3. Per-joint refinement MLP + zero out padded frames/joints so padding never leaks noise.
        mlp_in = self.mlp_norm(tokens) * (1.0 + mlp_scale) + mlp_shift
        tokens = tokens + mlp_gate * self.joint_mlp(mlp_in)
        if frame_pad_mask is not None:
            tokens = tokens.masked_fill(frame_pad_mask[:, :, None, None], 0.0)
        if joint_pad_mask is not None:
            tokens = tokens.masked_fill(joint_pad_mask[:, None, :, None], 0.0)
        return tokens


class KeyframeInbetweener(nn.Module):
    """Factorized Skeletal-Temporal Flow Matching Transformer over (B, N, J, D_joint) tokens
    with native continuous per-joint constraint weights and skeleton graph attention."""

    def __init__(
        self,
        num_styles: int,
        joint_feat_dim: int = JOINT_FEAT_DIM,
        joint_meta_dim: int = JOINT_META_DIM,
        d_model: int = 192,
        n_layers: int = 5,
        n_heads: int = 6,
        mlp_ratio: float = 3.0,
        max_graph_dist: int = 8,
        max_time_dist: int = 16,
    ):
        super().__init__()
        self.num_styles = num_styles
        self.joint_feat_dim = joint_feat_dim
        self.joint_meta_dim = joint_meta_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.max_graph_dist = max_graph_dist
        self.max_time_dist = max_time_dist
        # Extra style slot used as "unconditional / no style" for Classifier-Free Guidance.
        self.null_style_id = num_styles

        # Packs [noisy_joint, active_target_joint, continuous_weight] per (frame, joint) into a token.
        self.joint_in_proj = nn.Linear(joint_feat_dim * 3, d_model)
        # Embeds rest-pose offset, world rest position, and root/foot flags so every bone has identity.
        self.joint_meta_proj = nn.Sequential(
            nn.Linear(joint_meta_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Stamps each frame with its timeline position so temporal attention knows keyframe spacing.
        self.pos_embed = SinusoidalWaveEncoder(d_model)
        # Maps scalar flow progress (0=noise -> 1=clean) into the shared AdaLN conditioning vector.
        self.time_embed = nn.Sequential(
            SinusoidalWaveEncoder(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.style_embed = nn.Embedding(num_styles + 1, d_model)

        self.blocks = nn.ModuleList(
            [
                StyledSkeletalTemporalBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_ratio=mlp_ratio,
                    max_graph_dist=max_graph_dist,
                    max_time_dist=max_time_dist,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, joint_feat_dim)

    def forward(
        self,
        noisy_joints: torch.Tensor,                      # (B, N, J, 10) current flow state
        target_joints: torch.Tensor,                     # (B, N, J, 10) keyframe/guide pose
        joint_weights: torch.Tensor,                     # (B, N, J, 10) continuous weights in [0, 1]
        denoise_progress: torch.Tensor,                  # (B,) flow progress in [0, 1]
        style_id: torch.Tensor,                          # (B,) style index (or null_style_id)
        joint_metadata: torch.Tensor,                    # (J, 8) or (B, J, 8) static bone descriptors
        graph_dist_matrix: torch.Tensor,                 # (J, J) or (B, J, J) tree hop distances
        frame_pad_mask: Optional[torch.Tensor] = None,   # (B, N) True = padded frame
        joint_pad_mask: Optional[torch.Tensor] = None,   # (B, J) True = padded joint
    ) -> torch.Tensor:
        _, num_frames, _, _ = noisy_joints.shape

        # Keep target pose undistorted whenever w > 0 so soft weights don't shrink rotation vectors.
        has_constraint = (joint_weights > 1e-4).to(noisy_joints.dtype)
        token_inputs = torch.cat([noisy_joints, target_joints * has_constraint, joint_weights], dim=-1)
        tokens = self.joint_in_proj(token_inputs)

        # Add static skeleton identity (bone offset, rest position, role) and timeline index waves.
        meta_emb = self.joint_meta_proj(joint_metadata.to(tokens.dtype))
        if meta_emb.ndim == 2:
            tokens = tokens + meta_emb[None, None, :, :]
        else:
            tokens = tokens + meta_emb[:, None, :, :]

        timeline_indices = torch.arange(num_frames, device=noisy_joints.device, dtype=noisy_joints.dtype)
        tokens = tokens + self.pos_embed(timeline_indices)[None, :, None, :]

        if frame_pad_mask is not None:
            tokens = tokens.masked_fill(frame_pad_mask[:, :, None, None], 0.0)
        if joint_pad_mask is not None:
            tokens = tokens.masked_fill(joint_pad_mask[:, None, :, None], 0.0)

        # Combine denoising stage and locomotion style into one AdaLN-Zero control vector per clip.
        style_time_cond = self.time_embed(denoise_progress * 1000.0) + self.style_embed(style_id)
        for block in self.blocks:
            tokens = block(
                tokens,
                style_time_cond,
                graph_dist_matrix=graph_dist_matrix,
                frame_pad_mask=frame_pad_mask,
                joint_pad_mask=joint_pad_mask,
            )

        pred_joints = self.out_proj(self.out_norm(tokens))
        if frame_pad_mask is not None:
            pred_joints = pred_joints.masked_fill(frame_pad_mask[:, :, None, None], 0.0)
        if joint_pad_mask is not None:
            pred_joints = pred_joints.masked_fill(joint_pad_mask[:, None, :, None], 0.0)
        return pred_joints
