from dataclasses import dataclass
import math
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation


@dataclass
class BVHData:
    header_text: str            # Exact HIERARCHY block for lossless BVH export
    joint_names: List[str]
    parents: np.ndarray         # (J,) int, root = -1
    offsets: np.ndarray         # (J, 3) float32 (raw BVH units)
    channels: List[List[str]]   # Per-joint channel names
    rot_orders: List[str]       # e.g. 'ZXY', 'YXZ' (intrinsic uppercase for SciPy)
    frame_time: float
    root_pos: np.ndarray        # (F, 3) float32 (raw BVH units)
    local_rots: np.ndarray      # (F, J, 3, 3) float32 rotation matrices


def _axis_order_from_channels(channel_names: List[str]) -> str:
    axis_order = "".join(channel[0].upper() for channel in channel_names if "rotation" in channel.lower())
    if len(axis_order) != 3:
        raise ValueError(f"Expected 3 rotation channels, got: {channel_names}")
    return axis_order


def read_bvh(path: str | Path) -> BVHData:
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    motion_idx = next(idx for idx, line in enumerate(lines) if line.strip().upper() == "MOTION")
    header_text = "\n".join(lines[:motion_idx])

    joint_names: List[str] = []
    parents: List[int] = []
    offsets: List[List[float]] = []
    channels: List[List[str]] = []

    parent_stack: List[int] = []
    in_end_site = False

    for line in lines[:motion_idx]:
        tokens = line.strip().split()
        if not tokens:
            continue
        keyword = tokens[0].upper()
        if keyword in ("ROOT", "JOINT"):
            parent_idx = parent_stack[-1] if parent_stack else -1
            joint_idx = len(joint_names)
            joint_names.append(tokens[1])
            parents.append(parent_idx)
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            parent_stack.append(joint_idx)
        elif keyword == "END":
            in_end_site = True
            parent_stack.append(-999)
        elif keyword == "OFFSET" and not in_end_site:
            offsets[parent_stack[-1]] = [float(tokens[1]), float(tokens[2]), float(tokens[3])]
        elif keyword == "CHANNELS" and not in_end_site:
            num_channels = int(tokens[1])
            channels[parent_stack[-1]] = tokens[2 : 2 + num_channels]
        elif keyword == "}":
            popped_idx = parent_stack.pop()
            if popped_idx == -999:
                in_end_site = False

    # Parse MOTION block
    declared_frames = int(lines[motion_idx + 1].split(":")[1].strip())
    frame_time = float(lines[motion_idx + 2].split(":")[1].strip())
    raw_frames = np.loadtxt(lines[motion_idx + 3 : motion_idx + 3 + declared_frames], dtype=np.float32)
    if raw_frames.ndim == 1:
        raw_frames = raw_frames[None, :]

    num_frames = raw_frames.shape[0]
    num_joints = len(joint_names)
    root_pos = np.zeros((num_frames, 3), dtype=np.float32)
    local_rots = np.zeros((num_frames, num_joints, 3, 3), dtype=np.float32)
    rot_orders: List[str] = []

    col_offset = 0
    for joint_idx, joint_channels in enumerate(channels):
        joint_values = raw_frames[:, col_offset : col_offset + len(joint_channels)]
        col_offset += len(joint_channels)

        if joint_idx == 0:
            pos_channel_map = {ch.lower(): idx for idx, ch in enumerate(joint_channels)}
            root_pos[:, 0] = joint_values[:, pos_channel_map["xposition"]]
            root_pos[:, 1] = joint_values[:, pos_channel_map["yposition"]]
            root_pos[:, 2] = joint_values[:, pos_channel_map["zposition"]]

        rot_col_indices = [idx for idx, ch in enumerate(joint_channels) if "rotation" in ch.lower()]
        rot_order = _axis_order_from_channels(joint_channels)
        rot_orders.append(rot_order)
        # SciPy uppercase Euler = intrinsic rotations R = R1 @ R2 @ R3 (matches BVH spec)
        local_rots[:, joint_idx] = Rotation.from_euler(
            rot_order, joint_values[:, rot_col_indices], degrees=True
        ).as_matrix()

    return BVHData(
        header_text=header_text,
        joint_names=joint_names,
        parents=np.array(parents, dtype=np.int64),
        offsets=np.array(offsets, dtype=np.float32),
        channels=channels,
        rot_orders=rot_orders,
        frame_time=frame_time,
        root_pos=root_pos,
        local_rots=local_rots,
    )


def write_bvh(
    out_path: str | Path,
    header_text: str,
    channels: List[List[str]],
    rot_orders: List[str],
    root_pos: np.ndarray,
    local_rots: np.ndarray,
    frame_time: float = 1.0 / 30.0,
) -> None:
    """Writes root_pos (F, 3) and local_rots (F, J, 3, 3) using the original skeleton header."""
    num_frames, _ = local_rots.shape[:2]
    total_channels = sum(len(joint_channels) for joint_channels in channels)
    frame_matrix = np.zeros((num_frames, total_channels), dtype=np.float32)

    col_offset = 0
    for joint_idx, joint_channels in enumerate(channels):
        num_channels = len(joint_channels)
        if joint_idx == 0:
            pos_channel_map = {ch.lower(): idx for idx, ch in enumerate(joint_channels)}
            frame_matrix[:, col_offset + pos_channel_map["xposition"]] = root_pos[:, 0]
            frame_matrix[:, col_offset + pos_channel_map["yposition"]] = root_pos[:, 1]
            frame_matrix[:, col_offset + pos_channel_map["zposition"]] = root_pos[:, 2]

        rot_col_indices = [idx for idx, ch in enumerate(joint_channels) if "rotation" in ch.lower()]
        euler_angles = Rotation.from_matrix(local_rots[:, joint_idx]).as_euler(rot_orders[joint_idx], degrees=True)
        for axis_idx, rot_col_idx in enumerate(rot_col_indices):
            frame_matrix[:, col_offset + rot_col_idx] = euler_angles[:, axis_idx]
        col_offset += num_channels

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as bvh_file:
        bvh_file.write(header_text.rstrip() + "\n")
        bvh_file.write("MOTION\n")
        bvh_file.write(f"Frames: {num_frames}\n")
        bvh_file.write(f"Frame Time: {frame_time:.7f}\n")
        for row in frame_matrix:
            bvh_file.write(" ".join(f"{val:.5f}" for val in row) + "\n")


# --- Differentiable 6D Rotation & Forward Kinematics (PyTorch) ---

def mat_to_rot6d(rot_matrix: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 6) using first two matrix columns."""
    return torch.cat([rot_matrix[..., :, 0], rot_matrix[..., :, 1]], dim=-1)


def rot6d_to_mat(rot6d: torch.Tensor) -> torch.Tensor:
    """(..., 6) -> (..., 3, 3) via Gram-Schmidt orthogonalization."""
    col1_raw, col2_raw = rot6d[..., 0:3], rot6d[..., 3:6]
    basis_x = F.normalize(col1_raw, dim=-1, eps=1e-6)
    basis_y = col2_raw - (basis_x * col2_raw).sum(dim=-1, keepdim=True) * basis_x
    basis_y = F.normalize(basis_y, dim=-1, eps=1e-6)
    basis_z = torch.cross(basis_x, basis_y, dim=-1)
    return torch.stack([basis_x, basis_y, basis_z], dim=-1)


def forward_kinematics(
    root_pos: torch.Tensor,      # (..., 3)
    local_rot: torch.Tensor,     # (..., J, 3, 3)
    parents: List[int],
    offsets: torch.Tensor,       # (J, 3)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Autograd-safe Forward Kinematics. Returns world_pos (..., J, 3) and world_rot (..., J, 3, 3)."""
    world_pos: List[torch.Tensor] = []
    world_rot: List[torch.Tensor] = []

    for joint_idx, parent_idx in enumerate(parents):
        if parent_idx < 0:
            world_pos.append(root_pos)
            world_rot.append(local_rot[..., joint_idx, :, :])
        else:
            rotated_offset = torch.matmul(world_rot[parent_idx], offsets[joint_idx])
            world_pos.append(world_pos[parent_idx] + rotated_offset)
            world_rot.append(torch.matmul(world_rot[parent_idx], local_rot[..., joint_idx, :, :]))

    return torch.stack(world_pos, dim=-2), torch.stack(world_rot, dim=-3)


# --- Shared Canonicalization, Rotation & Foot Contact Helpers ---

def yaw_matrix(yaw_rad: float) -> np.ndarray:
    """Right-handed Y-up rotation matrix turning +Z toward +X by yaw_rad."""
    cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[cos_y, 0.0, sin_y], [0.0, 1.0, 0.0], [-sin_y, 0.0, cos_y]], dtype=np.float32)


def slerp_rotation_matrix(rot_a: np.ndarray, rot_b: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc SLERP between two 3x3 rotation matrices."""
    rel_vec = Rotation.from_matrix(rot_a.T @ rot_b).as_rotvec()
    return (rot_a @ Rotation.from_rotvec(alpha * rel_vec).as_matrix()).astype(np.float32)


def _facing_yaw_from_frame(
    world_pos_frame: np.ndarray,   # (J, 3)
    root_rot: np.ndarray,          # (3, 3)
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
) -> float:
    if left_hip_idx is not None and right_hip_idx is not None:
        forward = np.cross(
            world_pos_frame[left_hip_idx] - world_pos_frame[right_hip_idx],
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        forward[1] = 0.0
        # When upright/prone/supine, hip-line XZ projection is ~0.21m; when lying on one side it collapses.
        if float(np.linalg.norm(forward)) >= 0.05:
            return float(np.arctan2(forward[0], forward[2]))

    # Fallback for side-lying / rolling poses: pelvis +Z projected onto XZ, then pelvis +Y if +Z is vertical.
    pelvis_fwd = root_rot @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
    pelvis_fwd[1] = 0.0
    if float(np.linalg.norm(pelvis_fwd)) >= 0.2:
        return float(np.arctan2(pelvis_fwd[0], pelvis_fwd[2]))
    pelvis_up = root_rot @ np.array([0.0, 1.0, 0.0], dtype=np.float32)
    pelvis_up[1] = 0.0
    return float(np.arctan2(pelvis_up[0], pelvis_up[2])) if float(np.linalg.norm(pelvis_up)) > 1e-5 else 0.0


def compute_canonical_transform(
    root_pos_m: np.ndarray,        # (3,)
    local_rots: np.ndarray,        # (J, 3, 3)
    parents: List[int],
    offsets_m: torch.Tensor,
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Computes (xz0, yaw_rad, rot_y) moving reference root XZ to (0, 0) and facing yaw to +Z."""
    with torch.no_grad():
        world_pos_m, _ = forward_kinematics(
            torch.from_numpy(root_pos_m[None]), torch.from_numpy(local_rots[None]), parents, offsets_m
        )
    yaw_rad = _facing_yaw_from_frame(world_pos_m[0].numpy(), local_rots[0], left_hip_idx, right_hip_idx)
    xz0 = np.array([root_pos_m[0], 0.0, root_pos_m[2]], dtype=np.float32)
    return xz0, yaw_rad, yaw_matrix(-yaw_rad)


def canonicalize_clip(
    root_pos_m: np.ndarray,        # (N, 3) meters, Y-up
    local_rots: np.ndarray,        # (N, J, 3, 3)
    world_pos_m: np.ndarray,       # (N, J, 3) meters
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Moves frame-0 root XZ to (0, 0) and rotates yaw so frame-0 faces +Z."""
    yaw_rad = _facing_yaw_from_frame(world_pos_m[0], local_rots[0, 0], left_hip_idx, right_hip_idx)
    rot_y = yaw_matrix(-yaw_rad)
    xz0 = np.array([root_pos_m[0, 0], 0.0, root_pos_m[0, 2]], dtype=np.float32)
    canon_root = (root_pos_m - xz0) @ rot_y.T
    canon_rots = local_rots.copy()
    canon_rots[:, 0] = np.einsum("ij,njk->nik", rot_y, local_rots[:, 0])
    return canon_root.astype(np.float32), canon_rots.astype(np.float32)


def compute_foot_contacts(
    world_pos_m: np.ndarray,       # (N, J, 3)
    foot_indices: List[int],
    fps: float = 30.0,
    vel_thresh: float = 0.15,
    height_margin: float = 0.06,
    joint_names: Optional[List[str]] = None,
) -> np.ndarray:
    """Returns binary foot contact flags (N, len(foot_indices)) anchored to world floor height."""
    foot_pos = world_pos_m[:, foot_indices, :]
    # Cap empirical 2nd-percentile floor_y so purely airborne or lying-down clips never invent a floating floor.
    empirical_floor_y = np.percentile(foot_pos[:, :, 1], 2.0, axis=0, keepdims=True)
    if joint_names is not None:
        max_floor = np.array(
            [0.04 if "toe" in joint_names[idx].lower() else 0.12 for idx in foot_indices],
            dtype=np.float32,
        )[None, :]
    else:
        max_floor = np.full((1, len(foot_indices)), 0.12, dtype=np.float32)
    floor_y = np.minimum(empirical_floor_y, max_floor)

    # Use 3D foot speed so vertical jump takeoff/landing isn't mistaken for planted stance.
    speed_3d = np.zeros_like(foot_pos[:, :, 0])
    speed_3d[1:] = np.linalg.norm(foot_pos[1:] - foot_pos[:-1], axis=-1) * fps
    speed_3d[0] = speed_3d[1]
    return ((speed_3d < vel_thresh) & ((foot_pos[:, :, 1] - floor_y) < height_margin)).astype(np.float32)


# Canonical 5-effector handle ordering shared across training, inference, and DCC UI.
EFFECTOR_NAMES: Tuple[str, ...] = (
    "head",
    "left_hand",
    "right_hand",
    "left_foot",
    "right_foot",
)


def resolve_effector_indices(joint_names: List[str]) -> List[int]:
    """Resolves canonical 5 end-effector joint indices [Head, LHand, RHand, LFoot, RFoot]."""
    low_names = [n.lower() for n in joint_names]

    def _find(pred, label: str) -> int:
        for idx, low in enumerate(low_names):
            if pred(low):
                return idx
        raise ValueError(f"Could not resolve effector '{label}' from joint names: {joint_names}")

    return [
        _find(lambda s: "head" in s, "head"),
        _find(lambda s: "left" in s and ("wrist" in s or "hand" in s), "left_hand"),
        _find(lambda s: "right" in s and ("wrist" in s or "hand" in s), "right_hand"),
        _find(lambda s: "left" in s and ("ankle" in s or "foot" in s), "left_foot"),
        _find(lambda s: "right" in s and ("ankle" in s or "foot" in s), "right_foot"),
    ]
