from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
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