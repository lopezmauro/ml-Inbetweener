"""Pure-NumPy math utilities replacing SciPy and PyTorch autograd/kinematics for unified inference.

Every function that replaces a SciPy or PyTorch primitive explicitly documents the exact
upstream function it replaces and the numerical method used so learners and contributors can
audit or compare against the reference PyTorch/SciPy training codebase.

Summary of SciPy / PyTorch Replacements
---------------------------------------
1. ``matrix_to_quat_xyzw``
   Replaces: ``scipy.spatial.transform.Rotation.from_matrix(R).as_quat()``
2. ``matrix_to_rotvec``
   Replaces: ``scipy.spatial.transform.Rotation.from_matrix(R).as_rotvec()``
3. ``rotvec_to_matrix``
   Replaces: ``scipy.spatial.transform.Rotation.from_rotvec(rv).as_matrix()``
4. ``matrix_to_euler_intrinsic``
   Replaces: ``scipy.spatial.transform.Rotation.from_matrix(R).as_euler(order, degrees=True)``
5. ``pchip_interpolate``
   Replaces: ``scipy.interpolate.PchipInterpolator(x, y)(x_new)``
6. ``fk_effector_rot6d_grad``
   Replaces: ``torch.autograd.grad(loss_e, rot_var)`` through ``core.bvh_io.forward_kinematics``
             and ``core.bvh_io.rot6d_to_mat`` for 3D effector handle FK guidance.
"""

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np

# Canonical 5-effector handle ordering shared across training, inference, and DCC UI.
EFFECTOR_NAMES: Tuple[str, ...] = (
    "head",
    "left_hand",
    "right_hand",
    "left_foot",
    "right_foot",
)


# ---------------------------------------------------------------------------
# 1. Rotation Replacements (replaces scipy.spatial.transform.Rotation)
# ---------------------------------------------------------------------------

def matrix_to_quat_xyzw(rot_matrices: np.ndarray) -> np.ndarray:
    """Converts 3x3 rotation matrices (..., 3, 3) to unit quaternions (..., 4) in [x, y, z, w] order.

    Replaces:
        ``scipy.spatial.transform.Rotation.from_matrix(R).as_quat()``

    Method:
        Shepperd's 4-branch algorithm (identical to SciPy's internal implementation). Picks the
        largest diagonal/trace branch per matrix to avoid division near zero at 180-degree
        rotations, normalizes to unit length, and canonicalizes to the ``w >= 0`` hemisphere.
    """
    R = np.asarray(rot_matrices, dtype=np.float64)
    orig_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    n = R_flat.shape[0]
    q = np.empty((n, 4), dtype=np.float64)

    m00, m01, m02 = R_flat[:, 0, 0], R_flat[:, 0, 1], R_flat[:, 0, 2]
    m10, m11, m12 = R_flat[:, 1, 0], R_flat[:, 1, 1], R_flat[:, 1, 2]
    m20, m21, m22 = R_flat[:, 2, 0], R_flat[:, 2, 1], R_flat[:, 2, 2]

    trace = m00 + m11 + m22

    # Branch 0: trace > 0 (largest component is w)
    b0 = trace > 0.0
    if np.any(b0):
        s = np.sqrt(np.maximum(trace[b0] + 1.0, 1e-16)) * 2.0
        q[b0, 3] = 0.25 * s
        q[b0, 0] = (m21[b0] - m12[b0]) / s
        q[b0, 1] = (m02[b0] - m20[b0]) / s
        q[b0, 2] = (m10[b0] - m01[b0]) / s

    # Branch 1: m00 >= m11 and m00 >= m22 (largest component is x)
    b1 = (~b0) & (m00 >= m11) & (m00 >= m22)
    if np.any(b1):
        s = np.sqrt(np.maximum(1.0 + m00[b1] - m11[b1] - m22[b1], 1e-16)) * 2.0
        q[b1, 3] = (m21[b1] - m12[b1]) / s
        q[b1, 0] = 0.25 * s
        q[b1, 1] = (m01[b1] + m10[b1]) / s
        q[b1, 2] = (m02[b1] + m20[b1]) / s

    # Branch 2: m11 > m22 (largest component is y)
    b2 = (~b0) & (~b1) & (m11 > m22)
    if np.any(b2):
        s = np.sqrt(np.maximum(1.0 + m11[b2] - m00[b2] - m22[b2], 1e-16)) * 2.0
        q[b2, 3] = (m02[b2] - m20[b2]) / s
        q[b2, 0] = (m01[b2] + m10[b2]) / s
        q[b2, 1] = 0.25 * s
        q[b2, 2] = (m12[b2] + m21[b2]) / s

    # Branch 3: remaining (largest component is z)
    b3 = (~b0) & (~b1) & (~b2)
    if np.any(b3):
        s = np.sqrt(np.maximum(1.0 + m22[b3] - m00[b3] - m11[b3], 1e-16)) * 2.0
        q[b3, 3] = (m10[b3] - m01[b3]) / s
        q[b3, 0] = (m02[b3] + m20[b3]) / s
        q[b3, 1] = (m12[b3] + m21[b3]) / s
        q[b3, 2] = 0.25 * s

    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norms, 1e-16)
    neg_w = q[:, 3] < 0.0
    q[neg_w] = -q[neg_w]
    return q.reshape(*orig_shape, 4).astype(np.float32)


def matrix_to_rotvec(rot_matrices: np.ndarray) -> np.ndarray:
    """Converts 3x3 rotation matrices (..., 3, 3) to axis-angle rotation vectors (..., 3) in radians.

    Replaces:
        ``scipy.spatial.transform.Rotation.from_matrix(R).as_rotvec()``

    Method:
        Extracts the canonical ``w >= 0`` unit quaternion via ``matrix_to_quat_xyzw`` (avoiding
        trace singularities at 180 degrees), then computes ``angle = 2 * atan2(||q_xyz||, q_w)``
        and uses the small-angle Taylor series ``angle / sin(angle/2) = 2 + angle^2/12`` when
        ``angle < 1e-3`` (matching SciPy's exact numerical stability formula).
    """
    R = np.asarray(rot_matrices, dtype=np.float64)
    orig_shape = R.shape[:-2]
    q = matrix_to_quat_xyzw(R).astype(np.float64).reshape(-1, 4)
    q_xyz = q[:, :3]
    q_w = np.clip(q[:, 3], 0.0, 1.0)

    sin_half = np.linalg.norm(q_xyz, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, q_w)

    small = angle < 1e-3
    scale = np.empty_like(angle)
    scale[small] = 2.0 + (angle[small] ** 2) / 12.0 + (7.0 * (angle[small] ** 4)) / 2880.0
    scale[~small] = angle[~small] / sin_half[~small]

    rotvec = q_xyz * scale[:, None]
    return rotvec.reshape(*orig_shape, 3).astype(np.float32)


def rotvec_to_matrix(rotvecs: np.ndarray) -> np.ndarray:
    """Converts axis-angle rotation vectors (..., 3) in radians to 3x3 rotation matrices (..., 3, 3).

    Replaces:
        ``scipy.spatial.transform.Rotation.from_rotvec(rv).as_matrix()``

    Method:
        Exact Rodrigues formula ``R = I + A * [v]_x + B * [v]_x^2`` where
        ``A = sin(theta)/theta`` and ``B = (1 - cos(theta))/theta^2``, using 4th-order Taylor
        expansions for ``theta < 1e-3`` so zero vectors map smoothly to identity.
    """
    rv = np.asarray(rotvecs, dtype=np.float64)
    orig_shape = rv.shape[:-1]
    v = rv.reshape(-1, 3)
    n = v.shape[0]

    theta2 = np.sum(v * v, axis=-1)
    theta = np.sqrt(theta2)
    small = theta < 1e-3

    A = np.empty(n, dtype=np.float64)
    B = np.empty(n, dtype=np.float64)
    if np.any(small):
        t2 = theta2[small]
        A[small] = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0
        B[small] = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
    if np.any(~small):
        th = theta[~small]
        t2 = theta2[~small]
        A[~small] = np.sin(th) / th
        B[~small] = (1.0 - np.cos(th)) / t2

    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - B * (vy * vy + vz * vz)
    R[:, 0, 1] = B * vx * vy - A * vz
    R[:, 0, 2] = B * vx * vz + A * vy
    R[:, 1, 0] = B * vx * vy + A * vz
    R[:, 1, 1] = 1.0 - B * (vx * vx + vz * vz)
    R[:, 1, 2] = B * vy * vz - A * vx
    R[:, 2, 0] = B * vx * vz - A * vy
    R[:, 2, 1] = B * vy * vz + A * vx
    R[:, 2, 2] = 1.0 - B * (vx * vx + vy * vy)
    return R.reshape(*orig_shape, 3, 3).astype(np.float32)


def matrix_to_euler_intrinsic(
    rot_matrices: np.ndarray,
    order: str,
    degrees: bool = True,
) -> np.ndarray:
    """Converts 3x3 rotation matrices (..., 3, 3) to intrinsic Tait-Bryan Euler angles (..., 3).

    Replaces:
        ``scipy.spatial.transform.Rotation.from_matrix(R).as_euler(order, degrees=True)``
        for uppercase intrinsic 3-axis BVH orders (``XYZ``, ``XZY``, ``YXZ``, ``YZX``, ``ZXY``, ``ZYX``).

    Method:
        Exact Davenport / SciPy quaternion-to-Euler decomposition (Bernardes & Viollet 2022,
        the exact algorithm used by SciPy >= 1.10). Handles gimbal lock cleanly by setting the
        third angle to 0 and folding the combined spin into the first angle, matching SciPy's
        sign and branch conventions across all 6 Tait-Bryan orders.
    """
    seq = order.strip()
    if len(seq) != 3 or not seq.isupper() or len(set(seq)) != 3 or any(c not in "XYZ" for c in seq):
        raise ValueError(f"Expected 3 distinct uppercase Tait-Bryan axes (e.g. 'ZXY'), got '{order}'")

    axis_map = {"X": 0, "Y": 1, "Z": 2}
    i = axis_map[seq[2]]  # extrinsic 1st axis (intrinsic 3rd)
    j = axis_map[seq[1]]  # middle axis
    k = axis_map[seq[0]]  # extrinsic 3rd axis (intrinsic 1st)
    sign = 1.0 if ((i - j) * (j - k) * (k - i) > 0) else -1.0

    R = np.asarray(rot_matrices, dtype=np.float64)
    orig_shape = R.shape[:-2]
    q = matrix_to_quat_xyzw(R).astype(np.float64).reshape(-1, 4)

    q0 = q[:, 3]
    q1 = q[:, i]
    q2 = q[:, j]
    q3 = q[:, k] * sign

    a = q0 - q2
    b = q1 + q3
    c = q2 + q0
    d = q3 - q1

    theta2 = 2.0 * np.arctan2(np.hypot(c, d), np.hypot(a, b)) - 0.5 * math.pi
    half_sum = np.arctan2(b, a)
    half_diff = np.arctan2(d, c)

    eps = 1e-7
    gimbal_pos = np.abs(theta2 - 0.5 * math.pi) < eps
    gimbal_neg = np.abs(theta2 + 0.5 * math.pi) < eps
    normal = (~gimbal_pos) & (~gimbal_neg)

    e0 = np.zeros_like(theta2)
    e1 = theta2
    e2 = np.zeros_like(theta2)

    e0[normal] = half_sum[normal] - half_diff[normal]
    e2[normal] = half_sum[normal] + half_diff[normal]

    # Match SciPy's intrinsic gimbal-lock convention: set intrinsic 3rd angle (e0) = 0,
    # put full rotation into intrinsic 1st angle (e2).
    if np.any(gimbal_pos):
        e0[gimbal_pos] = 0.0
        e2[gimbal_pos] = 2.0 * half_diff[gimbal_pos]
    if np.any(gimbal_neg):
        e0[gimbal_neg] = 0.0
        e2[gimbal_neg] = 2.0 * half_sum[gimbal_neg]

    e2 = e2 * sign
    angles = np.stack([e2, e1, e0], axis=-1)
    angles = (angles + math.pi) % (2.0 * math.pi) - math.pi

    if degrees:
        angles = np.degrees(angles)
    return angles.reshape(*orig_shape, 3).astype(np.float32)


def slerp_rotation_matrix(rot_a: np.ndarray, rot_b: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc SLERP between two 3x3 rotation matrices (replaces SciPy ``Rotation`` SLERP)."""
    rel_vec = matrix_to_rotvec(rot_a.T @ rot_b)
    return (rot_a @ rotvec_to_matrix(alpha * rel_vec)).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. PCHIP Monotone Cubic Spline (replaces scipy.interpolate.PchipInterpolator)
# ---------------------------------------------------------------------------

def pchip_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Piecewise Cubic Hermite Interpolating Polynomial (monotone, overshoot-free).

    Replaces:
        ``scipy.interpolate.PchipInterpolator(x, y)(x_new)``

    Method:
        Exact Fritsch-Carlson / Brodlie algorithm used by SciPy:
          - Interior slopes: weighted harmonic mean of adjacent secants ``mk[k-1], mk[k]``
            when they share the same sign (zero at local extrema to preserve monotonicity).
          - Endpoint slopes: non-centered 3-point shape-preserving estimate clamped to
            ``[0, 3 * mk_edge]`` (exact ``_edge_case`` formula from SciPy's ``_cubic.py``).
          - Evaluation: cubic Hermite basis over each interval ``[x[i], x[i+1]]``.
    """
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64)
    xq = np.asarray(x_new, dtype=np.float64).reshape(-1)
    squeeze_1d = y_arr.ndim == 1
    if squeeze_1d:
        y_arr = y_arr[:, None]

    k_pts = y_arr.shape[0]
    if k_pts < 2:
        raise ValueError(f"pchip_interpolate requires at least 2 knots, got {k_pts}")

    hk = np.diff(x_arr)
    if np.any(hk <= 0.0):
        raise ValueError("x knots must be strictly increasing for pchip_interpolate")

    mk = np.diff(y_arr, axis=0) / hk[:, None]

    if k_pts == 2:
        slopes = np.repeat(mk, 2, axis=0)
    else:
        slopes = np.zeros_like(y_arr)
        h_prev = hk[:-1, None]
        h_next = hk[1:, None]
        m_prev = mk[:-1]
        m_next = mk[1:]
        same_sign = (m_prev * m_next) > 0.0
        w1 = 2.0 * h_next + h_prev
        w2 = h_next + 2.0 * h_prev
        denom = np.where(same_sign, w1 / np.where(same_sign, m_prev, 1.0) + w2 / np.where(same_sign, m_next, 1.0), 1.0)
        slopes[1:-1] = np.where(same_sign, (w1 + w2) / denom, 0.0)

        def _edge_case(h0: float, h1: float, m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
            d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
            mask_zero = np.sign(d) != np.sign(m0)
            d = np.where(mask_zero, 0.0, d)
            mask_clamp = (np.sign(m0) != np.sign(m1)) & (np.abs(d) > np.abs(3.0 * m0))
            d = np.where(mask_clamp, 3.0 * m0, d)
            return d

        slopes[0] = _edge_case(float(hk[0]), float(hk[1]), mk[0], mk[1])
        slopes[-1] = _edge_case(float(hk[-1]), float(hk[-2]), mk[-1], mk[-2])

    idx = np.clip(np.searchsorted(x_arr, xq, side="right") - 1, 0, k_pts - 2)
    h = hk[idx][:, None]
    t = (xq - x_arr[idx])[:, None] / h

    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2

    out = h00 * y_arr[idx] + h10 * h * slopes[idx] + h01 * y_arr[idx + 1] + h11 * h * slopes[idx + 1]
    return out[:, 0] if squeeze_1d else out


# ---------------------------------------------------------------------------
# 3. 6D Rotation, Forward Kinematics & Analytic FK Jacobian (replaces PyTorch)
# ---------------------------------------------------------------------------

def mat_to_rot6d_np(rot_matrix: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6) using the first two columns of each rotation matrix."""
    R = np.asarray(rot_matrix, dtype=np.float32)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot6d_to_mat_np(rot6d: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) via Gram-Schmidt orthogonalization (mirrors core.bvh_io.rot6d_to_mat)."""
    r6 = np.asarray(rot6d, dtype=np.float32)
    col1_raw, col2_raw = r6[..., 0:3], r6[..., 3:6]
    n1 = np.maximum(np.linalg.norm(col1_raw, axis=-1, keepdims=True), eps)
    basis_x = col1_raw / n1
    proj = np.sum(basis_x * col2_raw, axis=-1, keepdims=True)
    u2 = col2_raw - proj * basis_x
    n2 = np.maximum(np.linalg.norm(u2, axis=-1, keepdims=True), eps)
    basis_y = u2 / n2
    basis_z = np.cross(basis_x, basis_y, axis=-1)
    return np.stack([basis_x, basis_y, basis_z], axis=-1).astype(np.float32)


def forward_kinematics_np(
    root_pos: np.ndarray,
    local_rot: np.ndarray,
    parents: Sequence[int],
    offsets: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Forward Kinematics. Returns world_pos (..., J, 3) and world_rot (..., J, 3, 3)."""
    rp = np.asarray(root_pos, dtype=np.float32)
    lr = np.asarray(local_rot, dtype=np.float32)
    off = np.asarray(offsets, dtype=np.float32)

    world_pos: List[np.ndarray] = []
    world_rot: List[np.ndarray] = []

    for joint_idx, parent_idx in enumerate(parents):
        if parent_idx < 0:
            world_pos.append(rp)
            world_rot.append(lr[..., joint_idx, :, :])
        else:
            rotated_offset = np.einsum("...ij,j->...i", world_rot[parent_idx], off[joint_idx])
            world_pos.append(world_pos[parent_idx] + rotated_offset)
            world_rot.append(np.matmul(world_rot[parent_idx], lr[..., joint_idx, :, :]))

    return (
        np.stack(world_pos, axis=-2).astype(np.float32),
        np.stack(world_rot, axis=-3).astype(np.float32),
    )


def _rot6d_to_mat_vjp(rot6d: np.ndarray, grad_R: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact vector-Jacobian product (reverse-mode gradient) through ``rot6d_to_mat_np``."""
    a1 = rot6d[..., 0:3].astype(np.float64)
    a2 = rot6d[..., 3:6].astype(np.float64)
    g1 = grad_R[..., :, 0].astype(np.float64)
    g2 = grad_R[..., :, 1].astype(np.float64)
    g3 = grad_R[..., :, 2].astype(np.float64)

    raw_n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    n1 = np.maximum(raw_n1, eps)
    b1 = a1 / n1

    proj = np.sum(b1 * a2, axis=-1, keepdims=True)
    u2 = a2 - proj * b1
    raw_n2 = np.linalg.norm(u2, axis=-1, keepdims=True)
    n2 = np.maximum(raw_n2, eps)
    b2 = u2 / n2

    gb1 = g1 + np.cross(b2, g3, axis=-1)
    gb2 = g2 + np.cross(g3, b1, axis=-1)

    unclamped2 = raw_n2 > eps
    gu2 = np.where(unclamped2, (gb2 - np.sum(gb2 * b2, axis=-1, keepdims=True) * b2) / n2, gb2 / eps)

    dot_gu2_b1 = np.sum(gu2 * b1, axis=-1, keepdims=True)
    ga2 = gu2 - dot_gu2_b1 * b1
    gb1 = gb1 - dot_gu2_b1 * a2 - proj * gu2

    unclamped1 = raw_n1 > eps
    ga1 = np.where(unclamped1, (gb1 - np.sum(gb1 * b1, axis=-1, keepdims=True) * b1) / n1, gb1 / eps)

    return np.concatenate([ga1, ga2], axis=-1).astype(np.float32)


def fk_effector_rot6d_grad(
    rot6d: np.ndarray,
    world_pos: np.ndarray,
    world_rot: np.ndarray,
    parents: Sequence[int],
    eff_joint_idx: int,
    grad_eff_pos: np.ndarray,
) -> np.ndarray:
    """Computes exact analytic gradient ``dL / drot6d`` for one end-effector position loss.

    Replaces:
        ``torch.autograd.grad(loss_e, rot_var, retain_graph=True)`` in
        ``inference/sampler.py::_apply_effector_fk_guidance``.

    Method:
        For every strict ancestor joint ``a`` of ``eff_joint_idx``, the effector world position
        satisfies ``p_eff = p_a + R_world[parent(a)] @ R_local[a] @ v_a`` where
        ``v_a = R_world[a].T @ (p_eff - p_a)`` is the effector offset in joint ``a``'s local frame.
        Hence ``dL / dR_local[a] = (R_world[parent(a)].T @ grad_eff_pos) @ v_a.T``, pulled back
        through ``_rot6d_to_mat_vjp`` to yield the exact ``(1, N, J, 6)`` gradient.
    """
    grad_rot6d = np.zeros_like(rot6d, dtype=np.float32)
    p_eff = world_pos[:, :, eff_joint_idx, :]

    ancestors: List[int] = []
    cur = int(parents[eff_joint_idx])
    while cur >= 0:
        ancestors.append(cur)
        cur = int(parents[cur])

    for a in ancestors:
        parent_a = int(parents[a])
        rel_world = p_eff - world_pos[:, :, a, :]
        v_a = np.einsum("...ji,...j->...i", world_rot[:, :, a, :, :], rel_world)
        if parent_a >= 0:
            u_a = np.einsum("...ji,...j->...i", world_rot[:, :, parent_a, :, :], grad_eff_pos)
        else:
            u_a = grad_eff_pos
        grad_R_a = np.einsum("...i,...j->...ij", u_a, v_a)
        grad_rot6d[:, :, a, :] = _rot6d_to_mat_vjp(rot6d[:, :, a, :], grad_R_a)

    return grad_rot6d


# ---------------------------------------------------------------------------
# 4. Canonicalization, BVH Export & Effector Helpers (mirrors core/bvh_io.py)
# ---------------------------------------------------------------------------

def yaw_matrix(yaw_rad: float) -> np.ndarray:
    """Right-handed Y-up rotation matrix turning +Z toward +X by yaw_rad."""
    cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[cos_y, 0.0, sin_y], [0.0, 1.0, 0.0], [-sin_y, 0.0, cos_y]], dtype=np.float32)


def _facing_yaw_from_frame(
    world_pos_frame: np.ndarray,
    root_rot: np.ndarray,
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
) -> float:
    if left_hip_idx is not None and right_hip_idx is not None:
        forward = np.cross(
            world_pos_frame[left_hip_idx] - world_pos_frame[right_hip_idx],
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        forward[1] = 0.0
        if float(np.linalg.norm(forward)) >= 0.05:
            return float(np.arctan2(forward[0], forward[2]))

    pelvis_fwd = root_rot @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
    pelvis_fwd[1] = 0.0
    if float(np.linalg.norm(pelvis_fwd)) >= 0.2:
        return float(np.arctan2(pelvis_fwd[0], pelvis_fwd[2]))
    pelvis_up = root_rot @ np.array([0.0, 1.0, 0.0], dtype=np.float32)
    pelvis_up[1] = 0.0
    return float(np.arctan2(pelvis_up[0], pelvis_up[2])) if float(np.linalg.norm(pelvis_up)) > 1e-5 else 0.0


def compute_canonical_transform_np(
    root_pos_m: np.ndarray,
    local_rots: np.ndarray,
    parents: Sequence[int],
    offsets_m: np.ndarray,
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Computes (xz0, yaw_rad, rot_y) moving reference root XZ to (0, 0) and facing yaw to +Z."""
    world_pos_m, _ = forward_kinematics_np(root_pos_m[None], local_rots[None], parents, offsets_m)
    yaw_rad = _facing_yaw_from_frame(world_pos_m[0], local_rots[0], left_hip_idx, right_hip_idx)
    xz0 = np.array([root_pos_m[0], 0.0, root_pos_m[2]], dtype=np.float32)
    return xz0, yaw_rad, yaw_matrix(-yaw_rad)


def resolve_effector_indices(joint_names: Sequence[str]) -> List[int]:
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


def write_bvh_np(
    out_path: str | Path,
    header_text: str,
    channels: List[List[str]],
    rot_orders: List[str],
    root_pos: np.ndarray,
    local_rots: np.ndarray,
    frame_time: float = 1.0 / 30.0,
) -> None:
    """Writes root_pos (F, 3) and local_rots (F, J, 3, 3) to BVH without SciPy."""
    num_frames = local_rots.shape[0]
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
        euler_angles = matrix_to_euler_intrinsic(local_rots[:, joint_idx], rot_orders[joint_idx], degrees=True)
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
