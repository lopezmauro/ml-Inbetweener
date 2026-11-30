import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import forward_kinematics, mat_to_rot6d, rot6d_to_mat, write_bvh
from core.foot_ik import apply_foot_lock_ik
from scripts.sample import (
    estimate_transition_frames,
    load_inbetweener_from_checkpoint,
    sample_inbetween_clip,
)


def _compute_canonical_transform(
    root_pos_m: np.ndarray,      # (3,)
    local_rots: np.ndarray,      # (J, 3, 3)
    world_pos_m: np.ndarray,     # (J, 3)
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Computes (xz0, yaw_rad, rot_y) moving start root XZ to (0, 0) and rotating facing to +Z."""
    if left_hip_idx is not None and right_hip_idx is not None:
        hip_across = world_pos_m[left_hip_idx] - world_pos_m[right_hip_idx]
        forward = np.cross(hip_across, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    else:
        forward = local_rots[0] @ np.array([0.0, 0.0, 1.0], dtype=np.float32)

    forward[1] = 0.0
    norm = float(np.linalg.norm(forward))
    yaw_rad = float(np.arctan2(forward[0], forward[2])) if norm > 1e-5 else 0.0

    cos_y, sin_y = math.cos(-yaw_rad), math.sin(-yaw_rad)
    rot_y = np.array([[cos_y, 0.0, sin_y], [0.0, 1.0, 0.0], [-sin_y, 0.0, cos_y]], dtype=np.float32)
    xz0 = np.array([root_pos_m[0], 0.0, root_pos_m[2]], dtype=np.float32)
    return xz0, yaw_rad, rot_y


def _apply_canonical_to_pose(
    root_pos_m: np.ndarray,
    local_rots: np.ndarray,
    xz0: np.ndarray,
    rot_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transforms one world-space pose into the start pose's canonical (+Z facing) frame."""
    canon_root = (root_pos_m - xz0) @ rot_y.T
    canon_rots = local_rots.copy()
    canon_rots[0] = rot_y @ local_rots[0]
    return canon_root.astype(np.float32), canon_rots.astype(np.float32)


def _uncanonicalize_clip(
    root_pos_m: np.ndarray,      # (N, 3)
    local_rots: np.ndarray,      # (N, J, 3, 3)
    xz0: np.ndarray,             # (3,)
    rot_y: np.ndarray,           # (3, 3)
) -> Tuple[np.ndarray, np.ndarray]:
    """Transforms a canonical-space generated clip back to original Blender world XZ and yaw."""
    rot_y_inv = rot_y.T
    world_root = (root_pos_m @ rot_y_inv.T) + xz0
    world_rots = local_rots.copy()
    world_rots[:, 0] = np.einsum("ij,njk->nik", rot_y_inv, local_rots[:, 0])
    return world_root.astype(np.float32), world_rots.astype(np.float32)


def _pose_dict_to_arrays(
    pose_dict: dict, joint_names: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts root_pos_m (3,) and local_rots (J, 3, 3) ordered by dataset joint_names."""
    root_pos_m = np.array(pose_dict["root_pos_m"], dtype=np.float32)
    bone_mats: Dict[str, list] = pose_dict["local_rots"]
    num_joints = len(joint_names)
    local_rots = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_joints, axis=0)
    for joint_idx, name in enumerate(joint_names):
        if name in bone_mats:
            local_rots[joint_idx] = np.array(bone_mats[name], dtype=np.float32)
    return root_pos_m, local_rots


def _pack_canonical_pose(
    canon_root: np.ndarray,
    canon_rots: np.ndarray,
    parents: List[int],
    offsets_m: torch.Tensor,
    foot_indices: List[int],
) -> np.ndarray:
    """Packs one canonical pose into [root_pos(3), rot6d(6J), contacts(C)]."""
    with torch.no_grad():
        world_pos, _ = forward_kinematics(
            torch.from_numpy(canon_root[None]),
            torch.from_numpy(canon_rots[None]),
            parents,
            offsets_m,
        )
    # Mark a foot planted only if it is close to the floor (< 0.16m) and near the lowest foot.
    foot_y = world_pos[0, foot_indices, 1].numpy()
    min_y = float(foot_y.min())
    contacts = ((foot_y < 0.16) & ((foot_y - min_y) < 0.06)).astype(np.float32)
    rot6d_flat = mat_to_rot6d(torch.from_numpy(canon_rots)).numpy().reshape(-1)
    return np.concatenate([canon_root, rot6d_flat, contacts], axis=-1).astype(np.float32)


def _geodesic_midpoint(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Computes the exact SLERP midpoint between two 3x3 rotation matrices."""
    rel_vec = Rotation.from_matrix(rot_a.T @ rot_b).as_rotvec()
    return (rot_a @ Rotation.from_rotvec(0.5 * rel_vec).as_matrix()).astype(np.float32)


def apply_smooth_boundary_easing(
    world_root_m: np.ndarray,    # (N, 3)
    world_rots: np.ndarray,      # (N, J, 3, 3)
    weight_mask: np.ndarray,     # (N, D) continuous weights in [0, 1]
    ease_frames: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Spreads any leftover seam residual at hard-locked (w == 1) frames smoothly over +-ease_frames
    using a raised-cosine curve so custom OOD poses never 1-frame pop."""
    num_frames, num_joints = world_rots.shape[:2]
    if ease_frames <= 0 or num_frames < 4:
        return world_root_m, world_rots

    out_root = world_root_m.copy()
    out_rots = world_rots.copy()

    # 1. Smoothly ease any leftover root-position seam residual at hard-locked root frames.
    root_hard_frames = np.where(weight_mask[:, :3].min(axis=-1) >= 0.999)[0].tolist()
    root_delta_accum = np.zeros_like(out_root)
    for idx_pos, lock_f in enumerate(root_hard_frames):
        if lock_f == 0:
            est_root = 2.0 * world_root_m[1] - world_root_m[2]
        elif lock_f == num_frames - 1:
            est_root = 2.0 * world_root_m[num_frames - 2] - world_root_m[num_frames - 3]
        else:
            est_root = 0.5 * (world_root_m[lock_f - 1] + world_root_m[lock_f + 1])

        residual = world_root_m[lock_f] - est_root
        prev_lock = root_hard_frames[idx_pos - 1] if idx_pos > 0 else -1
        next_lock = root_hard_frames[idx_pos + 1] if idx_pos + 1 < len(root_hard_frames) else num_frames

        # Cap blend span at half the gap to adjacent locked frames so tails never collide.
        left_span = min(ease_frames, (lock_f - prev_lock - 1) // 2) if prev_lock >= 0 else min(ease_frames, lock_f)
        right_span = min(ease_frames, (next_lock - lock_f - 1) // 2) if next_lock < num_frames else min(ease_frames, num_frames - 1 - lock_f)

        for offset in range(1, left_span + 1):
            alpha = 0.5 * (1.0 + math.cos(math.pi * offset / (left_span + 1)))
            root_delta_accum[lock_f - offset] += alpha * residual
        for offset in range(1, right_span + 1):
            alpha = 0.5 * (1.0 + math.cos(math.pi * offset / (right_span + 1)))
            root_delta_accum[lock_f + offset] += alpha * residual
    out_root = out_root + root_delta_accum

    # 2. Smoothly ease any leftover per-bone rotation seam residual in shortest-arc axis-angle space.
    for joint_idx in range(num_joints):
        col_start = 3 + 6 * joint_idx
        bone_hard_frames = np.where(weight_mask[:, col_start : col_start + 6].min(axis=-1) >= 0.999)[0].tolist()
        if not bone_hard_frames:
            continue

        rotvec_accum = np.zeros((num_frames, 3), dtype=np.float32)
        for idx_pos, lock_f in enumerate(bone_hard_frames):
            if lock_f == 0:
                est_rot = world_rots[1, joint_idx]
            elif lock_f == num_frames - 1:
                est_rot = world_rots[num_frames - 2, joint_idx]
            else:
                est_rot = _geodesic_midpoint(world_rots[lock_f - 1, joint_idx], world_rots[lock_f + 1, joint_idx])

            delta_rotvec = Rotation.from_matrix(world_rots[lock_f, joint_idx] @ est_rot.T).as_rotvec().astype(np.float32)
            if float(np.linalg.norm(delta_rotvec)) < 1e-4:
                continue

            prev_lock = bone_hard_frames[idx_pos - 1] if idx_pos > 0 else -1
            next_lock = bone_hard_frames[idx_pos + 1] if idx_pos + 1 < len(bone_hard_frames) else num_frames
            left_span = min(ease_frames, (lock_f - prev_lock - 1) // 2) if prev_lock >= 0 else min(ease_frames, lock_f)
            right_span = min(ease_frames, (next_lock - lock_f - 1) // 2) if next_lock < num_frames else min(ease_frames, num_frames - 1 - lock_f)

            for offset in range(1, left_span + 1):
                alpha = 0.5 * (1.0 + math.cos(math.pi * offset / (left_span + 1)))
                rotvec_accum[lock_f - offset] += alpha * delta_rotvec
            for offset in range(1, right_span + 1):
                alpha = 0.5 * (1.0 + math.cos(math.pi * offset / (right_span + 1)))
                rotvec_accum[lock_f + offset] += alpha * delta_rotvec

        for frame_idx in range(num_frames):
            if float(np.linalg.norm(rotvec_accum[frame_idx])) > 1e-5:
                delta_m = Rotation.from_rotvec(rotvec_accum[frame_idx]).as_matrix().astype(np.float32)
                out_rots[frame_idx, joint_idx] = delta_m @ out_rots[frame_idx, joint_idx]

    return out_root.astype(np.float32), out_rots.astype(np.float32)


def run_blender_request(request_path: Path) -> None:
    req = json.loads(request_path.read_text(encoding="utf-8"))
    data_pt = Path(req["data_pt"])
    ckpt_pt = Path(req["ckpt_pt"])
    out_bvh = Path(req["out_bvh"])
    response_path = Path(req["response_json"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_pkg = torch.load(data_pt, weights_only=False)
    checkpoint = torch.load(ckpt_pt, map_location=device, weights_only=False)
    inbetweener = load_inbetweener_from_checkpoint(checkpoint, device)

    joint_names: List[str] = dataset_pkg["joint_names"]
    parents: List[int] = dataset_pkg["parents"]
    offsets_m: torch.Tensor = dataset_pkg["offsets_m"]
    foot_indices: List[int] = dataset_pkg["foot_indices"]
    fps = float(dataset_pkg.get("fps", 30.0))
    num_joints = len(parents)
    max_frames = int(checkpoint.get("max_frames", dataset_pkg.get("window", 120)))
    min_frames = int(checkpoint.get("min_frames", 24))

    left_hips = [
        i for i, n in enumerate(joint_names) if "left" in n.lower() and ("hip" in n.lower() or "upleg" in n.lower())
    ]
    right_hips = [
        i for i, n in enumerate(joint_names) if "right" in n.lower() and ("hip" in n.lower() or "upleg" in n.lower())
    ]
    left_hip_idx = left_hips[0] if left_hips else None
    right_hip_idx = right_hips[0] if right_hips else None

    # 1. Extract Start, End, and all In-Between poses into the Start pose's canonical space.
    start_root, start_rots = _pose_dict_to_arrays(req["start_pose"], joint_names)
    end_root, end_rots = _pose_dict_to_arrays(req["end_pose"], joint_names)

    with torch.no_grad():
        start_world_pos, _ = forward_kinematics(
            torch.from_numpy(start_root[None]),
            torch.from_numpy(start_rots[None]),
            parents,
            offsets_m,
        )
    xz0, _, rot_y = _compute_canonical_transform(
        start_root, start_rots, start_world_pos[0].numpy(), left_hip_idx, right_hip_idx
    )

    start_c_root, start_c_rots = _apply_canonical_to_pose(start_root, start_rots, xz0, rot_y)
    end_c_root, end_c_rots = _apply_canonical_to_pose(end_root, end_rots, xz0, rot_y)
    start_feat = torch.from_numpy(_pack_canonical_pose(start_c_root, start_c_rots, parents, offsets_m, foot_indices))
    end_feat = torch.from_numpy(_pack_canonical_pose(end_c_root, end_c_rots, parents, offsets_m, foot_indices))

    inbetweens = req.get("inbetweens", [])
    parsed_inbetweens: List[Tuple[dict, torch.Tensor]] = []
    waypoint_poses: List[torch.Tensor] = []
    for inb in inbetweens:
        inb_root, inb_rots = _pose_dict_to_arrays(inb["pose"], joint_names)
        inb_c_root, inb_c_rots = _apply_canonical_to_pose(inb_root, inb_rots, xz0, rot_y)
        inb_feat = torch.from_numpy(
            _pack_canonical_pose(inb_c_root, inb_c_rots, parents, offsets_m, foot_indices)
        )
        parsed_inbetweens.append((inb, inb_feat))
        if float(inb.get("root_weight", 1.0)) > 0.1:
            waypoint_poses.append(inb_feat)

    # 2. Resolve requested locomotion style ID.
    style_name = req.get("style", "None")
    if style_name.lower() == "none":
        style_id = inbetweener.null_style_id
        resolved_style = None
    elif style_name in dataset_pkg["style_to_id"]:
        style_id = dataset_pkg["style_to_id"][style_name]
        resolved_style = style_name
    else:
        style_id = inbetweener.null_style_id
        resolved_style = None

    # 3. Determine clip duration from manual frame count or total Start -> Waypoints -> End distance.
    requested_frames = int(req.get("frames", 0))
    duration_scale = float(np.clip(req.get("duration_scale", 1.0), 0.5, 1.5))
    if requested_frames > 0:
        num_frames = max(12, min(max_frames, requested_frames))
    else:
        num_frames = estimate_transition_frames(
            start_feat,
            end_feat,
            resolved_style,
            dataset_pkg,
            min_frames=min_frames,
            max_frames=max_frames,
            fps=fps,
            duration_buffer=duration_scale,
            waypoint_poses=waypoint_poses,
        )

    # 4. Pack boundary keyframes and weighted in-betweens into flat (1, N, D) poses + continuous weights.
    feat_dim = int(checkpoint["feat_dim"])
    keyframe_poses = torch.zeros((1, num_frames, feat_dim), device=device)
    weight_mask = torch.zeros((1, num_frames, feat_dim), device=device)

    keyframe_poses[0, 0] = start_feat.to(device)
    weight_mask[0, 0, :] = 1.0
    hard_locked_frames = [0]

    # End pose supports optional per-bone / root weights (defaults to exact 1.0 full-body lock).
    keyframe_poses[0, -1] = end_feat.to(device)
    end_root_w = float(np.clip(req.get("end_root_weight", 1.0), 0.0, 1.0))
    end_bone_weights_map: Optional[Dict[str, float]] = req.get("end_bone_weights", None)
    if end_bone_weights_map is None and end_root_w >= 0.999:
        weight_mask[0, -1, :] = 1.0
        hard_locked_frames.append(num_frames - 1)
    else:
        weight_mask[0, -1, :3] = end_root_w
        all_end_hard = end_root_w >= 0.999
        end_bone_weights_map = end_bone_weights_map or {}
        for joint_idx, joint_name in enumerate(joint_names):
            bone_w = float(np.clip(end_bone_weights_map.get(joint_name, 1.0), 0.0, 1.0))
            weight_mask[0, -1, 3 + 6 * joint_idx : 3 + 6 * (joint_idx + 1)] = bone_w
            if bone_w < 0.999:
                all_end_hard = False
        weight_mask[0, -1, 3 + 6 * num_joints :] = 1.0 if all_end_hard else 0.0
        if all_end_hard:
            hard_locked_frames.append(num_frames - 1)

    for idx_inb, (inb, inb_feat) in enumerate(parsed_inbetweens):
        if inb.get("auto_frame", False) or int(inb.get("frame", -1)) < 0:
            target_f = int(round((idx_inb + 1) * (num_frames - 1) / (len(parsed_inbetweens) + 1)))
        else:
            # Blender frames are 1-based; convert cleanly to 0-based index inside [1, num_frames - 2].
            target_f = int(inb["frame"]) - 1
        target_f = max(1, min(num_frames - 2, target_f))

        keyframe_poses[0, target_f] = inb_feat.to(device)
        root_w = float(np.clip(inb.get("root_weight", 1.0), 0.0, 1.0))
        bone_weights_map: Dict[str, float] = inb.get("bone_weights", {})
        weight_mask[0, target_f, :3] = root_w

        all_hard = root_w >= 0.999
        for joint_idx, joint_name in enumerate(joint_names):
            bone_w = float(np.clip(bone_weights_map.get(joint_name, 1.0), 0.0, 1.0))
            weight_mask[0, target_f, 3 + 6 * joint_idx : 3 + 6 * (joint_idx + 1)] = bone_w
            if bone_w < 0.999:
                all_hard = False

        # Lock contact channels only when the entire pose is hard-locked (matches training contract).
        weight_mask[0, target_f, 3 + 6 * num_joints :] = 1.0 if all_hard else 0.0
        if all_hard:
            hard_locked_frames.append(target_f)

    # 5. Run clean native-weight Flat Temporal Flow Matching ODE in canonical space.
    mean = checkpoint.get("mean", dataset_pkg["mean"]).to(device)
    std = checkpoint.get("std", dataset_pkg["std"]).to(device)
    target_poses_norm = (keyframe_poses - mean) / std

    pred_norm = sample_inbetween_clip(
        inbetweener=inbetweener,
        target_poses_norm=target_poses_norm,
        weight_mask=weight_mask,
        style_id=style_id,
        cfg_scale=float(req.get("cfg", 1.75)),
        steps=int(req.get("steps", 20)),
        seed=int(req.get("seed", 42)),
    )
    pred_clip = (pred_norm * std + mean)[0]

    # 6. Un-canonicalize back to Blender world space, ease any tiny boundary residuals, then Foot-Lock IK.
    canon_root_out = pred_clip[:, :3].cpu().numpy()
    rot6d_out = pred_clip[:, 3 : 3 + 6 * num_joints].reshape(-1, num_joints, 6)
    canon_rots_out = rot6d_to_mat(rot6d_out).cpu().numpy()
    world_root_m, world_rots = _uncanonicalize_clip(canon_root_out, canon_rots_out, xz0, rot_y)

    if bool(req.get("boundary_ease", True)):
        world_root_m, world_rots = apply_smooth_boundary_easing(
            world_root_m=world_root_m,
            world_rots=world_rots,
            weight_mask=weight_mask[0].cpu().numpy(),
            ease_frames=int(req.get("ease_frames", 6)),
        )

    if bool(req.get("foot_ik", True)) and num_frames >= 4:
        pred_contacts = pred_clip[:, 3 + 6 * num_joints :].clamp(0.0, 1.0).cpu().numpy()
        world_rots = apply_foot_lock_ik(
            root_pos_m=world_root_m,
            local_rots=world_rots,
            pred_contacts=pred_contacts,
            joint_names=joint_names,
            parents=parents,
            offsets_m=offsets_m.cpu().numpy(),
            foot_indices=foot_indices,
            locked_frames=tuple(sorted(set(hard_locked_frames))),
            blend_frames=4,
            fps=fps,
        )

    root_pos_raw = world_root_m / float(dataset_pkg["scale_to_m"])
    write_bvh(
        out_bvh,
        dataset_pkg["header_text"],
        dataset_pkg["channels"],
        dataset_pkg["rot_orders"],
        root_pos_raw,
        world_rots,
        frame_time=1.0 / fps,
    )

    resp = {
        "status": "ok",
        "out_bvh": str(out_bvh.resolve()),
        "frames": num_frames,
        "style": style_name,
        "num_inbetweens": len(inbetweens),
    }
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
    print(f"[Blender Infer] Wrote {out_bvh} ({num_frames} frames, style={style_name})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, default=None, help="JSON request exported by Blender UI")
    parser.add_argument("--list_styles", action="store_true", help="Print JSON list of style names in --data_pt")
    parser.add_argument("--data_pt", type=Path, default=None)
    args = parser.parse_args()

    if args.list_styles:
        assert args.data_pt is not None, "--data_pt required with --list_styles"
        pkg = torch.load(args.data_pt, weights_only=False)
        styles = ["None"] + sorted(pkg["style_to_id"].keys())
        print(json.dumps({"styles": styles, "joint_names": pkg["joint_names"]}))
        return

    assert args.request is not None, "Provide --request <path.json>"
    run_blender_request(args.request)


if __name__ == "__main__":
    main()
