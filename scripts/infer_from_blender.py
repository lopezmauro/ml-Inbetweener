import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.bvh_io import forward_kinematics, mat_to_rot6d, rot6d_to_mat, write_bvh
from core.foot_ik import apply_foot_lock_ik
from core.model import KeyframeInbetweener
from scripts.sample import estimate_transition_frames


def _compute_canonical_transform(
    root_pos_m: np.ndarray,      # (3,)
    local_rots: np.ndarray,      # (J, 3, 3)
    world_pos_m: np.ndarray,     # (J, 3)
    left_hip_idx: Optional[int],
    right_hip_idx: Optional[int],
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Computes (xz0, yaw_rad, Ry_to_canon) that moves root XZ to (0,0) and faces +Z."""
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
    """Transforms a single world-space pose into the start pose's canonical space."""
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
    """Transforms a canonical-space generated clip back to original world XZ and yaw."""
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
    for j_idx, name in enumerate(joint_names):
        if name in bone_mats:
            local_rots[j_idx] = np.array(bone_mats[name], dtype=np.float32)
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
    # Approximate static foot contact from ankle/toe proximity to ground (y < 0.14m).
    foot_y = world_pos[0, foot_indices, 1].numpy()
    min_y = float(foot_y.min())
    contacts = ((foot_y - min_y) < 0.06).astype(np.float32)
    rot6d_flat = mat_to_rot6d(torch.from_numpy(canon_rots)).numpy().reshape(-1)
    return np.concatenate([canon_root, rot6d_flat, contacts], axis=-1).astype(np.float32)


@torch.no_grad()
def sample_inbetween_clip_weighted(
    inbetweener: KeyframeInbetweener,
    keyframe_poses_norm: torch.Tensor,   # (1, N, D)
    weight_mask: torch.Tensor,           # (1, N, D) continuous weights in [0, 1]
    style_id: int,
    cfg_scale: float = 1.75,
    steps: int = 20,
    seed: int = 42,
) -> torch.Tensor:
    """
    Flow Matching ODE integration supporting continuous per-bone weights in [0, 1]:
      - w == 1.0: hard-locked for all steps (exact match)
      - 0 < w < 1: guides the channel for the first w fraction of steps (Flow SDEdit),
                   then releases it so the model refines natural timing and physics
      - w == 0.0: completely free
    """
    device = keyframe_poses_norm.device
    rng = torch.Generator(device=device).manual_seed(seed)

    hard_mask = (weight_mask >= 0.999).float()
    noise = torch.randn(keyframe_poses_norm.shape, generator=rng, device=device)
    # Initialize hard locks exact and soft-guided channels partially blended toward target.
    soft_init = weight_mask * keyframe_poses_norm + (1.0 - weight_mask) * noise
    current_clip = hard_mask * keyframe_poses_norm + (1.0 - hard_mask) * soft_init

    styled_id = torch.tensor([style_id], dtype=torch.long, device=device)
    uncond_style_id = torch.tensor([inbetweener.null_style_id], dtype=torch.long, device=device)
    use_cfg = (
        inbetweener.num_styles > 1
        and abs(cfg_scale - 1.0) > 1e-4
        and style_id != inbetweener.null_style_id
    )
    step_size = 1.0 / steps

    for step_idx in range(steps):
        progress_scalar = step_idx * step_size
        progress_tensor = torch.tensor([progress_scalar], dtype=torch.float32, device=device)

        # Channels with weight w remain active while progress < w, then release for natural polish.
        active_mask = (weight_mask > (progress_scalar + 1e-4)).float()
        active_mask = torch.maximum(active_mask, hard_mask)

        if use_cfg:
            batched_clip = torch.cat([current_clip, current_clip], dim=0)
            batched_keyframes = torch.cat([keyframe_poses_norm, keyframe_poses_norm], dim=0)
            batched_mask = torch.cat([active_mask, active_mask], dim=0)
            batched_progress = torch.cat([progress_tensor, progress_tensor], dim=0)
            batched_style = torch.cat([styled_id, uncond_style_id], dim=0)

            batched_pred = inbetweener(
                batched_clip, batched_keyframes, batched_mask, batched_progress, batched_style
            )
            pred_styled, pred_unstyled = batched_pred[0:1], batched_pred[1:2]
            pred_clean_guided = pred_unstyled + cfg_scale * (pred_styled - pred_unstyled)
        else:
            pred_clean_guided = inbetweener(
                current_clip, keyframe_poses_norm, active_mask, progress_tensor, styled_id
            )

        # Softly blend active guided channels during their active window; hard-clamp w == 1.0.
        soft_pull = torch.where(active_mask > 0.5, weight_mask, torch.zeros_like(weight_mask))
        pred_clean_guided = (1.0 - soft_pull) * pred_clean_guided + soft_pull * keyframe_poses_norm
        pred_clean_guided = hard_mask * keyframe_poses_norm + (1.0 - hard_mask) * pred_clean_guided

        flow_velocity = (pred_clean_guided - current_clip) / max(1.0 - progress_scalar, 1e-5)
        current_clip = current_clip + step_size * flow_velocity
        current_clip = hard_mask * keyframe_poses_norm + (1.0 - hard_mask) * current_clip

    return current_clip


def run_blender_request(request_path: Path) -> None:
    req = json.loads(request_path.read_text(encoding="utf-8"))
    data_pt = Path(req["data_pt"])
    ckpt_pt = Path(req["ckpt_pt"])
    out_bvh = Path(req["out_bvh"])
    response_path = Path(req["response_json"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_pkg = torch.load(data_pt, weights_only=False)
    checkpoint = torch.load(ckpt_pt, map_location=device, weights_only=False)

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

    # 1. Extract Start and End poses from Blender request and compute canonical frame from Start.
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

    # 2. Load model and resolve style ID.
    inbetweener = KeyframeInbetweener(
        feat_dim=checkpoint["feat_dim"], num_styles=checkpoint["num_styles"]
    ).to(device)
    inbetweener.load_state_dict(checkpoint["model"])
    inbetweener.eval()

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

    # 3. Determine clip duration (manual or auto-estimated from Start -> End distance).
    requested_frames = int(req.get("frames", 0))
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
        )

    feat_dim = int(checkpoint["feat_dim"])
    keyframe_poses = torch.zeros((1, num_frames, feat_dim), device=device)
    weight_mask = torch.zeros((1, num_frames, feat_dim), device=device)

    keyframe_poses[0, 0] = start_feat.to(device)
    weight_mask[0, 0, :] = 1.0
    keyframe_poses[0, -1] = end_feat.to(device)
    weight_mask[0, -1, :] = 1.0
    hard_locked_frames = [0, num_frames - 1]

    # 4. Apply any number of user in-between poses with per-bone & root weights in [0, 1].
    inbetweens = req.get("inbetweens", [])
    for idx_inb, inb in enumerate(inbetweens):
        inb_root, inb_rots = _pose_dict_to_arrays(inb["pose"], joint_names)
        inb_c_root, inb_c_rots = _apply_canonical_to_pose(inb_root, inb_rots, xz0, rot_y)
        inb_feat = torch.from_numpy(
            _pack_canonical_pose(inb_c_root, inb_c_rots, parents, offsets_m, foot_indices)
        ).to(device)

        if inb.get("auto_frame", False) or int(inb.get("frame", -1)) < 0:
            # Evenly space auto-placed in-betweens between start and end.
            target_f = int(round((idx_inb + 1) * (num_frames - 1) / (len(inbetweens) + 1)))
        else:
            # Blender frames are 1-based; convert cleanly to 0-based index inside [1, num_frames - 2].
            target_f = int(inb["frame"]) - 1
        target_f = max(1, min(num_frames - 2, target_f))

        keyframe_poses[0, target_f] = inb_feat

        root_w = float(np.clip(inb.get("root_weight", 1.0), 0.0, 1.0))
        bone_weights_map: Dict[str, float] = inb.get("bone_weights", {})
        weight_mask[0, target_f, :3] = root_w

        all_hard = root_w >= 0.999
        for j_idx, j_name in enumerate(joint_names):
            bw = float(np.clip(bone_weights_map.get(j_name, 1.0), 0.0, 1.0))
            weight_mask[0, target_f, 3 + 6 * j_idx : 3 + 6 * (j_idx + 1)] = bw
            if bw < 0.999:
                all_hard = False

        # Only lock contact channels when the entire pose is hard-locked.
        weight_mask[0, target_f, 3 + 6 * num_joints :] = 1.0 if all_hard else 0.0
        if all_hard:
            hard_locked_frames.append(target_f)

    # 5. Run weighted Flow Matching sampling in canonical space.
    mean = dataset_pkg["mean"].to(device)
    std = dataset_pkg["std"].to(device)
    keyframe_poses_norm = (keyframe_poses - mean) / std
    pred_norm = sample_inbetween_clip_weighted(
        inbetweener=inbetweener,
        keyframe_poses_norm=keyframe_poses_norm,
        weight_mask=weight_mask,
        style_id=style_id,
        cfg_scale=float(req.get("cfg", 1.75)),
        steps=int(req.get("steps", 20)),
        seed=int(req.get("seed", 42)),
    )
    pred_clip = (pred_norm * std + mean)[0]

    # 6. Un-canonicalize back to Blender world space and apply optional 2-bone foot-lock IK.
    canon_root_out = pred_clip[:, :3].cpu().numpy()
    rot6d_out = pred_clip[:, 3 : 3 + 6 * num_joints].reshape(-1, num_joints, 6)
    canon_rots_out = rot6d_to_mat(rot6d_out).cpu().numpy()
    world_root_m, world_rots = _uncanonicalize_clip(canon_root_out, canon_rots_out, xz0, rot_y)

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
