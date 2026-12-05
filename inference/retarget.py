"""Pure-NumPy DCC-agnostic rig mapping & bidirectional retargeting engine.

Shared across Blender and Maya (zero PyTorch, zero SciPy, zero bpy/maya imports).
All positions and rotation matrices operate in BVH Y-up meters (+Y up, +Z forward, +X left).

Key capabilities:
  1. Auto-mapper templates for Rigify, CloudRig v4 (Snow), CloudRig v3 (Rain), Unreal Mannequin,
     KayKit, Mixamo, 100STYLE, and generic humanoid skeletons.
  2. Rest-pose calibration handling arbitrary armature facing yaw (e.g., 180-deg FBX),
     A-pose -> virtual T-pose arm/leg alignment, split deform/control bones, missing optional
     joints, arbitrary spine bone counts, and head-to-head leg-length scaling.
  3. Canonical -> Target retargeting with target-proportion Foot-Lock IK, FK world rotations,
     IK hand/foot target matrices (preserving arbitrary control pivot offsets), and stable
     bend-plane + kinematic-fallback pole vector positions.
  4. Target -> Canonical pose conversion (for bidirectional / single-rig timeline posing).
"""

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from inference.foot_ik import _rotation_between_vectors, apply_foot_lock_ik
from inference.math_utils import forward_kinematics_np, slerp_rotation_matrix

# Canonical 23-joint 100STYLE skeleton order.
CANONICAL_JOINTS: Tuple[str, ...] = (
    "Hips",
    "Chest",
    "Chest2",
    "Chest3",
    "Chest4",
    "Neck",
    "Head",
    "RightCollar",
    "RightShoulder",
    "RightElbow",
    "RightWrist",
    "LeftCollar",
    "LeftShoulder",
    "LeftElbow",
    "LeftWrist",
    "RightHip",
    "RightKnee",
    "RightAnkle",
    "RightToe",
    "LeftHip",
    "LeftKnee",
    "LeftAnkle",
    "LeftToe",
)

CANONICAL_PARENTS: Tuple[int, ...] = (
    -1, 0, 1, 2, 3, 4, 5,
    4, 7, 8, 9,
    4, 11, 12, 13,
    0, 15, 16, 17,
    0, 19, 20, 21,
)

# Canonical 100STYLE rest offsets in meters (Y-up, +Z forward, +X left).
# Used as fallback if model_meta.json isn't explicitly passed.
DEFAULT_CANONICAL_OFFSETS_M = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 0.129534, -0.000284],
    [0.0, 0.102803, 0.000516],
    [0.0, 0.092872, 0.0],
    [0.0, 0.092872, 0.0],
    [0.0, 0.132963, 0.0],
    [0.0, 0.089593, 0.000990],
    [-0.031935, 0.074514, 0.0],
    [-0.157921, 0.0, 0.0],
    [-0.311518, 0.0, 0.0],
    [-0.255363, 0.0, 0.000023],
    [0.031935, 0.074514, 0.0],
    [0.157921, 0.0, 0.0],
    [0.311518, 0.0, 0.0],
    [0.255363, 0.0, 0.000023],
    [-0.107457, 0.001393, 0.000142],
    [0.0, -0.437439, -0.000061],
    [0.0, -0.432142, 0.000899],
    [0.0, -0.096998, 0.191516],
    [0.107457, 0.001393, 0.000142],
    [0.0, -0.437439, -0.000061],
    [0.0, -0.432142, 0.000899],
    [0.0, -0.096998, 0.191516],
], dtype=np.float32)

DEFAULT_FOOT_INDICES: Tuple[int, ...] = (17, 18, 21, 22)

# Limb definitions: (root_joint, mid_joint, end_joint, optional_toe_joint)
LIMB_CHAINS: Dict[str, Tuple[str, str, str, Optional[str]]] = {
    "left_arm": ("LeftShoulder", "LeftElbow", "LeftWrist", None),
    "right_arm": ("RightShoulder", "RightElbow", "RightWrist", None),
    "left_leg": ("LeftHip", "LeftKnee", "LeftAnkle", "LeftToe"),
    "right_leg": ("RightHip", "RightKnee", "RightAnkle", "RightToe"),
}

# Limb joints eligible for automatic A-pose / rest-angle -> virtual T-pose swing alignment.
# Format: joint_name -> (child_joint_for_direction, max_swing_deg)
_SWING_ALIGN_SPEC: Dict[str, Tuple[str, float]] = {
    "LeftShoulder": ("LeftElbow", 70.0),
    "LeftElbow": ("LeftWrist", 70.0),
    "RightShoulder": ("RightElbow", 70.0),
    "RightElbow": ("RightWrist", 70.0),
    "LeftHip": ("LeftKnee", 30.0),
    "LeftKnee": ("LeftAnkle", 30.0),
    "RightHip": ("RightKnee", 30.0),
    "RightKnee": ("RightAnkle", 30.0),
}
_SWING_INHERIT_FROM_PARENT: Tuple[str, ...] = ("LeftWrist", "RightWrist")


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _orthonormalize_rot3(mat: np.ndarray) -> np.ndarray:
    """Projects a 3x3 matrix onto SO(3) via SVD."""
    m = np.asarray(mat, dtype=np.float64)
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r.astype(np.float32)


def _compose_rt4(rot3: np.ndarray, pos3: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = rot3
    m[:3, 3] = pos3
    return m


def _invert_rt4(m: np.ndarray) -> np.ndarray:
    """Exact rigid SE(3) inverse."""
    r = m[:3, :3]
    t = m[:3, 3]
    inv = np.eye(4, dtype=np.float32)
    inv[:3, :3] = r.T
    inv[:3, 3] = -(r.T @ t)
    return inv


def _compute_canon_rest_positions(
    parents: Sequence[int], offsets_m: np.ndarray
) -> np.ndarray:
    num_j = len(parents)
    pos = np.zeros((num_j, 3), dtype=np.float32)
    for j, p in enumerate(parents):
        pos[j] = (pos[p] if p >= 0 else 0.0) + offsets_m[j]
    return pos


def _angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


# ---------------------------------------------------------------------------
# Auto-Mapper (Template detection + Generic humanoid heuristics)
# ---------------------------------------------------------------------------

def _side_of_name(name: str) -> Optional[str]:
    """Detects 'left' or 'right' token in a bone name without false positives like 'pelvis' or 'collar'."""
    low = name.lower()
    # Explicit dot/underscore/dash side suffixes or prefixes.
    if re.search(r"(^|[._\-\s:])(l|left)([._\-\s:\d]|$)", low):
        if not re.search(r"(^|[._\-\s:])(r|right)([._\-\s:\d]|$)", low):
            return "left"
    if re.search(r"(^|[._\-\s:])(r|right)([._\-\s:\d]|$)", low):
        if not re.search(r"(^|[._\-\s:])(l|left)([._\-\s:\d]|$)", low):
            return "right"
    if "left" in low and "right" not in low:
        return "left"
    if "right" in low and "left" not in low:
        return "right"
    return None


def _is_ignored_bone(name: str) -> bool:
    low = name.lower()
    skip = (
        "finger", "thumb", "index", "middle", "ring", "pinky", "palm", "carpal",
        "lip", "eye", "brow", "cheek", "nose", "jaw", "teeth", "tongue", "ear", "hair",
        "lid", "forehead", "temple", "chin", "laugh", "cloth", "shoe", "pant", "shirt",
        "jacket", "scarf", "hood", "lace", "sleeve", "cuff", "pocket", "button", "zip",
        "strap", "buckle", "ponytail", "glasses", "twist", "corrective", "cor-", "cor_",
        "handslot", "weapon", "prop", "ik_", "mch-", "org-", "vis_", "tweak", "leaf",
        "breast", "pect", "glute", "bicep", "tricep", "deltoid",
    )
    if any(tok in low for tok in skip):
        return True
    # Skip second segment of split deform bones like DEF-thigh.L.001, DEF-Thigh2.L, DEF-Thigh_2.L
    if re.search(r"\.00[1-9]$", low):
        return True
    if re.search(r"[_\-]?[234]\.[lr]$", low):
        return True
    return False


def _filter_existing(mapping: Dict[str, str], bone_set: set) -> Dict[str, str]:
    return {k: v for k, v in mapping.items() if v and v in bone_set}


def auto_map_rig(
    bone_names: Sequence[str],
    deform_bones: Optional[Sequence[str]] = None,
    ik_props: Optional[Dict[str, Dict[str, float]]] = None,
) -> dict:
    """Detects rig template (Rigify, CloudRig v3/v4, Unreal, KayKit, Mixamo, Generic) and builds a mapping profile.

    Returns a JSON-serializable dict:
      template              : str
      split_deform_control  : bool
      read_map              : Dict[canonical_joint, bone_name]
      write_map             : Dict[canonical_joint, bone_name]
      limb_modes            : Dict[limb, 'FK' | 'IK']
      ik_controls           : Dict[limb, {'target': str, 'pole': str}]
      rig_prop_overrides    : List[{'bone': str, 'prop': str, 'value': float|bool}]
    """
    bset = set(bone_names)

    # 1. Blender Rigify template
    if {"torso", "foot_ik.L", "hand_ik.L", "DEF-thigh.L"}.issubset(bset):
        read_map = _filter_existing({
            "Hips": "DEF-spine",
            "Chest": "DEF-spine.001",
            "Chest2": "DEF-spine.002",
            "Chest4": "DEF-spine.003",
            "Neck": "DEF-spine.004",
            "Head": "DEF-spine.006",
            "RightCollar": "DEF-shoulder.R",
            "RightShoulder": "DEF-upper_arm.R",
            "RightElbow": "DEF-forearm.R",
            "RightWrist": "DEF-hand.R",
            "LeftCollar": "DEF-shoulder.L",
            "LeftShoulder": "DEF-upper_arm.L",
            "LeftElbow": "DEF-forearm.L",
            "LeftWrist": "DEF-hand.L",
            "RightHip": "DEF-thigh.R",
            "RightKnee": "DEF-shin.R",
            "RightAnkle": "DEF-foot.R",
            "RightToe": "DEF-toe.R",
            "LeftHip": "DEF-thigh.L",
            "LeftKnee": "DEF-shin.L",
            "LeftAnkle": "DEF-foot.L",
            "LeftToe": "DEF-toe.L",
        }, bset)
        # Note: in Rigify, spine_fk.001..003 are the sequential FK torso bones under torso;
        # head/neck/shoulder.L/R sit directly on top.
        write_map = _filter_existing({
            "Hips": "torso",
            "Chest": "spine_fk.001",
            "Chest2": "spine_fk.002",
            "Chest4": "spine_fk.003",
            "Neck": "neck",
            "Head": "head",
            "RightCollar": "shoulder.R",
            "RightShoulder": "upper_arm_fk.R",
            "RightElbow": "forearm_fk.R",
            "RightWrist": "hand_fk.R",
            "LeftCollar": "shoulder.L",
            "LeftShoulder": "upper_arm_fk.L",
            "LeftElbow": "forearm_fk.L",
            "LeftWrist": "hand_fk.L",
            "RightHip": "thigh_fk.R",
            "RightKnee": "shin_fk.R",
            "RightAnkle": "foot_fk.R",
            "RightToe": "toe_ik.R",
            "LeftHip": "thigh_fk.L",
            "LeftKnee": "shin_fk.L",
            "LeftAnkle": "foot_fk.L",
            "LeftToe": "toe_ik.L",
        }, bset)
        ik_controls = {
            "left_arm": {"target": "hand_ik.L" if "hand_ik.L" in bset else "", "pole": "upper_arm_ik_target.L" if "upper_arm_ik_target.L" in bset else ""},
            "right_arm": {"target": "hand_ik.R" if "hand_ik.R" in bset else "", "pole": "upper_arm_ik_target.R" if "upper_arm_ik_target.R" in bset else ""},
            "left_leg": {"target": "foot_ik.L" if "foot_ik.L" in bset else "", "pole": "thigh_ik_target.L" if "thigh_ik_target.L" in bset else ""},
            "right_leg": {"target": "foot_ik.R" if "foot_ik.R" in bset else "", "pole": "thigh_ik_target.R" if "thigh_ik_target.R" in bset else ""},
        }
        # Detect active IK/FK modes if ik_props provided (Rigify: 0.0 == IK, 1.0 == FK).
        limb_modes = {"left_arm": "IK", "right_arm": "IK", "left_leg": "IK", "right_leg": "IK"}
        if ik_props:
            for limb, pbone in (
                ("left_arm", "upper_arm_parent.L"),
                ("right_arm", "upper_arm_parent.R"),
                ("left_leg", "thigh_parent.L"),
                ("right_leg", "thigh_parent.R"),
            ):
                if pbone in ik_props and "IK_FK" in ik_props[pbone]:
                    limb_modes[limb] = "FK" if float(ik_props[pbone]["IK_FK"]) > 0.5 else "IK"
        # Rigify defaults pole_vector=False; enable it for IK limbs so pole targets actually steer knees/elbows.
        rig_prop_overrides = []
        for limb, pbone in (
            ("left_arm", "upper_arm_parent.L"),
            ("right_arm", "upper_arm_parent.R"),
            ("left_leg", "thigh_parent.L"),
            ("right_leg", "thigh_parent.R"),
        ):
            if pbone in bset and limb_modes[limb] == "IK":
                rig_prop_overrides.append({"bone": pbone, "prop": "pole_vector", "value": True})
        if limb_modes["left_leg"] == "FK" and "toe_fk.L" in bset:
            write_map["LeftToe"] = "toe_fk.L"
        if limb_modes["right_leg"] == "FK" and "toe_fk.R" in bset:
            write_map["RightToe"] = "toe_fk.R"
        return {
            "template": "Rigify",
            "split_deform_control": True,
            "read_map": read_map,
            "write_map": write_map,
            "limb_modes": limb_modes,
            "ik_controls": ik_controls,
            "rig_prop_overrides": rig_prop_overrides,
        }

    # 2. CloudRig v4 template (e.g., Blender Studio Snow v4.2)
    if {"TORSO-Spine", "IK-Foot.L", "DEF-Thigh_1.L"}.issubset(bset):
        read_map = _filter_existing({
            "Hips": "DEF-Hips" if "DEF-Hips" in bset else "DEF-Spine",
            "Chest": "DEF-Spine",
            "Chest2": "DEF-RibCage",
            "Chest4": "DEF-Chest",
            "Neck": "DEF-Neck",
            "Head": "DEF-Head",
            "RightCollar": "DEF-Shoulder.R",
            "RightShoulder": "DEF-UpperArm_1.R",
            "RightElbow": "DEF-Forearm_1.R",
            "RightWrist": "DEF-Wrist.R",
            "LeftCollar": "DEF-Shoulder.L",
            "LeftShoulder": "DEF-UpperArm_1.L",
            "LeftElbow": "DEF-Forearm_1.L",
            "LeftWrist": "DEF-Wrist.L",
            "RightHip": "DEF-Thigh_1.R",
            "RightKnee": "DEF-Knee_1.R",
            "RightAnkle": "DEF-Foot.R",
            "RightToe": "DEF-Toes.R",
            "LeftHip": "DEF-Thigh_1.L",
            "LeftKnee": "DEF-Knee_1.L",
            "LeftAnkle": "DEF-Foot.L",
            "LeftToe": "DEF-Toes.L",
        }, bset)
        write_map = _filter_existing({
            "Hips": "TORSO-Spine",
            "Chest": "FK-Spine",
            "Chest2": "FK-RibCage",
            "Chest4": "FK-Chest",
            "Neck": "FK-Neck",
            "Head": "FK-Head",
            "RightCollar": "FK-Shoulder.R",
            "RightShoulder": "FK-UpperArm.R",
            "RightElbow": "FK-Forearm.R",
            "RightWrist": "FK-Wrist.R",
            "LeftCollar": "FK-Shoulder.L",
            "LeftShoulder": "FK-UpperArm.L",
            "LeftElbow": "FK-Forearm.L",
            "LeftWrist": "FK-Wrist.L",
            "RightHip": "FK-Thigh.R",
            "RightKnee": "FK-Knee.R",
            "RightAnkle": "FK-W-Foot.R",
            "RightToe": "FK-Toes.R",
            "LeftHip": "FK-Thigh.L",
            "LeftKnee": "FK-Knee.L",
            "LeftAnkle": "FK-W-Foot.L",
            "LeftToe": "FK-Toes.L",
        }, bset)
        ik_controls = {
            "left_arm": {"target": "IK-Wrist.L" if "IK-Wrist.L" in bset else "", "pole": "POLE-UpperArm.L" if "POLE-UpperArm.L" in bset else ""},
            "right_arm": {"target": "IK-Wrist.R" if "IK-Wrist.R" in bset else "", "pole": "POLE-UpperArm.R" if "POLE-UpperArm.R" in bset else ""},
            "left_leg": {"target": "IK-Foot.L" if "IK-Foot.L" in bset else "", "pole": "POLE-Thigh.L" if "POLE-Thigh.L" in bset else ""},
            "right_leg": {"target": "IK-Foot.R" if "IK-Foot.R" in bset else "", "pole": "POLE-Thigh.R" if "POLE-Thigh.R" in bset else ""},
        }
        limb_modes = {"left_arm": "IK", "right_arm": "IK", "left_leg": "IK", "right_leg": "IK"}
        if ik_props and "Properties" in ik_props:
            props = ik_props["Properties"]
            for limb, pkey in (
                ("left_arm", "ik_left_upperarm"),
                ("right_arm", "ik_right_upperarm"),
                ("left_leg", "ik_left_thigh"),
                ("right_leg", "ik_right_thigh"),
            ):
                if pkey in props:
                    limb_modes[limb] = "IK" if float(props[pkey]) > 0.5 else "FK"
        rig_prop_overrides = []
        if "Properties" in bset:
            rig_prop_overrides.append({"bone": "Properties", "prop": "ik_spine", "value": 0.0})
        return {
            "template": "CloudRig v4",
            "split_deform_control": True,
            "read_map": read_map,
            "write_map": write_map,
            "limb_modes": limb_modes,
            "ik_controls": ik_controls,
            "rig_prop_overrides": rig_prop_overrides,
        }

    # 3. CloudRig v3 template (e.g., Blender Studio Rain v3.4)
    if {"MSTR-Pelvis", "MSTR-Foot.L", "IK-Hand.L", "DEF-Thigh1.L"}.issubset(bset):
        read_map = _filter_existing({
            "Hips": "DEF-Pelvis",
            "Chest": "DEF-Spine1",
            "Chest2": "DEF-Spine2",
            "Chest4": "DEF-Spine3",
            "Neck": "DEF-Neck",
            "Head": "DEF-Head",
            "RightCollar": "DEF-Clavicle.R",
            "RightShoulder": "DEF-Upperarm1.R",
            "RightElbow": "DEF-Forearm1.R",
            "RightWrist": "DEF-Hand.R",
            "LeftCollar": "DEF-Clavicle.L",
            "LeftShoulder": "DEF-Upperarm1.L",
            "LeftElbow": "DEF-Forearm1.L",
            "LeftWrist": "DEF-Hand.L",
            "RightHip": "DEF-Thigh1.R",
            "RightKnee": "DEF-Shin1.R",
            "RightAnkle": "DEF-Foot.R",
            "RightToe": "DEF-Toe.R",
            "LeftHip": "DEF-Thigh1.L",
            "LeftKnee": "DEF-Shin1.L",
            "LeftAnkle": "DEF-Foot.L",
            "LeftToe": "DEF-Toe.L",
        }, bset)
        write_map = _filter_existing({
            "Hips": "MSTR-Pelvis",
            "Chest": "FK-Spine",
            "Chest2": "FK-RibCage",
            "Chest4": "FK-Chest",
            "Neck": "FK-Neck",
            "Head": "FK-Head",
            "RightCollar": "MSTR-Clavicle.R",
            "RightShoulder": "FK-Upperarm.R",
            "RightElbow": "FK-Forearm.R",
            "RightWrist": "FK-Hand.R",
            "LeftCollar": "MSTR-Clavicle.L",
            "LeftShoulder": "FK-Upperarm.L",
            "LeftElbow": "FK-Forearm.L",
            "LeftWrist": "FK-Hand.L",
            "RightHip": "FK-Thigh.R",
            "RightKnee": "FK-Shin.R",
            "RightAnkle": "FK-Foot.R",
            "RightToe": "FK-Toe.R",
            "LeftHip": "FK-Thigh.L",
            "LeftKnee": "FK-Shin.L",
            "LeftAnkle": "FK-Foot.L",
            "LeftToe": "FK-Toe.L",
        }, bset)
        ik_controls = {
            "left_arm": {"target": "IK-Hand.L" if "IK-Hand.L" in bset else "", "pole": "IK-Pole-Forearm.L" if "IK-Pole-Forearm.L" in bset else ""},
            "right_arm": {"target": "IK-Hand.R" if "IK-Hand.R" in bset else "", "pole": "IK-Pole-Forearm.R" if "IK-Pole-Forearm.R" in bset else ""},
            "left_leg": {"target": "MSTR-Foot.L" if "MSTR-Foot.L" in bset else "", "pole": "IK-Pole-Shin.L" if "IK-Pole-Shin.L" in bset else ""},
            "right_leg": {"target": "MSTR-Foot.R" if "MSTR-Foot.R" in bset else "", "pole": "IK-Pole-Shin.R" if "IK-Pole-Shin.R" in bset else ""},
        }
        limb_modes = {"left_arm": "IK", "right_arm": "IK", "left_leg": "IK", "right_leg": "IK"}
        if ik_props and "Properties_IKFK" in ik_props:
            props = ik_props["Properties_IKFK"]
            for limb, pkey in (
                ("left_arm", "ik_arm_left"),
                ("right_arm", "ik_arm_right"),
                ("left_leg", "ik_leg_left"),
                ("right_leg", "ik_leg_right"),
            ):
                if pkey in props:
                    limb_modes[limb] = "IK" if float(props[pkey]) > 0.5 else "FK"
        # Rain defaults ik_spine=1.0; switch to FK spine (0.0) so FK-Spine/FK-RibCage/FK-Chest drive the torso cleanly.
        rig_prop_overrides = []
        if "Properties_IKFK" in bset:
            rig_prop_overrides.append({"bone": "Properties_IKFK", "prop": "ik_spine", "value": 0.0})
        return {
            "template": "CloudRig v3",
            "split_deform_control": True,
            "read_map": read_map,
            "write_map": write_map,
            "limb_modes": limb_modes,
            "ik_controls": ik_controls,
            "rig_prop_overrides": rig_prop_overrides,
        }

    # 4. Canonical 100STYLE skeleton (exact match)
    if all(j in bset for j in ("Hips", "Chest", "LeftHip", "LeftKnee", "LeftAnkle")):
        exact = _filter_existing({j: j for j in CANONICAL_JOINTS}, bset)
        return {
            "template": "100STYLE",
            "split_deform_control": False,
            "read_map": dict(exact),
            "write_map": dict(exact),
            "limb_modes": {"left_arm": "FK", "right_arm": "FK", "left_leg": "FK", "right_leg": "FK"},
            "ik_controls": {k: {"target": "", "pole": ""} for k in LIMB_CHAINS},
            "rig_prop_overrides": [],
        }

    # 5. Generic / Game FK skeleton heuristic (Unreal, KayKit, Mixamo, Quaternius, VRM, custom)
    pool = [b for b in (deform_bones if deform_bones else bone_names) if not _is_ignored_bone(b)]
    if not pool:
        pool = list(bone_names)

    used = set()

    def _pick(patterns: Sequence[str], side: Optional[str] = None) -> str:
        for pat in patterns:
            rx = re.compile(pat, re.IGNORECASE)
            for b in pool:
                if b in used:
                    continue
                b_side = _side_of_name(b)
                if side is not None and b_side != side:
                    continue
                if side is None and b_side is not None:
                    continue
                if rx.search(b):
                    used.add(b)
                    return b
        return ""

    # Detect template label for user feedback.
    low_set = {b.lower() for b in bone_names}
    if {"pelvis", "thigh_l", "calf_l"}.issubset(low_set):
        template_name = "Unreal Mannequin"
    elif {"upperleg.l", "lowerleg.l", "upperarm.l"}.issubset(low_set):
        template_name = "KayKit / Humanoid FK"
    elif any("mixamorig" in b.lower() for b in bone_names):
        template_name = "Mixamo"
    else:
        template_name = "Generic Humanoid"

    mapped: Dict[str, str] = {}
    mapped["Hips"] = _pick([r"(^|[._:\-])(hips|pelvis|hip)($|[._:\-])", r"hips|pelvis"])

    # Collect spine chain bones in order (e.g. spine, spine_01..03, spine1..2, chest, upperchest)
    spine_candidates = []
    for b in pool:
        if b in used or _side_of_name(b) is not None:
            continue
        low = b.lower()
        if any(k in low for k in ("spine", "chest", "torso", "ribcage", "waist", "abdomen")):
            if "root" not in low:
                spine_candidates.append(b)
    # Sort so spine -> spine1/01 -> spine2/02 -> chest -> upperchest
    def _spine_sort_key(n: str):
        low = n.lower()
        if "upper" in low and "chest" in low:
            return (3, low)
        if "chest" in low or "rib" in low:
            return (2, low)
        m = re.search(r"(\d+)", low)
        return (1, int(m.group(1)) if m else 0, low)
    spine_candidates.sort(key=_spine_sort_key)
    # Anchor the top spine bone to Chest4 (where Neck & Collars attach in 100STYLE) so fewer
    # spine bones still accumulate the full upper-torso rotation cleanly!
    n_sp = min(len(spine_candidates), 4)
    spine_slot_table = {
        1: ("Chest4",),
        2: ("Chest", "Chest4"),
        3: ("Chest", "Chest2", "Chest4"),
        4: ("Chest", "Chest2", "Chest3", "Chest4"),
    }
    for canon_slot, b in zip(spine_slot_table.get(n_sp, ()), spine_candidates[:n_sp]):
        mapped[canon_slot] = b
        used.add(b)

    mapped["Neck"] = _pick([r"(^|[._:\-])neck", r"neck"])
    mapped["Head"] = _pick([r"(^|[._:\-])head($|[._:\-\d])", r"head"])

    for side_key, side_lbl in (("Left", "left"), ("Right", "right")):
        mapped[f"{side_key}Collar"] = _pick([r"clavicle|collar", r"(^|[._:\-])shoulder"], side=side_lbl)
        mapped[f"{side_key}Shoulder"] = _pick([r"upper[_\-\s]?arm|up[_\-\s]?arm|bicep", r"(^|[._:\-])arm([._:\-]|$)", r"shoulder"], side=side_lbl)
        mapped[f"{side_key}Elbow"] = _pick([r"lower[_\-\s]?arm|fore[_\-\s]?arm|elbow"], side=side_lbl)
        # Prefer wrist if distinct wrist bone exists (e.g. KayKit has wrist.l right at forearm tip), else hand
        mapped[f"{side_key}Wrist"] = _pick([r"wrist", r"(^|[._:\-])hand($|[._:\-])", r"hand"], side=side_lbl)

        mapped[f"{side_key}Hip"] = _pick([r"upper[_\-\s]?leg|up[_\-\s]?leg|thigh", r"hip"], side=side_lbl)
        mapped[f"{side_key}Knee"] = _pick([r"lower[_\-\s]?leg|calf|shin|knee", r"(^|[._:\-])leg([._:\-]|$)"], side=side_lbl)
        mapped[f"{side_key}Ankle"] = _pick([r"ankle|foot"], side=side_lbl)
        mapped[f"{side_key}Toe"] = _pick([r"toes?|ball"], side=side_lbl)

    mapped = {k: v for k, v in mapped.items() if v}
    return {
        "template": template_name,
        "split_deform_control": False,
        "read_map": dict(mapped),
        "write_map": dict(mapped),
        "limb_modes": {"left_arm": "FK", "right_arm": "FK", "left_leg": "FK", "right_leg": "FK"},
        "ik_controls": {k: {"target": "", "pole": ""} for k in LIMB_CHAINS},
        "rig_prop_overrides": [],
    }


# ---------------------------------------------------------------------------
# Rig Calibration (Facing Yaw, Virtual T-Pose Alignment, Leg Scale & Offsets)
# ---------------------------------------------------------------------------

def calibrate_rig(
    profile: dict,
    rest_world_pos_m: Dict[str, Sequence[float]],
    rest_world_rot: Dict[str, Sequence[Sequence[float]]],
    canon_joint_names: Sequence[str] = CANONICAL_JOINTS,
    canon_parents: Sequence[int] = CANONICAL_PARENTS,
    canon_offsets_m: Optional[np.ndarray] = None,
    auto_tpose: bool = True,
) -> dict:
    """Calibrates a target rig's rest pose against the canonical 23-joint 100STYLE T-pose.

    All positions and rotation matrices in ``rest_world_pos_m`` / ``rest_world_rot`` must be
    in BVH Y-up meters (+Y up, +Z canonical forward, +X canonical left).
    """
    canon_names = list(canon_joint_names)
    parents = [int(p) for p in canon_parents]
    offsets_c = (
        np.asarray(canon_offsets_m, dtype=np.float32)
        if canon_offsets_m is not None
        else DEFAULT_CANONICAL_OFFSETS_M.copy()
    )
    num_j = len(canon_names)
    name_to_idx = {n: i for i, n in enumerate(canon_names)}
    canon_rest_pos = _compute_canon_rest_positions(parents, offsets_c)

    read_map: Dict[str, str] = {
        k: v for k, v in profile.get("read_map", {}).items()
        if v and v in rest_world_pos_m and v in rest_world_rot
    }
    raw_write_map = profile.get("write_map") if profile.get("split_deform_control", False) else profile.get("read_map", {})
    write_map: Dict[str, str] = {
        k: v for k, v in (raw_write_map or {}).items()
        if v and v in rest_world_pos_m and v in rest_world_rot
    }
    limb_modes: Dict[str, str] = {
        limb: str(profile.get("limb_modes", {}).get(limb, "FK")).upper()
        for limb in LIMB_CHAINS
    }
    ik_controls: Dict[str, Dict[str, str]] = {
        limb: {
            "target": str(profile.get("ik_controls", {}).get(limb, {}).get("target", "")),
            "pole": str(profile.get("ik_controls", {}).get(limb, {}).get("pole", "")),
        }
        for limb in LIMB_CHAINS
    }

    def _pos(bname: str) -> np.ndarray:
        return np.asarray(rest_world_pos_m[bname], dtype=np.float32)

    def _rot(bname: str) -> np.ndarray:
        return _orthonormalize_rot3(rest_world_rot[bname])

    warnings: List[str] = []
    if "Hips" not in read_map:
        warnings.append("Missing Hips mapping.")

    # 1. Auto-detect target rest facing direction in XZ (handles 180-deg / 90-deg rotated armatures).
    u_left = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if "LeftHip" in read_map and "RightHip" in read_map:
        v = (_pos(read_map["LeftHip"]) - _pos(read_map["RightHip"])).astype(np.float64)
        v[1] = 0.0
        if float(np.linalg.norm(v)) > 1e-4:
            u_left = v / float(np.linalg.norm(v))
    elif "LeftShoulder" in read_map and "RightShoulder" in read_map:
        v = (_pos(read_map["LeftShoulder"]) - _pos(read_map["RightShoulder"])).astype(np.float64)
        v[1] = 0.0
        if float(np.linalg.norm(v)) > 1e-4:
            u_left = v / float(np.linalg.norm(v))

    u_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_fwd = np.cross(u_left, u_up)
    u_fwd_n = float(np.linalg.norm(u_fwd))
    u_fwd = u_fwd / u_fwd_n if u_fwd_n > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Columns [u_left, u_up, u_fwd] map canonical axes -> target facing axes; transpose maps target -> canonical.
    r_target_facing = np.column_stack([u_left, u_up, u_fwd]).astype(np.float32)
    r_facing_to_canon = r_target_facing.T.astype(np.float32)
    facing_yaw_deg = round(math.degrees(math.atan2(float(u_fwd[0]), float(u_fwd[2]))), 1)

    # 2. Automatic virtual T-pose swing alignment for limbs (handles A-pose rigs like Rigify's 30.9 deg arms).
    swing_mats = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_j, axis=0)
    arm_drop_angles: List[float] = []
    if auto_tpose:
        for jname, (child_name, max_deg) in _SWING_ALIGN_SPEC.items():
            if jname not in read_map or child_name not in read_map:
                continue
            j_idx, c_idx = name_to_idx[jname], name_to_idx[child_name]
            d_canon = canon_rest_pos[c_idx] - canon_rest_pos[j_idx]
            d_tgt = r_facing_to_canon @ (_pos(read_map[child_name]) - _pos(read_map[jname]))
            ang = _angle_between_deg(d_tgt, d_canon)
            if "Shoulder" in jname:
                arm_drop_angles.append(ang)
            if 1.5 < ang <= max_deg:
                swing_mats[j_idx] = _rotation_between_vectors(d_tgt, d_canon)
        for jname in _SWING_INHERIT_FROM_PARENT:
            if jname in name_to_idx:
                j_idx = name_to_idx[jname]
                p_idx = parents[j_idx]
                if p_idx >= 0:
                    swing_mats[j_idx] = swing_mats[p_idx]
    arm_drop_deg = round(float(np.mean(arm_drop_angles)), 1) if arm_drop_angles else 0.0

    # 3. Compute constant per-bone world-space basis offsets Q_read and Q_write.
    #    Canonical T-pose has R_c0 == I for every joint, so:
    #      R_t_world = R_c_world @ Q  <=>  R_c_world = R_t_world @ Q.T
    q_read = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_j, axis=0)
    q_write = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_j, axis=0)
    for j_idx, jname in enumerate(canon_names):
        if jname in read_map:
            r_t0 = _rot(read_map[jname])
            q_read[j_idx] = swing_mats[j_idx] @ r_facing_to_canon @ r_t0
        if jname in write_map:
            r_w0 = _rot(write_map[jname])
            q_write[j_idx] = swing_mats[j_idx] @ r_facing_to_canon @ r_w0
        elif jname in read_map:
            q_write[j_idx] = q_read[j_idx]

    # 4. Measure head-to-head leg lengths (immune to split 2-segment deform bones!) -> leg_scale.
    def _measure_leg_len(pos_fn, h_k, k_k, a_k) -> Optional[float]:
        if all(x is not None for x in (h_k, k_k, a_k)):
            p_h, p_k, p_a = pos_fn(h_k), pos_fn(k_k), pos_fn(a_k)
            return float(np.linalg.norm(p_k - p_h) + np.linalg.norm(p_a - p_k))
        return None

    canon_legs = [
        _measure_leg_len(lambda i: canon_rest_pos[i], name_to_idx["LeftHip"], name_to_idx["LeftKnee"], name_to_idx["LeftAnkle"]),
        _measure_leg_len(lambda i: canon_rest_pos[i], name_to_idx["RightHip"], name_to_idx["RightKnee"], name_to_idx["RightAnkle"]),
    ]
    canon_leg_len_m = float(np.mean([v for v in canon_legs if v and v > 1e-4]))

    tgt_legs = []
    for side in ("Left", "Right"):
        hk, kk, ak = read_map.get(f"{side}Hip"), read_map.get(f"{side}Knee"), read_map.get(f"{side}Ankle")
        L = _measure_leg_len(_pos, hk, kk, ak)
        if L and L > 1e-4:
            tgt_legs.append(L)
    if tgt_legs:
        target_leg_len_m = float(np.mean(tgt_legs))
        leg_scale = float(np.clip(target_leg_len_m / max(canon_leg_len_m, 1e-4), 0.15, 6.0))
    else:
        target_leg_len_m = canon_leg_len_m
        leg_scale = 1.0
        warnings.append("Legs not fully mapped; defaulting scale to 1.0x.")

    # 4b. Measure head-to-head arm lengths & shoulder height (for stylized hand/head handle Y scaling!).
    def _measure_arm_len(pos_fn, s_k, e_k, w_k) -> Optional[float]:
        if all(x is not None for x in (s_k, e_k, w_k)):
            p_s, p_e, p_w = pos_fn(s_k), pos_fn(e_k), pos_fn(w_k)
            return float(np.linalg.norm(p_e - p_s) + np.linalg.norm(p_w - p_e))
        return None

    canon_arms = [
        _measure_arm_len(lambda i: canon_rest_pos[i], name_to_idx["LeftShoulder"], name_to_idx["LeftElbow"], name_to_idx["LeftWrist"]),
        _measure_arm_len(lambda i: canon_rest_pos[i], name_to_idx["RightShoulder"], name_to_idx["RightElbow"], name_to_idx["RightWrist"]),
    ]
    canon_arm_len_m = float(np.mean([v for v in canon_arms if v and v > 1e-4]))
    canon_floor_y = float(min(canon_rest_pos[name_to_idx["LeftToe"], 1], canon_rest_pos[name_to_idx["RightToe"], 1]))
    canon_shoulder_y_m = float(
        0.5 * (canon_rest_pos[name_to_idx["LeftShoulder"], 1] + canon_rest_pos[name_to_idx["RightShoulder"], 1]) - canon_floor_y + 0.015
    )

    tgt_arms = []
    tgt_sh_ys = []
    for side in ("Left", "Right"):
        sk, ek, wk = read_map.get(f"{side}Shoulder"), read_map.get(f"{side}Elbow"), read_map.get(f"{side}Wrist")
        la = _measure_arm_len(_pos, sk, ek, wk)
        if la and la > 1e-4:
            tgt_arms.append(la)
        if sk:
            tgt_sh_ys.append(float(_pos(sk)[1]))
    arm_scale = float(np.clip(float(np.mean(tgt_arms)) / max(canon_arm_len_m, 1e-4), 0.15, 6.0)) if tgt_arms else leg_scale
    target_shoulder_y_m = float(np.mean(tgt_sh_ys)) if tgt_sh_ys else (canon_shoulder_y_m * leg_scale)

    # 5. Build virtual 23-joint target-proportion skeleton offsets & effective mapped parent links.
    #    Each mapped joint attaches directly to its nearest mapped ancestor so fewer spine bones
    #    (e.g. 2-bone KayKit or 3-bone Unreal/Rigify/CloudRig) rotate offsets by the true mapped
    #    parent orientation rather than an unmapped intermediate canonical joint!
    target_offsets_m = np.zeros((num_j, 3), dtype=np.float32)
    mapped_parents = list(parents)
    for j_idx, jname in enumerate(canon_names):
        p_idx = parents[j_idx]
        if p_idx < 0:
            target_offsets_m[j_idx] = 0.0
            mapped_parents[j_idx] = -1
            continue
        if jname not in read_map:
            has_mapped_descendant = False
            for k_idx, kname in enumerate(canon_names):
                if kname in read_map:
                    cur = parents[k_idx]
                    while cur >= 0:
                        if cur == j_idx:
                            has_mapped_descendant = True
                            break
                        cur = parents[cur]
                if has_mapped_descendant:
                    break
            target_offsets_m[j_idx] = 0.0 if has_mapped_descendant else (offsets_c[j_idx] * leg_scale)
            continue

        # Find nearest mapped ancestor.
        anc_idx = p_idx
        while anc_idx >= 0 and canon_names[anc_idx] not in read_map:
            anc_idx = parents[anc_idx]
        if anc_idx >= 0:
            mapped_parents[j_idx] = anc_idx
            raw_off = r_facing_to_canon @ (_pos(read_map[jname]) - _pos(read_map[canon_names[anc_idx]]))
            # Rotate limb segment offsets into the same virtual T-pose as their parent bone's swing!
            target_offsets_m[j_idx] = swing_mats[anc_idx] @ raw_off
        else:
            target_offsets_m[j_idx] = offsets_c[j_idx] * leg_scale

    # 6. Record rest floor reference heights for target feet/toes (so output aligns to target's floor).
    toe_ys = [_pos(read_map[n])[1] for n in ("LeftToe", "RightToe") if n in read_map]
    ankle_ys = [_pos(read_map[n])[1] for n in ("LeftAnkle", "RightAnkle") if n in read_map]
    if toe_ys:
        floor_ref_kind = "toe"
        floor_ref_y_m = float(min(toe_ys))
    elif ankle_ys:
        floor_ref_kind = "ankle"
        floor_ref_y_m = float(min(ankle_ys))
    else:
        floor_ref_kind = "none"
        floor_ref_y_m = 0.0

    # 7. Rigid control offsets:
    #    - Hips COG control offset relative to deform Hips
    hips_ctrl_offset = np.eye(4, dtype=np.float32)
    if "Hips" in read_map and "Hips" in write_map and read_map["Hips"] != write_map["Hips"]:
        m_def = _compose_rt4(_rot(read_map["Hips"]), _pos(read_map["Hips"]))
        m_ctl = _compose_rt4(_rot(write_map["Hips"]), _pos(write_map["Hips"]))
        hips_ctrl_offset = _invert_rt4(m_def) @ m_ctl

    #    - IK hand/foot controller offsets + rest pole vector calibration
    ik_offsets: Dict[str, np.ndarray] = {}
    pole_calib: Dict[str, dict] = {}
    for limb, (root_j, mid_j, end_j, _) in LIMB_CHAINS.items():
        tgt_bone = ik_controls[limb]["target"]
        if tgt_bone and tgt_bone in rest_world_pos_m and tgt_bone in rest_world_rot and end_j in read_map:
            m_eff = _compose_rt4(_rot(read_map[end_j]), _pos(read_map[end_j]))
            m_ctl = _compose_rt4(_rot(tgt_bone), _pos(tgt_bone))
            ik_offsets[limb] = _invert_rt4(m_eff) @ m_ctl

        pole_bone = ik_controls[limb]["pole"]
        if pole_bone and pole_bone in rest_world_pos_m and mid_j in read_map:
            p_mid = _pos(read_map[mid_j])
            p_pole = _pos(pole_bone)
            vec_world = p_pole - p_mid
            dist = float(np.linalg.norm(vec_world))
            if dist > 1e-4:
                dir_world = vec_world / dist
                # Express rest pole direction in the virtual T-pose canonical frame of the mid joint
                # so rotating by tgt_wr_canon[f, mid_idx] gives the exact animated fallback direction!
                mid_idx = name_to_idx[mid_j]
                local_dir = swing_mats[mid_idx] @ (r_facing_to_canon @ dir_world)
                local_dir = local_dir / max(float(np.linalg.norm(local_dir)), 1e-6)
                pole_calib[limb] = {
                    "dist_m": float(np.clip(dist, 0.25 * leg_scale, 2.0 * max(leg_scale, 1.0))),
                    "local_dir": local_dir.astype(np.float32),
                }

    return {
        "template": profile.get("template", "Custom"),
        "split_deform_control": bool(profile.get("split_deform_control", False)),
        "read_map": read_map,
        "write_map": write_map,
        "limb_modes": limb_modes,
        "ik_controls": ik_controls,
        "rig_prop_overrides": list(profile.get("rig_prop_overrides", [])),
        "canon_joint_names": canon_names,
        "canon_parents": parents,
        "facing_yaw_deg": facing_yaw_deg,
        "r_facing_to_canon": r_facing_to_canon,
        "arm_drop_deg": arm_drop_deg,
        "swing_mats": swing_mats,
        "q_read": q_read,
        "q_write": q_write,
        "canon_leg_len_m": round(canon_leg_len_m, 4),
        "target_leg_len_m": round(target_leg_len_m, 4),
        "leg_scale": round(leg_scale, 4),
        "arm_scale": round(arm_scale, 4),
        "canon_shoulder_y_m": round(canon_shoulder_y_m, 4),
        "target_shoulder_y_m": round(target_shoulder_y_m, 4),
        "target_offsets_m": target_offsets_m,
        "mapped_parents": mapped_parents,
        "floor_ref_kind": floor_ref_kind,
        "floor_ref_y_m": floor_ref_y_m,
        "hips_ctrl_offset": hips_ctrl_offset,
        "ik_offsets": ik_offsets,
        "pole_calib": pole_calib,
        "mapped_count": len(read_map),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Canonical Motion -> Target Rig Retargeting (FK + IK + Poles + Target Foot-IK)
# ---------------------------------------------------------------------------

def _solve_pole_positions(
    world_pos: np.ndarray,
    world_rot_canon: np.ndarray,
    root_idx: int,
    mid_idx: int,
    end_idx: int,
    pole_dist: float,
    rest_local_dir: np.ndarray,
) -> np.ndarray:
    """Computes smooth, flip-free world pole positions for a 2-bone limb across all frames."""
    num_frames = world_pos.shape[0]
    poles = np.zeros((num_frames, 3), dtype=np.float32)

    p_r = world_pos[:, root_idx]
    p_m = world_pos[:, mid_idx]
    p_e = world_pos[:, end_idx]

    seg_len = float(np.linalg.norm(p_m[0] - p_r[0]) + np.linalg.norm(p_e[0] - p_m[0]))
    lo_bend = max(1e-4, 0.03 * seg_len)
    hi_bend = max(2e-4, 0.09 * seg_len)

    prev_dir: Optional[np.ndarray] = None
    for f in range(num_frames):
        chord = p_e[f] - p_r[f]
        chord_len2 = float(np.dot(chord, chord))
        chord_dir = chord / max(math.sqrt(chord_len2), 1e-6)

        # Kinematic fallback from mid joint orientation (exact at rest pose & straight limbs).
        kin_dir = world_rot_canon[f, mid_idx] @ rest_local_dir
        kin_dir = kin_dir - float(np.dot(kin_dir, chord_dir)) * chord_dir
        kin_n = float(np.linalg.norm(kin_dir))
        if kin_n > 1e-5:
            kin_dir = kin_dir / kin_n
        elif prev_dir is not None:
            kin_dir = prev_dir.copy()
        else:
            kin_dir = rest_local_dir.copy()

        # Geometric bend direction perpendicular to hip->ankle (or shoulder->wrist) chord.
        t_proj = float(np.clip(np.dot(p_m[f] - p_r[f], chord) / max(chord_len2, 1e-8), 0.0, 1.0))
        proj = p_r[f] + t_proj * chord
        bend = p_m[f] - proj
        bend_n = float(np.linalg.norm(bend))

        if bend_n > lo_bend:
            geo_dir = bend / bend_n
            # Smoothly blend from kinematic fallback to true bend plane as flexion grows.
            u = float(np.clip((bend_n - lo_bend) / max(hi_bend - lo_bend, 1e-6), 0.0, 1.0))
            alpha = u * u * (3.0 - 2.0 * u)
            # Only guard against opposite blend if kinematic fallback is nearly opposite during tiny bend.
            if float(np.dot(geo_dir, kin_dir)) < -0.5 and u < 0.8:
                pole_dir = kin_dir
            else:
                pole_dir = (1.0 - alpha) * kin_dir + alpha * geo_dir
                pn = float(np.linalg.norm(pole_dir))
                pole_dir = pole_dir / pn if pn > 1e-5 else geo_dir
        else:
            pole_dir = kin_dir

        prev_dir = pole_dir
        poles[f] = p_m[f] + pole_dir.astype(np.float32) * float(pole_dist)

    return poles


def retarget_motion_to_target(
    canon_root_m: np.ndarray,
    canon_local_rots: np.ndarray,
    calib: dict,
    pred_contacts: Optional[np.ndarray] = None,
    foot_indices: Sequence[int] = DEFAULT_FOOT_INDICES,
    fps: float = 30.0,
    apply_target_foot_ik: bool = True,
    scale_root_xz: bool = True,
    anchor_start_xz_m: Optional[Tuple[float, float]] = None,
    locked_frames: Sequence[int] = (),
    target_handles: Optional[Sequence[dict]] = None,
) -> dict:
    """Retargets a canonical 23-joint motion clip onto a calibrated target rig (FK + IK + Poles).

    Returns world-space trajectories in BVH Y-up meters ready for top-down DCC baking.
    """
    canon_names: List[str] = calib["canon_joint_names"]
    parents: List[int] = calib["canon_parents"]
    mapped_parents: List[int] = calib.get("mapped_parents", parents)
    name_to_idx = {n: i for i, n in enumerate(canon_names)}
    leg_scale = float(calib["leg_scale"])
    target_offsets_m: np.ndarray = calib["target_offsets_m"]
    q_read: np.ndarray = calib["q_read"]
    q_write: np.ndarray = calib["q_write"]
    read_map: Dict[str, str] = calib["read_map"]
    write_map: Dict[str, str] = calib["write_map"]
    limb_modes: Dict[str, str] = calib["limb_modes"]
    ik_controls: Dict[str, Dict[str, str]] = calib["ik_controls"]
    ik_offsets: Dict[str, np.ndarray] = calib["ik_offsets"]
    pole_calib: Dict[str, dict] = calib["pole_calib"]

    root_in = np.asarray(canon_root_m, dtype=np.float32)
    rots_in = np.asarray(canon_local_rots, dtype=np.float32)
    num_frames = root_in.shape[0]

    # Convert canonical local rotations -> world rotations -> effective local rotations under mapped_parents
    # so target-proportion FK uses the target's true mapped parent rotations (exact for 2/3-bone spines!).
    _, canon_wr = forward_kinematics_np(root_in, rots_in, parents, DEFAULT_CANONICAL_OFFSETS_M)
    eff_local_rots = rots_in.copy()
    for j_idx, mp in enumerate(mapped_parents):
        if mp != parents[j_idx] and mp >= 0:
            eff_local_rots[:, j_idx] = np.einsum("fji,fjk->fik", canon_wr[:, mp], canon_wr[:, j_idx])

    # 1. Scale root trajectory by leg_scale (keeping stride length physically proportional to leg length).
    tgt_root_m = root_in.copy()
    if scale_root_xz:
        start_xz = np.array(
            anchor_start_xz_m if anchor_start_xz_m is not None else (root_in[0, 0] * leg_scale, root_in[0, 2] * leg_scale),
            dtype=np.float32,
        )
        tgt_root_m[:, 0] = start_xz[0] + (root_in[:, 0] - root_in[0, 0]) * leg_scale
        tgt_root_m[:, 2] = start_xz[1] + (root_in[:, 2] - root_in[0, 2]) * leg_scale
    tgt_root_m[:, 1] = root_in[:, 1] * leg_scale

    # 2. Run target-proportion FK and align vertical floor to target's rest ankle/toe ground height.
    tgt_wp, tgt_wr = forward_kinematics_np(tgt_root_m, eff_local_rots, mapped_parents, target_offsets_m)
    floor_kind = calib["floor_ref_kind"]
    floor_ref_y = float(calib["floor_ref_y_m"])
    if floor_kind == "toe":
        ref_indices = [name_to_idx[n] for n in ("LeftToe", "RightToe") if n in read_map]
    elif floor_kind == "ankle":
        ref_indices = [name_to_idx[n] for n in ("LeftAnkle", "RightAnkle") if n in read_map]
    else:
        ref_indices = []
    if ref_indices:
        clip_floor_y = float(np.percentile(tgt_wp[:, ref_indices, 1], 2.0))
        tgt_root_m[:, 1] -= (clip_floor_y - floor_ref_y)

    # 3. Run scale-aware Foot-Lock IK in the target rig's exact proportions!
    tgt_local_rots = eff_local_rots.copy()
    if apply_target_foot_ik and num_frames >= 4:
        tgt_root_m, tgt_local_rots = apply_foot_lock_ik(
            root_pos_m=tgt_root_m,
            local_rots=tgt_local_rots,
            pred_contacts=pred_contacts,
            joint_names=canon_names,
            parents=mapped_parents,
            offsets_m=target_offsets_m,
            foot_indices=list(foot_indices),
            locked_frames=tuple(locked_frames),
            blend_frames=4,
            fps=fps,
            max_pelvis_drop_m=0.06,
            char_scale=leg_scale,
        )
    tgt_wp, tgt_wr = forward_kinematics_np(tgt_root_m, tgt_local_rots, mapped_parents, target_offsets_m)

    # 3b. Optional exact unscaled 3D handle blending for IK effectors (lets stylized arm/leg lengths hit world props).
    if target_handles:
        eff_to_joint = {
            "left_hand": "LeftWrist",
            "right_hand": "RightWrist",
            "left_foot": "LeftAnkle",
            "right_foot": "RightAnkle",
        }
        for hdl in target_handles:
            eff_key = str(hdl.get("effector", "")).lower()
            jname = eff_to_joint.get(eff_key)
            if jname is None or jname not in name_to_idx:
                continue
            j_idx = name_to_idx[jname]
            f0 = max(0, int(hdl.get("frame_start", 1)) - 1)
            f1 = min(num_frames - 1, int(hdl.get("frame_end", f0 + 1)) - 1)
            if f1 < f0:
                continue
            wpos = np.asarray(hdl["world_pos_m"], dtype=np.float32)
            base_w = float(np.clip(hdl.get("weight", 1.0), 0.0, 1.0))
            w_arr = hdl.get("weights")
            for idx_in_span, f in enumerate(range(f0, f1 + 1)):
                wf = float(np.clip(w_arr[idx_in_span], 0.0, 1.0)) if (w_arr is not None and idx_in_span < len(w_arr)) else base_w
                if wf <= 1e-4:
                    continue
                p_goal = wpos[idx_in_span] if (wpos.ndim == 2 and idx_in_span < len(wpos)) else (wpos if wpos.ndim == 1 else wpos[-1])
                tgt_wp[f, j_idx] = (1.0 - wf) * tgt_wp[f, j_idx] + wf * p_goal

    # 4. Build world-space target poses for COG/Hips, FK controls, IK targets, and IK poles.
    #    Skip FK limb bones for limbs driven in IK mode (keep Toe FK so foot push-off stays crisp).
    ik_skipped_joints = set()
    for limb, (root_j, mid_j, end_j, _) in LIMB_CHAINS.items():
        if limb_modes.get(limb) == "IK" and limb in ik_offsets:
            ik_skipped_joints.update((root_j, mid_j, end_j))

    hips_ctrl_out = None
    if "Hips" in write_map:
        hips_pos = np.zeros((num_frames, 3), dtype=np.float32)
        hips_rot = np.zeros((num_frames, 3, 3), dtype=np.float32)
        hips_off = calib["hips_ctrl_offset"]
        for f in range(num_frames):
            r_def = tgt_wr[f, 0] @ q_read[0]
            m_def = _compose_rt4(r_def, tgt_wp[f, 0])
            m_ctl = m_def @ hips_off
            hips_pos[f] = m_ctl[:3, 3]
            hips_rot[f] = m_ctl[:3, :3]
        hips_ctrl_out = {
            "bone": write_map["Hips"],
            "pos_m": hips_pos,
            "rot": hips_rot,
        }

    # FK controls in topological order (parents always before children).
    fk_rotations = []
    seen_write_bones = set()
    if hips_ctrl_out is not None:
        seen_write_bones.add(hips_ctrl_out["bone"])
    for j_idx, jname in enumerate(canon_names):
        if j_idx == 0 or jname in ik_skipped_joints:
            continue
        wbone = write_map.get(jname, "")
        if not wbone or wbone in seen_write_bones:
            continue
        seen_write_bones.add(wbone)
        ctrl_rots = np.einsum("fij,jk->fik", tgt_wr[:, j_idx], q_write[j_idx]).astype(np.float32)
        fk_rotations.append({
            "canonical": jname,
            "bone": wbone,
            "rot": ctrl_rots,
        })

    # IK targets & poles for IK-mode limbs.
    ik_targets_out: Dict[str, dict] = {}
    ik_poles_out: Dict[str, dict] = {}
    for limb, (root_j, mid_j, end_j, _) in LIMB_CHAINS.items():
        if limb_modes.get(limb) != "IK" or limb not in ik_offsets:
            continue
        eff_idx = name_to_idx[end_j]
        off4 = ik_offsets[limb]
        t_pos = np.zeros((num_frames, 3), dtype=np.float32)
        t_rot = np.zeros((num_frames, 3, 3), dtype=np.float32)
        for f in range(num_frames):
            r_def = tgt_wr[f, eff_idx] @ q_read[eff_idx]
            m_def = _compose_rt4(r_def, tgt_wp[f, eff_idx])
            m_ctl = m_def @ off4
            t_pos[f] = m_ctl[:3, 3]
            t_rot[f] = m_ctl[:3, :3]
        ik_targets_out[limb] = {
            "bone": ik_controls[limb]["target"],
            "pos_m": t_pos,
            "rot": t_rot,
        }

        if limb in pole_calib and ik_controls[limb]["pole"]:
            p_pos = _solve_pole_positions(
                tgt_wp,
                tgt_wr,
                name_to_idx[root_j],
                name_to_idx[mid_j],
                eff_idx,
                pole_calib[limb]["dist_m"],
                pole_calib[limb]["local_dir"],
            )
            ik_poles_out[limb] = {
                "bone": ik_controls[limb]["pole"],
                "pos_m": p_pos,
            }

    return {
        "hips_ctrl": hips_ctrl_out,
        "fk_rotations": fk_rotations,
        "ik_targets": ik_targets_out,
        "ik_poles": ik_poles_out,
        "rig_prop_overrides": calib["rig_prop_overrides"],
        "target_world_pos_m": tgt_wp,
        "target_root_m": tgt_root_m,
        "leg_scale": leg_scale,
    }


# ---------------------------------------------------------------------------
# Target Rig Pose -> Canonical 23-Joint Pose (Bidirectional Input Support)
# ---------------------------------------------------------------------------

def target_pose_to_canonical(
    posed_world_pos_m: Dict[str, Sequence[float]],
    posed_world_rot: Dict[str, Sequence[Sequence[float]]],
    calib: dict,
    canon_offsets_m: Optional[np.ndarray] = None,
) -> dict:
    """Converts a single posed target rig snapshot (evaluated deform bones) into a canonical 23-joint pose."""
    canon_names: List[str] = calib["canon_joint_names"]
    parents: List[int] = calib["canon_parents"]
    read_map: Dict[str, str] = calib["read_map"]
    q_read: np.ndarray = calib["q_read"]
    leg_scale = max(float(calib["leg_scale"]), 1e-4)
    offsets_c = (
        np.asarray(canon_offsets_m, dtype=np.float32)
        if canon_offsets_m is not None
        else DEFAULT_CANONICAL_OFFSETS_M
    )
    num_j = len(canon_names)

    # 1. Recover canonical world rotations for mapped joints; fill unmapped joints from parent.
    world_rots = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_j, axis=0)
    mapped_flags = [False] * num_j
    for j_idx, jname in enumerate(canon_names):
        bname = read_map.get(jname, "")
        if bname and bname in posed_world_rot:
            r_t = _orthonormalize_rot3(posed_world_rot[bname])
            world_rots[j_idx] = r_t @ q_read[j_idx].T
            mapped_flags[j_idx] = True
        elif parents[j_idx] >= 0:
            world_rots[j_idx] = world_rots[parents[j_idx]]

    # 2. Smoothly split rotation across unmapped intermediate spine joints (e.g., 2-bone spine -> Chest..Chest4).
    spine_chain = [0, 1, 2, 3, 4]
    i = 0
    while i < len(spine_chain) - 1:
        if mapped_flags[spine_chain[i]]:
            nxt = i + 1
            while nxt < len(spine_chain) and not mapped_flags[spine_chain[nxt]]:
                nxt += 1
            if nxt < len(spine_chain) and nxt > i + 1:
                r0, r1 = world_rots[spine_chain[i]], world_rots[spine_chain[nxt]]
                span = float(nxt - i)
                for step in range(1, nxt - i):
                    world_rots[spine_chain[i + step]] = slerp_rotation_matrix(r0, r1, step / span)
            i = nxt
        else:
            i += 1

    # 3. Parent-relative local rotations.
    local_rots = np.zeros((num_j, 3, 3), dtype=np.float32)
    for j_idx, p_idx in enumerate(parents):
        if p_idx < 0:
            local_rots[j_idx] = world_rots[j_idx]
        else:
            local_rots[j_idx] = world_rots[p_idx].T @ world_rots[j_idx]

    # 4. Scale root position into canonical 100STYLE meters & align floor height.
    if "Hips" in read_map and read_map["Hips"] in posed_world_pos_m:
        hips_pos = np.asarray(posed_world_pos_m[read_map["Hips"]], dtype=np.float32)
        root_pos_m = hips_pos / leg_scale
        # Shift Y so canonical rest floor matches target's rest floor difference.
        wp, _ = forward_kinematics_np(root_pos_m[None, :], local_rots[None, :], parents, offsets_c)
        canon_min_y = float(np.min(wp[0, [17, 18, 21, 22], 1]))
        tgt_foot_ys = [
            float(posed_world_pos_m[read_map[n]][1])
            for n in ("LeftToe", "RightToe", "LeftAnkle", "RightAnkle")
            if n in read_map and read_map[n] in posed_world_pos_m
        ]
        if tgt_foot_ys:
            tgt_lift_canon = (min(tgt_foot_ys) - float(calib["floor_ref_y_m"])) / leg_scale
            root_pos_m[1] -= (canon_min_y - (0.015 + tgt_lift_canon))
    else:
        root_pos_m = np.array([0.0, 0.95, 0.0], dtype=np.float32)

    return {
        "root_pos_m": [float(v) for v in root_pos_m],
        "local_rots": {
            jname: [[float(v) for v in row] for row in local_rots[j_idx]]
            for j_idx, jname in enumerate(canon_names)
        },
    }


def scale_path_curve_to_canonical(path_curve: Optional[dict], calib: dict) -> Optional[dict]:
    """Scales a scene-space floor path curve into canonical 100STYLE meters using 1 / leg_scale."""
    if not isinstance(path_curve, dict) or not path_curve.get("points_xz_m"):
        return path_curve
    leg_scale = max(float(calib["leg_scale"]), 1e-4)
    out = dict(path_curve)
    out["points_xz_m"] = [
        [round(float(pt[0]) / leg_scale, 5), round(float(pt[1]) / leg_scale, 5)]
        for pt in path_curve["points_xz_m"]
    ]
    return out


def scale_handles_to_canonical(handles: Sequence[dict], calib: dict) -> List[dict]:
    """Scales scene-space 3D effector handle targets into canonical 100STYLE meters for model guidance.

    XZ scales by ``1 / leg_scale`` to match root travel; foot Y scales by ``1 / leg_scale`` above floor,
    while hand/head Y maps relative to shoulder height using ``arm_scale`` so short-legged stylized rigs
    (like Barbarian at 0.43x legs / 0.88x arms) don't send hand targets flying 3m into the sky.
    """
    leg_scale = max(float(calib["leg_scale"]), 1e-4)
    arm_scale = max(float(calib.get("arm_scale", leg_scale)), 1e-4)
    floor_ref = float(calib["floor_ref_y_m"])
    tgt_sh_y = float(calib.get("target_shoulder_y_m", 1.37 * leg_scale))
    canon_sh_y = float(calib.get("canon_shoulder_y_m", 1.37))

    def _scale_pt(pt, is_foot: bool):
        y_t = float(pt[1])
        if is_foot:
            y_c = 0.015 + (y_t - floor_ref) / leg_scale
        else:
            y_c = float(np.clip(canon_sh_y + (y_t - tgt_sh_y) / arm_scale, 0.10, 2.30))
        return [
            round(float(pt[0]) / leg_scale, 5),
            round(y_c, 5),
            round(float(pt[2]) / leg_scale, 5),
        ]

    scaled: List[dict] = []
    for hdl in handles:
        entry = dict(hdl)
        eff = str(hdl.get("effector", "")).lower()
        is_foot = "foot" in eff
        wp = hdl.get("world_pos_m")
        if isinstance(wp, list) and len(wp) > 0:
            if isinstance(wp[0], (list, tuple)):
                entry["world_pos_m"] = [_scale_pt(p, is_foot) for p in wp]
            else:
                entry["world_pos_m"] = _scale_pt(wp, is_foot)
        scaled.append(entry)
    return scaled
