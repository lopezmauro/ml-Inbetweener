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

import json
import math
import re
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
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
# Template Discovery & Loading (mapping_templates/*.json)
# ---------------------------------------------------------------------------

def _filter_existing(mapping: Dict[str, str], bone_set: set) -> Dict[str, str]:
    return {k: v for k, v in mapping.items() if v and v in bone_set}


def load_mapping_template(
    template_data: dict,
    bone_names: Sequence[str],
    ik_props: Optional[Dict[str, Dict[str, float]]] = None,
) -> dict:
    """Hydrates a JSON template dict against ``bone_names`` and live rig ``ik_props``."""
    bset = set(bone_names)
    read_map = _filter_existing(dict(template_data.get("read_map", {})), bset)
    write_map = _filter_existing(dict(template_data.get("write_map", read_map)), bset)
    limb_modes = {
        limb: ("IK" if str(template_data.get("limb_modes", {}).get(limb, "FK")).upper() == "IK" else "FK")
        for limb in LIMB_CHAINS
    }
    raw_ik = template_data.get("ik_controls", {})
    ik_controls = {}
    for limb in LIMB_CHAINS:
        ctl = raw_ik.get(limb, {})
        tgt = str(ctl.get("target", ""))
        pol = str(ctl.get("pole", ""))
        ik_controls[limb] = {
            "target": tgt if tgt in bset else "",
            "pole": pol if pol in bset else "",
        }

    # Resolve optional rig custom-property IK/FK switches (e.g., Rigify IK_FK, CloudRig ik_*).
    for limb, spec in template_data.get("ik_mode_props", {}).items():
        if limb not in limb_modes or not ik_props:
            continue
        pbone = str(spec.get("bone", ""))
        pkey = str(spec.get("prop", ""))
        if pbone in ik_props and pkey in ik_props[pbone]:
            val = float(ik_props[pbone][pkey])
            if "fk_when_gt" in spec:
                limb_modes[limb] = "FK" if val > float(spec["fk_when_gt"]) else "IK"
            elif "ik_when_gt" in spec:
                limb_modes[limb] = "IK" if val > float(spec["ik_when_gt"]) else "FK"
        if limb_modes[limb] == "FK" and spec.get("fk_toe") and spec["fk_toe"] in bset:
            toe_slot = "LeftToe" if limb == "left_leg" else "RightToe"
            write_map[toe_slot] = str(spec["fk_toe"])

    rig_prop_overrides = []
    for ov in template_data.get("rig_prop_overrides", []):
        pbone = str(ov.get("bone", ""))
        if pbone not in bset:
            continue
        only_ik = ov.get("only_if_ik")
        if only_ik and limb_modes.get(str(only_ik)) != "IK":
            continue
        rig_prop_overrides.append({
            "bone": pbone,
            "prop": str(ov.get("prop", "")),
            "value": ov.get("value"),
        })

    return {
        "template": str(template_data.get("template", "Template")),
        "split_deform_control": bool(template_data.get("split_deform_control", False)),
        "read_map": read_map,
        "write_map": write_map,
        "limb_modes": limb_modes,
        "ik_controls": ik_controls,
        "rig_prop_overrides": rig_prop_overrides,
    }


def find_matching_templates(
    bone_names: Sequence[str],
    template_dirs: Sequence[Path],
    ik_props: Optional[Dict[str, Dict[str, float]]] = None,
    min_overlap: float = 0.85,
) -> List[dict]:
    """Scans ``mapping_templates/*.json`` and returns matching templates sorted by confidence."""
    bset = set(bone_names)
    if not bset:
        return []
    matches: List[dict] = []
    seen_paths = set()
    for tdir in template_dirs:
        pdir = Path(tdir)
        if not pdir.is_dir():
            continue
        for jf in sorted(pdir.glob("*.json")):
            rpath = str(jf.resolve())
            if rpath in seen_paths:
                continue
            seen_paths.add(rpath)
            try:
                raw = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict) or not raw.get("read_map"):
                continue

            match_bones = raw.get("match_bones")
            if isinstance(match_bones, list) and match_bones:
                if not set(match_bones).issubset(bset):
                    continue

            ref_bones = set(raw.get("read_map", {}).values())
            if raw.get("split_deform_control"):
                ref_bones.update(raw.get("write_map", {}).values())
            for ctl in raw.get("ik_controls", {}).values():
                if ctl.get("target"):
                    ref_bones.add(ctl["target"])
            ref_bones = {b for b in ref_bones if b}
            if not ref_bones:
                continue
            overlap = len(ref_bones & bset) / float(len(ref_bones))
            if overlap < float(min_overlap):
                continue

            profile = load_mapping_template(raw, bone_names, ik_props=ik_props)
            matches.append({
                "name": profile["template"],
                "path": rpath,
                "match_pct": int(round(overlap * 100.0)),
                "overlap": overlap,
                "profile": profile,
            })
    matches.sort(key=lambda m: (m["overlap"], len(m["profile"]["read_map"])), reverse=True)
    return matches


# ---------------------------------------------------------------------------
# Semantic Bone Name Scorer (Precomputed E5 Table + Character N-Gram Fallback)
# ---------------------------------------------------------------------------

_VOCAB_CACHE: Optional[dict] = None

_RIG_PREFIX_TOKENS: Set[str] = {
    "def", "fk", "ik", "mstr", "master", "ctrl", "ctl", "con", "org", "mch", "mech",
    "jnt", "joint", "bn", "bone", "skn", "skin", "rig", "bip", "bip01", "bip001",
    "mixamorig", "mixamorig1", "cc", "base", "valvebiped", "b", "c", "j", "w",
}


def _load_rig_vocab_emb() -> Optional[dict]:
    """Lazily loads ``inference/rig_vocab_emb.npz`` into memory (pure NumPy)."""
    global _VOCAB_CACHE
    if _VOCAB_CACHE is not None:
        return _VOCAB_CACHE
    npz_path = Path(__file__).with_name("rig_vocab_emb.npz")
    if not npz_path.exists():
        return None
    data = np.load(npz_path, allow_pickle=False)
    vocab = [str(x) for x in data["vocab"].tolist()]
    roles = [str(x) for x in data["roles"].tolist()]
    role_sim = data["role_sim"].astype(np.float32)
    ngram_index: Dict[str, List[int]] = {}
    vocab_ngram_lens: List[int] = []
    for v_idx, w in enumerate(vocab):
        ngs = _char_ngrams(w)
        vocab_ngram_lens.append(len(ngs))
        for ng in ngs:
            ngram_index.setdefault(ng, []).append(v_idx)
    _VOCAB_CACHE = {
        "vocab": vocab,
        "vocab_index": {w: i for i, w in enumerate(vocab)},
        "ngram_index": ngram_index,
        "vocab_ngram_lens": vocab_ngram_lens,
        "ngram_cache": {},
        "roles": roles,
        "role_to_idx": {r: i for i, r in enumerate(roles)},
        "role_sim": role_sim,
    }
    return _VOCAB_CACHE


def _char_ngrams(token: str, ns: Tuple[int, ...] = (3, 4)) -> Set[str]:
    padded = f"^{token.lower()}$"
    out: Set[str] = set()
    for n in ns:
        if len(padded) >= n:
            for i in range(len(padded) - n + 1):
                out.add(padded[i : i + n])
    if not out:
        out.add(padded)
    return out


def _side_of_name(name: str) -> Optional[str]:
    """Detects multilingual Left/Right side token without false positives like 'pelvis' or 'collar'."""
    if "左" in name and "右" not in name:
        return "left"
    if "右" in name and "左" not in name:
        return "right"

    spaced = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
    parts = [p.lower() for p in re.split(r"[._\-\s:/\\]+", spaced) if p]
    left_exact = {"l", "left", "lf", "lt", "izq", "izquierda", "gauche", "links", "esq", "esquerda", "sx", "sinistra", "hidari"}
    right_exact = {"r", "right", "rt", "rg", "der", "derecha", "droite", "rechts", "dir", "direita", "dx", "destra", "migi"}

    has_l = any(p in left_exact or re.fullmatch(r"(left|izq|links)\d*", p) for p in parts)
    has_r = any(p in right_exact or re.fullmatch(r"(right|der|rechts)\d*", p) for p in parts)
    if has_l and not has_r:
        return "left"
    if has_r and not has_l:
        return "right"

    low = name.lower()
    if "left" in low and "right" not in low:
        return "left"
    if "right" in low and "left" not in low:
        return "right"
    return None


def _tokenize_bone_name(name: str) -> Tuple[List[str], Dict[str, bool]]:
    """Splits a bone name into semantic tokens (with compound joins) plus rig-tag flags."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
    spaced = re.sub(r"([a-zA-Z])(\d+)", r"\1_\2", spaced)
    raw_parts = [p.lower() for p in re.split(r"[._\-\s:/\\]+", spaced) if p]

    flags = {
        "ik": any(p == "ik" or (p.startswith("ik") and len(p) <= 4) for p in raw_parts),
        "fk": "fk" in raw_parts,
        "pole": any(p in ("pole", "pv", "polevector", "swivel") for p in raw_parts),
        "def": "def" in raw_parts,
        "mch": any(p in ("mch", "org", "mech", "wgt", "vis", "tweak") for p in raw_parts),
        "mstr": any(p in ("mstr", "master", "torso", "cog", "root") for p in raw_parts),
        "ik_target_name": ("ik" in raw_parts and "target" in raw_parts),
    }

    side_tokens = {
        "l", "r", "left", "right", "lf", "rt", "izq", "der", "gauche", "droite",
        "links", "rechts", "esq", "dir", "sx", "dx", "hidari", "migi",
    }
    clean: List[str] = []
    for p in raw_parts:
        p = p.replace("左", "").replace("右", "")
        if not p or p.isdigit() or p in side_tokens or p in _RIG_PREFIX_TOKENS:
            continue
        clean.append(p)

    compounds: List[str] = []
    for a, b in zip(clean[:-1], clean[1:]):
        compounds.append(a + b)
        compounds.append(f"{a}_{b}")
    return clean + compounds, flags


def score_bone_name_roles(name: str) -> Tuple[Dict[str, float], Dict[str, bool]]:
    """Scores a bone name across all 16 semantic roles using ``rig_vocab_emb.npz`` + char n-grams."""
    tokens, flags = _tokenize_bone_name(name)
    emb = _load_rig_vocab_emb()
    if emb is None:
        return {}, flags

    vocab_index = emb["vocab_index"]
    ngram_index = emb["ngram_index"]
    vocab_ngram_lens = emb["vocab_ngram_lens"]
    ngram_cache = emb["ngram_cache"]
    roles = emb["roles"]
    role_sim = emb["role_sim"]
    num_r = len(roles)

    best_scores = np.zeros(num_r, dtype=np.float32)
    generic_limb_toks = {"arm", "leg"}
    has_specific_part = any(
        tok not in generic_limb_toks
        and (vocab_index.get(tok) is not None)
        and float(role_sim[vocab_index[tok]].max()) >= 0.70
        for tok in tokens
    )
    for tok in tokens:
        idx = vocab_index.get(tok)
        if idx is not None:
            vec = role_sim[idx]
            if tok in generic_limb_toks and has_specific_part:
                weight = 0.25
            else:
                weight = 1.15 if len(tok) >= 7 else 1.0
            best_scores = np.maximum(best_scores, vec * weight)
        elif len(tok) >= 3 and "_" not in tok:
            cached = ngram_cache.get(tok)
            if cached is None:
                q_ng = _char_ngrams(tok)
                q_len = float(len(q_ng))
                hits: Dict[int, int] = {}
                for ng in q_ng:
                    for v_idx in ngram_index.get(ng, ()):
                        hits[v_idx] = hits.get(v_idx, 0) + 1
                scored = []
                for v_idx, inter in hits.items():
                    sim = inter / math.sqrt(q_len * float(vocab_ngram_lens[v_idx]))
                    if sim >= 0.35:
                        scored.append((sim, v_idx))
                if scored:
                    scored.sort(reverse=True)
                    top_k = scored[:3]
                    w_sum = sum(sv for sv, _ in top_k)
                    blended = np.zeros(num_r, dtype=np.float32)
                    for sv, v_idx in top_k:
                        blended += (sv / max(w_sum, 1e-6)) * role_sim[v_idx]
                    conf = min(1.0, top_k[0][0] / 0.58)
                    cached = blended * conf
                else:
                    cached = np.zeros(num_r, dtype=np.float32)
                ngram_cache[tok] = cached
            best_scores = np.maximum(best_scores, cached)

    scores = {r: float(best_scores[i]) for i, r in enumerate(roles)}
    return scores, flags


def _is_split_limb_segment(name: str, side: Optional[str]) -> bool:
    """Detects bendy/twist split limb sub-segments (e.g., DEF-thigh.L.001, DEF-Thigh_2.L, shoulderTwist2_env).

    Preserves sequential whole-limb chains like ``BND_L_Arm1/Arm2/Arm3`` and ``BND_L_Leg1/Leg2/Leg3``
    as well as twist-chain roots (``Twist0``) which some rigs use as their sole upper-limb deform joint.
    """
    if side is None:
        return False
    low = name.lower()
    if re.search(r"\.00[1-9]$", low):
        return True
    if re.search(r"twist[_\-]?[1-9]", low):
        return True
    if re.search(r"(thigh|shin|knee|calf|forearm|upperarm|lowerarm|upper_arm|lower_arm)[_\-]?[2-9]", low):
        return True
    return False


_HARD_IGNORE_TOKENS: Set[str] = {
    # Rig helpers / widgets / rivets / bendy sub-controls
    "cor", "str", "hng", "os", "child", "parent", "tweak", "mch", "org", "wgt", "vis",
    "hlp", "helper", "rivet", "rivetenv", "bend", "bendy", "splay", "thickness", "settings",
    "chk", "stretch", "leaf", "nub", "corrective", "collision", "grip", "handgrip", "handslot",
    # Fingers (even when compounded with 'hand', e.g., L_handThumb_ctrl, LeftHandIndex1)
    "finger", "fingers", "thumb", "index", "middle", "ring", "pinky", "pointer",
    "metacarpal", "phalanx", "knuckle", "fingertip",
    # Face detail
    "eyelid", "eyebrow", "eyelash", "eyeball", "pupil", "iris", "jaw", "tongue",
    "mouth", "lip", "lips", "teeth", "tooth", "cheek", "nostril", "nose", "brow",
    # Garments / hair / props (even when compounded with 'back', e.g., BND_C_SkirtBack_3, PonchoBack)
    "skirt", "poncho", "cape", "cloak", "hood", "hair", "ponytail", "braid", "bangs",
    "scarf", "belt", "strap", "buckle", "pouch", "ribbon", "cloth", "clothes", "dress",
    "sleeve", "weapon", "sword", "gun", "shield", "prop", "glut", "glute", "boob", "breast",
}


def _is_ignored_bone(name: str, scores: Optional[Dict[str, float]] = None, flags: Optional[Dict[str, bool]] = None) -> bool:
    if flags and flags.get("mch"):
        return True
    spaced = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
    spaced = re.sub(r"([a-zA-Z])(\d+)", r"\1_\2", spaced)
    low = name.lower()
    if any(k in low for k in ("handslot", "corrective", "tweak", "weapon", "prop", "root_motion", "rivet", "poncho", "skirt", "handgrip")):
        return True
    # Allow Twist0 / twist_0 roots (some rigs skin upper arm / thigh directly to Twist0), ignore other twist joints.
    if "twist" in low and not re.search(r"twist[_\-]?0(?:\D|$)", low):
        return True
    toks = [t for t in re.split(r"[._\-\s:/\\]+", spaced.lower()) if t]
    if any(t in _HARD_IGNORE_TOKENS for t in toks):
        return True
    if scores:
        ign = float(scores.get("ignore", 0.0))
        body_max = max(
            (float(scores.get(r, 0.0)) for r in (
                "hips", "spine", "chest", "neck", "head", "collar",
                "upper_arm", "forearm", "wrist", "thigh", "shin", "ankle", "toe",
            )),
            default=0.0,
        )
        if ign >= 0.72 and ign > body_max + 0.05:
            return True
    return False


# ---------------------------------------------------------------------------
# Generic Auto-Mapper (Semantic Embeddings + 3D Geometry + Hierarchy + UI Freedom)
# ---------------------------------------------------------------------------

def _is_descendant(child: str, ancestor: str, parents: Dict[str, str], max_depth: int = 16) -> int:
    """Returns hop count (>0) if ``child`` descends from ``ancestor``, else 0."""
    cur = parents.get(child, "")
    steps = 1
    while cur and steps <= max_depth:
        if cur == ancestor:
            return steps
        cur = parents.get(cur, "")
        steps += 1
    return 0


def _compute_normalized_rest_coords(
    pool: Sequence[str],
    rest_pos_m: Dict[str, Sequence[float]],
    bone_scores: Dict[str, Dict[str, float]],
    bone_sides: Dict[str, Optional[str]],
) -> Tuple[Dict[str, Tuple[float, float, float]], float]:
    """Normalizes candidate rest positions to facing-aligned (nx, ny, nz) with ny in [0, 1] and +nx = Left."""
    pts = {b: np.asarray(rest_pos_m[b], dtype=np.float64) for b in pool if b in rest_pos_m}
    if len(pts) < 4:
        return {}, 1.0

    ys = [p[1] for p in pts.values()]
    y_min = min(ys)
    y_max = max(ys)
    height = max(float(y_max - y_min), 0.20)

    l_pts = [pts[b] for b in pts if bone_sides.get(b) == "left"]
    r_pts = [pts[b] for b in pts if bone_sides.get(b) == "right"]
    if l_pts and r_pts:
        lr = np.mean(l_pts, axis=0) - np.mean(r_pts, axis=0)
        lr[1] = 0.0
        nrm = float(np.linalg.norm(lr))
        left_axis = (lr / nrm) if nrm > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        xz = np.array([[p[0], p[2]] for p in pts.values()], dtype=np.float64)
        xz_c = xz - xz.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(xz_c, full_matrices=False)
        left_axis = np.array([vt[0, 0], 0.0, vt[0, 1]], dtype=np.float64)
        if left_axis[0] < 0.0:
            left_axis = -left_axis

    fwd_axis = np.cross(left_axis, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    fn = float(np.linalg.norm(fwd_axis))
    fwd_axis = (fwd_axis / fn) if fn > 1e-4 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    mid_pts = [pts[b] for b in pts if bone_sides.get(b) is None]
    origin_xz = np.mean(mid_pts if mid_pts else list(pts.values()), axis=0)

    norm_coords: Dict[str, Tuple[float, float, float]] = {}
    for b, p in pts.items():
        rel = p - origin_xz
        nx = float(np.dot(rel, left_axis)) / height
        ny = float(p[1] - y_min) / height
        nz = float(np.dot(rel, fwd_axis)) / height
        norm_coords[b] = (nx, ny, nz)
    return norm_coords, height


def _pick_best_limb_chain(
    candidates: Sequence[str],
    side_lbl: str,
    slot_roles: Tuple[str, str, str],
    slot_y_targets: Tuple[float, float, float],
    bone_scores: Dict[str, Dict[str, float]],
    norm_coords: Dict[str, Tuple[float, float, float]],
    parents: Dict[str, str],
    prefer_horizontal: bool,
) -> Tuple[str, str, str]:
    """Finds the globally best (root, mid, end) 3-bone limb chain combining semantics, geometry, and hierarchy."""
    if not candidates:
        return ("", "", "")

    def _slot_score(b: str, role: str, y_tgt: float) -> float:
        b_sc = bone_scores.get(b, {})
        sem = float(b_sc.get(role, 0.0))
        # A left/right side-tagged 'hip' bone (e.g., L_leg_hipTwist0_env, LeftHip) is the thigh joint.
        if role == "thigh":
            sem = max(sem, 0.90 * float(b_sc.get("hips", 0.0)))
        geo = 0.0
        if b in norm_coords:
            nx, ny, _ = norm_coords[b]
            geo = max(0.0, 1.0 - abs(ny - y_tgt) / 0.35)
            if (side_lbl == "left" and nx < -0.02) or (side_lbl == "right" and nx > 0.02):
                geo -= 0.5
        low_b = b.lower()
        pen = 0.0
        if "twist" in low_b:
            pen += 0.20
        if re.search(r"end(?:[_\-.]|$)", low_b):
            pen += 0.30
        return 1.25 * sem + 0.45 * geo - pen

    top_r = sorted(candidates, key=lambda b: _slot_score(b, slot_roles[0], slot_y_targets[0]), reverse=True)[:10]
    top_m = sorted(candidates, key=lambda b: _slot_score(b, slot_roles[1], slot_y_targets[1]), reverse=True)[:10]
    top_e = sorted(candidates, key=lambda b: _slot_score(b, slot_roles[2], slot_y_targets[2]), reverse=True)[:10]

    best_triple = ("", "", "")
    best_total = -1e9
    for br in top_r:
        sr = _slot_score(br, slot_roles[0], slot_y_targets[0])
        for bm in top_m:
            if bm == br:
                continue
            sm = _slot_score(bm, slot_roles[1], slot_y_targets[1])
            d_rm = _is_descendant(bm, br, parents) if parents else 0
            for be in top_e:
                if be == br or be == bm:
                    continue
                se = _slot_score(be, slot_roles[2], slot_y_targets[2])
                d_me = _is_descendant(be, bm, parents) if parents else 0
                topo = 0.0
                if parents:
                    if d_rm == 1:
                        topo += 0.85
                    elif d_rm > 1:
                        topo += 0.55
                    else:
                        topo -= 0.40
                    if d_me == 1:
                        topo += 0.85
                    elif d_me > 1:
                        topo += 0.55
                    else:
                        topo -= 0.40
                geom_ord = 0.0
                if br in norm_coords and bm in norm_coords and be in norm_coords:
                    xr, yr, _ = norm_coords[br]
                    xm, ym, _ = norm_coords[bm]
                    xe, ye, _ = norm_coords[be]
                    if prefer_horizontal:
                        if abs(xe) > abs(xm) > abs(xr):
                            geom_ord += 0.35 + 0.35 * abs(xe)
                        elif abs(xe) > abs(xr):
                            geom_ord += 0.15 + 0.20 * abs(xe)
                    else:
                        if yr > ym > ye:
                            geom_ord += 0.45
                        elif yr > ye:
                            geom_ord += 0.10
                        else:
                            geom_ord -= 0.60
                total = sr + sm + se + topo + geom_ord
                if total > best_total:
                    best_total = total
                    best_triple = (br, bm, be)
    return best_triple


def _find_nearest_free_ancestor(
    bone: str,
    constraints: Dict[str, List[dict]],
    parents: Dict[str, str],
    free_set: Set[str],
    max_hops: int = 6,
) -> str:
    if not bone:
        return ""
    if bone in free_set:
        return bone
    visited = {bone}
    q = deque([(bone, 0)])
    while q:
        cur, d = q.popleft()
        if d >= max_hops:
            continue
        for c in constraints.get(cur, ()):
            if c.get("mute") or float(c.get("influence", 1.0)) <= 0.2:
                continue
            sub = str(c.get("subtarget", ""))
            if sub in free_set:
                return sub
            if sub and sub not in visited:
                visited.add(sub)
                q.append((sub, d + 1))
        par = parents.get(cur, "")
        if par in free_set:
            return par
        if par and par not in visited:
            visited.add(par)
            q.append((par, d + 1))
    return ""


def _trace_upstream_free_controls(
    start_bone: str,
    constraints: Dict[str, List[dict]],
    parents: Dict[str, str],
    free_set: Set[str],
    max_hops: int = 8,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Walks upstream constraints from a deform bone to find driving free controls and active IK (target, pole) pairs."""
    found_controls: List[str] = []
    seen_ctrl: Set[str] = set()
    ik_hits: List[Tuple[str, str]] = []

    visited: Set[str] = {start_bone}
    q = deque([(start_bone, 0)])
    drive_types = {"COPY_TRANSFORMS", "COPY_ROTATION", "COPY_LOCATION", "ARMATURE", "DAMPED_TRACK", "STRETCH_TO", "CHILD_OF", "IK"}

    while q:
        cur, depth = q.popleft()
        if depth > max_hops:
            continue
        for c in constraints.get(cur, ()):
            if c.get("mute") or float(c.get("influence", 1.0)) <= 0.15:
                continue
            ctype = str(c.get("type", "")).upper()
            if ctype not in drive_types:
                continue
            sub = str(c.get("subtarget", ""))
            pole = str(c.get("pole_subtarget", ""))
            if ctype == "IK" and float(c.get("influence", 1.0)) > 0.5:
                tgt_ctrl = sub if sub in free_set else _find_nearest_free_ancestor(sub, constraints, parents, free_set)
                pol_ctrl = pole if pole in free_set else _find_nearest_free_ancestor(pole, constraints, parents, free_set)
                if tgt_ctrl:
                    ik_hits.append((tgt_ctrl, pol_ctrl))
                continue
            if sub:
                if sub in free_set and sub not in seen_ctrl:
                    seen_ctrl.add(sub)
                    found_controls.append(sub)
                elif sub not in visited:
                    visited.add(sub)
                    q.append((sub, depth + 1))
        par = parents.get(cur, "")
        if par and par not in visited and par not in free_set and depth < max_hops:
            par_low = par.lower()
            if any(k in par_low for k in ("org", "mch", "mech", "str", "fk", "ik", "def")):
                visited.add(par)
                q.append((par, depth + 1))
    return found_controls, ik_hits


def auto_map_rig(
    bone_names: Sequence[str],
    deform_bones: Optional[Sequence[str]] = None,
    ik_props: Optional[Dict[str, Dict[str, float]]] = None,
    rig_descriptor: Optional[dict] = None,
) -> dict:
    """Generic humanoid rig auto-mapper using multilingual E5 semantics, 3D rest geometry, hierarchy, and UI freedom.

    Does NOT load hardcoded templates by default (use ``find_matching_templates`` to offer saved JSON templates).
    Accepts either a rich DCC-agnostic ``rig_descriptor`` or just ``bone_names`` / ``deform_bones``.
    """
    desc = rig_descriptor or {}
    all_bones = list(desc.get("bone_names", bone_names))
    bset = set(all_bones)
    parents: Dict[str, str] = dict(desc.get("parents", {}))
    rest_pos_m: Dict[str, Sequence[float]] = dict(desc.get("rest_pos_m", {}))
    constraints: Dict[str, List[dict]] = dict(desc.get("constraints", {}))
    control_info: Dict[str, dict] = dict(desc.get("control_info", {}))
    vgroup_bones = [b for b in desc.get("vertex_group_bones", ()) if b in bset]
    def_bones = [b for b in (desc.get("deform_bones") or deform_bones or ()) if b in bset]
    free_ctrls = [b for b in desc.get("visible_free_controls", ()) if b in bset]
    free_set = set(free_ctrls)

    if len(vgroup_bones) >= 10:
        raw_pool = vgroup_bones
    elif len(def_bones) >= 10:
        raw_pool = def_bones
    else:
        raw_pool = list(all_bones)

    bone_scores: Dict[str, Dict[str, float]] = {}
    bone_flags: Dict[str, Dict[str, bool]] = {}
    bone_sides: Dict[str, Optional[str]] = {}
    for b in all_bones:
        sc, fl = score_bone_name_roles(b)
        bone_scores[b] = sc
        bone_flags[b] = fl
        bone_sides[b] = _side_of_name(b)

    pool = [
        b for b in raw_pool
        if (not _is_ignored_bone(b, bone_scores[b], bone_flags[b]))
        and (not _is_split_limb_segment(b, bone_sides[b]))
        and (not bone_flags[b].get("pole"))
    ]
    if len(pool) < 8:
        pool = [b for b in raw_pool if not _is_split_limb_segment(b, bone_sides[b])] or list(raw_pool)

    norm_coords, char_height = _compute_normalized_rest_coords(pool, rest_pos_m, bone_scores, bone_sides)
    for b in pool:
        if bone_sides[b] is None and b in norm_coords:
            nx = norm_coords[b][0]
            if nx > 0.015:
                bone_sides[b] = "left"
            elif nx < -0.015:
                bone_sides[b] = "right"

    desc_count: Dict[str, int] = {b: 0 for b in pool}
    if parents:
        pool_set = set(pool)
        for b in pool:
            cur = parents.get(b, "")
            hops = 0
            while cur and hops < 20:
                if cur in pool_set:
                    desc_count[cur] += 1
                cur = parents.get(cur, "")
                hops += 1

    used: Set[str] = set()
    read_map: Dict[str, str] = {}

    for side_key, side_lbl in (("Left", "left"), ("Right", "right")):
        side_pool = [b for b in pool if bone_sides.get(b) == side_lbl and b not in used]
        if not side_pool:
            continue

        b_hip, b_knee, b_ankle = _pick_best_limb_chain(
            side_pool, side_lbl,
            slot_roles=("thigh", "shin", "ankle"),
            slot_y_targets=(0.50, 0.27, 0.06),
            bone_scores=bone_scores, norm_coords=norm_coords, parents=parents, prefer_horizontal=False,
        )
        if b_hip:
            read_map[f"{side_key}Hip"] = b_hip
            used.add(b_hip)
        if b_knee:
            read_map[f"{side_key}Knee"] = b_knee
            used.add(b_knee)
        if b_ankle:
            read_map[f"{side_key}Ankle"] = b_ankle
            used.add(b_ankle)
            toe_cands = [b for b in side_pool if b not in used]
            best_toe, best_ts = "", 0.35
            for b in toe_cands:
                ts = 1.2 * bone_scores[b].get("toe", 0.0)
                if parents and _is_descendant(b, b_ankle, parents, max_depth=3):
                    ts += 0.70
                if b in norm_coords and norm_coords[b][1] <= 0.14:
                    ts += 0.25
                if re.search(r"end(?:[_\-.]|$)", b.lower()):
                    ts -= 0.30
                if ts > best_ts:
                    best_ts, best_toe = ts, b
            if best_toe:
                read_map[f"{side_key}Toe"] = best_toe
                used.add(best_toe)

        arm_pool = [b for b in side_pool if b not in used]
        b_sh, b_el, b_wr = _pick_best_limb_chain(
            arm_pool, side_lbl,
            slot_roles=("upper_arm", "forearm", "wrist"),
            slot_y_targets=(0.80, 0.76, 0.72),
            bone_scores=bone_scores, norm_coords=norm_coords, parents=parents, prefer_horizontal=True,
        )
        if b_sh:
            read_map[f"{side_key}Shoulder"] = b_sh
            used.add(b_sh)
            col_cands = [b for b in arm_pool if b not in used]
            best_col, best_cs = "", 0.55
            for b in col_cands:
                cs = 1.15 * bone_scores[b].get("collar", 0.0) + 0.35 * bone_scores[b].get("upper_arm", 0.0)
                if parents and _is_descendant(b_sh, b, parents, max_depth=2):
                    cs += 0.85
                if b in norm_coords and b_sh in norm_coords:
                    if abs(norm_coords[b][0]) < abs(norm_coords[b_sh][0]) + 0.02 and abs(norm_coords[b][1] - norm_coords[b_sh][1]) < 0.15:
                        cs += 0.25
                if cs > best_cs:
                    best_cs, best_col = cs, b
            if best_col:
                read_map[f"{side_key}Collar"] = best_col
                used.add(best_col)
        if b_el:
            read_map[f"{side_key}Elbow"] = b_el
            used.add(b_el)
        if b_wr:
            read_map[f"{side_key}Wrist"] = b_wr
            used.add(b_wr)

    mid_pool = [b for b in pool if bone_sides.get(b) is None and b not in used]
    sh_ys = [norm_coords[read_map[k]][1] for k in ("LeftShoulder", "RightShoulder") if k in read_map and read_map[k] in norm_coords]
    hip_ys = [norm_coords[read_map[k]][1] for k in ("LeftHip", "RightHip") if k in read_map and read_map[k] in norm_coords]
    ref_sh_y = float(np.mean(sh_ys)) if sh_ys else 0.80
    ref_hip_y = float(np.mean(hip_ys)) if hip_ys else 0.50

    best_hips, best_hs = "", -1e9
    max_desc = max((desc_count.get(b, 0) for b in mid_pool), default=1) or 1
    for b in mid_pool:
        low = b.lower()
        low_toks = [t for t in re.split(r"[._\-\s:/\\]+", low) if t]
        if low in ("root", "armature", "reference", "origin") or ("root" in low_toks and bone_scores[b].get("hips", 0.0) < 0.7):
            continue
        hs = 1.40 * bone_scores[b].get("hips", 0.0) + 0.35 * bone_scores[b].get("spine", 0.0)
        if b in norm_coords:
            nx, ny, _ = norm_coords[b]
            if ny < 0.18:
                hs -= 1.5
            else:
                hs += 0.65 * max(0.0, 1.0 - abs(ny - ref_hip_y) / 0.25)
            hs -= 0.5 * abs(nx)
        hs += 0.35 * (desc_count.get(b, 0) / float(max_desc))
        if hs > best_hs:
            best_hs, best_hips = hs, b
    if best_hips:
        read_map["Hips"] = best_hips
        used.add(best_hips)

    hips_y = norm_coords[best_hips][1] if (best_hips and best_hips in norm_coords) else ref_hip_y
    torso_cands = []
    for b in mid_pool:
        if b in used:
            continue
        low = b.lower()
        low_toks = [t for t in re.split(r"[._\-\s:/\\]+", low) if t]
        if low in ("root", "armature", "reference", "origin") or ("root" in low_toks and bone_scores[b].get("hips", 0.0) < 0.7):
            continue
        if b in norm_coords and norm_coords[b][1] < hips_y - 0.03:
            continue
        core_sem = max(
            bone_scores[b].get("spine", 0.0),
            bone_scores[b].get("chest", 0.0),
            bone_scores[b].get("neck", 0.0),
            bone_scores[b].get("head", 0.0),
        )
        is_desc = bool(parents and best_hips and _is_descendant(b, best_hips, parents, max_depth=12))
        if core_sem >= 0.30 or is_desc:
            torso_cands.append(b)

    def _mid_sort_key(b: str):
        if b in norm_coords:
            return (0, round(norm_coords[b][1], 4), _is_descendant(b, best_hips, parents) if (parents and best_hips) else 0)
        low = b.lower()
        if bone_scores[b].get("head", 0.0) > 0.7:
            return (3, 0, low)
        if bone_scores[b].get("neck", 0.0) > 0.7:
            return (2, 0, low)
        m = re.search(r"(\d+)", low)
        return (1, int(m.group(1)) if m else 0, low)

    torso_cands.sort(key=_mid_sort_key)

    # Pick Head (prefer primary head bone over secondary sub-bones like Head_Top / Head_End).
    best_head, best_hds = "", 0.45
    for b in torso_cands:
        low_b = b.lower()
        hds = 1.40 * bone_scores[b].get("head", 0.0)
        if any(k in low_b for k in ("_top", "_end", "tip", "nub", "hair", "hat")):
            hds -= 0.45
        if b in norm_coords:
            ny = norm_coords[b][1]
            if ny >= ref_sh_y + 0.03:
                hds += 0.55 + 0.30 * ny
            else:
                hds -= 0.60
        if hds > best_hds:
            best_hds, best_head = hds, b
    if not best_head and torso_cands:
        best_head = torso_cands[-1]
    if best_head:
        read_map["Head"] = best_head
        used.add(best_head)

    head_y = norm_coords[best_head][1] if (best_head and best_head in norm_coords) else 0.92

    best_neck, best_nks = "", 0.55
    for b in torso_cands:
        if b in used:
            continue
        nks = 1.35 * bone_scores[b].get("neck", 0.0)
        if b in norm_coords:
            ny = norm_coords[b][1]
            if ref_sh_y - 0.02 <= ny < head_y - 0.01:
                nks += 0.65
            elif ny < ref_sh_y - 0.05:
                nks -= 0.40
        if nks > best_nks:
            best_nks, best_neck = nks, b
    if best_neck:
        read_map["Neck"] = best_neck
        used.add(best_neck)

    neck_y = norm_coords[best_neck][1] if (best_neck and best_neck in norm_coords) else head_y
    spine_chain = [
        b for b in torso_cands
        if b not in used and (b not in norm_coords or norm_coords[b][1] <= neck_y + 0.01)
    ]
    if len(spine_chain) > 4:
        idxs = [int(round(i * (len(spine_chain) - 1) / 3.0)) for i in range(4)]
        spine_chain = [spine_chain[i] for i in idxs]
    spine_slot_table = {
        1: ("Chest4",),
        2: ("Chest", "Chest4"),
        3: ("Chest", "Chest2", "Chest4"),
        4: ("Chest", "Chest2", "Chest3", "Chest4"),
    }
    for cslot, b in zip(spine_slot_table.get(len(spine_chain), ()), spine_chain):
        read_map[cslot] = b
        used.add(b)

    read_free_hits = sum(1 for b in read_map.values() if b in free_set)
    split_controls = (
        len(free_ctrls) >= 8
        and len(read_map) > 0
        and (read_free_hits / float(len(read_map))) < 0.60
    )

    if not split_controls:
        return {
            "template": "Auto (FK Skeleton)",
            "split_deform_control": False,
            "read_map": dict(read_map),
            "write_map": dict(read_map),
            "limb_modes": {limb: "FK" for limb in LIMB_CHAINS},
            "ik_controls": {limb: {"target": "", "pole": ""} for limb in LIMB_CHAINS},
            "rig_prop_overrides": [],
        }

    write_map: Dict[str, str] = {}
    limb_modes: Dict[str, str] = {limb: "FK" for limb in LIMB_CHAINS}
    ik_controls: Dict[str, Dict[str, str]] = {limb: {"target": "", "pole": ""} for limb in LIMB_CHAINS}

    # Prefer clickable viewport-widget controls (has_shape=True) when the rig uses custom control shapes!
    shaped_ctrls = [b for b in free_ctrls if control_info.get(b, {}).get("has_shape")]
    eff_free_ctrls = shaped_ctrls if len(shaped_ctrls) >= 8 else free_ctrls
    body_ctrls = [b for b in eff_free_ctrls if not _is_ignored_bone(b, bone_scores[b], bone_flags[b])]
    if len(body_ctrls) < 8:
        body_ctrls = list(eff_free_ctrls)
    body_ctrl_set = set(body_ctrls)
    ctrl_norm, _ = _compute_normalized_rest_coords(body_ctrls, rest_pos_m, bone_scores, bone_sides)
    for b in body_ctrls:
        if bone_sides[b] is None and b in ctrl_norm:
            if ctrl_norm[b][0] > 0.045:
                bone_sides[b] = "left"
            elif ctrl_norm[b][0] < -0.045:
                bone_sides[b] = "right"

    def _dist_m(b1: str, b2: str) -> float:
        if b1 in rest_pos_m and b2 in rest_pos_m:
            p1, p2 = np.asarray(rest_pos_m[b1], dtype=np.float64), np.asarray(rest_pos_m[b2], dtype=np.float64)
            return float(np.linalg.norm(p1 - p2))
        return 999.0

    for limb, (root_j, mid_j, end_j, _) in LIMB_CHAINS.items():
        side_lbl = "left" if limb.startswith("left") else "right"
        is_arm = "arm" in limb
        end_def = read_map.get(end_j, "")
        mid_def = read_map.get(mid_j, "")
        root_def = read_map.get(root_j, "")

        ik_hits: List[Tuple[str, str]] = []
        for db in (mid_def, end_def, root_def):
            if db:
                _, hits = _trace_upstream_free_controls(db, constraints, parents, body_ctrl_set)
                ik_hits.extend(hits)
        if ik_hits:
            limb_modes[limb] = "IK"
            ik_t, ik_p = ik_hits[0]
            # Prefer a direct child IK control over a parent-switch wrapper (e.g., P-IK-Wrist.L -> IK-Wrist.L).
            if ik_t.lower().startswith("p-"):
                child_ik = next((c for c in body_ctrls if parents.get(c) == ik_t and bone_flags[c].get("ik")), "")
                if child_ik:
                    ik_t = child_ik
            ik_controls[limb]["target"] = ik_t
            ik_controls[limb]["pole"] = ik_p

        if not ik_controls[limb]["target"] and end_def:
            best_ik, best_iks = "", 0.80
            for c in body_ctrls:
                if bone_sides.get(c) != side_lbl:
                    continue
                ci = control_info.get(c, {})
                if not ci.get("free_loc", True):
                    continue
                d_rel = _dist_m(c, end_def) / max(char_height, 0.2)
                if d_rel > 0.22:
                    continue
                fl = bone_flags[c]
                if fl.get("pole") or fl.get("fk"):
                    continue
                role_key = "wrist" if is_arm else "ankle"
                sc = (
                    (0.95 if fl.get("ik") else 0.0)
                    + (0.45 if fl.get("mstr") else 0.0)
                    + 0.70 * bone_scores[c].get(role_key, 0.0)
                    + 0.45 * bone_scores[c].get("ik_target", 0.0)
                    + 0.80 * max(0.0, 1.0 - d_rel / 0.18)
                    + (0.20 if ci.get("has_shape") else 0.0)
                )
                if sc > best_iks:
                    best_iks, best_ik = sc, c
            if best_ik:
                ik_controls[limb]["target"] = best_ik

        if not ik_controls[limb]["pole"] and mid_def:
            best_pol, best_ps = "", 0.75
            for c in body_ctrls:
                if bone_sides.get(c) != side_lbl or c == ik_controls[limb]["target"]:
                    continue
                ci = control_info.get(c, {})
                if not ci.get("free_loc", True):
                    continue
                fl = bone_flags[c]
                if fl.get("fk"):
                    continue
                d_rel = _dist_m(c, mid_def) / max(char_height, 0.2)
                if d_rel > 0.85:
                    continue
                mid_role = "forearm" if is_arm else "shin"
                root_role = "upper_arm" if is_arm else "thigh"
                is_pole_named = fl.get("pole") or fl.get("ik_target_name") or (bone_scores[c].get("pole", 0.0) > 0.65)
                if not is_pole_named:
                    continue
                opp_role_a, opp_role_b = ("thigh", "shin") if is_arm else ("upper_arm", "forearm")
                if max(bone_scores[c].get(opp_role_a, 0.0), bone_scores[c].get(opp_role_b, 0.0)) >= 0.70:
                    continue
                sc = (
                    (1.10 if fl.get("pole") else 0.75)
                    + 0.65 * max(bone_scores[c].get(mid_role, 0.0), bone_scores[c].get(root_role, 0.0))
                    + 0.50 * max(0.0, 1.0 - d_rel / 0.80)
                    + (0.20 if (not ci.get("free_rot", True)) else 0.0)
                )
                if sc > best_ps:
                    best_ps, best_pol = sc, c
            if best_pol:
                ik_controls[limb]["pole"] = best_pol

    used_write: Set[str] = set()
    slot_to_role = {
        "Hips": "hips", "Chest": "spine", "Chest2": "spine", "Chest3": "spine", "Chest4": "chest",
        "Neck": "neck", "Head": "head",
        "LeftCollar": "collar", "RightCollar": "collar",
        "LeftShoulder": "upper_arm", "RightShoulder": "upper_arm",
        "LeftElbow": "forearm", "RightElbow": "forearm",
        "LeftWrist": "wrist", "RightWrist": "wrist",
        "LeftHip": "thigh", "RightHip": "thigh",
        "LeftKnee": "shin", "RightKnee": "shin",
        "LeftAnkle": "ankle", "RightAnkle": "ankle",
        "LeftToe": "toe", "RightToe": "toe",
    }
    ik_target_set = {v["target"] for v in ik_controls.values() if v["target"]}
    ik_pole_set = {v["pole"] for v in ik_controls.values() if v["pole"]}

    for cslot in CANONICAL_JOINTS:
        def_b = read_map.get(cslot, "")
        if not def_b:
            continue
        side_req = "left" if cslot.startswith("Left") else ("right" if cslot.startswith("Right") else None)
        role = slot_to_role.get(cslot, "spine")

        traced, _ = _trace_upstream_free_controls(def_b, constraints, parents, body_ctrl_set)
        traced_valid = [
            c for c in traced
            if c in body_ctrl_set
            and c not in used_write
            and c not in ik_pole_set
            and (c not in ik_target_set or cslot in ("LeftToe", "RightToe"))
            and (bone_sides.get(c) == side_req)
            and control_info.get(c, {}).get("free_rot", True)
            and (cslot != "Hips" or control_info.get(c, {}).get("free_loc", True))
        ]
        cand_pool = set(traced_valid)
        for c in body_ctrls:
            if c in used_write or c in ik_pole_set:
                continue
            if c in ik_target_set and cslot not in ("LeftToe", "RightToe"):
                continue
            if bone_sides.get(c) != side_req:
                continue
            ci = control_info.get(c, {})
            if not ci.get("free_rot", True):
                continue
            if cslot == "Hips" and not ci.get("free_loc", True):
                continue
            if _dist_m(c, def_b) / max(char_height, 0.2) <= 0.16:
                cand_pool.add(c)

        best_w, best_ws = "", -1e9
        for c in cand_pool:
            d_rel = _dist_m(c, def_b) / max(char_height, 0.2)
            fl = bone_flags[c]
            ci = control_info.get(c, {})
            ws = (
                (0.75 if c in traced_valid else 0.0)
                + 1.00 * max(0.0, 1.0 - d_rel / 0.15)
                + 0.70 * bone_scores[c].get(role, 0.0)
                + (0.35 if fl.get("fk") and cslot != "Hips" else 0.0)
                + (0.50 if cslot == "Hips" and fl.get("mstr") else 0.0)
                + (0.20 if ci.get("has_shape") else 0.0)
                - (0.45 if fl.get("ik") and cslot not in ("LeftToe", "RightToe") else 0.0)
                - (0.65 if "effector" in c.lower() and cslot != "Hips" else 0.0)
            )
            if ws > best_ws:
                best_ws, best_w = ws, c
        if best_w:
            write_map[cslot] = best_w
            used_write.add(best_w)

    return {
        "template": "Auto (Control Rig)",
        "split_deform_control": True,
        "read_map": read_map,
        "write_map": write_map,
        "limb_modes": limb_modes,
        "ik_controls": ik_controls,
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
    #    - Per-slot control rigid offset relative to its paired deform joint (drives Hips + translating IK-spine/head controls)
    hips_ctrl_offset = np.eye(4, dtype=np.float32)
    write_ctrl_offsets: Dict[str, np.ndarray] = {}
    for jname in canon_names:
        rb = read_map.get(jname, "")
        wb = write_map.get(jname, "")
        if rb and wb and rb in rest_world_pos_m and rb in rest_world_rot and wb in rest_world_pos_m and wb in rest_world_rot:
            if rb != wb:
                m_def = _compose_rt4(_rot(rb), _pos(rb))
                m_ctl = _compose_rt4(_rot(wb), _pos(wb))
                write_ctrl_offsets[jname] = (_invert_rt4(m_def) @ m_ctl).astype(np.float32)
            else:
                write_ctrl_offsets[jname] = np.eye(4, dtype=np.float32)
    if "Hips" in write_ctrl_offsets:
        hips_ctrl_offset = write_ctrl_offsets["Hips"]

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
        "write_ctrl_offsets": write_ctrl_offsets,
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
    foot_ik_weights: Optional[Sequence[float]] = None,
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
            foot_ik_weights=foot_ik_weights,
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

    # FK / translating core controls in topological order (parents always before children).
    fk_rotations = []
    write_ctrl_offsets = calib.get("write_ctrl_offsets", {})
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
        entry = {
            "canonical": jname,
            "bone": wbone,
            "rot": ctrl_rots,
        }
        if jname in write_ctrl_offsets:
            off4 = write_ctrl_offsets[jname]
            c_pos = np.zeros((num_frames, 3), dtype=np.float32)
            for f in range(num_frames):
                r_def = tgt_wr[f, j_idx] @ q_read[j_idx]
                m_def = _compose_rt4(r_def, tgt_wp[f, j_idx])
                c_pos[f] = (m_def @ off4)[:3, 3]
            entry["pos_m"] = c_pos
        fk_rotations.append(entry)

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
        "split_deform_control": bool(calib.get("split_deform_control", False)),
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
