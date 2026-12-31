"""Pure-Maya scene bridge for ML Motion Inbetweener (Y-up native, zero external packages).

Handles:
  - Scene linear-unit conversion (cm/m/mm/in/ft <-> BVH meters)
  - Spawning clean 23-joint 100STYLE pose skeletons directly from ``model_meta.json``
  - Extracting world-space root + exact local 3x3 rotation matrices from posed skeletons
  - Sampling Maya NURBS curves (floor paths) and animated/static Locators (3D effector handles)
  - Baking generated motion (root XYZ + per-joint WXYZ quaternions) with shortest-path Euler unwrapping
"""

import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from maya import cmds
from maya.api import OpenMaya as om2

# Linear unit -> meters conversion matching Maya's cmds.currentUnit(q=True, linear=True).
_UNIT_TO_METERS = {
    "mm": 0.001,
    "cm": 0.01,
    "m": 1.0,
    "km": 1000.0,
    "in": 0.0254,
    "ft": 0.3048,
    "yd": 0.9144,
}


def get_scene_unit_to_meters() -> float:
    """Returns multiplier converting current Maya linear units into meters (default cm -> 0.01)."""
    unit = str(cmds.currentUnit(q=True, linear=True)).lower()
    return float(_UNIT_TO_METERS.get(unit, 0.01))


def _short_name(dag_path: str) -> str:
    """Strips Maya namespace and DAG hierarchy prefix to recover the bare joint name."""
    leaf = dag_path.rsplit("|", 1)[-1]
    return leaf.rsplit(":", 1)[-1]


def _build_joint_lookup(root_joint: str) -> Dict[str, str]:
    """Maps bare joint names under ``root_joint`` (inclusive) to their full Maya DAG paths."""
    if not cmds.objExists(root_joint):
        raise ValueError(f"Maya object does not exist: '{root_joint}'")
    long_root = cmds.ls(root_joint, long=True)[0]
    descendants = cmds.listRelatives(long_root, allDescendents=True, fullPath=True, type="joint") or []
    lookup: Dict[str, str] = {_short_name(long_root): long_root}
    for dag in descendants:
        lookup.setdefault(_short_name(dag), dag)
    return lookup


def _world_rot_col_matrix(dag_path: str) -> List[List[float]]:
    """Returns orthonormalized 3x3 world rotation matrix in column-vector convention (R = M_maya^T)."""
    flat = cmds.xform(dag_path, q=True, ws=True, matrix=True)
    # Maya's 4x4 matrix is row-major row-vector: basis vectors are rows 0, 1, 2 -> columns of R.
    bx = [flat[0], flat[1], flat[2]]
    by = [flat[4], flat[5], flat[6]]
    bz = [flat[8], flat[9], flat[10]]

    def _norm3(v):
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return [v[0] / n, v[1] / n, v[2] / n] if n > 1e-8 else [0.0, 0.0, 0.0]

    bx = _norm3(bx)
    dot_xy = bx[0] * by[0] + bx[1] * by[1] + bx[2] * by[2]
    by = _norm3([by[0] - dot_xy * bx[0], by[1] - dot_xy * bx[1], by[2] - dot_xy * bx[2]])
    bz = [
        bx[1] * by[2] - bx[2] * by[1],
        bx[2] * by[0] - bx[0] * by[2],
        bx[0] * by[1] - bx[1] * by[0],
    ]
    return [
        [bx[0], by[0], bz[0]],
        [bx[1], by[1], bz[1]],
        [bx[2], by[2], bz[2]],
    ]


def _mat3_transpose_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """Computes 3x3 matrix product ``a^T @ b``."""
    return [
        [
            a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j]
            for j in range(3)
        ]
        for i in range(3)
    ]


def spawn_reference_skeleton(
    meta: dict,
    name_prefix: str = "Pose_Rig",
    offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    """Creates a clean 23-joint 100STYLE skeleton in Maya with zero jointOrient (exact BVH rest space).

    Returns the full DAG path of the created root joint (Hips).
    """
    joint_names: List[str] = list(meta["joint_names"])
    parents: List[int] = [int(p) for p in meta["parents"]]
    offsets_m = meta["offsets_m"]
    m_to_ui = 1.0 / get_scene_unit_to_meters()
    z_up = _is_maya_z_up()

    # Estimate natural standing pelvis height from downward leg offsets so the skeleton stands on the floor (Y=0 / Z=0).
    min_y = 0.0
    world_y = [0.0] * len(joint_names)
    for j, p in enumerate(parents):
        world_y[j] = (world_y[p] if p >= 0 else 0.0) + float(offsets_m[j][1])
        min_y = min(min_y, world_y[j])
    root_y_m = max(0.0, -min_y)

    # Create a clean top-level group so multiple pose rigs (Start, End, In-Betweens) never collide in names.
    grp = cmds.group(empty=True, name=f"{name_prefix}_GRP")
    created_dags: List[str] = []

    cmds.select(clear=True)
    for j, (jname, p_idx) in enumerate(zip(joint_names, parents)):
        ox, oy, oz = float(offsets_m[j][0]), float(offsets_m[j][1]), float(offsets_m[j][2])
        if p_idx < 0:
            cmds.select(grp, replace=True)
            tx, ty, tz = _bvh_m_to_maya_pos(
                (offset_m[0] + ox, offset_m[1] + root_y_m + oy, offset_m[2] + oz),
                m_to_ui,
                z_up,
            )
        else:
            cmds.select(created_dags[p_idx], replace=True)
            tx, ty, tz = _bvh_m_to_maya_pos((ox, oy, oz), m_to_ui, z_up)

        jnt = cmds.joint(name=jname, relative=True, position=(tx, ty, tz))
        cmds.setAttr(f"{jnt}.jointOrient", 0.0, 0.0, 0.0, type="double3")
        cmds.setAttr(f"{jnt}.radius", 0.035 * m_to_ui)
        created_dags.append(cmds.ls(jnt, long=True)[0])

    cmds.select(created_dags[0], replace=True)
    return created_dags[0]


def duplicate_pose_rig(src_root_joint: str, name_prefix: str = "InBetween_Rig") -> str:
    """Duplicates a pose skeleton's parent group (or root joint), strips animation, and returns new root DAG."""
    long_src = cmds.ls(src_root_joint, long=True)[0]
    parent = cmds.listRelatives(long_src, parent=True, fullPath=True)
    dup_target = parent[0] if (parent and cmds.nodeType(parent[0]) == "transform") else long_src
    dup_root = cmds.duplicate(dup_target, renameChildren=False, returnRootsOnly=True)[0]
    if cmds.nodeType(dup_root) == "transform":
        dup_root = cmds.rename(dup_root, f"{name_prefix}_GRP")
        children = cmds.listRelatives(dup_root, children=True, fullPath=True, type="joint") or []
        new_joint = children[0] if children else cmds.ls(dup_root, long=True)[0]
    else:
        new_joint = cmds.ls(dup_root, long=True)[0]

    # Clear any keyframes on the duplicated pose hierarchy so it acts as a static pose target.
    all_nodes = [new_joint] + (cmds.listRelatives(new_joint, allDescendents=True, fullPath=True, type="joint") or [])
    cmds.cutKey(all_nodes, clear=True)
    cmds.select(new_joint, replace=True)
    return new_joint


def extract_rig_pose_bvh(root_joint: str, meta: dict) -> dict:
    """Extracts world-space root position (meters) and exact BVH local 3x3 rotation matrices from a Maya rig."""
    joint_names: List[str] = list(meta["joint_names"])
    parents: List[int] = [int(p) for p in meta["parents"]]
    unit_to_m = get_scene_unit_to_meters()
    z_up = _is_maya_z_up()
    lookup = _build_joint_lookup(root_joint)

    root_dag = lookup.get(joint_names[0], cmds.ls(root_joint, long=True)[0])
    pos_ui = cmds.xform(root_dag, q=True, ws=True, translation=True)
    root_pos_m = _maya_pos_to_bvh_m(pos_ui, unit_to_m, z_up)

    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    world_rots: List[List[List[float]]] = []
    for j_idx, jname in enumerate(joint_names):
        dag = lookup.get(jname)
        if dag is not None:
            world_rots.append(_maya_rot_to_bvh(_world_rot_col_matrix(dag), z_up))
        elif parents[j_idx] >= 0:
            world_rots.append(world_rots[parents[j_idx]])
        else:
            world_rots.append(ident)

    local_rots: Dict[str, List[List[float]]] = {}
    for j_idx, (jname, p_idx) in enumerate(zip(joint_names, parents)):
        if p_idx < 0:
            local_rots[jname] = world_rots[j_idx]
        else:
            local_rots[jname] = _mat3_transpose_mul(world_rots[p_idx], world_rots[j_idx])

    return {"root_pos_m": root_pos_m, "local_rots": local_rots}


def sample_maya_curve_bvh(
    curve_node: str,
    num_samples: int = 96,
    u_range: Optional[Tuple[float, float]] = None,
) -> Optional[dict]:
    """Samples a Maya NURBS curve into a BVH Y-up meters XZ floor polyline."""
    if not curve_node or not cmds.objExists(curve_node):
        return None
    shapes = cmds.listRelatives(curve_node, shapes=True, fullPath=True, type="nurbsCurve") or []
    shape = shapes[0] if shapes else (curve_node if cmds.nodeType(curve_node) == "nurbsCurve" else None)
    if shape is None:
        return None

    sel = om2.MSelectionList()
    sel.add(shape)
    dag_path = sel.getDagPath(0)
    fn_curve = om2.MFnNurbsCurve(dag_path)
    total_len = fn_curve.length()
    if total_len < 1e-4:
        return None

    unit_to_m = get_scene_unit_to_meters()
    z_up = _is_maya_z_up()
    u0, u1 = (max(0.0, min(1.0, float(u_range[0]))), max(0.0, min(1.0, float(u_range[1])))) if u_range else (0.0, 1.0)
    if u1 <= u0 + 1e-5:
        u0, u1 = 0.0, 1.0
    pts_xz: List[List[float]] = []
    for i in range(num_samples):
        u = u0 + (u1 - u0) * (float(i) / float(max(num_samples - 1, 1)))
        dist = total_len * u
        param = fn_curve.findParamFromLength(dist)
        pt = fn_curve.getPointAtParam(param, om2.MSpace.kWorld)
        bvh_p = _maya_pos_to_bvh_m((pt.x, pt.y, pt.z), unit_to_m, z_up)
        pts_xz.append([bvh_p[0], bvh_p[2]])

    return {
        "points_xz_m": pts_xz,
        "radii": [1.0] * len(pts_xz),
        "tilts_rad": [0.0] * len(pts_xz),
    }


def build_path_marker_knots(
    markers: Sequence[dict],
    clip_start: int,
    clip_end: int,
) -> Tuple[List[float], List[float], List[bool]]:
    """Builds sorted PCHIP/linear knot arrays ``(xs, ys, seg_lin)`` from path timing markers."""
    active = []
    c0, c1 = int(clip_start), max(int(clip_start) + 1, int(clip_end))
    for m in markers:
        if not m.get("enabled", True):
            continue
        f0 = max(c0 + 1, min(c1 - 1, int(m.get("frame", (c0 + c1) // 2))))
        u = max(0.0, min(1.0, float(m.get("progress", 0.5))))
        hold = max(0, int(m.get("hold_frames", 0)))
        is_lin = str(m.get("ease", "SMOOTH")).upper() == "LINEAR"
        active.append((f0, u, hold, is_lin))
    if not active:
        return [float(c0), float(c1)], [0.0, 1.0], [True]
    active.sort(key=lambda item: (item[0], item[1]))

    xs = [float(c0)]
    ys = [0.0]
    seg_lin: List[bool] = []
    for f0, u, hold, is_lin in active:
        if f0 > xs[-1] + 0.5:
            xs.append(float(f0))
            ys.append(u)
            seg_lin.append(is_lin)
        else:
            ys[-1] = u
        f1 = min(c1 - 1, f0 + hold)
        if f1 > xs[-1] + 0.5:
            xs.append(float(f1))
            ys.append(u)
            seg_lin.append(True)
    if float(c1) > xs[-1] + 0.5:
        xs.append(float(c1))
        ys.append(1.0)
        seg_lin.append(False)
    else:
        ys[-1] = 1.0
    return xs, ys, seg_lin


def evaluate_path_markers_progress(
    markers: Sequence[dict],
    clip_start: int,
    clip_end: int,
) -> Optional[List[float]]:
    """Evaluates monotone PCHIP / linear path progress [0..1] over [clip_start, clip_end] from timing markers."""
    if not any(m.get("enabled", True) for m in markers):
        return None
    c0, c1 = int(clip_start), max(int(clip_start) + 1, int(clip_end))
    xs, ys, seg_lin = build_path_marker_knots(markers, c0, c1)

    k = len(xs)
    hk = [xs[i + 1] - xs[i] for i in range(k - 1)]
    mk = [(ys[i + 1] - ys[i]) / max(hk[i], 1e-8) for i in range(k - 1)]
    slopes = [0.0] * k
    if k == 2:
        slopes = [mk[0], mk[0]]
    else:
        for i in range(1, k - 1):
            if mk[i - 1] * mk[i] > 0.0:
                w1 = 2.0 * hk[i] + hk[i - 1]
                w2 = hk[i] + 2.0 * hk[i - 1]
                slopes[i] = (w1 + w2) / (w1 / mk[i - 1] + w2 / mk[i])

        def _edge(h0, h1, m0, m1):
            d = ((2.0 * h0 + h1) * m0 - h0 * m1) / max(h0 + h1, 1e-8)
            if (d > 0.0) != (m0 > 0.0) or abs(m0) < 1e-12:
                return 0.0
            if ((m0 > 0.0) != (m1 > 0.0)) and abs(d) > abs(3.0 * m0):
                return 3.0 * m0
            return d

        slopes[0] = _edge(hk[0], hk[1], mk[0], mk[1])
        slopes[-1] = _edge(hk[-1], hk[-2], mk[-1], mk[-2])

    out: List[float] = []
    for f in range(c0, c1 + 1):
        fv = float(f)
        if fv <= xs[0]:
            val = ys[0]
        elif fv >= xs[-1]:
            val = ys[-1]
        else:
            lo, hi = 0, k - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if xs[mid] <= fv:
                    lo = mid
                else:
                    hi = mid
            h = max(xs[hi] - xs[lo], 1e-8)
            t = (fv - xs[lo]) / h
            if seg_lin[lo]:
                val = ys[lo] + t * (ys[hi] - ys[lo])
            else:
                t2 = t * t
                t3 = t2 * t
                val = (
                    (2.0 * t3 - 3.0 * t2 + 1.0) * ys[lo]
                    + (t3 - 2.0 * t2 + t) * h * slopes[lo]
                    + (-2.0 * t3 + 3.0 * t2) * ys[hi]
                    + (t3 - t2) * h * slopes[hi]
                )
        out.append(round(max(0.0, min(1.0, float(val))), 5))
    return out


def _evaluate_handle_ease(u: float, ease_mode: str) -> float:
    u = max(0.0, min(1.0, float(u)))
    if ease_mode == "LINEAR":
        return u
    if ease_mode == "EASE_IN":
        return u * u
    if ease_mode == "EASE_OUT":
        return 1.0 - (1.0 - u) * (1.0 - u)
    if ease_mode == "CUBIC":
        return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0
    return 0.5 * (1.0 - math.cos(math.pi * u))


def sample_maya_handles_payload(
    handles: Sequence[dict],
    clip_start: int,
    frame_window: Optional[Tuple[int, int]] = None,
) -> List[dict]:
    """Samples static or animated Maya Locator targets into the worker's ``handles`` JSON schema."""
    unit_to_m = get_scene_unit_to_meters()
    z_up = _is_maya_z_up()
    orig_time = cmds.currentTime(q=True)
    payload: List[dict] = []

    needs_time_scrub = any(h.get("mode") == "TRAJECTORY" and h.get("target") for h in handles)
    try:
        for h in handles:
            target = h.get("target", "")
            if not target or not cmds.objExists(target):
                continue
            f_start = int(h["frame_start"])
            f_end = max(f_start, int(h["frame_end"]))
            if frame_window is not None:
                win_start, win_end = int(frame_window[0]), int(frame_window[1])
                if f_end < win_start or f_start > win_end:
                    continue
            span = f_end - f_start + 1
            weight = max(0.0, min(1.0, float(h.get("weight", 1.0))))
            if weight <= 1e-4:
                continue

            ease_in = max(0, int(h.get("ease_in", 4)))
            ease_out = max(0, int(h.get("ease_out", 4)))
            ease_mode = str(h.get("ease_mode", "SMOOTH")).upper()

            weights_arr: List[float] = []
            for idx in range(span):
                w_in = _evaluate_handle_ease((idx + 1) / float(ease_in + 1), ease_mode) if (ease_in > 0 and idx < ease_in) else 1.0
                rem = span - 1 - idx
                w_out = _evaluate_handle_ease((rem + 1) / float(ease_out + 1), ease_mode) if (ease_out > 0 and rem < ease_out) else 1.0
                weights_arr.append(round(weight * min(w_in, w_out), 5))

            if h.get("mode") == "TRAJECTORY" and span > 1:
                positions: List[List[float]] = []
                for gf in range(f_start, f_end + 1):
                    cmds.currentTime(gf, edit=True, update=True)
                    p_ui = cmds.xform(target, q=True, ws=True, rp=True)
                    positions.append(_maya_pos_to_bvh_m(p_ui, unit_to_m, z_up))
                world_pos_val = positions
            else:
                p_ui = cmds.xform(target, q=True, ws=True, rp=True)
                world_pos_val = _maya_pos_to_bvh_m(p_ui, unit_to_m, z_up)

            payload.append({
                "effector": str(h["effector"]).lower(),
                "frame_start": f_start - clip_start + 1,
                "frame_end": f_end - clip_start + 1,
                "world_pos_m": world_pos_val,
                "weight": weight,
                "weights": weights_arr,
            })
    finally:
        if needs_time_scrub:
            cmds.currentTime(orig_time, edit=True, update=True)
    return payload


_EFFECTOR_CANONICAL_JOINT = {
    "head": "Head",
    "left_hand": "LeftWrist",
    "right_hand": "RightWrist",
    "left_foot": "LeftAnkle",
    "right_foot": "RightAnkle",
}


def find_effector_world_pos_ui(
    root_joint: Optional[str],
    effector_key: str,
    profile: Optional[dict] = None,
    rig_desc: Optional[dict] = None,
) -> Optional[List[float]]:
    """Returns current Maya world-space UI position of an effector joint on a canonical or mapped rig."""
    canon = _EFFECTOR_CANONICAL_JOINT.get(str(effector_key).lower(), "")
    if profile and rig_desc and canon:
        bname = profile.get("read_map", {}).get(canon, "")
        dag = rig_desc.get("node_paths", {}).get(bname, bname)
        if dag and cmds.objExists(dag):
            p = cmds.xform(dag, q=True, ws=True, rp=True)
            return [float(p[0]), float(p[1]), float(p[2])]
    if root_joint and cmds.objExists(root_joint):
        lookup = _build_joint_lookup(root_joint)
        dag = lookup.get(canon)
        if dag is None:
            key = str(effector_key).lower()
            for jname, jdag in lookup.items():
                low = jname.lower()
                if key == "head" and "head" in low:
                    dag = jdag
                    break
                if key == "left_hand" and "left" in low and ("wrist" in low or "hand" in low):
                    dag = jdag
                    break
                if key == "right_hand" and "right" in low and ("wrist" in low or "hand" in low):
                    dag = jdag
                    break
                if key == "left_foot" and "left" in low and ("ankle" in low or "foot" in low):
                    dag = jdag
                    break
                if key == "right_foot" and "right" in low and ("ankle" in low or "foot" in low):
                    dag = jdag
                    break
        dag = dag or root_joint
        p = cmds.xform(dag, q=True, ws=True, rp=True)
        return [float(p[0]), float(p[1]), float(p[2])]
    return None


def spawn_handle_locator(
    name: str,
    near_joint: Optional[str] = None,
    world_pos_ui: Optional[Sequence[float]] = None,
) -> str:
    """Creates a visible Maya Locator for a 3D effector handle."""
    loc = cmds.spaceLocator(name=name)[0]
    m_to_ui = 1.0 / get_scene_unit_to_meters()
    cmds.setAttr(f"{loc}.localScale", 0.12 * m_to_ui, 0.12 * m_to_ui, 0.12 * m_to_ui, type="double3")
    if world_pos_ui is not None and len(world_pos_ui) >= 3:
        cmds.xform(loc, ws=True, translation=(float(world_pos_ui[0]), float(world_pos_ui[1]), float(world_pos_ui[2])))
    elif near_joint and cmds.objExists(near_joint):
        p = cmds.xform(near_joint, q=True, ws=True, rp=True)
        cmds.xform(loc, ws=True, translation=p)
    else:
        cmds.xform(loc, ws=True, translation=(0.0, 1.2 * m_to_ui, 0.5 * m_to_ui))
    cmds.select(loc, replace=True)
    long_loc = cmds.ls(loc, long=True)[0]
    try:
        from ml_inbetweener import viewport_guides

        viewport_guides.decorate_handle_locator(long_loc)
    except Exception:
        pass
    return long_loc


def spawn_path_curve(
    anchors_bvh_m: Sequence[Sequence[float]],
    floor_y_m: float = 0.0,
    name: str = "Motion_Path",
) -> str:
    """Creates an editable Maya NURBS floor curve connecting BVH Y-up meter anchors."""
    z_up = _is_maya_z_up()
    m_to_ui = 1.0 / get_scene_unit_to_meters()
    pts = [list(a) for a in anchors_bvh_m]
    if len(pts) < 2:
        pts = [[0.0, floor_y_m, 0.0], [0.0, floor_y_m, 1.5], [0.0, floor_y_m, 3.0]]
    elif len(pts) == 2:
        mid = [0.5 * (pts[0][0] + pts[1][0]), floor_y_m, 0.5 * (pts[0][2] + pts[1][2])]
        pts.insert(1, mid)
    if len(pts) == 3:
        # Insert 1/3 and 2/3 CVs so degree-3 NURBS curve has smooth editable handles.
        p0, p1, p2 = pts
        pts = [
            p0,
            [0.5 * (p0[0] + p1[0]), floor_y_m, 0.5 * (p0[2] + p1[2])],
            p1,
            [0.5 * (p1[0] + p2[0]), floor_y_m, 0.5 * (p1[2] + p2[2])],
            p2,
        ]
    ui_pts = [tuple(_bvh_m_to_maya_pos([p[0], floor_y_m, p[2]], m_to_ui, z_up)) for p in pts]
    deg = min(3, max(1, len(ui_pts) - 1))
    curve = cmds.curve(name=name, degree=deg, point=ui_pts)
    cmds.select(curve, replace=True)
    long_curve = cmds.ls(curve, long=True)[0]
    try:
        from ml_inbetweener import viewport_guides

        viewport_guides.style_path_curve(long_curve)
    except Exception:
        pass
    return long_curve


def get_curve_arc_length_m(curve_node: str) -> float:
    """Returns world-space arc length of a Maya NURBS curve in meters."""
    if not curve_node or not cmds.objExists(curve_node):
        return 0.0
    shapes = cmds.listRelatives(curve_node, shapes=True, fullPath=True, type="nurbsCurve") or []
    shape = shapes[0] if shapes else (curve_node if cmds.nodeType(curve_node) == "nurbsCurve" else None)
    if shape is None:
        return 0.0
    sel = om2.MSelectionList()
    sel.add(shape)
    fn_curve = om2.MFnNurbsCurve(sel.getDagPath(0))
    return float(fn_curve.length()) * get_scene_unit_to_meters()


def project_node_onto_curve_progress(curve_node: str, ref_node: str, num_samples: int = 128) -> Optional[float]:
    """Returns normalized [0..1] arc-length progress on ``curve_node`` closest to ``ref_node`` on the floor plane."""
    if not curve_node or not ref_node or not cmds.objExists(curve_node) or not cmds.objExists(ref_node):
        return None
    sampled = sample_maya_curve_bvh(curve_node, num_samples=num_samples)
    if sampled is None or len(sampled["points_xz_m"]) < 2:
        return None
    pts = sampled["points_xz_m"]
    ref_bvh = _maya_pos_to_bvh_m(cmds.xform(ref_node, q=True, ws=True, rp=True), get_scene_unit_to_meters(), _is_maya_z_up())
    rx, rz = ref_bvh[0], ref_bvh[2]

    cum = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = cum[-1]
    if total < 1e-5:
        return 0.0

    best_d2 = float("inf")
    best_s = 0.0
    for i in range(len(pts) - 1):
        ax, az = pts[i]
        bx, bz = pts[i + 1]
        dx, dz = bx - ax, bz - az
        seg2 = dx * dx + dz * dz
        t = 0.0 if seg2 <= 1e-10 else max(0.0, min(1.0, ((rx - ax) * dx + (rz - az) * dz) / seg2))
        px, pz = ax + t * dx, az + t * dz
        d2 = (rx - px) ** 2 + (rz - pz) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_s = cum[i] + t * (cum[i + 1] - cum[i])
    return max(0.0, min(1.0, best_s / total))


def find_existing_generated_rig(rig_name: str = "Generated_Motion") -> Optional[str]:
    """Returns full DAG path of ``Generated_Motion`` root joint if present in scene, else None."""
    grp_name = f"{rig_name}_GRP"
    if cmds.objExists(grp_name):
        children = cmds.listRelatives(grp_name, children=True, fullPath=True, type="joint") or []
        if children:
            return children[0]
    return None


def get_rig_frame_range(root_joint: str) -> Tuple[int, int]:
    """Returns ``(min_frame, max_frame)`` of keyframes on a skeleton, falling back to playback range."""
    if root_joint and cmds.objExists(root_joint):
        long_root = cmds.ls(root_joint, long=True)[0]
        nodes = [long_root] + (cmds.listRelatives(long_root, allDescendents=True, fullPath=True, type="joint") or [])
        times = cmds.keyframe(nodes, q=True, timeChange=True) or []
        if times:
            return int(round(min(times))), int(round(max(times)))
    return (
        int(round(cmds.playbackOptions(q=True, minTime=True))),
        int(round(cmds.playbackOptions(q=True, maxTime=True))),
    )


def snap_inbetween_from_rig(src_root: str, dst_root: str, meta: dict) -> None:
    """Copies the evaluated pose of ``src_root`` at the current frame onto static pose rig ``dst_root``."""
    pose = extract_rig_pose_bvh(src_root, meta)
    m_to_ui = 1.0 / get_scene_unit_to_meters()
    z_up = _is_maya_z_up()
    rad_to_deg = 180.0 / math.pi
    lookup = _build_joint_lookup(dst_root)
    all_dags = [lookup[j] for j in meta["joint_names"] if j in lookup]
    if all_dags:
        cmds.cutKey(all_dags, clear=True)
    root_name = meta["joint_names"][0]
    root_dag = lookup.get(root_name, cmds.ls(dst_root, long=True)[0])
    rp_ui = _bvh_m_to_maya_pos(pose["root_pos_m"], m_to_ui, z_up)
    cmds.xform(root_dag, ws=True, translation=(rp_ui[0], rp_ui[1], rp_ui[2]))
    for jname, r_loc in pose["local_rots"].items():
        dag = lookup.get(jname)
        if dag is None:
            continue
        r_maya = _bvh_rot_to_maya(r_loc, z_up)
        if jname == root_name:
            p_world = _parent_world_col_matrix(dag)
            r_maya = _mat3_transpose_mul(p_world, r_maya)
        rot_order = int(cmds.getAttr(f"{dag}.rotateOrder"))
        tm = om2.MTransformationMatrix(_rotmat_col_to_mmatrix(r_maya))
        euler = tm.rotation(asQuaternion=True).asEulerRotation()
        if euler.order != rot_order:
            euler.reorderIt(rot_order)
        cmds.setAttr(
            f"{dag}.rotate",
            float(euler.x) * rad_to_deg,
            float(euler.y) * rad_to_deg,
            float(euler.z) * rad_to_deg,
            type="double3",
        )


def extract_canonical_motion_from_maya_rig(root_joint: str, meta: dict) -> Tuple[List[List[float]], List[List[List[List[float]]]], int]:
    """Samples canonical ``(root_pos_m, local_rots, start_frame)`` from an animated ``Generated_Motion`` skeleton."""
    f0, f1 = get_rig_frame_range(root_joint)
    jnames = list(meta["joint_names"])
    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    roots: List[List[float]] = []
    local_rots: List[List[List[List[float]]]] = []
    orig_time = cmds.currentTime(q=True)
    cmds.refresh(suspend=True)
    try:
        for f in range(f0, f1 + 1):
            cmds.currentTime(f, edit=True, update=True)
            pose = extract_rig_pose_bvh(root_joint, meta)
            roots.append(pose["root_pos_m"])
            local_rots.append([pose["local_rots"].get(jn, ident) for jn in jnames])
    finally:
        cmds.currentTime(orig_time, edit=True, update=True)
        cmds.refresh(suspend=False)
    return roots, local_rots, f0


def find_or_create_generated_rig(meta: dict, rig_name: str = "Generated_Motion") -> str:
    """Reuses existing ``Generated_Motion`` skeleton if valid, or spawns a fresh one."""
    grp_name = f"{rig_name}_GRP"
    if cmds.objExists(grp_name):
        children = cmds.listRelatives(grp_name, children=True, fullPath=True, type="joint") or []
        if children:
            lookup = _build_joint_lookup(children[0])
            if all(j in lookup for j in meta["joint_names"]):
                return children[0]
    return spawn_reference_skeleton(meta, name_prefix=rig_name)


def bake_motion_to_maya_rig(
    root_joint: str,
    motion_data: dict,
    start_frame: int = 1,
    keep_start: Optional[int] = None,
    keep_end: Optional[int] = None,
) -> None:
    """Bakes worker motion payload (root_pos_m + local_quats_wxyz) directly onto Maya joint animCurves.

    Uses ``MEulerRotation.setToClosestSolution`` per joint across consecutive frames so Maya's
    Graph Editor curves stay completely continuous without +/-360 degree gimbal flips.
    When ``keep_start``/``keep_end`` are provided, only frames in ``[keep_start, keep_end]`` are replaced.
    """
    joint_names: List[str] = list(motion_data["joint_names"])
    root_pos_m = motion_data["root_pos_m"]
    local_quats_wxyz = motion_data["local_quats_wxyz"]
    num_frames = len(root_pos_m)
    if num_frames == 0:
        return

    m_to_ui = 1.0 / get_scene_unit_to_meters()
    z_up = _is_maya_z_up()
    lookup = _build_joint_lookup(root_joint)
    root_dag = lookup.get(joint_names[0], cmds.ls(root_joint, long=True)[0])

    # Clear previous keys: full clear for a full clip, or only [w_start, w_end] when Range-splicing.
    all_dags = [lookup[j] for j in joint_names if j in lookup]
    end_frame = start_frame + num_frames - 1
    is_partial = keep_start is not None or keep_end is not None
    w_start = start_frame if keep_start is None else max(start_frame, int(keep_start))
    w_end = end_frame if keep_end is None else min(end_frame, int(keep_end))
    if all_dags:
        if is_partial:
            cmds.cutKey(all_dags, time=(w_start, w_end), clear=True)
        else:
            cmds.cutKey(all_dags, clear=True)

    # Pre-convert per-joint quaternion sequences into unwrapped Euler degrees.
    prev_eulers: Dict[int, om2.MEulerRotation] = {}
    rad_to_deg = 180.0 / math.pi

    cmds.refresh(suspend=True)
    try:
        # Bake root translation XYZ.
        for f_idx, pos_m in enumerate(root_pos_m):
            f_int = start_frame + f_idx
            if f_int < w_start or f_int > w_end:
                continue
            frame = float(f_int)
            px, py, pz = _bvh_m_to_maya_pos(pos_m, m_to_ui, z_up)
            cmds.setKeyframe(root_dag, attribute="translateX", time=frame, value=px)
            cmds.setKeyframe(root_dag, attribute="translateY", time=frame, value=py)
            cmds.setKeyframe(root_dag, attribute="translateZ", time=frame, value=pz)

        # Bake local rotations for every joint.
        for j_idx, jname in enumerate(joint_names):
            dag = lookup.get(jname)
            if dag is None:
                continue
            rot_order = int(cmds.getAttr(f"{dag}.rotateOrder"))
            for f_idx in range(num_frames):
                w, x, y, z = local_quats_wxyz[f_idx][j_idx]
                qx, qy, qz, qw = _bvh_quat_wxyz_to_maya_xyzw(w, x, y, z, z_up)
                quat = om2.MQuaternion(qx, qy, qz, qw)
                euler = quat.asEulerRotation()
                if euler.order != rot_order:
                    euler.reorderIt(rot_order)
                if j_idx in prev_eulers:
                    euler.setToClosestSolution(prev_eulers[j_idx])
                prev_eulers[j_idx] = om2.MEulerRotation(euler)

                f_int = start_frame + f_idx
                if f_int < w_start or f_int > w_end:
                    continue
                frame = float(f_int)
                cmds.setKeyframe(dag, attribute="rotateX", time=frame, value=float(euler.x) * rad_to_deg)
                cmds.setKeyframe(dag, attribute="rotateY", time=frame, value=float(euler.y) * rad_to_deg)
                cmds.setKeyframe(dag, attribute="rotateZ", time=frame, value=float(euler.z) * rad_to_deg)
    finally:
        cmds.refresh(suspend=False)

    if not is_partial:
        if start_frame == 1:
            cmds.playbackOptions(minTime=1, maxTime=end_frame)
        else:
            cmds.playbackOptions(
                minTime=min(start_frame, int(cmds.playbackOptions(q=True, minTime=True))),
                maxTime=max(end_frame, int(cmds.playbackOptions(q=True, maxTime=True))),
            )
        cmds.currentTime(start_frame, edit=True)


# ---------------------------------------------------------------------------
# Generic Custom Character Rig Support (Descriptor, Probing, Calibration & Baking)
# ---------------------------------------------------------------------------

_CANONICAL_DEPTH: Dict[str, int] = {
    "Hips": 0,
    "Chest": 1, "Chest2": 2, "Chest3": 3, "Chest4": 4, "Neck": 5, "Head": 6,
    "LeftCollar": 5, "LeftShoulder": 6, "LeftElbow": 7, "LeftWrist": 8,
    "RightCollar": 5, "RightShoulder": 6, "RightElbow": 7, "RightWrist": 8,
    "LeftHip": 1, "LeftKnee": 2, "LeftAnkle": 3, "LeftToe": 4,
    "RightHip": 1, "RightKnee": 2, "RightAnkle": 3, "RightToe": 4,
}


_UP_AXIS_OVERRIDE: str = "auto"


def set_up_axis_override(mode: str) -> str:
    """Sets up-axis handling mode: ``'auto'`` (Maya scene upAxis), ``'y'``, or ``'z'``."""
    global _UP_AXIS_OVERRIDE
    val = str(mode or "auto").strip().lower()
    _UP_AXIS_OVERRIDE = val if val in ("auto", "y", "z") else "auto"
    return _UP_AXIS_OVERRIDE


def get_up_axis_override() -> str:
    """Returns current up-axis override mode (``'auto'``, ``'y'``, or ``'z'``)."""
    return _UP_AXIS_OVERRIDE


def _is_maya_z_up() -> bool:
    if _UP_AXIS_OVERRIDE == "z":
        return True
    if _UP_AXIS_OVERRIDE == "y":
        return False
    return str(cmds.upAxis(q=True, axis=True)).lower() == "z"


def _bvh_quat_wxyz_to_maya_xyzw(w: float, x: float, y: float, z: float, z_up: bool) -> Tuple[float, float, float, float]:
    """Converts a BVH Y-up WXYZ local quaternion into Maya XYZW (for ``MQuaternion``), conjugating by ``C^T`` when Z-up."""
    fw, fx, fy, fz = float(w), float(x), float(y), float(z)
    if not z_up:
        return fx, fy, fz, fw
    # Conjugating R_bvh by C^T ((x, y, z) -> (x, -z, y)) rotates the quaternion axis by C^T.
    return fx, -fz, fy, fw


def _maya_pos_to_bvh_m(pos_ui: Sequence[float], scale_m: float, z_up: bool) -> List[float]:
    x = float(pos_ui[0]) * scale_m
    y = float(pos_ui[1]) * scale_m
    z = float(pos_ui[2]) * scale_m
    return [x, z, -y] if z_up else [x, y, z]


def _bvh_m_to_maya_pos(pos_m: Sequence[float], m_to_ui: float, z_up: bool) -> List[float]:
    x = float(pos_m[0]) * m_to_ui
    y = float(pos_m[1]) * m_to_ui
    z = float(pos_m[2]) * m_to_ui
    return [x, -z, y] if z_up else [x, y, z]


def _mat3_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [
        [
            a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
            for j in range(3)
        ]
        for i in range(3)
    ]


def _mat3_transpose(a: List[List[float]]) -> List[List[float]]:
    return [[a[j][i] for j in range(3)] for i in range(3)]


def _maya_rot_to_bvh(r_maya: List[List[float]], z_up: bool) -> List[List[float]]:
    """Converts 3x3 column-vector rotation from Maya world space into BVH Y-up space."""
    if not z_up:
        return r_maya
    # C maps Maya Z-up -> BVH Y-up: (x, y, z) -> (x, z, -y). R_bvh = C @ R_maya @ C^T.
    c = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    ct = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    return _mat3_mul(_mat3_mul(c, r_maya), ct)


def _bvh_rot_to_maya(r_bvh: List[List[float]], z_up: bool) -> List[List[float]]:
    """Converts 3x3 column-vector rotation from BVH Y-up space into Maya world space."""
    if not z_up:
        return r_bvh
    c = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    ct = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    return _mat3_mul(_mat3_mul(ct, r_bvh), c)


def _is_dag_visible(dag_path: str) -> bool:
    """Returns True if ``dag_path`` and all its DAG ancestors have visibility enabled."""
    cur = dag_path
    for _ in range(32):
        if not cur or not cmds.objExists(cur):
            break
        try:
            if not cmds.getAttr(f"{cur}.visibility"):
                return False
            if cmds.attributeQuery("lodVisibility", node=cur, exists=True):
                if not cmds.getAttr(f"{cur}.lodVisibility"):
                    return False
        except Exception:
            pass
        pars = cmds.listRelatives(cur, parent=True, fullPath=True) or []
        cur = pars[0] if pars else ""
    return True


def _free_channel_axes(dag_path: str, attrs: Sequence[str]) -> List[bool]:
    """Returns per-axis boolean flags indicating unlocked, keyable, non-constrained channels."""
    out: List[bool] = []
    for attr in attrs:
        plug = f"{dag_path}.{attr}"
        free = False
        try:
            if not cmds.getAttr(plug, lock=True):
                if cmds.getAttr(plug, keyable=True) or cmds.getAttr(plug, channelBox=True):
                    conns = cmds.listConnections(plug, source=True, destination=False) or []
                    driven = any(not cmds.nodeType(c).startswith("animCurve") for c in conns)
                    free = not driven
        except Exception:
            free = False
        out.append(free)
    return out


def _world_rp_bvh_m(dag_path: str, scale_m: float, z_up: bool) -> List[float]:
    p = cmds.xform(dag_path, q=True, ws=True, rp=True)
    return _maya_pos_to_bvh_m(p, scale_m, z_up)


def resolve_rig_root_node(node: str) -> str:
    """Resolves any selected joint, NURBS control, or HIK node to its character rig's top root node.

    Handles:
      - HumanIK (``HIKCharacterNode``, ``hikIKEffector``, ``hikFKJoint``, or HIK-connected joints)
      - Production Control Rigs where controls and bind joints live in sibling groups (AZRI, Delta, mGear, AdvancedSkeleton)
      - Pure joint skeletons (Mixamo / FBX)
      - Multi-character scene folders (stops at the individual character root rather than a shared folder)
    """
    if not node or not cmds.objExists(node):
        return node
    long_path = (cmds.ls(node, long=True) or [node])[0]

    # 1. HumanIK character detection (direct, 1-hop via HIKControlSetNode/solver, or via child HIK nodes).
    def _find_hik_character(probe_node: str) -> Optional[str]:
        if cmds.nodeType(probe_node) == "HIKCharacterNode":
            return probe_node
        direct = cmds.listConnections(probe_node, type="HIKCharacterNode") or []
        if direct:
            return direct[0]
        for conn in set(cmds.listConnections(probe_node, source=True, destination=True) or []):
            if cmds.nodeType(conn) == "HIKCharacterNode":
                return conn
            sub = cmds.listConnections(conn, type="HIKCharacterNode") or []
            if sub:
                return sub[0]
        return None

    hik_char = _find_hik_character(long_path)
    if hik_char:
        return hik_char
    if cmds.nodeType(long_path) == "transform":
        for child_typ in ("hikFKJoint", "hikIKEffector", "joint"):
            kids = cmds.listRelatives(long_path, allDescendents=True, fullPath=True, type=child_typ) or []
            for k in kids[:4]:
                hik_char = _find_hik_character(k)
                if hik_char:
                    return hik_char

    # 2. For DAG nodes, start at the top-level DAG root and step down only past multi-character folders.
    if not long_path.startswith("|"):
        return long_path
    parts = [p for p in long_path.split("|") if p]
    if len(parts) <= 1:
        return long_path

    # Collect skinCluster influence joints once so helper/ribbon joints inside a control group don't fool root detection.
    skin_infs: Set[str] = set()
    for sc in (cmds.ls(type="skinCluster") or []):
        for inf in (cmds.skinCluster(sc, q=True, influence=True) or []):
            for lp in (cmds.ls(inf, long=True) or []):
                skin_infs.add(lp)

    def _skel_weight(dag_node: str, use_skin_only: bool) -> int:
        desc = cmds.listRelatives(dag_node, allDescendents=True, fullPath=True, type="joint") or []
        if cmds.nodeType(dag_node) == "joint":
            desc.append(dag_node)
        if use_skin_only:
            return sum(1 for j in desc if j in skin_infs)
        return len(desc)

    cur = "|" + parts[0]
    for depth in range(1, len(parts)):
        nxt = cur + "|" + parts[depth]
        children = cmds.listRelatives(cur, children=True, fullPath=True, type="transform") or []
        siblings = [c for c in children if c != nxt]
        if not siblings:
            break
        cur_has_skin = bool(skin_infs) and _skel_weight(cur, use_skin_only=True) >= 15
        # Step down only if BOTH the child on our path AND a sibling each contain a full separate character (>= 15 joints).
        if _skel_weight(nxt, cur_has_skin) >= 15 and any(_skel_weight(sib, cur_has_skin) >= 15 for sib in siblings):
            cur = nxt
        else:
            break
    return cur


def _scope_scene_nodes(root_node: Optional[str]) -> Tuple[List[str], Set[str], Set[str], List[str], Set[str]]:
    """Collects (joints, skin_influences, nurbs_controls, hik_effectors, hik_fk_joints) for a rig or scene."""
    if root_node and cmds.objExists(root_node):
        root_long = (cmds.ls(root_node, long=True) or [root_node])[0]
        if cmds.nodeType(root_long) == "HIKCharacterNode":
            # Pull deform joints AND the 2-hop HIK Control Rig (HIKControlSetNode -> hikFKJoint + hikIKEffector).
            hop1 = list(set(cmds.listConnections(root_long, source=True, destination=True) or []))
            hik_nodes = list(hop1)
            for n in hop1:
                nt = cmds.nodeType(n)
                if nt in ("HIKControlSetNode", "HIKFK2State", "HIKState2FK", "HIKState2SK", "HIKProperty2State"):
                    hik_nodes.extend(cmds.listConnections(n, source=True, destination=True) or [])
            desc = set()
            for n in set(hik_nodes):
                for lp in (cmds.ls(n, long=True) or []):
                    if lp.startswith("|"):
                        desc.add(lp)
                        desc.update(cmds.listRelatives(lp, allDescendents=True, fullPath=True) or [])
            joints_long = [n for n in desc if cmds.nodeType(n) == "joint"]
            hik_effs_long = [n for n in desc if cmds.nodeType(n) == "hikIKEffector"]
            hik_fk_long = {n for n in desc if cmds.nodeType(n) == "hikFKJoint"}
            nurbs_shapes = [n for n in desc if cmds.nodeType(n) == "nurbsCurve"]
        else:
            desc = [root_long] + (cmds.listRelatives(root_long, allDescendents=True, fullPath=True) or [])
            joints_long = [n for n in desc if cmds.nodeType(n) == "joint"]
            hik_effs_long = [n for n in desc if cmds.nodeType(n) == "hikIKEffector"]
            hik_fk_long = {n for n in desc if cmds.nodeType(n) == "hikFKJoint"}
            nurbs_shapes = [n for n in desc if cmds.nodeType(n) == "nurbsCurve"]
    else:
        joints_long = cmds.ls(type="joint", long=True) or []
        hik_effs_long = cmds.ls(type="hikIKEffector", long=True) or []
        hik_fk_long = set(cmds.ls(type="hikFKJoint", long=True) or [])
        nurbs_shapes = cmds.ls(type="nurbsCurve", long=True) or []

    joint_set = set(joints_long)
    inf_long_set: Set[str] = set()
    for sc in (cmds.ls(type="skinCluster") or []):
        for inf in (cmds.skinCluster(sc, q=True, influence=True) or []):
            for lp in (cmds.ls(inf, long=True) or []):
                if lp in joint_set:
                    inf_long_set.add(lp)

    nurbs_ctrl_long: Set[str] = set()
    for sh in nurbs_shapes:
        try:
            if cmds.getAttr(f"{sh}.intermediateObject"):
                continue
        except Exception:
            continue
        # Use allParents=True so instanced shapes (e.g. shared IK/FK switch shapes) register every control parent.
        for par in (cmds.listRelatives(sh, allParents=True, fullPath=True) or []):
            nurbs_ctrl_long.add(par)

    return joints_long, inf_long_set, nurbs_ctrl_long, hik_effs_long, hik_fk_long


def build_maya_rig_descriptor(root_node: Optional[str] = None) -> dict:
    """Inspects a Maya character rig into the DCC-agnostic descriptor consumed by ``inference.retarget.auto_map_rig``.

    Works across pure joint skeletons (Mixamo/FBX), Maya HumanIK (``hikFKJoint`` + ``hikIKEffector``),
    and NURBS constraint/matrix Control Rigs (AdvancedSkeleton, AZRI, Delta, mGear).

    Returns a JSON-serializable dict with an extra ``node_paths`` mapping ``unique_name -> full_dag_path``.
    """
    z_up = _is_maya_z_up()
    scale_m = get_scene_unit_to_meters()
    joints_long, inf_long_set, nurbs_ctrl_long, hik_effs_long, hik_fk_long = _scope_scene_nodes(root_node)

    all_long: List[str] = []
    seen_long: Set[str] = set()
    for seq in (joints_long, sorted(hik_fk_long), sorted(nurbs_ctrl_long), hik_effs_long):
        for lp in seq:
            if lp not in seen_long:
                seen_long.add(lp)
                all_long.append(lp)

    # Disambiguate duplicate short names by falling back to full DAG path.
    short_counts: Dict[str, int] = {}
    for lp in all_long:
        sn = lp.rsplit("|", 1)[-1]
        short_counts[sn] = short_counts.get(sn, 0) + 1
    long_to_name: Dict[str, str] = {}
    node_paths: Dict[str, str] = {}
    for lp in all_long:
        sn = lp.rsplit("|", 1)[-1]
        uname = sn if short_counts[sn] == 1 else lp
        long_to_name[lp] = uname
        node_paths[uname] = lp

    bone_names = [long_to_name[lp] for lp in all_long]
    parents: Dict[str, str] = {}
    rest_pos_m: Dict[str, List[float]] = {}
    for lp in all_long:
        uname = long_to_name[lp]
        rest_pos_m[uname] = _world_rp_bvh_m(lp, scale_m, z_up)
        cur = lp
        par_name = ""
        for _ in range(16):
            pars = cmds.listRelatives(cur, parent=True, fullPath=True) or []
            if not pars:
                break
            cur = pars[0]
            if cur in long_to_name:
                par_name = long_to_name[cur]
                break
        parents[uname] = par_name

    deform_bones = [long_to_name[lp] for lp in joints_long if lp not in hik_fk_long]
    vertex_group_bones = [long_to_name[lp] for lp in joints_long if lp in inf_long_set]

    # Collect Maya constraints -> DCC-agnostic constraint edges.
    constraints: Dict[str, List[dict]] = {}
    ctype_map = {
        "parentConstraint": "COPY_TRANSFORMS",
        "orientConstraint": "COPY_ROTATION",
        "pointConstraint": "COPY_LOCATION",
        "aimConstraint": "DAMPED_TRACK",
    }
    for mtype, ctype in ctype_map.items():
        for cn in (cmds.ls(type=mtype) or []):
            try:
                dsts = cmds.listConnections(f"{cn}.constraintParentInverseMatrix", source=True, destination=False) or []
                if not dsts:
                    dsts = cmds.listRelatives(cn, parent=True, fullPath=True) or []
                dst_long = (cmds.ls(dsts[0], long=True) or [""])[0] if dsts else ""
                if dst_long not in long_to_name:
                    continue
                dst_name = long_to_name[dst_long]
                tgts = cmds.listConnections(f"{cn}.target", source=True, destination=False) or []
                for t in set(tgts):
                    if t == cn:
                        continue
                    t_long = (cmds.ls(t, long=True) or [""])[0]
                    if t_long in long_to_name:
                        constraints.setdefault(dst_name, []).append({
                            "type": ctype,
                            "subtarget": long_to_name[t_long],
                            "pole_subtarget": "",
                            "influence": 1.0,
                            "mute": False,
                        })
            except Exception:
                continue

    # Collect Maya ikHandles + poleVectorConstraints and record wired IK/Pole controls.
    wired_ik_long: Set[str] = set()
    for ikh in (cmds.ls(type="ikHandle", long=True) or []):
        try:
            ik_blend = float(cmds.getAttr(f"{ikh}.ikBlend")) if cmds.attributeQuery("ikBlend", node=ikh, exists=True) else 1.0
            if ik_blend <= 0.1:
                continue
            start_j = cmds.ikHandle(ikh, q=True, startJoint=True)
            eff = cmds.ikHandle(ikh, q=True, endEffector=True)
            if not start_j or not eff:
                continue
            # Resolve end joint (connected to effector translateX or effector's parent joint).
            eff_jnts = cmds.listConnections(f"{eff}.translateX", source=True, destination=False) or []
            if not eff_jnts:
                eff_jnts = cmds.listRelatives(eff, parent=True, fullPath=True) or []
            end_long = (cmds.ls(eff_jnts[0], long=True) or [""])[0] if eff_jnts else ""
            if end_long not in long_to_name:
                continue

            # Resolve pole vector target control.
            pole_name = ""
            pvcs = cmds.listConnections(ikh, type="poleVectorConstraint", source=True, destination=False) or []
            for pvc in set(pvcs):
                for pt in (cmds.poleVectorConstraint(pvc, q=True, targetList=True) or []):
                    pt_long = (cmds.ls(pt, long=True) or [""])[0]
                    if pt_long in long_to_name:
                        pole_name = long_to_name[pt_long]
                        wired_ik_long.add(pt_long)
                        break
                if pole_name:
                    break

            # Resolve IK target control (constraint driving ikHandle, or ancestor control transform).
            ikh_tgt_long = ""
            for cn in set(cmds.listConnections(ikh, type="constraint", source=True, destination=False) or []):
                if cmds.nodeType(cn) == "poleVectorConstraint":
                    continue
                for ct in set(cmds.listConnections(f"{cn}.target", source=True, destination=False) or []):
                    if ct == cn:
                        continue
                    ct_long = (cmds.ls(ct, long=True) or [""])[0]
                    if ct_long in long_to_name:
                        ikh_tgt_long = ct_long
                        break
                if ikh_tgt_long:
                    break
            if not ikh_tgt_long:
                cur = ikh
                for _ in range(8):
                    pars = cmds.listRelatives(cur, parent=True, fullPath=True) or []
                    if not pars:
                        break
                    cur = pars[0]
                    if cur in long_to_name:
                        ikh_tgt_long = cur
                        break
            if ikh_tgt_long:
                # If ikHandle is parented under a sub-control (e.g. CTL_L_Ball1 -> CTL_L_FootIK1), prefer IK foot parent.
                par_ctrl = parents.get(long_to_name[ikh_tgt_long], "")
                if "ball" in long_to_name[ikh_tgt_long].lower() and par_ctrl and "foot" in par_ctrl.lower():
                    ikh_tgt_long = node_paths[par_ctrl]
                wired_ik_long.add(ikh_tgt_long)
                end_name = long_to_name[end_long]
                for target_b in (end_name, parents.get(end_name, "")):
                    if target_b:
                        constraints.setdefault(target_b, []).append({
                            "type": "IK",
                            "subtarget": long_to_name[ikh_tgt_long],
                            "pole_subtarget": pole_name,
                            "influence": ik_blend,
                            "mute": False,
                        })
        except Exception:
            continue

    # Collect Maya HumanIK control-rig links (HIKCharacterNode <-> HIKControlSetNode) as generic constraints.
    hik_eff_set = set(hik_effs_long)
    if hik_fk_long or hik_effs_long:
        hik_chars: Set[str] = set()
        if root_node and cmds.objExists(root_node) and cmds.nodeType(root_node) == "HIKCharacterNode":
            hik_chars.add(root_node)
        else:
            for hc in (cmds.ls(type="HIKCharacterNode") or []):
                hik_chars.add(hc)
        hik_eff_slot_aliases = {
            "HipsEffector": "Hips",
            "LeftWristEffector": "LeftHand",
            "LeftHandEffector": "LeftHand",
            "RightWristEffector": "RightHand",
            "RightHandEffector": "RightHand",
            "LeftAnkleEffector": "LeftFoot",
            "LeftFootEffector": "LeftFoot",
            "RightAnkleEffector": "RightFoot",
            "RightFootEffector": "RightFoot",
            "HeadEffector": "Head",
        }
        for hc in hik_chars:
            try:
                # Map HIK slot attribute -> deform joint name
                char_slots: Dict[str, str] = {}
                c_pairs = cmds.listConnections(hc, plugs=True, connections=True, source=True, destination=True) or []
                for i in range(0, len(c_pairs) - 1, 2):
                    attr_name = c_pairs[i].split(".", 1)[-1]
                    other_node = c_pairs[i + 1].split(".", 1)[0]
                    olp = (cmds.ls(other_node, long=True) or [""])[0]
                    if olp in long_to_name and cmds.nodeType(olp) == "joint":
                        char_slots[attr_name] = long_to_name[olp]
                # Pair with HIKControlSetNode slot attributes -> hikFKJoint / hikIKEffector
                for cs in set(cmds.listConnections(hc, type="HIKControlSetNode") or []):
                    cs_pairs = cmds.listConnections(cs, plugs=True, connections=True, source=True, destination=True) or []
                    for i in range(0, len(cs_pairs) - 1, 2):
                        attr_name = cs_pairs[i].split(".", 1)[-1]
                        other_node = cs_pairs[i + 1].split(".", 1)[0]
                        olp = (cmds.ls(other_node, long=True) or [""])[0]
                        if olp not in long_to_name:
                            continue
                        ctrl_name = long_to_name[olp]
                        if olp in hik_fk_long and attr_name in char_slots:
                            constraints.setdefault(char_slots[attr_name], []).append({
                                "type": "COPY_TRANSFORMS",
                                "subtarget": ctrl_name,
                                "pole_subtarget": "",
                                "influence": 1.0,
                                "mute": False,
                            })
                        elif olp in hik_eff_set:
                            mapped_slot = hik_eff_slot_aliases.get(attr_name, "")
                            if mapped_slot and mapped_slot in char_slots:
                                constraints.setdefault(char_slots[mapped_slot], []).append({
                                    "type": "IK",
                                    "subtarget": ctrl_name,
                                    "pole_subtarget": "",
                                    "influence": 1.0,
                                    "mute": False,
                                })
            except Exception:
                continue

    control_info: Dict[str, dict] = {}
    visible_free_controls: List[str] = []
    for lp in all_long:
        uname = long_to_name[lp]
        # Keep HIK FK/IK controls and wired ikHandle/pole controls discoverable even when hidden by an IK/FK switch.
        vis = _is_dag_visible(lp) or (lp in hik_fk_long) or (lp in hik_eff_set) or (lp in wired_ik_long)
        free_loc = any(_free_channel_axes(lp, ("tx", "ty", "tz")))
        free_rot = any(_free_channel_axes(lp, ("rx", "ry", "rz")))
        has_shape = (lp in nurbs_ctrl_long) or (lp in hik_eff_set) or (lp in hik_fk_long)
        is_driven = (not free_loc) and (not free_rot)
        control_info[uname] = {
            "visible": vis,
            "free_loc": free_loc,
            "free_rot": free_rot,
            "has_shape": has_shape,
            "driven": is_driven,
        }
        if vis and (free_loc or free_rot):
            visible_free_controls.append(uname)

    return {
        "bone_names": bone_names,
        "parents": parents,
        "rest_pos_m": rest_pos_m,
        "deform_bones": deform_bones,
        "vertex_group_bones": vertex_group_bones,
        "visible_free_controls": visible_free_controls,
        "control_info": control_info,
        "constraints": constraints,
        "ik_props": {},
        "node_paths": node_paths,
    }


def collect_maya_rig_transforms_bvh(
    node_paths: Dict[str, str],
    node_names: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, List[float]], Dict[str, List[List[float]]]]:
    """Collects world-space positions (BVH Y-up meters) and 3x3 rotation matrices for Maya rig nodes."""
    z_up = _is_maya_z_up()
    scale_m = get_scene_unit_to_meters()
    names = list(node_names) if node_names is not None else list(node_paths.keys())
    pos_out: Dict[str, List[float]] = {}
    rot_out: Dict[str, List[List[float]]] = {}
    for name in names:
        dag = node_paths.get(name, name)
        if not dag or not cmds.objExists(dag):
            continue
        pos_out[name] = _world_rp_bvh_m(dag, scale_m, z_up)
        rot_out[name] = _maya_rot_to_bvh(_world_rot_col_matrix(dag), z_up)
    return pos_out, rot_out


def _maya_side_of_name(name: str) -> Optional[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
    toks = [t for t in re.split(r"[._\-\s:/\\|]+", spaced.lower()) if t]
    has_l = any(t in ("l", "left", "lf", "lt") for t in toks)
    has_r = any(t in ("r", "right", "rt", "rg") for t in toks)
    if has_l and not has_r:
        return "left"
    if has_r and not has_l:
        return "right"
    return None


def probe_maya_control_rig_sensitivity(profile: dict, rig_desc: dict) -> dict:
    """Empirically verifies & refines live Maya IK/FK/Hips controls via non-destructive micro-nudges.

    Works through any Maya evaluation graph (constraints, HumanIK, mGear/matrix nodes, expressions)
    with undo suspended so the scene state is left untouched.
    """
    if not profile.get("split_deform_control"):
        return profile
    read_map = profile.get("read_map", {})
    write_map = dict(profile.get("write_map", {}))
    limb_modes = dict(profile.get("limb_modes", {}))
    ik_controls = {k: dict(v) for k, v in profile.get("ik_controls", {}).items()}
    node_paths: Dict[str, str] = rig_desc.get("node_paths", {})
    ctrl_info: Dict[str, dict] = rig_desc.get("control_info", {})
    rest_pos: Dict[str, List[float]] = rig_desc.get("rest_pos_m", {})
    if not read_map or not node_paths:
        return profile

    free_all = list(rig_desc.get("visible_free_controls", ()))
    shaped = [c for c in free_all if ctrl_info.get(c, {}).get("has_shape")]
    cands = shaped if len(shaped) >= 6 else free_all
    if not cands:
        return profile

    z_up = _is_maya_z_up()
    scale_m = get_scene_unit_to_meters()
    nudge_ui = 0.04 / max(scale_m, 1e-6)  # 4 cm in scene units

    def _dist3(a: Sequence[float], b: Sequence[float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    watch_slots = [
        s for s in (
            "Hips", "Head",
            "LeftWrist", "RightWrist", "LeftAnkle", "RightAnkle",
            "LeftElbow", "RightElbow", "LeftKnee", "RightKnee",
        )
        if s in read_map and read_map[s] in node_paths
    ]
    base_pos = {s: _world_rp_bvh_m(node_paths[read_map[s]], scale_m, z_up) for s in watch_slots}

    def _test_translate(cname: str) -> Dict[str, float]:
        dag = node_paths.get(cname)
        if not dag or not cmds.objExists(dag):
            return {}
        free_t = _free_channel_axes(dag, ("tx", "ty", "tz"))
        if not any(free_t):
            return {}
        orig = cmds.getAttr(f"{dag}.translate")[0]
        deltas: Dict[str, float] = {}
        # Test each free translation axis (e.g. a T-pose left arm pointing along +X cannot stretch further along +X,
        # whereas +Y bends it cleanly) and keep max displacement per watched deform joint.
        for axis_i, attr in enumerate(("tx", "ty", "tz")):
            if not free_t[axis_i]:
                continue
            try:
                cmds.setAttr(f"{dag}.{attr}", orig[axis_i] + nudge_ui)
                for s, bp in base_pos.items():
                    np_ = _world_rp_bvh_m(node_paths[read_map[s]], scale_m, z_up)
                    d = _dist3(np_, bp)
                    if d > deltas.get(s, 0.0):
                        deltas[s] = d
            except Exception:
                pass
            finally:
                try:
                    cmds.setAttr(f"{dag}.{attr}", orig[axis_i])
                except Exception:
                    pass
        return deltas

    def _test_rotate(cname: str) -> Dict[str, float]:
        dag = node_paths.get(cname)
        if not dag or not cmds.objExists(dag):
            return {}
        free_r = _free_channel_axes(dag, ("rx", "ry", "rz"))
        if not any(free_r):
            return {}
        orig = cmds.getAttr(f"{dag}.rotate")[0]
        deltas: Dict[str, float] = {}
        # Test every free axis (e.g. X may be limb twist while Y/Z swing the arm/leg) and keep max displacement.
        for axis_i, attr in enumerate(("rx", "ry", "rz")):
            if not free_r[axis_i]:
                continue
            try:
                cmds.setAttr(f"{dag}.{attr}", orig[axis_i] + 8.0)
                for s, bp in base_pos.items():
                    np_ = _world_rp_bvh_m(node_paths[read_map[s]], scale_m, z_up)
                    d = _dist3(np_, bp)
                    if d > deltas.get(s, 0.0):
                        deltas[s] = d
            except Exception:
                pass
            finally:
                try:
                    cmds.setAttr(f"{dag}.{attr}", orig[axis_i])
                except Exception:
                    pass
        return deltas

    skip_words = ("grip", "weapon", "prop", "skirt", "poncho", "bend", "rivet", "thumb", "finger", "clav", "collar")

    def _near_cands(slot: str, max_dist_m: float, limit: int, side_req: Optional[str] = None) -> List[str]:
        if slot not in base_pos:
            return []
        tp = base_pos[slot]
        scored = []
        for c in cands:
            if c not in rest_pos or not ctrl_info.get(c, {}).get("free_loc"):
                continue
            low = c.lower()
            if any(k in low for k in skip_words):
                continue
            if side_req is not None:
                cs = _maya_side_of_name(c)
                if cs is not None and cs != side_req:
                    continue
            d = _dist3(rest_pos[c], tp)
            if d <= max_dist_m:
                scored.append((d, c))
        scored.sort()
        return [c for _, c in scored[:limit]]

    cmds.undoInfo(stateWithoutFlush=False)
    try:
        # 1. Verify / find live Hips control.
        hips_c = write_map.get("Hips", "")
        if hips_c:
            dh = _test_translate(hips_c)
            if dh.get("Hips", 0.0) < 0.01:
                hips_c = ""
        if not hips_c:
            best_h, best_s = "", 0.015
            for c in _near_cands("Hips", 0.45, 16):
                low = c.lower()
                if any(k in low for k in ("main", "master", "global", "placement", "world", "all")):
                    continue
                dh = _test_translate(c)
                if dh.get("Hips", 0.0) > best_s:
                    best_s, best_h = dh["Hips"], c
            if best_h:
                write_map["Hips"] = best_h

        # 1b. Verify / find live Head control (handles matrix/expression-driven Head controls).
        if "Head" in base_pos:
            head_rdag = node_paths[read_map["Head"]]

            def _head_rot_delta_deg(cname: str) -> float:
                dag = node_paths.get(cname)
                if not dag or not cmds.objExists(dag):
                    return 0.0
                free_r = _free_channel_axes(dag, ("rx", "ry", "rz"))
                if not any(free_r):
                    return 0.0
                r0 = _world_rot_col_matrix(head_rdag)
                orig = cmds.getAttr(f"{dag}.rotate")[0]
                best_deg = 0.0
                for axis_i, attr in enumerate(("rx", "ry", "rz")):
                    if not free_r[axis_i]:
                        continue
                    try:
                        cmds.setAttr(f"{dag}.{attr}", orig[axis_i] + 8.0)
                        r1 = _world_rot_col_matrix(head_rdag)
                        tr = sum(r0[r][c] * r1[r][c] for r in range(3) for c in range(3))
                        ang = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
                        if ang > best_deg:
                            best_deg = ang
                    except Exception:
                        pass
                    finally:
                        try:
                            cmds.setAttr(f"{dag}.{attr}", orig[axis_i])
                        except Exception:
                            pass
                return best_deg

            head_c = write_map.get("Head", "")
            head_ok = False
            if head_c and head_c in node_paths:
                if _head_rot_delta_deg(head_c) >= 3.0:
                    head_ok = True
            if not head_ok:
                best_hd, best_deg = "", 3.0
                tp_hd = base_pos["Head"]
                hd_cands = []
                for c in cands:
                    if c not in rest_pos:
                        continue
                    low = c.lower()
                    if any(k in low for k in skip_words + ("jaw", "eye", "brow", "lip", "tongue", "hair", "ear", "neck", "main", "master", "global")):
                        continue
                    d = _dist3(rest_pos[c], tp_hd)
                    if d <= 0.35:
                        hd_cands.append((0 if "head" in low else 1, d, c))
                hd_cands.sort()
                for _, _, c in hd_cands[:12]:
                    deg = _head_rot_delta_deg(c)
                    if deg > best_deg:
                        dt = _test_translate(c)
                        if dt.get("Hips", 0.0) < 0.01:
                            best_deg, best_hd = deg, c
                            if deg >= 7.0:
                                break
                if best_hd:
                    write_map["Head"] = best_hd

        # 2. Empirically verify IK vs FK mode per limb (hands & feet).
        limb_spec = {
            "left_arm": ("LeftShoulder", "LeftElbow", "LeftWrist", "left"),
            "right_arm": ("RightShoulder", "RightElbow", "RightWrist", "right"),
            "left_leg": ("LeftHip", "LeftKnee", "LeftAnkle", "left"),
            "right_leg": ("RightHip", "RightKnee", "RightAnkle", "right"),
        }
        for limb, (root_slot, mid_slot, end_slot, side_req) in limb_spec.items():
            if end_slot not in base_pos:
                continue
            tgt = ik_controls.get(limb, {}).get("target", "")
            ok_ik = False
            if tgt:
                dt = _test_translate(tgt)
                if dt.get(end_slot, 0.0) > 0.015 and dt.get(end_slot, 0.0) > 2.5 * dt.get("Hips", 0.0):
                    ok_ik = True
                    limb_modes[limb] = "IK"
            if not ok_ik:
                best_c, best_d = "", 0.015
                for c in _near_cands(end_slot, 0.25, 14, side_req=side_req):
                    if any(k in c.lower() for k in ("shldr", "shoulder", "fk")):
                        continue
                    dt = _test_translate(c)
                    if dt.get(end_slot, 0.0) > best_d and dt.get(end_slot, 0.0) > 2.5 * dt.get("Hips", 0.0):
                        best_d, best_c = dt[end_slot], c
                if best_c:
                    ik_controls[limb]["target"] = best_c
                    limb_modes[limb] = "IK"
                    ok_ik = True
            if not ok_ik:
                # Check if FK root/mid control moves the limb live -> explicitly mark FK mode.
                fk_moved = False
                for fk_slot in (root_slot, mid_slot):
                    fk_c = write_map.get(fk_slot, "")
                    if not fk_c:
                        continue
                    dr = _test_rotate(fk_c)
                    if dr.get(end_slot, 0.0) > 0.008 or dr.get(mid_slot, 0.0) > 0.005:
                        fk_moved = True
                        break
                if fk_moved:
                    limb_modes[limb] = "FK"
    finally:
        cmds.undoInfo(stateWithoutFlush=True)

    out = dict(profile)
    out["write_map"] = write_map
    out["limb_modes"] = limb_modes
    out["ik_controls"] = ik_controls
    return out


def _rotmat_col_to_mmatrix(r_col: List[List[float]]) -> om2.MMatrix:
    """Converts a 3x3 column-vector rotation matrix into Maya's row-vector 4x4 MMatrix (M = R^T)."""
    return om2.MMatrix([
        [r_col[0][0], r_col[1][0], r_col[2][0], 0.0],
        [r_col[0][1], r_col[1][1], r_col[2][1], 0.0],
        [r_col[0][2], r_col[1][2], r_col[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _mmatrix_to_rotmat_col(m: om2.MMatrix) -> List[List[float]]:
    """Extracts orthonormalized 3x3 column-vector rotation matrix from a Maya 4x4 MMatrix."""
    bx = [float(m.getElement(0, 0)), float(m.getElement(0, 1)), float(m.getElement(0, 2))]
    by = [float(m.getElement(1, 0)), float(m.getElement(1, 1)), float(m.getElement(1, 2))]

    def _norm3(v):
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return [v[0] / n, v[1] / n, v[2] / n] if n > 1e-8 else [0.0, 0.0, 0.0]

    bx = _norm3(bx)
    dxy = bx[0] * by[0] + bx[1] * by[1] + bx[2] * by[2]
    by = _norm3([by[0] - dxy * bx[0], by[1] - dxy * bx[1], by[2] - dxy * bx[2]])
    bz = [
        bx[1] * by[2] - bx[2] * by[1],
        bx[2] * by[0] - bx[0] * by[2],
        bx[0] * by[1] - bx[1] * by[0],
    ]
    return [
        [bx[0], by[0], bz[0]],
        [bx[1], by[1], bz[1]],
        [bx[2], by[2], bz[2]],
    ]


def _joint_orient_col_matrix(dag_path: str) -> Optional[List[List[float]]]:
    """Returns 3x3 column-vector jointOrient matrix for any joint/hikFKJoint with non-zero orient."""
    if not cmds.attributeQuery("jointOrient", node=dag_path, exists=True):
        return None
    try:
        jo = cmds.getAttr(f"{dag_path}.jointOrient")[0]
        if abs(jo[0]) < 1e-7 and abs(jo[1]) < 1e-7 and abs(jo[2]) < 1e-7:
            return None
        deg2rad = math.pi / 180.0
        eu = om2.MEulerRotation(jo[0] * deg2rad, jo[1] * deg2rad, jo[2] * deg2rad, om2.MEulerRotation.kXYZ)
        return _mmatrix_to_rotmat_col(eu.asMatrix())
    except Exception:
        return None


def _rotate_axis_col_matrix(dag_path: str) -> Optional[List[List[float]]]:
    """Returns 3x3 column-vector rotateAxis matrix for any transform/joint/hikFKJoint with non-zero rotateAxis."""
    if not cmds.attributeQuery("rotateAxis", node=dag_path, exists=True):
        return None
    try:
        ra = cmds.getAttr(f"{dag_path}.rotateAxis")[0]
        if abs(ra[0]) < 1e-7 and abs(ra[1]) < 1e-7 and abs(ra[2]) < 1e-7:
            return None
        deg2rad = math.pi / 180.0
        eu = om2.MEulerRotation(ra[0] * deg2rad, ra[1] * deg2rad, ra[2] * deg2rad, om2.MEulerRotation.kXYZ)
        return _mmatrix_to_rotmat_col(eu.asMatrix())
    except Exception:
        return None


def _parent_world_col_matrix(dag_path: str) -> List[List[float]]:
    """Returns parent's world 3x3 column-vector rotation matrix (including offsetParentMatrix if present)."""
    # parentMatrix[0] includes both DAG parent world matrix and offsetParentMatrix cleanly in Maya 2020+.
    try:
        flat = cmds.getAttr(f"{dag_path}.parentMatrix[0]")
        m = om2.MMatrix(flat)
        return _mmatrix_to_rotmat_col(m)
    except Exception:
        pars = cmds.listRelatives(dag_path, parent=True, fullPath=True) or []
        return _world_rot_col_matrix(pars[0]) if pars else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _apply_world_transform_maya(
    dag_path: str,
    world_pos_bvh_m: Optional[Sequence[float]],
    world_rot_bvh: Optional[List[List[float]]],
    m_to_ui: float,
    z_up: bool,
    prev_eulers: Dict[str, om2.MEulerRotation],
    free_cache: Dict[str, Tuple[List[bool], List[bool]]],
) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    """Applies world-space target rotation and/or position to a Maya joint or NURBS control.

    Handles non-zero ``jointOrient``, arbitrary parent offset groups, frozen transforms, non-zero
    ``rotatePivot``, and per-axis locked/constrained channels. Returns ``(local_t, local_r_deg)``.
    """
    if dag_path not in free_cache:
        free_cache[dag_path] = (
            _free_channel_axes(dag_path, ("tx", "ty", "tz")),
            _free_channel_axes(dag_path, ("rx", "ry", "rz")),
        )
    free_t, free_r = free_cache[dag_path]
    out_r: Optional[List[float]] = None
    out_t: Optional[List[float]] = None

    if world_rot_bvh is not None and any(free_r):
        r_world_maya = _bvh_rot_to_maya(world_rot_bvh, z_up)
        r_par = _parent_world_col_matrix(dag_path)
        r_loc = _mat3_transpose_mul(r_par, r_world_maya)
        r_jo = _joint_orient_col_matrix(dag_path)
        if r_jo is not None:
            r_loc = _mat3_transpose_mul(r_jo, r_loc)
        r_ra = _rotate_axis_col_matrix(dag_path)
        if r_ra is not None:
            r_loc = _mat3_mul(r_loc, _mat3_transpose(r_ra))

        rot_order = int(cmds.getAttr(f"{dag_path}.rotateOrder"))
        tm = om2.MTransformationMatrix(_rotmat_col_to_mmatrix(r_loc))
        euler = tm.rotation(asQuaternion=True).asEulerRotation()
        if euler.order != rot_order:
            euler.reorderIt(rot_order)
        if dag_path in prev_eulers:
            euler.setToClosestSolution(prev_eulers[dag_path])
        prev_eulers[dag_path] = om2.MEulerRotation(euler)

        rad_to_deg = 180.0 / math.pi
        deg_vals = [float(euler.x) * rad_to_deg, float(euler.y) * rad_to_deg, float(euler.z) * rad_to_deg]
        for idx, attr in enumerate(("rx", "ry", "rz")):
            if free_r[idx]:
                cmds.setAttr(f"{dag_path}.{attr}", deg_vals[idx])
        out_r = deg_vals

    if world_pos_bvh_m is not None and any(free_t):
        target_ws = _bvh_m_to_maya_pos(world_pos_bvh_m, m_to_ui, z_up)
        cur_ws = cmds.xform(dag_path, q=True, ws=True, rp=True)
        dws = [target_ws[0] - float(cur_ws[0]), target_ws[1] - float(cur_ws[1]), target_ws[2] - float(cur_ws[2])]
        # Convert world-space delta into parent local space via parentInverseMatrix[0].
        pinv = om2.MMatrix(cmds.getAttr(f"{dag_path}.parentInverseMatrix[0]"))
        dv_loc = om2.MVector(dws[0], dws[1], dws[2]) * pinv
        cur_t = cmds.getAttr(f"{dag_path}.translate")[0]
        new_t = [float(cur_t[0]) + float(dv_loc.x), float(cur_t[1]) + float(dv_loc.y), float(cur_t[2]) + float(dv_loc.z)]
        for idx, attr in enumerate(("tx", "ty", "tz")):
            if free_t[idx]:
                cmds.setAttr(f"{dag_path}.{attr}", new_t[idx])
        out_t = new_t

    return out_t, out_r


def fit_maya_curve_to_endpoints_xz(
    curve_node: str,
    start_xz_m: Sequence[float],
    end_xz_m: Sequence[float],
) -> bool:
    """Uniformly scales/rotates/translates a Maya NURBS curve's CVs in floor XZ so endpoints match ``start_xz_m -> end_xz_m``."""
    if not curve_node or not cmds.objExists(curve_node):
        return False
    shapes = cmds.listRelatives(curve_node, shapes=True, fullPath=True, type="nurbsCurve") or []
    shape = shapes[0] if shapes else (curve_node if cmds.nodeType(curve_node) == "nurbsCurve" else None)
    if shape is None:
        return False

    cvs = cmds.ls(f"{shape}.cv[*]", flatten=True) or []
    if len(cvs) < 2:
        return False
    unit_to_m = get_scene_unit_to_meters()
    m_to_ui = 1.0 / max(unit_to_m, 1e-8)
    z_up = _is_maya_z_up()

    cv_bvh = [_maya_pos_to_bvh_m(cmds.pointPosition(cv, world=True), unit_to_m, z_up) for cv in cvs]
    p0_x, p0_z = cv_bvh[0][0], cv_bvh[0][2]
    p1_x, p1_z = cv_bvh[-1][0], cv_bvh[-1][2]
    v_old_x, v_old_z = p1_x - p0_x, p1_z - p0_z
    v_new_x, v_new_z = float(end_xz_m[0]) - float(start_xz_m[0]), float(end_xz_m[1]) - float(start_xz_m[1])
    len_old = math.hypot(v_old_x, v_old_z)
    len_new = math.hypot(v_new_x, v_new_z)
    if len_old < 1e-4 or len_new < 1e-4:
        return False

    sc = len_new / len_old
    d_ang = math.atan2(v_new_z, v_new_x) - math.atan2(v_old_z, v_old_x)
    ca, sa = math.cos(d_ang) * sc, math.sin(d_ang) * sc

    for cv, bp in zip(cvs, cv_bvh):
        dx = bp[0] - p0_x
        dz = bp[2] - p0_z
        nx = float(start_xz_m[0]) + ca * dx - sa * dz
        nz = float(start_xz_m[1]) + sa * dx + ca * dz
        ui_p = _bvh_m_to_maya_pos([nx, bp[1], nz], m_to_ui, z_up)
        cmds.xform(cv, ws=True, translation=tuple(ui_p))
    return True


def shift_canonical_rig_xz(root_joint: str, dx_bvh_m: float, dz_bvh_m: float) -> None:
    """Translates a canonical pose skeleton's group (or root joint) on the floor plane by BVH XZ meters."""
    if not root_joint or not cmds.objExists(root_joint):
        return
    if abs(dx_bvh_m) < 1e-5 and abs(dz_bvh_m) < 1e-5:
        return
    long_root = cmds.ls(root_joint, long=True)[0]
    pars = cmds.listRelatives(long_root, parent=True, fullPath=True) or []
    mover = pars[0] if (pars and cmds.nodeType(pars[0]) == "transform") else long_root
    m_to_ui = 1.0 / max(get_scene_unit_to_meters(), 1e-8)
    d_ui = _bvh_m_to_maya_pos([dx_bvh_m, 0.0, dz_bvh_m], m_to_ui, _is_maya_z_up())
    cmds.xform(mover, relative=True, worldSpace=True, translation=(d_ui[0], d_ui[1], d_ui[2]))


def shift_target_rig_snapshot_xz(
    profile: dict,
    rig_desc: dict,
    snap: dict,
    dx_bvh_m: float,
    dz_bvh_m: float,
) -> dict:
    """Translates a Maya Target Rig pose snapshot in BVH XZ meters (updates deform_pos and control transforms)."""
    import copy

    if abs(dx_bvh_m) < 1e-5 and abs(dz_bvh_m) < 1e-5:
        return snap
    out = copy.deepcopy(snap)
    out["hips_xz_m"] = [float(out["hips_xz_m"][0]) + float(dx_bvh_m), float(out["hips_xz_m"][1]) + float(dz_bvh_m)]
    for pos in out.get("deform_pos", {}).values():
        pos[0] = float(pos[0]) + float(dx_bvh_m)
        pos[2] = float(pos[2]) + float(dz_bvh_m)

    node_paths = rig_desc.get("node_paths", {})
    movers: Set[str] = set()
    hips_c = profile.get("write_map", {}).get("Hips", "")
    if hips_c and hips_c in node_paths:
        movers.add(hips_c)
    for limb, ctl in profile.get("ik_controls", {}).items():
        if str(profile.get("limb_modes", {}).get(limb, "FK")).upper() == "IK":
            if ctl.get("target") and ctl["target"] in node_paths:
                movers.add(ctl["target"])
            if ctl.get("pole") and ctl["pole"] in node_paths:
                movers.add(ctl["pole"])

    m_to_ui = 1.0 / max(get_scene_unit_to_meters(), 1e-8)
    z_up = _is_maya_z_up()
    dws = _bvh_m_to_maya_pos([dx_bvh_m, 0.0, dz_bvh_m], m_to_ui, z_up)

    prior = capture_target_rig_snapshot(profile, rig_desc)
    cmds.undoInfo(stateWithoutFlush=False)
    try:
        restore_target_rig_snapshot(rig_desc, out)
        # Shift Hips first, then IK targets & poles so parented/space-switched controls stay exact.
        ordered = sorted(movers, key=lambda n: 0 if n == hips_c else 1)
        for cname in ordered:
            dag = node_paths.get(cname)
            if not dag or not cmds.objExists(dag) or cname not in out.get("ctrl_transforms", {}):
                continue
            free_t = _free_channel_axes(dag, ("tx", "ty", "tz"))
            if not any(free_t):
                continue
            pinv = om2.MMatrix(cmds.getAttr(f"{dag}.parentInverseMatrix[0]"))
            dv_loc = om2.MVector(dws[0], dws[1], dws[2]) * pinv
            cur_t = cmds.getAttr(f"{dag}.translate")[0]
            new_t = [float(cur_t[0]) + float(dv_loc.x), float(cur_t[1]) + float(dv_loc.y), float(cur_t[2]) + float(dv_loc.z)]
            for idx, attr in enumerate(("tx", "ty", "tz")):
                if free_t[idx]:
                    cmds.setAttr(f"{dag}.{attr}", new_t[idx])
            out["ctrl_transforms"][cname]["t"] = new_t
    finally:
        restore_target_rig_snapshot(rig_desc, prior)
        cmds.undoInfo(stateWithoutFlush=True)
    return out


def capture_target_pose_from_canonical(
    worker,
    python_exe: str,
    worker_dir: str,
    calib_id: str,
    profile: dict,
    rig_desc: dict,
    canon_root_joint: str,
    meta: dict,
    frame: int = 1,
) -> dict:
    """Retargets a canonical pose (Start, End, or In-Between) onto the Target Rig at its exact scene XZ and returns a snapshot."""
    pose = extract_rig_pose_bvh(canon_root_joint, meta)
    jnames = list(meta["joint_names"])
    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    local_rots = [[pose["local_rots"].get(jn, ident) for jn in jnames]]
    motion_single = {"root_pos_m": [pose["root_pos_m"]], "local_rots": local_rots}

    prior = capture_target_rig_snapshot(profile, rig_desc)
    cmds.undoInfo(stateWithoutFlush=False)
    try:
        retarget_and_bake_motion_to_maya_rig(
            worker=worker,
            python_exe=python_exe,
            worker_dir=worker_dir,
            calib_id=calib_id,
            motion_data=motion_single,
            rig_desc=rig_desc,
            start_frame=1,
            apply_target_foot_ik=False,
            scale_root_xz=False,
            anchor_start_xz_m=(float(pose["root_pos_m"][0]), float(pose["root_pos_m"][2])),
            pose_only=True,
        )
        snap = capture_target_rig_snapshot(profile, rig_desc)
        snap["frame"] = int(frame)
        return snap
    finally:
        restore_target_rig_snapshot(rig_desc, prior)
        cmds.undoInfo(stateWithoutFlush=True)


def capture_target_inbetween_from_canonical(
    worker,
    python_exe: str,
    worker_dir: str,
    calib_id: str,
    profile: dict,
    rig_desc: dict,
    canon_root_joint: str,
    meta: dict,
    frame: int = 1,
) -> dict:
    """Backward-compatible wrapper around capture_target_pose_from_canonical."""
    return capture_target_pose_from_canonical(
        worker=worker,
        python_exe=python_exe,
        worker_dir=worker_dir,
        calib_id=calib_id,
        profile=profile,
        rig_desc=rig_desc,
        canon_root_joint=canon_root_joint,
        meta=meta,
        frame=frame,
    )


def collect_mapped_control_names(profile: dict, rig_desc: dict) -> List[str]:
    """Collects all mapped write/IK/pole control node names present on the Target Rig."""
    node_paths = rig_desc.get("node_paths", {})
    names: Set[str] = set()
    for b in profile.get("write_map", {}).values():
        if b:
            names.add(b)
    for ctl in profile.get("ik_controls", {}).values():
        if ctl.get("target"):
            names.add(ctl["target"])
        if ctl.get("pole"):
            names.add(ctl["pole"])
    return sorted(n for n in names if n in node_paths)


def capture_target_rig_snapshot(
    profile: dict,
    rig_desc: dict,
    frame: Optional[int] = None,
) -> dict:
    """Captures evaluated deform world transforms + exact local control transforms from a Maya Target Rig."""
    orig_time = cmds.currentTime(q=True)
    target_f = int(round(frame)) if frame is not None else int(round(orig_time))
    node_paths = rig_desc.get("node_paths", {})
    try:
        if frame is not None and abs(float(frame) - float(orig_time)) > 1e-4:
            cmds.currentTime(target_f, edit=True, update=True)
        read_bones = sorted(set(b for b in profile.get("read_map", {}).values() if b))
        deform_pos, deform_rot = collect_maya_rig_transforms_bvh(node_paths, read_bones)

        hips_read = profile.get("read_map", {}).get("Hips", "")
        hips_p = deform_pos.get(hips_read, [0.0, 0.95, 0.0])
        hips_xz_m = [float(hips_p[0]), float(hips_p[2])]

        ctrl_transforms: Dict[str, dict] = {}
        for cname in collect_mapped_control_names(profile, rig_desc):
            dag = node_paths.get(cname, cname)
            if not dag or not cmds.objExists(dag):
                continue
            try:
                t_val = cmds.getAttr(f"{dag}.translate")[0]
                r_val = cmds.getAttr(f"{dag}.rotate")[0]
                ctrl_transforms[cname] = {
                    "t": [float(t_val[0]), float(t_val[1]), float(t_val[2])],
                    "r": [float(r_val[0]), float(r_val[1]), float(r_val[2])],
                }
            except Exception:
                continue

        return {
            "rig_name": str(rig_desc.get("_root_node") or ""),
            "frame": target_f,
            "hips_xz_m": hips_xz_m,
            "deform_pos": deform_pos,
            "deform_rot": deform_rot,
            "ctrl_transforms": ctrl_transforms,
        }
    finally:
        if frame is not None and abs(float(frame) - float(orig_time)) > 1e-4:
            cmds.currentTime(orig_time, edit=True, update=True)


def restore_target_rig_snapshot(rig_desc: dict, snap: dict) -> None:
    """Restores a captured control snapshot back onto the Maya Target Rig controls."""
    node_paths = rig_desc.get("node_paths", {})
    for cname, cdata in snap.get("ctrl_transforms", {}).items():
        dag = node_paths.get(cname, cname)
        if not dag or not cmds.objExists(dag):
            continue
        free_t = _free_channel_axes(dag, ("tx", "ty", "tz"))
        free_r = _free_channel_axes(dag, ("rx", "ry", "rz"))
        t_val = cdata.get("t")
        if t_val is not None:
            for idx, attr in enumerate(("tx", "ty", "tz")):
                if free_t[idx]:
                    try:
                        cmds.setAttr(f"{dag}.{attr}", float(t_val[idx]))
                    except Exception:
                        pass
        r_val = cdata.get("r")
        if r_val is not None:
            for idx, attr in enumerate(("rx", "ry", "rz")):
                if free_r[idx]:
                    try:
                        cmds.setAttr(f"{dag}.{attr}", float(r_val[idx]))
                    except Exception:
                        pass


def bake_retargeted_to_maya_rig(
    retarget_data: dict,
    node_paths: Dict[str, str],
    start_frame: int = 1,
    pose_only: bool = False,
    splice_existing: bool = False,
    boundary_ctrl_locks: Optional[Sequence[Tuple[int, dict]]] = None,
    boundary_ease_frames: int = 0,
) -> None:
    """Bakes worker ``retarget_data`` (Hips + FK rotations + IK targets + IK poles) onto any Maya rig.

    Evaluates top-down per frame so child world matrices automatically inherit parent rotations,
    optionally snaps locked boundary frames to exact captured control values with cosine easing,
    then writes continuous unwrapped Euler/translation keyframes.
    """
    target_root = retarget_data.get("target_root_m", [])
    num_frames = len(target_root)
    if num_frames == 0:
        return

    z_up = _is_maya_z_up()
    m_to_ui = 1.0 / get_scene_unit_to_meters()

    # Apply optional custom rig property overrides (e.g., IK/FK switches).
    for ov in retarget_data.get("rig_prop_overrides", []):
        dag = node_paths.get(ov.get("bone", ""), ov.get("bone", ""))
        prop = str(ov.get("prop", ""))
        if dag and prop and cmds.objExists(f"{dag}.{prop}"):
            try:
                cmds.setAttr(f"{dag}.{prop}", ov["value"])
            except Exception:
                pass

    is_control_rig = bool(retarget_data.get("split_deform_control", False))
    hips_ctrl = retarget_data.get("hips_ctrl")
    fk_list = list(retarget_data.get("fk_rotations", []))
    ik_targets = dict(retarget_data.get("ik_targets", {}))
    ik_poles = dict(retarget_data.get("ik_poles", {}))

    def _resolve(bname: str) -> Optional[str]:
        dag = node_paths.get(bname, bname)
        return dag if (dag and cmds.objExists(dag)) else None

    # Sort Hips + Pre-IK controls by TRUE Maya DAG depth (parent before child) so COG/parent
    # spine controls always evaluate before child pelvis/chest controls on any rig architecture.
    _TRANSLATABLE_CORE_SLOTS = {
        "Hips", "Chest", "Chest2", "Chest3", "Chest4", "Neck", "Head", "LeftCollar", "RightCollar",
    }
    pre_ik_items: List[Tuple[int, int, str, str, dict, bool]] = []
    if hips_ctrl is not None:
        hdag = _resolve(hips_ctrl["bone"])
        if hdag:
            pre_ik_items.append((hdag.count("|"), 0, "Hips", hdag, hips_ctrl, True))
    for item in fk_list:
        canon = str(item.get("canonical", ""))
        if "toe" in canon.lower():
            continue
        dag = _resolve(item["bone"])
        if not dag:
            continue
        use_pos = bool(is_control_rig and (canon in _TRANSLATABLE_CORE_SLOTS) and (item.get("pos_m") is not None))
        pre_ik_items.append((dag.count("|"), _CANONICAL_DEPTH.get(canon, 10), canon, dag, item, use_pos))
    pre_ik_items.sort(key=lambda x: (x[0], x[1]))
    fk_toes = [item for item in fk_list if "toe" in str(item.get("canonical", "")).lower()]

    # Collect every target node we will touch so we can clear keys cleanly if baking animation.
    touched_dags: List[str] = []
    seen_d: Set[str] = set()
    for bname in (
        ([hips_ctrl["bone"]] if hips_ctrl else [])
        + [it["bone"] for it in fk_list]
        + [it["bone"] for it in ik_targets.values()]
        + [it["bone"] for it in ik_poles.values()]
    ):
        dag = _resolve(bname)
        if dag and dag not in seen_d:
            seen_d.add(dag)
            touched_dags.append(dag)

    end_frame = start_frame + num_frames - 1
    if not pose_only and touched_dags:
        if splice_existing:
            cmds.cutKey(touched_dags, time=(start_frame, end_frame), clear=True)
        else:
            cmds.cutKey(touched_dags, clear=True)

    prev_eulers: Dict[str, om2.MEulerRotation] = {}
    free_cache: Dict[str, Tuple[List[bool], List[bool]]] = {}
    curves: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}

    def _record(dag: str, frame: float, t_vals: Optional[List[float]], r_vals: Optional[List[float]]) -> None:
        if pose_only:
            return
        free_t, free_r = free_cache[dag]
        if t_vals is not None:
            for idx, attr in enumerate(("translateX", "translateY", "translateZ")):
                if free_t[idx]:
                    curves.setdefault((dag, attr), []).append((frame, t_vals[idx]))
        if r_vals is not None:
            for idx, attr in enumerate(("rotateX", "rotateY", "rotateZ")):
                if free_r[idx]:
                    curves.setdefault((dag, attr), []).append((frame, r_vals[idx]))

    frames_to_run = [0] if pose_only else list(range(num_frames))
    cmds.refresh(suspend=True)
    try:
        for f in frames_to_run:
            frame_t = float(start_frame + f)
            # 1. Hips + Pre-IK controls in true Maya DAG parent-before-child order
            #    (applies world pos + rot to Hips and translating IK-spine/core controls, rot-only to FK controls).
            for _, _, _, dag, item, use_pos in pre_ik_items:
                pos_f = item["pos_m"][f] if use_pos else None
                t_v, r_v = _apply_world_transform_maya(
                    dag, pos_f, item["rot"][f],
                    m_to_ui, z_up, prev_eulers, free_cache,
                )
                _record(dag, frame_t, t_v if use_pos else None, r_v)

            # 3. IK targets (world pos + rot) and IK poles (world pos)
            for item in ik_targets.values():
                dag = _resolve(item["bone"])
                if not dag:
                    continue
                t_v, r_v = _apply_world_transform_maya(
                    dag, item["pos_m"][f], item["rot"][f],
                    m_to_ui, z_up, prev_eulers, free_cache,
                )
                _record(dag, frame_t, t_v, r_v)

            for item in ik_poles.values():
                dag = _resolve(item["bone"])
                if not dag:
                    continue
                t_v, _ = _apply_world_transform_maya(
                    dag, item["pos_m"][f], None,
                    m_to_ui, z_up, prev_eulers, free_cache,
                )
                _record(dag, frame_t, t_v, None)

            # 4. FK toes
            for item in fk_toes:
                dag = _resolve(item["bone"])
                if not dag:
                    continue
                _, r_v = _apply_world_transform_maya(
                    dag, None, item["rot"][f],
                    m_to_ui, z_up, prev_eulers, free_cache,
                )
                _record(dag, frame_t, None, r_v)

        # Snap hard-locked boundary frames to exact captured control values and ease residual smoothly.
        if not pose_only and boundary_ctrl_locks:
            locks_sorted = sorted(
                [(int(lf), ctrls) for lf, ctrls in boundary_ctrl_locks if 0 <= int(lf) < num_frames],
                key=lambda x: x[0],
            )
            lock_indices = [lf for lf, _ in locks_sorted]
            ease_n = max(0, int(boundary_ease_frames))
            for idx_pos, (lf, ctrls) in enumerate(locks_sorted):
                prev_l = lock_indices[idx_pos - 1] if idx_pos > 0 else -1
                next_l = lock_indices[idx_pos + 1] if idx_pos + 1 < len(lock_indices) else num_frames
                left_span = min(ease_n, (lf - prev_l - 1) // 2) if prev_l >= 0 else min(ease_n, lf)
                right_span = min(ease_n, (next_l - lf - 1) // 2) if next_l < num_frames else min(ease_n, num_frames - 1 - lf)
                for cname, cdata in ctrls.items():
                    dag = _resolve(cname)
                    if not dag:
                        continue
                    channel_targets = []
                    if cdata.get("t") is not None:
                        for i, attr in enumerate(("translateX", "translateY", "translateZ")):
                            channel_targets.append((attr, float(cdata["t"][i]), False))
                    if cdata.get("r") is not None:
                        for i, attr in enumerate(("rotateX", "rotateY", "rotateZ")):
                            channel_targets.append((attr, float(cdata["r"][i]), True))
                    for attr, tgt_val, is_rot in channel_targets:
                        samples = curves.get((dag, attr))
                        if not samples or len(samples) != num_frames:
                            continue
                        cur_val = samples[lf][1]
                        delta = tgt_val - cur_val
                        if is_rot:
                            delta = ((delta + 180.0) % 360.0) - 180.0
                        if abs(delta) < 1e-6:
                            continue
                        samples[lf] = (samples[lf][0], cur_val + delta)
                        for off in range(1, left_span + 1):
                            alpha = 0.5 * (1.0 + math.cos(math.pi * off / (left_span + 1)))
                            ft, fv = samples[lf - off]
                            samples[lf - off] = (ft, fv + alpha * delta)
                        for off in range(1, right_span + 1):
                            alpha = 0.5 * (1.0 + math.cos(math.pi * off / (right_span + 1)))
                            ft, fv = samples[lf + off]
                            samples[lf + off] = (ft, fv + alpha * delta)

        # Write all recorded keyframes cleanly to Maya animCurves.
        if not pose_only:
            for (dag, attr), samples in curves.items():
                for frame_t, val in samples:
                    cmds.setKeyframe(dag, attribute=attr, time=frame_t, value=val)
    finally:
        cmds.refresh(suspend=False)

    if not pose_only and not splice_existing:
        if start_frame == 1:
            cmds.playbackOptions(minTime=1, maxTime=end_frame)
        else:
            cmds.playbackOptions(
                minTime=min(start_frame, int(cmds.playbackOptions(q=True, minTime=True))),
                maxTime=max(end_frame, int(cmds.playbackOptions(q=True, maxTime=True))),
            )
        cmds.currentTime(start_frame, edit=True)


# ---------------------------------------------------------------------------
# High-Level Worker Bridge Wrappers (for Maya UI & Scripts)
# ---------------------------------------------------------------------------

def auto_map_maya_rig_via_worker(
    worker,
    python_exe: str,
    worker_dir: str,
    root_node: Optional[str] = None,
    run_probe: bool = True,
) -> Tuple[dict, dict]:
    """Builds Maya rig descriptor, runs worker ``auto_map_rig``, and optionally runs live micro-nudge probe.

    Returns ``(profile, rig_desc)``.
    """
    rig_desc = build_maya_rig_descriptor(root_node=root_node)
    clean_desc = {k: v for k, v in rig_desc.items() if k != "node_paths"}
    resp = worker.request(python_exe, worker_dir, {"cmd": "auto_map_rig", "rig_descriptor": clean_desc})
    profile = resp["profile"]
    if run_probe and profile.get("split_deform_control"):
        profile = probe_maya_control_rig_sensitivity(profile, rig_desc)
    return profile, rig_desc


def calibrate_maya_rig_via_worker(
    worker,
    python_exe: str,
    worker_dir: str,
    profile: dict,
    rig_desc: dict,
    meta: Optional[dict] = None,
    auto_tpose: bool = True,
    custom_rest_pos: Optional[Dict[str, List[float]]] = None,
    custom_rest_rot: Optional[Dict[str, List[List[float]]]] = None,
) -> dict:
    """Collects Maya rest transforms (or uses captured T-Pose) and calibrates the rig on the warm worker."""
    node_paths = rig_desc.get("node_paths", {})
    if custom_rest_pos is not None and custom_rest_rot is not None:
        rest_pos, rest_rot = custom_rest_pos, custom_rest_rot
        use_auto_tpose = False
    else:
        needed: Set[str] = set(profile.get("read_map", {}).values()) | set(profile.get("write_map", {}).values())
        for ctl in profile.get("ik_controls", {}).values():
            if ctl.get("target"):
                needed.add(ctl["target"])
            if ctl.get("pole"):
                needed.add(ctl["pole"])
        rest_pos, rest_rot = collect_maya_rig_transforms_bvh(node_paths, sorted(needed))
        use_auto_tpose = bool(auto_tpose)
    payload = {
        "cmd": "calibrate_rig",
        "profile": profile,
        "rest_world_pos_m": rest_pos,
        "rest_world_rot": rest_rot,
        "auto_tpose": use_auto_tpose,
    }
    if meta:
        payload["canon_joint_names"] = meta.get("joint_names")
        payload["canon_parents"] = meta.get("parents")
        payload["canon_offsets_m"] = meta.get("offsets_m")
    return worker.request(python_exe, worker_dir, payload)


def extract_target_rig_pose_canonical(
    worker,
    python_exe: str,
    worker_dir: str,
    calib_id: str,
    profile: dict,
    rig_desc: dict,
    meta: Optional[dict] = None,
    path_curve: Optional[dict] = None,
    handles: Optional[List[dict]] = None,
    posed_pos: Optional[Dict[str, List[float]]] = None,
    posed_rot: Optional[Dict[str, List[List[float]]]] = None,
) -> dict:
    """Converts a live or captured Maya target rig pose to a canonical 23-joint pose on the worker."""
    if posed_pos is None or posed_rot is None:
        node_paths = rig_desc.get("node_paths", {})
        read_bones = sorted(set(profile.get("read_map", {}).values()))
        posed_pos, posed_rot = collect_maya_rig_transforms_bvh(node_paths, read_bones)
    payload = {
        "cmd": "target_pose_to_canonical",
        "calib_id": calib_id,
        "posed_world_pos_m": posed_pos,
        "posed_world_rot": posed_rot,
    }
    if meta:
        payload["canon_offsets_m"] = meta.get("offsets_m")
    if path_curve is not None:
        payload["path_curve"] = path_curve
    if handles is not None:
        payload["handles"] = handles
    return worker.request(python_exe, worker_dir, payload)


def retarget_and_bake_motion_to_maya_rig(
    worker,
    python_exe: str,
    worker_dir: str,
    calib_id: str,
    motion_data: dict,
    rig_desc: dict,
    start_frame: int = 1,
    fps: float = 30.0,
    apply_target_foot_ik: bool = True,
    foot_ik_weights: Optional[Sequence[float]] = None,
    scale_root_xz: bool = True,
    anchor_start_xz_m: Optional[Tuple[float, float]] = None,
    locked_frames: Sequence[int] = (),
    target_handles: Optional[List[dict]] = None,
    pose_only: bool = False,
    splice_existing: bool = False,
    boundary_ctrl_locks: Optional[Sequence[Tuple[int, dict]]] = None,
    boundary_ease_frames: int = 0,
) -> dict:
    """Retargets canonical worker motion onto a calibrated Maya target rig and bakes it onto scene controls."""
    motion = motion_data.get("motion", motion_data)
    payload = {
        "cmd": "retarget_motion_to_target",
        "calib_id": calib_id,
        "canon_root_m": motion["root_pos_m"],
        "pred_contacts": motion.get("pred_contacts", motion_data.get("pred_contacts")),
        "fps": float(fps),
        "apply_target_foot_ik": bool(apply_target_foot_ik),
        "foot_ik_weights": list(foot_ik_weights) if foot_ik_weights is not None else None,
        "scale_root_xz": bool(scale_root_xz),
        "anchor_start_xz_m": list(anchor_start_xz_m) if anchor_start_xz_m is not None else None,
        "locked_frames": [int(x) for x in locked_frames],
        "target_handles": target_handles,
    }
    if motion.get("local_quats_wxyz") is not None:
        payload["canon_local_quats_wxyz"] = motion["local_quats_wxyz"]
    elif motion.get("local_rots") is not None:
        payload["canon_local_rots"] = motion["local_rots"]
    resp = worker.request(python_exe, worker_dir, payload)
    ret_data = resp["retarget_data"]
    bake_retargeted_to_maya_rig(
        retarget_data=ret_data,
        node_paths=rig_desc.get("node_paths", {}),
        start_frame=start_frame,
        pose_only=pose_only,
        splice_existing=splice_existing,
        boundary_ctrl_locks=boundary_ctrl_locks,
        boundary_ease_frames=boundary_ease_frames,
    )
    return ret_data
