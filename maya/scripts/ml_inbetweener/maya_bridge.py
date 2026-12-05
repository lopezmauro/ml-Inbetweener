"""Pure-Maya scene bridge for ML Motion Inbetweener (Y-up native, zero external packages).

Handles:
  - Scene linear-unit conversion (cm/m/mm/in/ft <-> BVH meters)
  - Spawning clean 23-joint 100STYLE pose skeletons directly from ``model_meta.json``
  - Extracting world-space root + exact local 3x3 rotation matrices from posed skeletons
  - Sampling Maya NURBS curves (floor paths) and animated/static Locators (3D effector handles)
  - Baking generated motion (root XYZ + per-joint WXYZ quaternions) with shortest-path Euler unwrapping
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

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

    # Estimate natural standing pelvis height from downward leg offsets so the skeleton stands on Y=0.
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
            tx = (offset_m[0] + ox) * m_to_ui
            ty = (offset_m[1] + root_y_m + oy) * m_to_ui
            tz = (offset_m[2] + oz) * m_to_ui
        else:
            cmds.select(created_dags[p_idx], replace=True)
            tx, ty, tz = ox * m_to_ui, oy * m_to_ui, oz * m_to_ui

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
    lookup = _build_joint_lookup(root_joint)

    root_dag = lookup.get(joint_names[0], cmds.ls(root_joint, long=True)[0])
    pos_ui = cmds.xform(root_dag, q=True, ws=True, translation=True)
    root_pos_m = [float(pos_ui[0]) * unit_to_m, float(pos_ui[1]) * unit_to_m, float(pos_ui[2]) * unit_to_m]

    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    world_rots: List[List[List[float]]] = []
    for j_idx, jname in enumerate(joint_names):
        dag = lookup.get(jname)
        if dag is not None:
            world_rots.append(_world_rot_col_matrix(dag))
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


def sample_maya_curve_bvh(curve_node: str, num_samples: int = 96) -> Optional[dict]:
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
    pts_xz: List[List[float]] = []
    for i in range(num_samples):
        dist = total_len * (float(i) / float(max(num_samples - 1, 1)))
        param = fn_curve.findParamFromLength(dist)
        pt = fn_curve.getPointAtParam(param, om2.MSpace.kWorld)
        pts_xz.append([float(pt.x) * unit_to_m, float(pt.z) * unit_to_m])

    return {
        "points_xz_m": pts_xz,
        "radii": [1.0] * len(pts_xz),
        "tilts_rad": [0.0] * len(pts_xz),
    }


def evaluate_path_markers_progress(
    markers: Sequence[dict],
    clip_start: int,
    clip_end: int,
) -> Optional[List[float]]:
    """Evaluates monotone PCHIP / linear path progress [0..1] over [clip_start, clip_end] from timing markers."""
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
        return None
    active.sort(key=lambda item: (item[0], item[1]))

    xs = [float(c0)]
    ys = [0.0]
    seg_lin = []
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


def sample_maya_handles_payload(handles: Sequence[dict], clip_start: int) -> List[dict]:
    """Samples static or animated Maya Locator targets into the worker's ``handles`` JSON schema."""
    unit_to_m = get_scene_unit_to_meters()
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
                    p_ui = cmds.xform(target, q=True, ws=True, translation=True)
                    positions.append([float(p_ui[0]) * unit_to_m, float(p_ui[1]) * unit_to_m, float(p_ui[2]) * unit_to_m])
                world_pos_val = positions
            else:
                p_ui = cmds.xform(target, q=True, ws=True, translation=True)
                world_pos_val = [float(p_ui[0]) * unit_to_m, float(p_ui[1]) * unit_to_m, float(p_ui[2]) * unit_to_m]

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


def spawn_handle_locator(name: str, near_joint: Optional[str] = None) -> str:
    """Creates a visible Maya Locator for a 3D effector handle."""
    loc = cmds.spaceLocator(name=name)[0]
    m_to_ui = 1.0 / get_scene_unit_to_meters()
    cmds.setAttr(f"{loc}.localScale", 0.12 * m_to_ui, 0.12 * m_to_ui, 0.12 * m_to_ui, type="double3")
    if near_joint and cmds.objExists(near_joint):
        p = cmds.xform(near_joint, q=True, ws=True, translation=True)
        cmds.xform(loc, ws=True, translation=p)
    else:
        cmds.xform(loc, ws=True, translation=(0.0, 1.2 * m_to_ui, 0.5 * m_to_ui))
    cmds.select(loc, replace=True)
    return loc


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
) -> None:
    """Bakes worker motion payload (root_pos_m + local_quats_wxyz) directly onto Maya joint animCurves.

    Uses ``MEulerRotation.setToClosestSolution`` per joint across consecutive frames so Maya's
    Graph Editor curves stay completely continuous without +/-360 degree gimbal flips.
    """
    joint_names: List[str] = list(motion_data["joint_names"])
    root_pos_m = motion_data["root_pos_m"]
    local_quats_wxyz = motion_data["local_quats_wxyz"]
    num_frames = len(root_pos_m)
    if num_frames == 0:
        return

    m_to_ui = 1.0 / get_scene_unit_to_meters()
    lookup = _build_joint_lookup(root_joint)
    root_dag = lookup.get(joint_names[0], cmds.ls(root_joint, long=True)[0])

    # Clear existing keys in the target frame range across the skeleton.
    all_dags = [lookup[j] for j in joint_names if j in lookup]
    end_frame = start_frame + num_frames - 1
    cmds.cutKey(all_dags, time=(start_frame, end_frame), clear=True)

    # Pre-convert per-joint quaternion sequences into unwrapped Euler degrees.
    prev_eulers: Dict[int, om2.MEulerRotation] = {}
    rad_to_deg = 180.0 / math.pi

    cmds.refresh(suspend=True)
    try:
        # Bake root translation XYZ.
        for f_idx, pos_m in enumerate(root_pos_m):
            frame = float(start_frame + f_idx)
            cmds.setKeyframe(root_dag, attribute="translateX", time=frame, value=float(pos_m[0]) * m_to_ui)
            cmds.setKeyframe(root_dag, attribute="translateY", time=frame, value=float(pos_m[1]) * m_to_ui)
            cmds.setKeyframe(root_dag, attribute="translateZ", time=frame, value=float(pos_m[2]) * m_to_ui)

        # Bake local rotations for every joint.
        for j_idx, jname in enumerate(joint_names):
            dag = lookup.get(jname)
            if dag is None:
                continue
            rot_order = int(cmds.getAttr(f"{dag}.rotateOrder"))
            for f_idx in range(num_frames):
                w, x, y, z = local_quats_wxyz[f_idx][j_idx]
                quat = om2.MQuaternion(float(x), float(y), float(z), float(w))
                euler = quat.asEulerRotation()
                if euler.order != rot_order:
                    euler.reorderIt(rot_order)
                if j_idx in prev_eulers:
                    euler.setToClosestSolution(prev_eulers[j_idx])
                prev_eulers[j_idx] = om2.MEulerRotation(euler)

                frame = float(start_frame + f_idx)
                cmds.setKeyframe(dag, attribute="rotateX", time=frame, value=float(euler.x) * rad_to_deg)
                cmds.setKeyframe(dag, attribute="rotateY", time=frame, value=float(euler.y) * rad_to_deg)
                cmds.setKeyframe(dag, attribute="rotateZ", time=frame, value=float(euler.z) * rad_to_deg)
    finally:
        cmds.refresh(suspend=False)

    cmds.playbackOptions(minTime=min(start_frame, int(cmds.playbackOptions(q=True, minTime=True))),
                         maxTime=max(end_frame, int(cmds.playbackOptions(q=True, maxTime=True))))
    cmds.currentTime(start_frame, edit=True)
