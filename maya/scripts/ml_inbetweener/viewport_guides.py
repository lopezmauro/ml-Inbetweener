"""Pure-Maya 3D viewport gizmos using native Maya nodes (zero custom Maya plugins).

Builds Blender-inspired visual guides entirely from Maya's built-in ``nurbsCurve``
shapes, ``annotationShape`` labels, RGB draw overrides, and lightweight DG constraints:
  - Floor Path Curve direction chevrons, Timing Marker pins + labels, and a live
    Playhead Ghost that tracks timeline scrubbing in <1 ms.
  - 3D Effector Handle wireframe sphere curves (on the handle locator itself) plus
    live weight-pulsing halo rings and labels under ``ML_Inbetweener_Guides_GRP``.
  - In-Between Pose ground halos + frame labels that follow each pose rig on the floor.

All guide builds and playhead updates run with ``undoInfo(stateWithoutFlush=False)``
so UI interactions and timeline scrubbing never pollute Maya's Undo stack.
"""

from contextlib import contextmanager
import math
from typing import Dict, List, Optional, Sequence, Tuple

from maya import cmds
from maya.api import OpenMaya as om2

from ml_inbetweener import maya_bridge

GUIDES_GROUP = "ML_Inbetweener_Guides_GRP"
_HANDLE_WIRE_TAG = "mlInbetweenerHandleWire"

# RGB palette matching blender/blender_inbetweener_ui.py
COL_CYAN = (0.30, 0.88, 1.00)
COL_SOFT_CYAN = (0.35, 0.72, 1.00)
COL_PATH = (0.22, 0.72, 1.00)
COL_GOLD = (1.00, 0.80, 0.16)
COL_ORANGE = (1.00, 0.56, 0.18)
COL_GREEN = (0.28, 1.00, 0.58)
COL_IDLE = (0.45, 0.55, 0.65)


@contextmanager
def _no_undo():
    """Suspends Maya's undo queue without flushing existing undo history."""
    prev = True
    try:
        prev = bool(cmds.undoInfo(q=True, stateWithoutFlush=True))
        cmds.undoInfo(stateWithoutFlush=False)
    except Exception:
        prev = True
    try:
        yield
    finally:
        try:
            cmds.undoInfo(stateWithoutFlush=prev)
        except Exception:
            pass


@contextmanager
def _preserve_selection():
    """Restores the user's Maya viewport selection and component-mode hilite after building guide nodes."""
    saved_sel = cmds.ls(selection=True, long=True) or []
    try:
        saved_hl = cmds.ls(hilite=True, long=True) or []
    except Exception:
        saved_hl = []
    try:
        yield
    finally:
        try:
            alive_sel = [n for n in saved_sel if cmds.objExists(n)]
            alive_hl = [n for n in saved_hl if cmds.objExists(n)]
            if alive_hl:
                cmds.select(clear=True)
                cmds.hilite(alive_hl, replace=True)
                if alive_sel:
                    cmds.select(alive_sel, replace=True)
            elif alive_sel:
                cmds.select(alive_sel, replace=True)
            else:
                cmds.select(clear=True)
        except Exception:
            pass


def _apply_rgb(node: str, rgb: Tuple[float, float, float], line_width: Optional[float] = None) -> None:
    """Applies vibrant Viewport 2.0 RGB override color (and optional curve line width)."""
    cmds.setAttr(f"{node}.overrideEnabled", 1)
    cmds.setAttr(f"{node}.overrideDisplayType", 0)
    cmds.setAttr(f"{node}.overrideRGBColors", 1)
    cmds.setAttr(f"{node}.overrideColorRGB", float(rgb[0]), float(rgb[1]), float(rgb[2]), type="double3")
    if line_width is not None:
        try:
            cmds.setAttr(f"{node}.lineWidth", float(line_width))
        except Exception:
            pass


def _lock_trs(xf: str) -> None:
    for attr in ("tx", "ty", "tz", "rx", "ry", "rz", "sx", "sy", "sz"):
        try:
            cmds.setAttr(f"{xf}.{attr}", lock=True, keyable=False, channelBox=False)
        except Exception:
            pass


def _lerp_weight_color(w: float) -> Tuple[float, float, float]:
    """Maps handle envelope weight [0..1] from cool cyan -> gold -> emerald green."""
    t = max(0.0, min(1.0, float(w)))
    if t < 0.5:
        u = t * 2.0
        return (
            COL_CYAN[0] + (COL_GOLD[0] - COL_CYAN[0]) * u,
            COL_CYAN[1] + (COL_GOLD[1] - COL_CYAN[1]) * u,
            COL_CYAN[2] + (COL_GOLD[2] - COL_CYAN[2]) * u,
        )
    u = (t - 0.5) * 2.0
    return (
        COL_GOLD[0] + (COL_GREEN[0] - COL_GOLD[0]) * u,
        COL_GOLD[1] + (COL_GREEN[1] - COL_GOLD[1]) * u,
        COL_GOLD[2] + (COL_GREEN[2] - COL_GOLD[2]) * u,
    )


def _circle_points(radius: float, plane: str, segments: int = 28) -> List[Tuple[float, float, float]]:
    pts: List[Tuple[float, float, float]] = []
    for i in range(segments + 1):
        ang = (2.0 * math.pi * i) / float(segments)
        ca, sa = math.cos(ang) * radius, math.sin(ang) * radius
        if plane == "XY":
            pts.append((ca, sa, 0.0))
        elif plane == "XZ":
            pts.append((ca, 0.0, sa))
        else:  # YZ
            pts.append((0.0, ca, sa))
    return pts


def _add_curve_shape(
    parent_xf: str,
    points: Sequence[Tuple[float, float, float]],
    rgb: Tuple[float, float, float],
    line_width: float = 2.0,
    shape_name: Optional[str] = None,
    as_reference: bool = True,
) -> str:
    """Creates a degree-1 nurbsCurve shape directly under ``parent_xf``.

    When ``as_reference=True``, leaves ``overrideEnabled=0`` so the curve inherits
    ``overrideDisplayType=2`` (Reference / 100% click-through) from ``ML_Inbetweener_Guides_GRP``,
    never blocking CV selection on ``Motion_Path`` or rig controls underneath.
    """
    tmp = cmds.curve(degree=1, point=list(points))
    shapes = cmds.listRelatives(tmp, shapes=True, fullPath=True) or []
    shape = shapes[0]
    parented = cmds.parent(shape, parent_xf, shape=True, relative=True)[0]
    cmds.delete(tmp)
    if shape_name:
        parented = cmds.rename(parented, shape_name)
    full_shape = cmds.ls(parented, long=True)[0]
    if as_reference:
        try:
            cmds.setAttr(f"{full_shape}.lineWidth", float(line_width))
        except Exception:
            pass
    else:
        _apply_rgb(full_shape, rgb, line_width=line_width)
    return full_shape


def _add_annotation(
    parent_xf: str,
    text: str,
    local_offset: Tuple[float, float, float],
    rgb: Tuple[float, float, float],
    name: str,
) -> str:
    """Creates a clean arrow-less Maya ``annotationShape`` label under ``parent_xf``.

    Connects ``lbl_xf.worldMatrix[0] -> ann.dagObjectMatrix[0]`` so Viewport 2.0 always
    renders the text reliably at the transform's world position with vibrant RGB color.
    """
    lbl_xf = cmds.createNode("transform", name=f"{name}_LBL", parent=parent_xf)
    cmds.setAttr(f"{lbl_xf}.translate", float(local_offset[0]), float(local_offset[1]), float(local_offset[2]), type="double3")
    _lock_trs(lbl_xf)
    ann = cmds.createNode("annotationShape", name=f"{name}_ANNShape", parent=lbl_xf)
    cmds.setAttr(f"{ann}.text", str(text), type="string")
    cmds.setAttr(f"{ann}.displayArrow", False)
    try:
        cmds.connectAttr(f"{lbl_xf}.worldMatrix[0]", f"{ann}.dagObjectMatrix[0]", force=True)
    except Exception:
        pass
    full_ann = cmds.ls(ann, long=True)[0]
    _apply_rgb(full_ann, rgb)
    return full_ann


def _up_vec(height: float, z_up: bool) -> Tuple[float, float, float]:
    return (0.0, 0.0, height) if z_up else (0.0, height, 0.0)


def _floor_plane(z_up: bool) -> str:
    return "XY" if z_up else "XZ"


def decorate_handle_locator(
    loc_node: str,
    radius_m: float = 0.11,
    rgb: Tuple[float, float, float] = COL_CYAN,
) -> None:
    """Adds 3 orthogonal wireframe sphere rings directly under a Maya handle locator."""
    if not loc_node or not cmds.objExists(loc_node):
        return
    if cmds.attributeQuery(_HANDLE_WIRE_TAG, node=loc_node, exists=True):
        return
    m_to_ui = 1.0 / maya_bridge.get_scene_unit_to_meters()
    rad = float(radius_m) * m_to_ui
    with _no_undo(), _preserve_selection():
        # Color the base locator crosshair to match.
        for shp in cmds.listRelatives(loc_node, shapes=True, fullPath=True, type="locator") or []:
            _apply_rgb(shp, rgb)
        for plane in ("XY", "XZ", "YZ"):
            _add_curve_shape(loc_node, _circle_points(rad, plane, 24), rgb, line_width=2.0, as_reference=False)
        try:
            cmds.addAttr(loc_node, longName=_HANDLE_WIRE_TAG, attributeType="bool", defaultValue=True)
        except Exception:
            pass


def style_path_curve(curve_node: str, rgb: Tuple[float, float, float] = COL_PATH) -> None:
    """Gives a spawned ``Motion_Path`` NURBS curve a crisp viewport color while keeping it editable."""
    if not curve_node or not cmds.objExists(curve_node):
        return
    with _no_undo():
        shapes = cmds.listRelatives(curve_node, shapes=True, fullPath=True, type="nurbsCurve") or []
        if not shapes and cmds.nodeType(curve_node) == "nurbsCurve":
            shapes = [curve_node]
        for shp in shapes:
            _apply_rgb(shp, rgb, line_width=2.5)


def _sample_curve_world_ui(curve_node: str, num_samples: int = 128) -> Optional[Tuple[List[Tuple[float, float, float]], List[float], float]]:
    """Samples world-space UI coordinates and cumulative arc length along a Maya NURBS curve."""
    if not curve_node or not cmds.objExists(curve_node):
        return None
    shapes = cmds.listRelatives(curve_node, shapes=True, fullPath=True, type="nurbsCurve") or []
    shape = shapes[0] if shapes else (curve_node if cmds.nodeType(curve_node) == "nurbsCurve" else None)
    if shape is None:
        return None
    sel = om2.MSelectionList()
    sel.add(shape)
    fn = om2.MFnNurbsCurve(sel.getDagPath(0))
    total_ui = float(fn.length())
    if total_ui < 1e-5:
        return None
    n = max(16, int(num_samples))
    pts: List[Tuple[float, float, float]] = []
    cum: List[float] = [0.0]
    for i in range(n):
        frac = i / float(n - 1)
        param = fn.findParamFromLength(frac * total_ui)
        p = fn.getPointAtParam(param, om2.MSpace.kWorld)
        pt = (float(p.x), float(p.y), float(p.z))
        if pts:
            prev = pts[-1]
            cum.append(cum[-1] + math.sqrt((pt[0] - prev[0]) ** 2 + (pt[1] - prev[1]) ** 2 + (pt[2] - prev[2]) ** 2))
        pts.append(pt)
    return pts, cum, cum[-1]


def _interp_polyline(pts: Sequence[Tuple[float, float, float]], cum: Sequence[float], total_s: float, u: float) -> Tuple[float, float, float]:
    sq = max(0.0, min(1.0, float(u))) * total_s
    lo, hi = 0, len(cum) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cum[mid] <= sq:
            lo = mid
        else:
            hi = mid
    span = max(cum[hi] - cum[lo], 1e-8)
    t = max(0.0, min(1.0, (sq - cum[lo]) / span))
    a, b = pts[lo], pts[hi]
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _eval_handle_weight_at_frame(h: dict, cur_f: int) -> Tuple[bool, float]:
    """Returns ``(is_in_range, envelope_weight)`` matching ``maya_bridge.sample_handles_bvh``."""
    f0 = int(h.get("frame_start", 1))
    f1 = max(f0, int(h.get("frame_end", f0)))
    if not (f0 <= cur_f <= f1):
        return False, 0.0
    span = f1 - f0 + 1
    idx = cur_f - f0
    peak = max(0.0, min(1.0, float(h.get("weight", 1.0))))
    ease_in = max(0, int(h.get("ease_in", 4)))
    ease_out = max(0, int(h.get("ease_out", 4)))
    ease_mode = str(h.get("ease_mode", "SMOOTH")).upper()
    w_in = maya_bridge._evaluate_handle_ease((idx + 1) / float(ease_in + 1), ease_mode) if (ease_in > 0 and idx < ease_in) else 1.0
    rem = span - 1 - idx
    w_out = maya_bridge._evaluate_handle_ease((rem + 1) / float(ease_out + 1), ease_mode) if (ease_out > 0 and rem < ease_out) else 1.0
    return True, peak * min(w_in, w_out)


class ViewportGuidesManager:
    """Manages native-Maya viewport guide curves & annotations under ``ML_Inbetweener_Guides_GRP``."""

    def __init__(self) -> None:
        self._path_cache: Optional[dict] = None
        self._handle_pulses: List[dict] = []

    def clear(self) -> None:
        """Deletes ``ML_Inbetweener_Guides_GRP`` cleanly without modifying Maya's Undo stack."""
        self._path_cache = None
        self._handle_pulses = []
        with _no_undo():
            if cmds.objExists(GUIDES_GROUP):
                try:
                    cmds.delete(GUIDES_GROUP)
                except Exception:
                    pass

    def deselect_guides_if_selected(self) -> None:
        """Prevents accidental viewport clicks on guide curves while keeping vibrant RGB colors."""
        prefix = f"|{GUIDES_GROUP}|"
        sel = cmds.ls(selection=True, long=True) or []
        if not any(s.startswith(prefix) for s in sel):
            return
        keep = [s for s in sel if not s.startswith(prefix)]
        with _no_undo():
            try:
                if keep:
                    cmds.select(keep, replace=True)
                else:
                    cmds.select(clear=True)
            except Exception:
                pass

    def rebuild(self, state: dict) -> None:
        """Rebuilds core viewport guides (Path pins/chevrons/playhead, Handle halos, In-Between halos)."""
        self._path_cache = None
        self._handle_pulses = []

        if not state.get("enabled", True):
            self.clear()
            return

        has_path = bool(state.get("path_curve") and cmds.objExists(state["path_curve"]))
        handles = [h for h in state.get("handles", []) if h.get("target") and cmds.objExists(h["target"])]
        inbetweens = (
            []
            if state.get("is_target_mode")
            else [item for item in state.get("inbetweens", []) if item.get("rig") and cmds.objExists(item["rig"])]
        )

        if not (has_path or handles or inbetweens):
            self.clear()
            return

        z_up = maya_bridge._is_maya_z_up()
        m_to_ui = 1.0 / maya_bridge.get_scene_unit_to_meters()
        floor_pl = _floor_plane(z_up)

        with _no_undo(), _preserve_selection():
            if cmds.objExists(GUIDES_GROUP):
                cmds.delete(GUIDES_GROUP)
            grp = cmds.group(empty=True, name=GUIDES_GROUP)
            grp_long = cmds.ls(grp, long=True)[0]
            # Reference display type makes all child guide curves 100% click-through so Motion_Path CVs
            # and rig controls underneath remain effortlessly selectable.
            cmds.setAttr(f"{grp_long}.overrideEnabled", 1)
            cmds.setAttr(f"{grp_long}.overrideDisplayType", 2)
            _lock_trs(grp_long)

            if has_path:
                self._build_path_guides(
                    grp_long,
                    curve_node=state["path_curve"],
                    markers=state.get("path_markers", []),
                    active_marker_idx=int(state.get("active_path_marker_idx", -1)),
                    clip_range=state.get("path_clip_range", (1, 90)),
                    z_up=z_up,
                    m_to_ui=m_to_ui,
                    floor_pl=floor_pl,
                )

            if handles:
                self._build_handle_guides(
                    grp_long,
                    handles=handles,
                    active_handle_idx=int(state.get("active_handle_idx", -1)),
                    effector_labels=state.get("effector_labels", {}),
                    z_up=z_up,
                    m_to_ui=m_to_ui,
                )

            if inbetweens:
                self._build_inbetween_guides(
                    grp_long,
                    inbetweens=inbetweens,
                    active_inb_idx=int(state.get("active_inbetween_idx", -1)),
                    z_up=z_up,
                    m_to_ui=m_to_ui,
                    floor_pl=floor_pl,
                )

        try:
            cur_f = int(round(float(cmds.currentTime(q=True))))
        except Exception:
            cur_f = 1
        self.update_playhead(cur_f)

    def _build_path_guides(
        self,
        grp: str,
        curve_node: str,
        markers: Sequence[dict],
        active_marker_idx: int,
        clip_range: Tuple[int, int],
        z_up: bool,
        m_to_ui: float,
        floor_pl: str,
    ) -> None:
        sampled = _sample_curve_world_ui(curve_node, num_samples=128)
        if sampled is None:
            return
        pts, cum, total_ui = sampled
        total_m = total_ui / max(m_to_ui, 1e-6)
        path_grp = cmds.group(empty=True, name="Path_Guides", parent=grp)
        _lock_trs(path_grp)

        # 1. Direction chevrons along the curve on the floor plane.
        num_arrows = max(4, min(18, int(round(total_m / 0.55)) + 1))
        shaft = 0.22 * m_to_ui
        head = 0.09 * m_to_ui
        lift = 0.03 * m_to_ui
        spread = math.radians(145.0)
        chev_xf = cmds.group(empty=True, name="Path_Chevrons", parent=path_grp)
        _lock_trs(chev_xf)
        last_ang = 0.0
        for i in range(num_arrows):
            u = i / float(max(num_arrows - 1, 1))
            p0 = _interp_polyline(pts, cum, total_ui, max(0.0, u - 0.015))
            p1 = _interp_polyline(pts, cum, total_ui, min(1.0, u + 0.015))
            pc = _interp_polyline(pts, cum, total_ui, u)
            if z_up:
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                if math.hypot(dx, dy) > 1e-5:
                    last_ang = math.atan2(dy, dx)
                bx, by, bz = pc[0], pc[1], pc[2] + lift
                tip = (bx + math.cos(last_ang) * shaft, by + math.sin(last_ang) * shaft, bz)
                wl = (tip[0] + math.cos(last_ang + spread) * head, tip[1] + math.sin(last_ang + spread) * head, bz)
                wr = (tip[0] + math.cos(last_ang - spread) * head, tip[1] + math.sin(last_ang - spread) * head, bz)
            else:
                dx, dz = p1[0] - p0[0], p1[2] - p0[2]
                if math.hypot(dx, dz) > 1e-5:
                    last_ang = math.atan2(dz, dx)
                bx, by, bz = pc[0], pc[1] + lift, pc[2]
                tip = (bx + math.cos(last_ang) * shaft, by, bz + math.sin(last_ang) * shaft)
                wl = (tip[0] + math.cos(last_ang + spread) * head, by, tip[2] + math.sin(last_ang + spread) * head)
                wr = (tip[0] + math.cos(last_ang - spread) * head, by, tip[2] + math.sin(last_ang - spread) * head)
            _add_curve_shape(chev_xf, [(bx, by, bz), tip, wl, tip, wr], COL_PATH, line_width=1.8)

        # 2. Timing Marker pins + annotations.
        for idx, m in enumerate(markers):
            if not m.get("enabled", True):
                continue
            is_sel = idx == active_marker_idx
            u_m = max(0.0, min(1.0, float(m.get("progress", 0.5))))
            hold_n = max(0, int(m.get("hold_frames", 0)))
            frame_m = int(m.get("frame", 1))
            pos = _interp_polyline(pts, cum, total_ui, u_m)
            base = (pos[0], pos[1], pos[2] + lift) if z_up else (pos[0], pos[1] + lift, pos[2])
            pin_h = (0.44 if is_sel else 0.34) * m_to_ui

            if is_sel:
                col = COL_GOLD
            elif hold_n > 0:
                col = COL_ORANGE
            else:
                col = COL_CYAN

            pin_xf = cmds.createNode("transform", name=f"PathMarker_{idx + 1}", parent=path_grp)
            cmds.setAttr(f"{pin_xf}.translate", base[0], base[1], base[2], type="double3")
            if is_sel:
                _add_curve_shape(pin_xf, _circle_points(0.18 * m_to_ui, floor_pl, 24), col, line_width=2.6)
                _add_curve_shape(pin_xf, _circle_points(0.24 * m_to_ui, floor_pl, 24), col, line_width=2.6)
            else:
                rad = (0.18 if hold_n > 0 else 0.15) * m_to_ui
                _add_curve_shape(pin_xf, _circle_points(rad, floor_pl, 20), col, line_width=2.0)
            _add_curve_shape(pin_xf, [(0.0, 0.0, 0.0), _up_vec(pin_h, z_up)], col, line_width=2.4 if is_sel else 2.0)

            pct = int(round(u_m * 100.0))
            lbl = f"F{frame_m}-{frame_m + hold_n} HOLD ({pct}%)" if hold_n > 0 else f"F{frame_m} ({pct}%)"
            _add_annotation(pin_xf, lbl, _up_vec(pin_h + 0.06 * m_to_ui, z_up), col, name=f"PathMarker_{idx + 1}")
            _lock_trs(pin_xf)

        # 3. Live Playhead Ghost ring + crosshair + annotation.
        ghost_xf = cmds.createNode("transform", name="ML_Guide_PlayheadGhost", parent=path_grp)
        ghost_long = cmds.ls(ghost_xf, long=True)[0]
        r_ring = 0.22 * m_to_ui
        r_cross = 0.14 * m_to_ui
        h_post = 0.56 * m_to_ui
        _add_curve_shape(ghost_long, _circle_points(r_ring, floor_pl, 28), COL_GREEN, line_width=2.5)
        if z_up:
            _add_curve_shape(ghost_long, [(-r_cross, 0.0, 0.0), (r_cross, 0.0, 0.0)], COL_GREEN, line_width=2.0)
            _add_curve_shape(ghost_long, [(0.0, -r_cross, 0.0), (0.0, r_cross, 0.0)], COL_GREEN, line_width=2.0)
        else:
            _add_curve_shape(ghost_long, [(-r_cross, 0.0, 0.0), (r_cross, 0.0, 0.0)], COL_GREEN, line_width=2.0)
            _add_curve_shape(ghost_long, [(0.0, 0.0, -r_cross), (0.0, 0.0, r_cross)], COL_GREEN, line_width=2.0)
        _add_curve_shape(ghost_long, [(0.0, 0.0, 0.0), _up_vec(h_post, z_up)], COL_GREEN, line_width=2.5)
        ghost_ann = _add_annotation(ghost_long, "F1", _up_vec(h_post + 0.06 * m_to_ui, z_up), COL_GREEN, name="PlayheadGhost")

        c0, c1 = int(clip_range[0]), max(int(clip_range[0]) + 1, int(clip_range[1]))
        active_markers = [m for m in markers if m.get("enabled", True)]
        prog = maya_bridge.evaluate_path_markers_progress(active_markers, c0, c1) if active_markers else None
        self._path_cache = {
            "ghost_xf": ghost_long,
            "ghost_ann": ghost_ann,
            "pts": pts,
            "cum": cum,
            "total_ui": total_ui,
            "c0": c0,
            "c1": c1,
            "prog": prog,
            "z_up": z_up,
            "lift": 0.035 * m_to_ui,
        }

    def _build_handle_guides(
        self,
        grp: str,
        handles: Sequence[dict],
        active_handle_idx: int,
        effector_labels: Dict[str, str],
        z_up: bool,
        m_to_ui: float,
    ) -> None:
        hdl_grp = cmds.group(empty=True, name="Handle_Guides", parent=grp)
        _lock_trs(hdl_grp)

        for idx, h in enumerate(handles):
            target = h["target"]
            is_sel = idx == active_handle_idx
            eff_key = str(h.get("effector", ""))
            eff_lbl = effector_labels.get(eff_key, eff_key.replace("_", " ").title())
            f0 = int(h.get("frame_start", 1))
            f1 = max(f0, int(h.get("frame_end", f0)))
            col = COL_GOLD if is_sel else COL_CYAN

            # Ensure handle locator has wireframe sphere decoration.
            decorate_handle_locator(target, rgb=COL_CYAN)

            g_xf = cmds.createNode("transform", name=f"ML_Guide_Handle_{idx + 1}", parent=hdl_grp)
            g_long = cmds.ls(g_xf, long=True)[0]
            cmds.pointConstraint(target, g_long, maintainOffset=False)

            lbl_txt = f"{eff_lbl} [F{f0}-F{f1}]" if f1 > f0 else f"{eff_lbl} [F{f0}]"
            _add_annotation(g_long, lbl_txt, _up_vec(0.24 * m_to_ui, z_up), col, name=f"Handle_{idx + 1}")

            # Pulsing halo sphere child (scaled live during timeline scrub; Reference/click-through).
            p_xf = cmds.createNode("transform", name=f"ML_Guide_HandlePulse_{idx + 1}", parent=g_long)
            p_long = cmds.ls(p_xf, long=True)[0]
            base_r = 0.14 * m_to_ui
            for plane in ("XY", "XZ", "YZ"):
                _add_curve_shape(p_long, _circle_points(base_r, plane, 24), col, line_width=2.4 if is_sel else 1.8)
            target_shapes = cmds.listRelatives(target, shapes=True, fullPath=True) or []
            self._handle_pulses.append({
                "xf": p_long,
                "target_shapes": target_shapes,
                "handle": dict(h),
                "is_sel": is_sel,
            })

    def _build_inbetween_guides(
        self,
        grp: str,
        inbetweens: Sequence[dict],
        active_inb_idx: int,
        z_up: bool,
        m_to_ui: float,
        floor_pl: str,
    ) -> None:
        inb_grp = cmds.group(empty=True, name="Inbetween_Guides", parent=grp)
        _lock_trs(inb_grp)

        for idx, item in enumerate(inbetweens):
            rig = item["rig"]
            is_sel = idx == active_inb_idx
            col = COL_GOLD if is_sel else COL_SOFT_CYAN
            frame_n = int(item.get("frame", 1))
            p = cmds.xform(rig, q=True, ws=True, rp=True)

            # Floor projection height (slight lift above origin floor).
            lift = 0.018 * m_to_ui
            xf = cmds.createNode("transform", name=f"ML_Guide_Inbtw_{idx + 1}", parent=inb_grp)
            xf_long = cmds.ls(xf, long=True)[0]
            if z_up:
                cmds.setAttr(f"{xf_long}.translate", float(p[0]), float(p[1]), lift, type="double3")
                cmds.pointConstraint(rig, xf_long, skip="z", maintainOffset=False)
                pelvis_h = max(0.25 * m_to_ui, float(p[2]) - lift)
            else:
                cmds.setAttr(f"{xf_long}.translate", float(p[0]), lift, float(p[2]), type="double3")
                cmds.pointConstraint(rig, xf_long, skip="y", maintainOffset=False)
                pelvis_h = max(0.25 * m_to_ui, float(p[1]) - lift)

            if is_sel:
                _add_curve_shape(xf_long, _circle_points(0.34 * m_to_ui, floor_pl, 28), col, line_width=2.8)
                _add_curve_shape(xf_long, _circle_points(0.41 * m_to_ui, floor_pl, 28), col, line_width=2.8)
                _add_curve_shape(xf_long, [(0.0, 0.0, 0.0), _up_vec(pelvis_h, z_up)], col, line_width=1.8)
            else:
                _add_curve_shape(xf_long, _circle_points(0.28 * m_to_ui, floor_pl, 24), col, line_width=1.8)

            _add_annotation(
                xf_long,
                f"Inbtw #{idx + 1} [F{frame_n}]",
                _up_vec(0.18 * m_to_ui, z_up),
                col,
                name=f"Inbtw_{idx + 1}",
            )

    def update_playhead(self, cur_frame: int) -> None:
        """Fast (<1 ms) per-frame update for Playhead Ghost and 3D Handle weight pulses."""
        if self._path_cache is None and not self._handle_pulses:
            return
        with _no_undo():
            # 1. Move Playhead Ghost on floor path curve.
            pc = self._path_cache
            if pc is not None and cmds.objExists(pc["ghost_xf"]):
                c0, c1 = pc["c0"], pc["c1"]
                in_span = c0 <= cur_frame <= c1
                cmds.setAttr(f"{pc['ghost_xf']}.visibility", bool(in_span))
                if in_span:
                    prog = pc["prog"]
                    if prog and (cur_frame - c0) < len(prog):
                        u_now = float(prog[cur_frame - c0])
                    else:
                        u_now = float(cur_frame - c0) / float(max(c1 - c0, 1))
                    pos = _interp_polyline(pc["pts"], pc["cum"], pc["total_ui"], u_now)
                    if pc["z_up"]:
                        cmds.setAttr(f"{pc['ghost_xf']}.translate", pos[0], pos[1], pos[2] + pc["lift"], type="double3")
                    else:
                        cmds.setAttr(f"{pc['ghost_xf']}.translate", pos[0], pos[1] + pc["lift"], pos[2], type="double3")
                    if cmds.objExists(pc["ghost_ann"]):
                        cmds.setAttr(f"{pc['ghost_ann']}.text", f"F{cur_frame}", type="string")

            # 2. Scale Reference pulse ring & tint clickable Handle locator shapes by envelope weight.
            for item in self._handle_pulses:
                xf = item["xf"]
                if not cmds.objExists(xf):
                    continue
                in_rng, w_now = _eval_handle_weight_at_frame(item["handle"], cur_frame)
                if in_rng and w_now > 1e-4:
                    cmds.setAttr(f"{xf}.visibility", True)
                    sc = 0.85 + 0.75 * w_now
                    cmds.setAttr(f"{xf}.scale", sc, sc, sc, type="double3")
                    col = _lerp_weight_color(w_now)
                elif item["is_sel"]:
                    cmds.setAttr(f"{xf}.visibility", True)
                    cmds.setAttr(f"{xf}.scale", 1.05, 1.05, 1.05, type="double3")
                    col = COL_GOLD
                else:
                    cmds.setAttr(f"{xf}.visibility", False)
                    col = COL_CYAN
                for shp in item.get("target_shapes", ()):
                    if cmds.objExists(shp):
                        _apply_rgb(shp, col)
