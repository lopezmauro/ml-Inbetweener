"""Interactive 4-Track Dockable Timing Strip Widget for ML Motion Inbetweener in Maya (PySide2/PySide6).

Feature-for-feature Qt port of ``blender/timing_strip_hud.py``:
  1. Poses  (Blue diamonds)  : Start, In-Betweens (with live m/s segment speed pills), End
  2. Guides (Teal trapezoids): 3D Effector Handle spans, Ease-In/Out ramps, & vertical Weight drag (▲▼)
  3. Path   (Gold triangles) : Floor Path Timing Markers + Hold bars
  4. Feel   (Amber diamonds) : Motion Feel keyframes (+Key, expandable 12D intensity curves with 2D drag)
  + Hollow Green Regen Range outline with draggable left/right resize arrows (◀ ▶),
    Range & Auto Gen checkboxes, middle-click delete with confirmation, and live Maya Playhead.
"""

import math
from typing import Dict, List, Optional, Tuple

from ml_inbetweener.qt_compat import QtCore, QtGui, QtWidgets

try:
    import maya.cmds as cmds
except Exception:  # pragma: no cover - standalone Qt testing outside Maya
    cmds = None

try:
    from maya.app.general.mayaMixin import MayaQWidgetDockableMixin
    _HAS_MAYA_MIXIN = True
except Exception:  # pragma: no cover - standalone Qt testing outside Maya
    class MayaQWidgetDockableMixin(object):  # type: ignore[no-redef]
        pass
    _HAS_MAYA_MIXIN = False


_FEEL_AXIS_KEYS: Tuple[str, ...] = (
    "body_energy",
    "arm_energy",
    "bounce",
    "stiffness",
    "sway",
    "crouch",
    "step_size",
    "torso_lean",
    "foot_lift",
    "stance_width",
    "asymmetry",
    "arm_spread",
)

_FEEL_AXIS_LABELS: Dict[str, str] = {
    "body_energy": "Body",
    "arm_energy": "Arms",
    "bounce": "Bounce",
    "stiffness": "Stiff",
    "sway": "Sway",
    "crouch": "Crouch",
    "step_size": "Step",
    "torso_lean": "Lean",
    "foot_lift": "Lift",
    "stance_width": "Stance",
    "asymmetry": "Asym",
    "arm_spread": "Spread",
}

_MAYA_FPS_MAP: Dict[str, float] = {
    "game": 15.0,
    "film": 24.0,
    "pal": 25.0,
    "ntsc": 30.0,
    "show": 48.0,
    "palf": 50.0,
    "ntscf": 60.0,
}


def _qt_pos(event) -> Tuple[float, float]:
    """PySide6 (position()) / PySide2 (localPos()) compatible mouse position."""
    if hasattr(event, "position"):
        p = event.position()
        return float(p.x()), float(p.y())
    p = event.localPos()
    return float(p.x()), float(p.y())


def _maya_fps() -> float:
    if cmds is None:
        return 30.0
    try:
        unit = str(cmds.currentUnit(q=True, time=True) or "ntsc")
        if unit in _MAYA_FPS_MAP:
            return _MAYA_FPS_MAP[unit]
        if unit.endswith("fps"):
            return max(1.0, float(unit[:-3]))
    except Exception:
        pass
    return 30.0


def _maya_current_frame() -> int:
    if cmds is None:
        return 1
    try:
        return int(round(float(cmds.currentTime(q=True))))
    except Exception:
        return 1


def _maya_set_frame(frame: int) -> None:
    if cmds is None:
        return
    try:
        cmds.currentTime(int(frame), edit=True)
    except Exception:
        pass


def _maya_rig_world_xz_m(rig_name: str) -> Optional[Tuple[float, float]]:
    """Returns approximate world ground (x, z) in meters for a Maya rig root joint (Maya Y-up cm -> m)."""
    if cmds is None or not rig_name:
        return None
    try:
        if not cmds.objExists(rig_name):
            return None
        pos = cmds.xform(rig_name, q=True, ws=True, t=True)
        if not pos or len(pos) < 3:
            return None
        # Convert Maya linear unit to meters (default cm = 0.01)
        lin = str(cmds.currentUnit(q=True, linear=True) or "cm")
        scale = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}.get(lin, 0.01)
        return (float(pos[0]) * scale, float(pos[2]) * scale)
    except Exception:
        return None


def _collect_feel_axis_keyframes(node: Optional[str]) -> Dict[str, List[Tuple[int, float]]]:
    """Returns {axis_key: [(frame, value), ...]} for all 12 Motion Feel axes on ML_Inbetweener_Feel_CTRL."""
    result: Dict[str, List[Tuple[int, float]]] = {k: [] for k in _FEEL_AXIS_KEYS}
    if cmds is None or not node or not cmds.objExists(node):
        return result
    for axis in _FEEL_AXIS_KEYS:
        plug = f"{node}.{axis}"
        if not cmds.attributeQuery(axis, node=node, exists=True):
            continue
        try:
            times = cmds.keyframe(plug, q=True, timeChange=True) or []
            vals = cmds.keyframe(plug, q=True, valueChange=True) or []
            pts = sorted((int(round(float(t))), float(v)) for t, v in zip(times, vals))
            result[axis] = pts
        except Exception:
            pass
    return result


def _collect_feel_summary_frames(axis_kfs: Dict[str, List[Tuple[int, float]]]) -> List[int]:
    frames = set()
    for pts in axis_kfs.values():
        for f, _ in pts:
            frames.add(f)
    return sorted(frames)


def _eval_feel_curve(node: Optional[str], axis: str, frame: float) -> float:
    if cmds is None or not node or not cmds.objExists(node):
        return 0.0
    try:
        return float(cmds.getAttr(f"{node}.{axis}", time=float(frame)))
    except Exception:
        return 0.0


def _move_feel_keyframes_all(node: Optional[str], old_frame: int, new_frame: int) -> bool:
    """Shifts all Motion Feel keyframes at old_frame to new_frame on ML_Inbetweener_Feel_CTRL."""
    if cmds is None or not node or not cmds.objExists(node) or old_frame == new_frame:
        return False
    moved = False
    for axis in _FEEL_AXIS_KEYS:
        for attr in (axis, f"use_{axis}"):
            if not cmds.attributeQuery(attr, node=node, exists=True):
                continue
            plug = f"{node}.{attr}"
            try:
                cnt = cmds.keyframe(plug, q=True, time=(old_frame, old_frame), keyframeCount=True) or 0
                if cnt > 0:
                    cmds.keyframe(plug, edit=True, time=(old_frame, old_frame), timeChange=float(new_frame))
                    moved = True
            except Exception:
                pass
    return moved


def _edit_single_feel_keyframe(
    node: Optional[str], axis: str, old_frame: int, new_frame: int, new_val: Optional[float] = None
) -> bool:
    """Edits a single Motion Feel axis keyframe in time (X) and optionally intensity (Y)."""
    if cmds is None or not node or not cmds.objExists(node):
        return False
    if not cmds.attributeQuery(axis, node=node, exists=True):
        return False
    plug = f"{node}.{axis}"
    edited = False
    try:
        cnt = cmds.keyframe(plug, q=True, time=(old_frame, old_frame), keyframeCount=True) or 0
        if cnt <= 0:
            return False
        cur_t = old_frame
        if new_frame != old_frame:
            cmds.keyframe(plug, edit=True, time=(old_frame, old_frame), timeChange=float(new_frame))
            cur_t = new_frame
            edited = True
        if new_val is not None:
            clamped_v = max(-2.5, min(2.5, float(new_val)))
            cmds.keyframe(plug, edit=True, time=(cur_t, cur_t), valueChange=clamped_v)
            edited = True
    except Exception:
        pass
    return edited


def _delete_feel_keyframes_all(node: Optional[str], frame: int) -> bool:
    if cmds is None or not node or not cmds.objExists(node):
        return False
    removed = False
    for axis in _FEEL_AXIS_KEYS:
        for attr in (axis, f"use_{axis}"):
            if not cmds.attributeQuery(attr, node=node, exists=True):
                continue
            try:
                cnt = cmds.keyframe(f"{node}.{attr}", q=True, time=(frame, frame), keyframeCount=True) or 0
                if cnt > 0:
                    cmds.cutKey(node, attribute=attr, time=(frame, frame), clear=True)
                    removed = True
            except Exception:
                pass
    return removed


def _delete_single_feel_keyframe(node: Optional[str], axis: str, frame: int) -> bool:
    if cmds is None or not node or not cmds.objExists(node):
        return False
    if not cmds.attributeQuery(axis, node=node, exists=True):
        return False
    try:
        cnt = cmds.keyframe(f"{node}.{axis}", q=True, time=(frame, frame), keyframeCount=True) or 0
        if cnt > 0:
            cmds.cutKey(node, attribute=axis, time=(frame, frame), clear=True)
            return True
    except Exception:
        pass
    return False


def _collect_foot_ik_keyframes(node: Optional[str]) -> List[Tuple[int, float]]:
    if cmds is None or not node or not cmds.objExists(node):
        return []
    if not cmds.attributeQuery("foot_ik_weight", node=node, exists=True):
        return []
    try:
        times = cmds.keyframe(f"{node}.foot_ik_weight", q=True, timeChange=True) or []
        vals = cmds.keyframe(f"{node}.foot_ik_weight", q=True, valueChange=True) or []
        pts = [(int(round(float(t))), max(0.0, min(1.0, float(v)))) for t, v in zip(times, vals)]
        pts.sort(key=lambda pair: pair[0])
        return pts
    except Exception:
        return []


def _eval_foot_ik_curve(node: Optional[str], frame: float) -> float:
    if cmds is None or not node or not cmds.objExists(node):
        return 1.0
    if not cmds.attributeQuery("foot_ik_weight", node=node, exists=True):
        return 1.0
    try:
        return max(0.0, min(1.0, float(cmds.getAttr(f"{node}.foot_ik_weight", time=float(frame)))))
    except Exception:
        return 1.0


def _edit_foot_ik_keyframe(
    node: Optional[str], old_frame: int, new_frame: int, new_val: Optional[float] = None
) -> bool:
    if cmds is None or not node or not cmds.objExists(node):
        return False
    if not cmds.attributeQuery("foot_ik_weight", node=node, exists=True):
        return False
    plug = f"{node}.foot_ik_weight"
    edited = False
    try:
        cnt = cmds.keyframe(plug, q=True, time=(old_frame, old_frame), keyframeCount=True) or 0
        if cnt <= 0:
            return False
        cur_t = old_frame
        if new_frame != old_frame:
            cmds.keyframe(plug, edit=True, time=(old_frame, old_frame), timeChange=float(new_frame))
            cur_t = new_frame
            edited = True
        if new_val is not None:
            clamped_v = max(0.0, min(1.0, float(new_val)))
            cmds.keyframe(plug, edit=True, time=(cur_t, cur_t), valueChange=clamped_v)
            edited = True
    except Exception:
        pass
    return edited


def _delete_foot_ik_keyframe(node: Optional[str], frame: int) -> bool:
    return _delete_single_feel_keyframe(node, "foot_ik_weight", frame)


class TimingStripCanvas(QtWidgets.QWidget):
    """QPainter-rendered 4-track interactive Timing Strip canvas (with expandable 12D Feel)."""

    closeRequested = QtCore.Signal()

    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self._win = main_window
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.ClickFocus)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

        self._hover: Optional[dict] = None
        self._drag: Optional[dict] = None
        self._hitboxes: List[dict] = []
        self._buttons: List[dict] = []
        self._auto_generate: bool = False  # off by default
        self._feel_expanded: bool = False

        self._update_height()

    def _compute_layout(self) -> dict:
        w = max(320.0, float(self.width()))
        header_h = 30.0
        ruler_h = 22.0
        track_h = 30.0
        sub_h = 24.0 if self._feel_expanded else 0.0
        num_sub = len(_FEEL_AXIS_KEYS) if self._feel_expanded else 0
        footer_pad = 6.0

        y_header = 0.0
        y_ruler = y_header + header_h
        y_poses = y_ruler + ruler_h
        y_guides = y_poses + track_h
        y_path = y_guides + track_h
        y_foot_ik = y_path + track_h
        y_feel = y_foot_ik + track_h
        y_sub_top = y_feel + track_h
        y_tracks_bottom = y_sub_top + num_sub * sub_h
        total_h = y_tracks_bottom + footer_pad

        label_w = 112.0
        track_x0 = label_w + 10.0
        track_x1 = max(track_x0 + 60.0, w - 16.0)

        return {
            "w": w, "h": total_h,
            "header_h": header_h, "ruler_h": ruler_h, "track_h": track_h,
            "sub_h": sub_h, "feel_expanded": self._feel_expanded,
            "label_w": label_w, "track_x0": track_x0, "track_x1": track_x1,
            "y_header": y_header, "y_ruler": y_ruler,
            "y_poses": y_poses, "y_guides": y_guides,
            "y_path": y_path, "y_foot_ik": y_foot_ik, "y_feel": y_feel,
            "y_sub_top": y_sub_top, "y_tracks_bottom": y_tracks_bottom,
        }

    def _update_height(self) -> None:
        lay = self._compute_layout()
        h = int(round(lay["h"]))
        self.setMinimumHeight(h)
        self.setMaximumHeight(h)
        self.updateGeometry()

    def _clip_range(self) -> Tuple[int, int]:
        win = self._win
        f_start = int(win.spin_clip_start.value())
        if win.chk_auto_dur.isChecked():
            try:
                _, f_end = win._estimate_path_clip_range()
            except Exception:
                f_end = int(win.spin_clip_end.value())
        else:
            f_end = int(win.spin_clip_end.value())
        return f_start, max(f_start + 1, int(f_end))

    def _frame_to_x(self, frame: float, f_start: int, f_end: int, lay: dict) -> float:
        span = max(1, f_end - f_start)
        t = max(0.0, min(1.0, (float(frame) - float(f_start)) / float(span)))
        return lay["track_x0"] + t * (lay["track_x1"] - lay["track_x0"])

    def _x_to_frame(self, x: float, f_start: int, f_end: int, lay: dict, clamp: bool = True) -> int:
        span_px = max(1.0, lay["track_x1"] - lay["track_x0"])
        raw = f_start + ((x - lay["track_x0"]) / span_px) * (f_end - f_start)
        val = int(round(raw))
        return max(f_start, min(f_end, val)) if clamp else val

    @staticmethod
    def _feel_val_to_y(val: float, sy_top: float, sub_h: float) -> float:
        """Maps Feel intensity [-2.5, +2.5] -> Qt pixel Y (top = +2.5, bottom = -2.5)."""
        pad = 4.0
        uh = max(4.0, sub_h - 2.0 * pad)
        t = (max(-2.5, min(2.5, float(val))) + 2.5) / 5.0
        return sy_top + pad + (1.0 - t) * uh

    @staticmethod
    def _y_to_feel_val(y: float, sy_top: float, sub_h: float) -> float:
        pad = 4.0
        uh = max(4.0, sub_h - 2.0 * pad)
        t = 1.0 - max(0.0, min(1.0, (y - (sy_top + pad)) / uh))
        return round(-2.5 + t * 5.0, 2)

    @staticmethod
    def _ik_val_to_y(val: float, y_top: float, track_h: float) -> float:
        """Maps Foot IK weight [0.0, 1.0] -> Qt pixel Y (top = 1.0, bottom = 0.0)."""
        pad = 4.5
        uh = max(4.0, track_h - 2.0 * pad)
        t = max(0.0, min(1.0, float(val)))
        return y_top + pad + (1.0 - t) * uh

    @staticmethod
    def _y_to_ik_val(y: float, y_top: float, track_h: float) -> float:
        pad = 4.5
        uh = max(4.0, track_h - 2.0 * pad)
        return round(1.0 - max(0.0, min(1.0, (y - (y_top + pad)) / uh)), 2)

    def _is_axis_enabled(self, axis_key: str) -> bool:
        win = self._win
        if axis_key == "step_size":
            return win.cmb_step_mode.currentData() == "size"
        row = win._axis_rows.get(axis_key)
        if row is not None:
            return bool(row.get_state().get("enabled", False))
        return False

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)

        win = self._win
        lay = self._compute_layout()
        hitboxes: List[dict] = []
        buttons: List[dict] = []

        f_start, f_end = self._clip_range()
        fps = _maya_fps()
        cur_f = _maya_current_frame()
        hover = self._hover
        drag = self._drag

        # 1. Outer background + header background
        p.fillRect(QtCore.QRectF(0, 0, lay["w"], lay["h"]), QtGui.QColor(28, 30, 36))
        p.fillRect(QtCore.QRectF(0, lay["y_header"], lay["w"], lay["header_h"]), QtGui.QColor(36, 39, 46))
        p.setPen(QtGui.QPen(QtGui.QColor(72, 78, 94), 1.0))
        p.drawRect(QtCore.QRectF(0.5, 0.5, lay["w"] - 1.0, lay["h"] - 1.0))

        # Alternating track lane backgrounds & labels
        track_defs = [
            ("Poses",  lay["y_poses"],  QtGui.QColor(76, 163, 255)),
            ("Guides",  lay["y_guides"],  QtGui.QColor(46, 212, 191)),
            ("Path",    lay["y_path"],    QtGui.QColor(245, 176, 64)),
            ("Foot IK", lay["y_foot_ik"], QtGui.QColor(194, 112, 250)),
            ("Feel",    lay["y_feel"],    QtGui.QColor(245, 158, 12)),
        ]
        font_lbl = QtGui.QFont(self.font())
        font_lbl.setPointSize(9)
        font_lbl.setBold(True)
        font_sm = QtGui.QFont(self.font())
        font_sm.setPointSize(8)

        for idx, (t_name, ty, t_col) in enumerate(track_defs):
            bg = QtGui.QColor(34, 36, 43) if idx % 2 == 0 else QtGui.QColor(26, 28, 33)
            p.fillRect(QtCore.QRectF(1, ty, lay["w"] - 2, lay["track_h"]), bg)
            p.setPen(QtGui.QPen(QtGui.QColor(52, 56, 66), 1.0))
            p.drawLine(QtCore.QPointF(1, ty), QtCore.QPointF(lay["w"] - 1, ty))
            p.fillRect(QtCore.QRectF(6, ty + 5, 3, lay["track_h"] - 10), t_col)
            p.setFont(font_lbl)
            p.setPen(QtGui.QColor(214, 222, 235))
            p.drawText(QtCore.QRectF(14, ty, 66, lay["track_h"]), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, t_name)

        # Expanded 12D Feel sub-track backgrounds (drawn before grid & Regen Range)
        if self._feel_expanded:
            sub_h = lay["sub_h"]
            for a_idx in range(len(_FEEL_AXIS_KEYS)):
                sy = lay["y_sub_top"] + a_idx * sub_h
                s_bg = QtGui.QColor(28, 30, 36) if a_idx % 2 == 0 else QtGui.QColor(23, 25, 30)
                p.fillRect(QtCore.QRectF(1, sy, lay["w"] - 2, sub_h), s_bg)
                p.setPen(QtGui.QPen(QtGui.QColor(46, 50, 60), 1.0))
                p.drawLine(QtCore.QPointF(1, sy), QtCore.QPointF(lay["w"] - 1, sy))

        # Divider between label column and timeline area
        p.setPen(QtGui.QPen(QtGui.QColor(62, 67, 79), 1.0))
        p.drawLine(
            QtCore.QPointF(lay["track_x0"] - 4.0, lay["y_ruler"]),
            QtCore.QPointF(lay["track_x0"] - 4.0, lay["y_tracks_bottom"]),
        )

        # 2. Ruler ticks & vertical grid lines
        span = max(1, f_end - f_start)
        step_f = 5 if span <= 40 else (10 if span <= 100 else (15 if span <= 180 else 30))
        tick_frames = [f_start] + [f for f in range(((f_start // step_f) + 1) * step_f, f_end, step_f)] + [f_end]
        p.setFont(font_sm)
        for tf in tick_frames:
            tx = self._frame_to_x(tf, f_start, f_end, lay)
            p.setPen(QtGui.QPen(QtGui.QColor(56, 61, 74, 95), 1.0))
            p.drawLine(QtCore.QPointF(tx, lay["y_poses"]), QtCore.QPointF(tx, lay["y_tracks_bottom"]))
            p.setPen(QtGui.QPen(QtGui.QColor(130, 140, 160), 1.0))
            p.drawLine(QtCore.QPointF(tx, lay["y_poses"] - 5.0), QtCore.QPointF(tx, lay["y_poses"]))
            p.setPen(QtGui.QColor(174, 184, 204))
            p.drawText(QtCore.QRectF(tx - 16, lay["y_ruler"], 32, lay["ruler_h"] - 4), QtCore.Qt.AlignCenter, str(tf))

        hitboxes.append({
            "kind": "ruler",
            "x0": lay["track_x0"] - 4.0, "x1": lay["track_x1"] + 4.0,
            "y0": lay["y_ruler"], "y1": lay["y_poses"],
            "label": "Drag to scrub Playhead",
        })

        # 3. Track 1: POSES (Start, In-Betweens, End + live m/s speed pills)
        py = lay["y_poses"] + 0.5 * lay["track_h"]
        pose_nodes: List[Tuple[int, str, Optional[Tuple[float, float]], Optional[int], str]] = []
        s_rig = win.ed_start_rig.text().strip()
        e_rig = win.ed_end_rig.text().strip()
        pose_nodes.append((f_start, "Start", _maya_rig_world_xz_m(s_rig), None, s_rig))
        for idx, item in enumerate(win._inbetweens):
            rig = str(item.get("rig") or "")
            snap = item.get("snapshot")
            if not rig and snap is None:
                continue
            mf = max(f_start + 1, min(f_end - 1, int(item.get("frame", (f_start + f_end) // 2))))
            nm = (item.get("snapshot_label") or f"InB_{idx + 1}") if snap is not None else rig.rsplit("|", 1)[-1]
            pose_nodes.append((mf, nm, _maya_rig_world_xz_m(rig), idx, rig))
        pose_nodes.append((f_end, "End", _maya_rig_world_xz_m(e_rig), None, e_rig))
        pose_nodes.sort(key=lambda t: t[0])

        if len(pose_nodes) >= 2:
            x_first = self._frame_to_x(pose_nodes[0][0], f_start, f_end, lay)
            x_last = self._frame_to_x(pose_nodes[-1][0], f_start, f_end, lay)
            p.setPen(QtGui.QPen(QtGui.QColor(76, 163, 255, 120), 2.0))
            p.drawLine(QtCore.QPointF(x_first, py), QtCore.QPointF(x_last, py))

            p.setFont(font_sm)
            for i in range(len(pose_nodes) - 1):
                f_a, _, xz_a, _, _ = pose_nodes[i]
                f_b, _, xz_b, _, _ = pose_nodes[i + 1]
                df = max(1, f_b - f_a)
                xa = self._frame_to_x(f_a, f_start, f_end, lay)
                xb = self._frame_to_x(f_b, f_start, f_end, lay)
                if xz_a is not None and xz_b is not None and (xb - xa) > 56.0:
                    dist_m = math.hypot(xz_b[0] - xz_a[0], xz_b[1] - xz_a[1])
                    spd = dist_m / (df / max(fps, 1.0))
                    if df < 6 or spd > 4.5:
                        pill_col = QtGui.QColor(217, 66, 66, 220)
                    elif spd > 2.2:
                        pill_col = QtGui.QColor(209, 143, 41, 220)
                    else:
                        pill_col = QtGui.QColor(41, 112, 158, 210)
                    spd_txt = f"{spd:.1f} m/s"
                    pw = 60.0
                    ph = 16.0
                    mx = 0.5 * (xa + xb) - 0.5 * pw
                    my = py - 0.5 * ph
                    p.setPen(QtCore.Qt.NoPen)
                    p.setBrush(pill_col)
                    p.drawRoundedRect(QtCore.QRectF(mx, my, pw, ph), 3.0, 3.0)
                    p.setPen(QtGui.QColor(247, 250, 255))
                    p.drawText(QtCore.QRectF(mx, my, pw, ph), QtCore.Qt.AlignCenter, spd_txt)

        cur_inb = win.lst_inbetweens.currentRow()
        r_d = 6.5
        for pf, pname, _, inb_idx, rig_name in pose_nodes:
            px = self._frame_to_x(pf, f_start, f_end, lay)
            is_start = (inb_idx is None and pname == "Start")
            is_end = (inb_idx is None and pname == "End")
            kind = "start_pose" if is_start else ("end_pose" if is_end else "inbetween")
            is_sel = (inb_idx is not None and inb_idx == cur_inb)
            is_hov = (
                hover is not None
                and hover.get("kind") == kind
                and (inb_idx is None or hover.get("index") == inb_idx)
            )
            fill = (
                QtGui.QColor(140, 210, 255) if (is_sel or is_hov)
                else (QtGui.QColor(76, 163, 255) if inb_idx is not None else QtGui.QColor(61, 128, 210))
            )
            out_c = QtGui.QColor(255, 255, 255) if (is_sel or is_hov) else QtGui.QColor(24, 34, 50)
            self._draw_diamond(p, px, py, r_d if inb_idx is not None else r_d * 0.9, fill, out_c)
            hb = {
                "kind": kind, "rig": rig_name,
                "x0": px - r_d - 4.0, "x1": px + r_d + 4.0,
                "y0": lay["y_poses"], "y1": lay["y_poses"] + lay["track_h"],
                "label": f"{pname} • F{pf} • Drag to retime" + (" / MMB Delete" if inb_idx is not None else ""),
                "delete_label": f"In-Between '{pname}' @ F{pf}",
            }
            if inb_idx is not None:
                hb["index"] = inb_idx
            hitboxes.append(hb)

        # 4. Track 2: GUIDES (3D Effector Handle trapezoids + Weight height + ▲▼ top arrows)
        gy_bot = lay["y_guides"] + lay["track_h"] - 3.5
        gy_min_top = lay["y_guides"] + 3.5
        cur_hdl = win.lst_handles.currentRow()
        for h_idx, h in enumerate(win._handles):
            hs = max(f_start, min(f_end, int(h.get("frame_start", f_start))))
            he = max(hs + 1, min(f_end, int(h.get("frame_end", f_end))))
            h_in = min(he, hs + max(0, int(h.get("ease_in", 0))))
            h_out = max(h_in, he - max(0, int(h.get("ease_out", 0))))
            h_w = max(0.0, min(1.0, float(h.get("weight", 1.0))))
            gy_top = gy_bot - max(0.12, h_w) * (gy_bot - gy_min_top)

            x0_h = self._frame_to_x(hs, f_start, f_end, lay)
            x1_h = self._frame_to_x(he, f_start, f_end, lay)
            xin_h = self._frame_to_x(h_in, f_start, f_end, lay)
            xout_h = self._frame_to_x(h_out, f_start, f_end, lay)
            is_sel = (h_idx == cur_hdl)
            w_hov = (
                (hover is not None and hover.get("kind") == "handle_weight" and hover.get("index") == h_idx)
                or (drag is not None and drag.get("kind") == "handle_weight" and drag.get("index") == h_idx)
            )
            poly = QtGui.QPolygonF([
                QtCore.QPointF(x0_h, gy_bot),
                QtCore.QPointF(xin_h, gy_top),
                QtCore.QPointF(xout_h, gy_top),
                QtCore.QPointF(x1_h, gy_bot),
            ])
            p.setBrush(QtGui.QColor(46, 212, 191, 110 if is_sel else 72))
            p.setPen(QtGui.QPen(QtGui.QColor(89, 245, 224) if is_sel else QtGui.QColor(46, 212, 191, 215), 1.4))
            p.drawPolygon(poly)

            # Top weight edge + up/down arrows (▲▼)
            w_col = QtGui.QColor(255, 255, 255) if w_hov else QtGui.QColor(140, 255, 240)
            p.setPen(QtGui.QPen(w_col, 2.4 if w_hov else 1.8))
            p.drawLine(QtCore.QPointF(xin_h, gy_top), QtCore.QPointF(xout_h, gy_top))
            wx_mid = 0.5 * (xin_h + xout_h)
            if (xout_h - xin_h) >= 12.0:
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(w_col)
                up_tri = QtGui.QPolygonF([
                    QtCore.QPointF(wx_mid, gy_top - 4.5),
                    QtCore.QPointF(wx_mid - 3.2, gy_top - 1.2),
                    QtCore.QPointF(wx_mid + 3.2, gy_top - 1.2),
                ])
                dn_tri = QtGui.QPolygonF([
                    QtCore.QPointF(wx_mid, gy_top + 4.5),
                    QtCore.QPointF(wx_mid - 3.2, gy_top + 1.2),
                    QtCore.QPointF(wx_mid + 3.2, gy_top + 1.2),
                ])
                p.drawPolygon(up_tri)
                p.drawPolygon(dn_tri)

            eff_short = str(h.get("effector", "")).upper().replace("LEFT_", "L.").replace("RIGHT_", "R.").replace("_", " ").title()
            if (x1_h - x0_h) > 38.0:
                p.setFont(font_sm)
                p.setPen(QtGui.QColor(240, 255, 250))
                p.drawText(QtCore.QRectF(x0_h, gy_top, x1_h - x0_h, gy_bot - gy_top), QtCore.Qt.AlignCenter, eff_short)

            hitboxes.append({
                "kind": "handle_start", "index": h_idx,
                "x0": x0_h - 6.0, "x1": x0_h + 6.0,
                "y0": lay["y_guides"], "y1": lay["y_guides"] + lay["track_h"],
                "label": f"{eff_short} Start • F{hs} • Drag edge",
                "delete_label": f"Handle '{eff_short}'",
            })
            hitboxes.append({
                "kind": "handle_end", "index": h_idx,
                "x0": x1_h - 6.0, "x1": x1_h + 6.0,
                "y0": lay["y_guides"], "y1": lay["y_guides"] + lay["track_h"],
                "label": f"{eff_short} End • F{he} • Drag edge",
                "delete_label": f"Handle '{eff_short}'",
            })
            hitboxes.append({
                "kind": "handle_weight", "index": h_idx,
                "x0": x0_h + 6.0, "x1": max(x0_h + 7.0, x1_h - 6.0),
                "y0": gy_top - 5.0, "y1": gy_top + 5.0,
                "label": f"{eff_short} Weight • {h_w:.2f} • Drag up/down",
                "delete_label": f"Handle '{eff_short}'",
            })
            hitboxes.append({
                "kind": "handle_move", "index": h_idx,
                "x0": x0_h + 6.0, "x1": max(x0_h + 7.0, x1_h - 6.0),
                "y0": lay["y_guides"], "y1": lay["y_guides"] + lay["track_h"],
                "label": f"{eff_short} • F{hs}-F{he} (W:{h_w:.2f}) • Drag slide / Top edge weight / MMB Del",
                "delete_label": f"Handle '{eff_short}'",
            })

        # 5. Track 3: PATH (Path Timing Markers + Hold bars)
        pty = lay["y_path"] + 0.5 * lay["track_h"]
        cur_pm = win.lst_path_markers.currentRow()
        for m_idx, mk in enumerate(win._path_markers):
            mf = max(f_start, min(f_end, int(mk.get("frame", f_start))))
            mx = self._frame_to_x(mf, f_start, f_end, lay)
            hold_f = max(0, int(mk.get("hold_frames", 0)))
            if hold_f > 0:
                mx_end = self._frame_to_x(min(f_end, mf + hold_f), f_start, f_end, lay)
                p.fillRect(QtCore.QRectF(mx, pty - 3.5, max(2.0, mx_end - mx), 7.0), QtGui.QColor(245, 176, 64, 145))
            is_sel = (m_idx == cur_pm)
            tri = QtGui.QPolygonF([
                QtCore.QPointF(mx, pty - 6.5),
                QtCore.QPointF(mx + 6.0, pty + 5.2),
                QtCore.QPointF(mx - 6.0, pty + 5.2),
            ])
            p.setBrush(QtGui.QColor(255, 204, 90) if is_sel else QtGui.QColor(245, 176, 64))
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255) if is_sel else QtGui.QColor(46, 33, 12), 1.3))
            p.drawPolygon(tri)
            pct = int(round(float(mk.get("progress", 0.5)) * 100.0))
            hitboxes.append({
                "kind": "path_marker", "index": m_idx,
                "x0": mx - 8.0, "x1": mx + 8.0,
                "y0": lay["y_path"], "y1": lay["y_path"] + lay["track_h"],
                "label": f"Path Marker • F{mf} ({pct}%" + (f", Hold {hold_f}f" if hold_f else "") + ") • Drag / MMB Delete",
                "delete_label": f"Path Marker @ F{mf}",
            })

        # 5b. Track 4: FOOT IK (Keyable Foot-Lock IK Weight [0.0..1.0] curve + 2D draggable keyframes + "+Key")
        ik_y = lay["y_foot_ik"]
        ik_h = lay["track_h"]
        ik_on = bool(win.chk_foot_ik.isChecked())
        feel_node = win._ensure_feel_ctrl_node(create=False)
        ik_kfs = _collect_foot_ik_keyframes(feel_node)
        y_ik_zero = self._ik_val_to_y(0.0, ik_y, ik_h)
        p.setPen(QtGui.QPen(QtGui.QColor(72, 77, 92, 95), 1.0))
        p.drawLine(QtCore.QPointF(lay["track_x0"], y_ik_zero), QtCore.QPointF(lay["track_x1"], y_ik_zero))

        if len(ik_kfs) >= 2:
            n_samples = min(90, max(20, f_end - f_start + 1))
            ik_path = QtGui.QPainterPath()
            for si in range(n_samples):
                sf = f_start + (float(si) / float(n_samples - 1)) * float(f_end - f_start)
                sv = _eval_foot_ik_curve(feel_node, sf)
                pt = QtCore.QPointF(self._frame_to_x(sf, f_start, f_end, lay), self._ik_val_to_y(sv, ik_y, ik_h))
                if si == 0:
                    ik_path.moveTo(pt)
                else:
                    ik_path.lineTo(pt)
            p.setPen(QtGui.QPen(QtGui.QColor(204, 122, 255, 235) if ik_on else QtGui.QColor(128, 102, 148, 115), 1.8))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawPath(ik_path)
        else:
            flat_v = ik_kfs[0][1] if len(ik_kfs) == 1 else float(win.spin_foot_ik_weight.value())
            flat_y = self._ik_val_to_y(flat_v if ik_on else 0.0, ik_y, ik_h)
            p.setPen(QtGui.QPen(QtGui.QColor(194, 112, 250, 120) if ik_on else QtGui.QColor(115, 102, 128, 70), 1.4))
            p.drawLine(QtCore.QPointF(lay["track_x0"], flat_y), QtCore.QPointF(lay["track_x1"], flat_y))

        for kf, kval in ik_kfs:
            if kf < f_start or kf > f_end:
                continue
            kx = self._frame_to_x(kf, f_start, f_end, lay)
            ky = self._ik_val_to_y(kval, ik_y, ik_h)
            is_cur = (kf == cur_f)
            is_hov = (hover is not None and hover.get("kind") == "foot_ik_key" and hover.get("frame") == kf)
            self._draw_diamond(
                p, kx, ky, 5.8,
                QtGui.QColor(230, 166, 255) if (is_cur or is_hov) else (QtGui.QColor(194, 112, 250) if ik_on else QtGui.QColor(133, 112, 153)),
                QtGui.QColor(255, 255, 255) if (is_cur or is_hov) else QtGui.QColor(41, 20, 56),
            )
            hitboxes.append({
                "kind": "foot_ik_key", "frame": kf, "val": kval,
                "x0": kx - 7.5, "x1": kx + 7.5,
                "y0": ky - 7.5, "y1": ky + 7.5,
                "label": f"Foot IK • F{kf} ({kval:.2f}) • Drag 2D / MMB Delete",
                "delete_label": f"Foot IK key @ F{kf}",
            })

        ikb_w, ikb_h = 36.0, 18.0
        ikb_x = lay["label_w"] - ikb_w - 2.0
        ikb_y = ik_y + 0.5 * (ik_h - ikb_h)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(148, 76, 199))
        p.drawRoundedRect(QtCore.QRectF(ikb_x, ikb_y, ikb_w, ikb_h), 3.0, 3.0)
        p.setFont(font_sm)
        p.setPen(QtGui.QColor(255, 245, 255))
        p.drawText(QtCore.QRectF(ikb_x, ikb_y, ikb_w, ikb_h), QtCore.Qt.AlignCenter, "+Key")
        buttons.append({"action": "key_foot_ik", "x0": ikb_x, "x1": ikb_x + ikb_w, "y0": ikb_y, "y1": ikb_y + ikb_h})

        # 6. Track 5: FEEL (Collapsed summary + "+Key" + Expand 12D toggle + Expanded 12D intensity curves)
        fy = lay["y_feel"] + 0.5 * lay["track_h"]
        axis_kfs = _collect_feel_axis_keyframes(feel_node)
        feel_frames = _collect_feel_summary_frames(axis_kfs)

        if len(feel_frames) >= 2:
            fx0 = self._frame_to_x(feel_frames[0], f_start, f_end, lay)
            fx1 = self._frame_to_x(feel_frames[-1], f_start, f_end, lay)
            p.setPen(QtGui.QPen(QtGui.QColor(245, 158, 12, 115), 1.8))
            p.drawLine(QtCore.QPointF(fx0, fy), QtCore.QPointF(fx1, fy))

        for ff in feel_frames:
            if ff < f_start or ff > f_end:
                continue
            fx = self._frame_to_x(ff, f_start, f_end, lay)
            is_cur = (ff == cur_f)
            is_hov = (hover is not None and hover.get("kind") == "feel_key" and hover.get("frame") == ff)
            self._draw_diamond(
                p, fx, fy, 6.2,
                QtGui.QColor(255, 199, 64) if (is_cur or is_hov) else QtGui.QColor(245, 158, 12),
                QtGui.QColor(255, 255, 255) if (is_cur or is_hov) else QtGui.QColor(51, 30, 5),
            )
            hitboxes.append({
                "kind": "feel_key", "frame": ff,
                "x0": fx - 8.0, "x1": fx + 8.0,
                "y0": lay["y_feel"], "y1": lay["y_feel"] + lay["track_h"],
                "label": f"Feel Key • F{ff} • Drag / MMB Delete",
                "delete_label": f"All Feel keys @ F{ff}",
            })

        # "+Key" button & Expand/Collapse arrow inside Feel label cell
        kb_w, kb_h = 36.0, 18.0
        kb_x = lay["label_w"] - kb_w - 2.0
        kb_y = lay["y_feel"] + 0.5 * (lay["track_h"] - kb_h)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(217, 133, 15))
        p.drawRoundedRect(QtCore.QRectF(kb_x, kb_y, kb_w, kb_h), 3.0, 3.0)
        p.setFont(font_sm)
        p.setPen(QtGui.QColor(255, 250, 235))
        p.drawText(QtCore.QRectF(kb_x, kb_y, kb_w, kb_h), QtCore.Qt.AlignCenter, "+Key")
        buttons.append({"action": "key_feel", "x0": kb_x, "x1": kb_x + kb_w, "y0": kb_y, "y1": kb_y + kb_h})

        exp_cx = kb_x - 11.0
        exp_cy = lay["y_feel"] + 0.5 * lay["track_h"]
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(250, 199, 89) if self._feel_expanded else QtGui.QColor(184, 194, 209))
        if self._feel_expanded:
            exp_poly = QtGui.QPolygonF([
                QtCore.QPointF(exp_cx - 4.0, exp_cy - 2.5),
                QtCore.QPointF(exp_cx + 4.0, exp_cy - 2.5),
                QtCore.QPointF(exp_cx, exp_cy + 3.2),
            ])
        else:
            exp_poly = QtGui.QPolygonF([
                QtCore.QPointF(exp_cx - 2.5, exp_cy - 4.0),
                QtCore.QPointF(exp_cx + 3.2, exp_cy),
                QtCore.QPointF(exp_cx - 2.5, exp_cy + 4.0),
            ])
        p.drawPolygon(exp_poly)
        buttons.append({
            "action": "toggle_feel_expand",
            "x0": 4.0, "x1": kb_x - 2.0,
            "y0": lay["y_feel"], "y1": lay["y_feel"] + lay["track_h"],
        })

        # 6b. Expanded 12D Feel sub-tracks (intensity curves + 2D draggable keyframes)
        if self._feel_expanded:
            sub_h = lay["sub_h"]
            for a_idx, axis_key in enumerate(_FEEL_AXIS_KEYS):
                sy = lay["y_sub_top"] + a_idx * sub_h
                y_zero = self._feel_val_to_y(0.0, sy, sub_h)
                axis_on = self._is_axis_enabled(axis_key)
                bar_col = QtGui.QColor(245, 166, 30) if axis_on else QtGui.QColor(107, 97, 82, 165)
                p.fillRect(QtCore.QRectF(12, sy + 4, 2.5, sub_h - 8), bar_col)
                albl = _FEEL_AXIS_LABELS.get(axis_key, axis_key)
                p.setFont(font_sm)
                p.setPen(QtGui.QColor(220, 224, 235) if axis_on else QtGui.QColor(140, 148, 163))
                p.drawText(QtCore.QRectF(19, sy, lay["label_w"] - 20, sub_h), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, albl)

                # Subtle 0.0 center baseline
                p.setPen(QtGui.QPen(QtGui.QColor(72, 77, 92, 110), 1.0))
                p.drawLine(QtCore.QPointF(lay["track_x0"], y_zero), QtCore.QPointF(lay["track_x1"], y_zero))

                pts = axis_kfs.get(axis_key, [])
                if feel_node and len(pts) >= 2:
                    n_samp = min(80, max(20, f_end - f_start + 1))
                    path = QtGui.QPainterPath()
                    for si in range(n_samp):
                        sf = f_start + (float(si) / float(n_samp - 1)) * float(f_end - f_start)
                        sv = _eval_feel_curve(feel_node, axis_key, sf)
                        pt = QtCore.QPointF(self._frame_to_x(sf, f_start, f_end, lay), self._feel_val_to_y(sv, sy, sub_h))
                        if si == 0:
                            path.moveTo(pt)
                        else:
                            path.lineTo(pt)
                    c_col = QtGui.QColor(250, 173, 36, 225) if axis_on else QtGui.QColor(143, 117, 76, 130)
                    p.setPen(QtGui.QPen(c_col, 1.6))
                    p.setBrush(QtCore.Qt.NoBrush)
                    p.drawPath(path)
                elif len(pts) == 1:
                    ky_flat = self._feel_val_to_y(pts[0][1], sy, sub_h)
                    p.setPen(QtGui.QPen(QtGui.QColor(245, 166, 30, 110 if axis_on else 60), 1.2))
                    p.drawLine(QtCore.QPointF(lay["track_x0"], ky_flat), QtCore.QPointF(lay["track_x1"], ky_flat))

                for kf, kval in pts:
                    if kf < f_start or kf > f_end:
                        continue
                    kx = self._frame_to_x(kf, f_start, f_end, lay)
                    ky = self._feel_val_to_y(kval, sy, sub_h)
                    is_hov = (
                        hover is not None
                        and hover.get("kind") == "feel_axis_key"
                        and hover.get("axis") == axis_key
                        and hover.get("frame") == kf
                    )
                    is_cur = (kf == cur_f)
                    k_fill = (
                        QtGui.QColor(255, 214, 89) if (is_hov or is_cur)
                        else (QtGui.QColor(245, 163, 25) if axis_on else QtGui.QColor(148, 117, 71))
                    )
                    k_out = QtGui.QColor(255, 255, 255) if (is_hov or is_cur) else QtGui.QColor(46, 30, 10)
                    self._draw_diamond(p, kx, ky, 4.5, k_fill, k_out)
                    hitboxes.append({
                        "kind": "feel_axis_key", "axis": axis_key, "frame": kf,
                        "sy": sy, "sub_h": sub_h,
                        "x0": kx - 7.0, "x1": kx + 7.0,
                        "y0": ky - 7.0, "y1": ky + 7.0,
                        "label": f"{albl} • F{kf} ({kval:+.2f}) • Drag X=Time Y=Intensity / MMB Del",
                        "delete_label": f"{albl} key @ F{kf}",
                    })

        # 7. Regen Range Overlay (Hollow Green rectangular outline + ◀ ▶ resize arrows)
        if win.chk_regen_range.isChecked():
            r0 = int(win.spin_regen_start.value())
            r1 = int(win.spin_regen_end.value())
            rx0 = self._frame_to_x(r0, f_start, f_end, lay)
            rx1 = self._frame_to_x(r1, f_start, f_end, lay)
            band_y0 = lay["y_poses"]
            band_h = lay["y_tracks_bottom"] - band_y0
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QColor(51, 224, 115, 235), 2.0))
            p.drawRect(QtCore.QRectF(rx0, band_y0, max(2.0, rx1 - rx0), band_h))

            ry_mid = band_y0 + 0.5 * band_h
            aw, ah = 6.5, 5.0
            l_act = (
                (drag is not None and drag.get("kind") == "regen_start")
                or (hover is not None and hover.get("kind") == "regen_start")
            )
            r_act = (
                (drag is not None and drag.get("kind") == "regen_end")
                or (hover is not None and hover.get("kind") == "regen_end")
            )
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(140, 255, 184) if l_act else QtGui.QColor(51, 224, 115))
            p.drawPolygon(QtGui.QPolygonF([
                QtCore.QPointF(rx0 - aw - 1.5, ry_mid),
                QtCore.QPointF(rx0 - 1.0, ry_mid - ah),
                QtCore.QPointF(rx0 - 1.0, ry_mid + ah),
            ]))
            p.setBrush(QtGui.QColor(140, 255, 184) if r_act else QtGui.QColor(51, 224, 115))
            p.drawPolygon(QtGui.QPolygonF([
                QtCore.QPointF(rx1 + aw + 1.5, ry_mid),
                QtCore.QPointF(rx1 + 1.0, ry_mid - ah),
                QtCore.QPointF(rx1 + 1.0, ry_mid + ah),
            ]))
            hitboxes.append({
                "kind": "regen_start",
                "x0": rx0 - aw - 4.0, "x1": rx0 + 6.0,
                "y0": band_y0, "y1": lay["y_tracks_bottom"],
                "label": f"Regen Start • F{r0} • Drag edge",
            })
            hitboxes.append({
                "kind": "regen_end",
                "x0": rx1 - 6.0, "x1": rx1 + aw + 4.0,
                "y0": band_y0, "y1": lay["y_tracks_bottom"],
                "label": f"Regen End • F{r1} • Drag edge",
            })

        # 8. Vertical Playhead line across Ruler + all tracks
        if f_start <= cur_f <= f_end:
            cx_play = self._frame_to_x(cur_f, f_start, f_end, lay)
            p.setPen(QtGui.QPen(QtGui.QColor(242, 247, 255, 235), 1.6))
            p.drawLine(QtCore.QPointF(cx_play, lay["y_ruler"]), QtCore.QPointF(cx_play, lay["y_tracks_bottom"]))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(71, 163, 255, 242))
            p.drawRoundedRect(QtCore.QRectF(cx_play - 16.0, lay["y_ruler"] + 1.0, 32.0, 14.0), 3.0, 3.0)
            p.setFont(font_sm)
            p.setPen(QtGui.QColor(255, 255, 255))
            p.drawText(QtCore.QRectF(cx_play - 16.0, lay["y_ruler"] + 1.0, 32.0, 14.0), QtCore.Qt.AlignCenter, f"F{cur_f}")

        # 9. Header: title, tooltip, Range checkbox, Auto Gen checkbox, Generate button, Close [x]
        p.setFont(font_lbl)
        p.setPen(QtGui.QColor(235, 242, 255))
        p.drawText(QtCore.QRectF(12, 0, 210, lay["header_h"]), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, f"Timing Strip  (F{f_start}-{f_end})")

        btn_h = 20.0
        btn_y = 0.5 * (lay["header_h"] - btn_h)

        # Close [x]
        cls_w = 20.0
        cls_x = lay["w"] - cls_w - 6.0
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(76, 82, 97))
        p.drawRoundedRect(QtCore.QRectF(cls_x, btn_y, cls_w, btn_h), 3.0, 3.0)
        p.setFont(font_lbl)
        p.setPen(QtGui.QColor(235, 240, 250))
        p.drawText(QtCore.QRectF(cls_x, btn_y, cls_w, btn_h), QtCore.Qt.AlignCenter, "x")
        buttons.append({"action": "close", "x0": cls_x, "x1": cls_x + cls_w, "y0": btn_y, "y1": btn_y + btn_h})

        # Generate button
        gen_w = 78.0
        gen_x = cls_x - gen_w - 6.0
        p.setBrush(QtGui.QColor(51, 138, 235))
        p.drawRoundedRect(QtCore.QRectF(gen_x, btn_y, gen_w, btn_h), 3.0, 3.0)
        p.setFont(font_sm)
        p.setPen(QtGui.QColor(255, 255, 255))
        p.drawText(QtCore.QRectF(gen_x, btn_y, gen_w, btn_h), QtCore.Qt.AlignCenter, "Generate")
        buttons.append({"action": "generate", "x0": gen_x, "x1": gen_x + gen_w, "y0": btn_y, "y1": btn_y + btn_h})

        # Auto Gen checkbox pill
        ag_w = 92.0
        ag_x = gen_x - ag_w - 6.0
        self._draw_checkbox_pill(p, ag_x, btn_y, ag_w, btn_h, "Auto Gen", self._auto_generate, font_sm)
        buttons.append({"action": "toggle_auto_gen", "x0": ag_x, "x1": ag_x + ag_w, "y0": btn_y, "y1": btn_y + btn_h})

        # Range checkbox pill
        rg_w = 72.0
        rg_x = ag_x - rg_w - 6.0
        self._draw_checkbox_pill(p, rg_x, btn_y, rg_w, btn_h, "Range", win.chk_regen_range.isChecked(), font_sm)
        buttons.append({"action": "toggle_regen_range", "x0": rg_x, "x1": rg_x + rg_w, "y0": btn_y, "y1": btn_y + btn_h})

        # Live center tooltip
        tip = ""
        if drag is not None and drag.get("label"):
            tip = str(drag["label"])
        elif hover is not None and hover.get("label"):
            tip = str(hover["label"])
        if tip:
            left_b = 205.0
            right_b = rg_x - 8.0
            if right_b - left_b > 50.0:
                p.setFont(font_sm)
                p.setPen(QtGui.QColor(158, 217, 255))
                p.drawText(QtCore.QRectF(left_b, 0, right_b - left_b, lay["header_h"]), QtCore.Qt.AlignCenter, tip)

        self._hitboxes = hitboxes
        self._buttons = buttons
        p.end()

    @staticmethod
    def _draw_diamond(p: QtGui.QPainter, cx: float, cy: float, r: float, fill: QtGui.QColor, outline: QtGui.QColor) -> None:
        poly = QtGui.QPolygonF([
            QtCore.QPointF(cx, cy - r),
            QtCore.QPointF(cx + r, cy),
            QtCore.QPointF(cx, cy + r),
            QtCore.QPointF(cx - r, cy),
        ])
        p.setBrush(fill)
        p.setPen(QtGui.QPen(outline, 1.3))
        p.drawPolygon(poly)

    @staticmethod
    def _draw_checkbox_pill(
        p: QtGui.QPainter, x: float, y: float, w: float, h: float, text: str, checked: bool, font: QtGui.QFont
    ) -> None:
        p.setBrush(QtGui.QColor(38, 72, 54) if checked else QtGui.QColor(46, 51, 61))
        p.setPen(QtGui.QPen(QtGui.QColor(51, 224, 115) if checked else QtGui.QColor(87, 94, 112), 1.0))
        p.drawRoundedRect(QtCore.QRectF(x, y, w, h), 3.0, 3.0)
        cb_s = 10.0
        cb_x = x + 5.0
        cb_y = y + 0.5 * (h - cb_s)
        p.setBrush(QtGui.QColor(51, 214, 112) if checked else QtGui.QColor(28, 30, 36))
        p.setPen(QtGui.QPen(QtGui.QColor(191, 255, 217) if checked else QtGui.QColor(128, 138, 158), 1.0))
        p.drawRect(QtCore.QRectF(cb_x, cb_y, cb_s, cb_s))
        if checked:
            p.setPen(QtGui.QPen(QtGui.QColor(15, 31, 20), 1.8))
            p.drawLine(QtCore.QPointF(cb_x + 2.0, cb_y + 5.0), QtCore.QPointF(cb_x + 4.3, cb_y + 7.6))
            p.drawLine(QtCore.QPointF(cb_x + 4.3, cb_y + 7.6), QtCore.QPointF(cb_x + 8.2, cb_y + 2.4))
        p.setFont(font)
        p.setPen(QtGui.QColor(235, 255, 242) if checked else QtGui.QColor(194, 204, 219))
        p.drawText(QtCore.QRectF(cb_x + cb_s + 4.0, y, w - cb_s - 10.0, h), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, text)

    # ------------------------------------------------------------------
    # Mouse Interaction
    # ------------------------------------------------------------------

    def _hit_test(self, mx: float, my: float) -> Tuple[Optional[dict], Optional[dict]]:
        for b in self._buttons:
            if b["x0"] <= mx <= b["x1"] and b["y0"] <= my <= b["y1"]:
                return b, None
        for h in self._hitboxes:
            if h["x0"] <= mx <= h["x1"] and h["y0"] <= my <= h["y1"]:
                return None, h
        return None, None

    def _trigger_auto_gen(self) -> None:
        if self._auto_generate:
            try:
                self._win._run_generate(increment_seed=False)
            except Exception:
                pass

    def _confirm_delete(self, hit: dict) -> None:
        kind = hit.get("kind", "")
        if kind not in ("inbetween", "handle_start", "handle_end", "handle_weight", "handle_move", "path_marker", "feel_key", "feel_axis_key", "foot_ik_key"):
            return
        lbl = str(hit.get("delete_label") or hit.get("label", "item").split("•")[0].strip())
        res = QtWidgets.QMessageBox.question(
            self,
            "Delete Timing Item",
            f"Delete {lbl}?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if res != QtWidgets.QMessageBox.Yes:
            return

        win = self._win
        changed = False
        idx = int(hit.get("index", -1))
        frame = int(hit.get("frame", -1))
        axis = str(hit.get("axis", ""))

        if kind == "inbetween" and 0 <= idx < len(win._inbetweens):
            win._inbetweens.pop(idx)
            win._refresh_inbetween_list()
            changed = True
        elif kind in ("handle_start", "handle_end", "handle_weight", "handle_move") and 0 <= idx < len(win._handles):
            win._handles.pop(idx)
            win._refresh_handle_list()
            changed = True
        elif kind == "path_marker" and 0 <= idx < len(win._path_markers):
            win._path_markers.pop(idx)
            win._refresh_path_marker_list()
            changed = True
        elif kind == "feel_key" and frame >= 0:
            node = win._ensure_feel_ctrl_node(create=False)
            changed = _delete_feel_keyframes_all(node, frame)
            if changed:
                win._sync_feel_from_node(_maya_current_frame(), read_values=True)
        elif kind == "feel_axis_key" and axis and frame >= 0:
            node = win._ensure_feel_ctrl_node(create=False)
            changed = _delete_single_feel_keyframe(node, axis, frame)
            if changed:
                win._sync_feel_from_node(_maya_current_frame(), read_values=True)
        elif kind == "foot_ik_key" and frame >= 0:
            node = win._ensure_feel_ctrl_node(create=False)
            changed = _delete_foot_ik_keyframe(node, frame)
            if changed:
                win._sync_feel_from_node(_maya_current_frame(), read_values=True)

        if changed:
            self.update()
            self._trigger_auto_gen()

    def mousePressEvent(self, event) -> None:
        mx, my = _qt_pos(event)
        btn, hit = self._hit_test(mx, my)

        if event.button() == QtCore.Qt.MiddleButton:
            if hit is not None:
                self._confirm_delete(hit)
            return

        if event.button() != QtCore.Qt.LeftButton:
            return

        win = self._win
        if btn is not None:
            act = btn["action"]
            if act == "close":
                self.closeRequested.emit()
            elif act == "generate":
                try:
                    win._run_generate(increment_seed=False)
                except Exception:
                    pass
            elif act == "toggle_auto_gen":
                self._auto_generate = not self._auto_generate
                self.update()
            elif act == "toggle_regen_range":
                win.chk_regen_range.setChecked(not win.chk_regen_range.isChecked())
                self.update()
            elif act == "key_feel":
                win._on_key_all_feel()
                self.update()
            elif act == "key_foot_ik":
                win._on_key_foot_ik()
                self.update()
            elif act == "toggle_feel_expand":
                self._feel_expanded = not self._feel_expanded
                self._update_height()
                self.update()
            return

        if hit is not None:
            lay = self._compute_layout()
            f_start, f_end = self._clip_range()
            click_f = self._x_to_frame(mx, f_start, f_end, lay)
            kind = hit["kind"]
            drag_info = {"kind": kind, "label": hit.get("label", ""), "dirty": False}

            if kind == "ruler":
                _maya_set_frame(click_f)
            elif kind in ("start_pose", "end_pose"):
                rig = hit.get("rig", "")
                if cmds is not None and rig and cmds.objExists(rig):
                    try:
                        cmds.select(rig, replace=True)
                    except Exception:
                        pass
                _maya_set_frame(f_start if kind == "start_pose" else f_end)
            elif kind == "inbetween":
                idx = hit["index"]
                win.lst_inbetweens.setCurrentRow(idx)
                drag_info["index"] = idx
                rig = hit.get("rig", "")
                if cmds is not None and rig and cmds.objExists(rig):
                    try:
                        cmds.select(rig, replace=True)
                    except Exception:
                        pass
                if 0 <= idx < len(win._inbetweens):
                    _maya_set_frame(int(win._inbetweens[idx].get("frame", click_f)))
            elif kind in ("handle_start", "handle_end", "handle_weight"):
                idx = hit["index"]
                win.lst_handles.setCurrentRow(idx)
                drag_info["index"] = idx
            elif kind == "handle_move":
                idx = hit["index"]
                win.lst_handles.setCurrentRow(idx)
                drag_info.update({
                    "index": idx,
                    "origin_frame": click_f,
                    "orig_start": int(win._handles[idx]["frame_start"]),
                    "orig_end": int(win._handles[idx]["frame_end"]),
                })
            elif kind == "path_marker":
                idx = hit["index"]
                win.lst_path_markers.setCurrentRow(idx)
                drag_info["index"] = idx
            elif kind == "feel_key":
                ff = hit["frame"]
                _maya_set_frame(ff)
                drag_info["cur_frame"] = ff
            elif kind == "feel_axis_key":
                ff = hit["frame"]
                _maya_set_frame(ff)
                drag_info.update({
                    "cur_frame": ff,
                    "axis": hit["axis"],
                    "sy": hit["sy"],
                    "sub_h": hit["sub_h"],
                })
            elif kind == "foot_ik_key":
                ff = hit["frame"]
                _maya_set_frame(ff)
                drag_info["cur_frame"] = ff

            self._drag = drag_info
            self.update()

    def mouseMoveEvent(self, event) -> None:
        mx, my = _qt_pos(event)
        lay = self._compute_layout()
        f_start, f_end = self._clip_range()
        win = self._win

        if self._drag is not None:
            drag = self._drag
            kind = drag["kind"]
            raw_f = self._x_to_frame(mx, f_start, f_end, lay, clamp=False)
            new_f = max(f_start, min(f_end, raw_f))

            if kind == "ruler":
                _maya_set_frame(new_f)
                drag["label"] = f"Playhead • F{new_f}"
            elif kind == "start_pose":
                clamped = max(1, min(f_end - 5, raw_f))
                if win.spin_clip_start.value() != clamped:
                    win.spin_clip_start.setValue(clamped)
                    drag["dirty"] = True
                drag["label"] = f"Start Pose • F{clamped}"
            elif kind == "end_pose":
                clamped = max(f_start + 5, min(1200, raw_f))
                if win.chk_auto_dur.isChecked() or win.spin_clip_end.value() != clamped:
                    win.chk_auto_dur.setChecked(False)
                    win.spin_clip_end.setValue(clamped)
                    drag["dirty"] = True
                drag["label"] = f"End Pose • F{clamped}"
            elif kind == "inbetween":
                idx = drag["index"]
                if 0 <= idx < len(win._inbetweens):
                    clamped = max(f_start + 1, min(f_end - 1, new_f))
                    item = win._inbetweens[idx]
                    if item.get("frame") != clamped or item.get("auto_frame"):
                        item["auto_frame"] = False
                        item["frame"] = clamped
                        win._refresh_inbetween_list()
                        if win.lst_inbetweens.currentRow() == idx:
                            win.chk_inb_auto_frame.blockSignals(True)
                            win.spin_inb_frame.blockSignals(True)
                            win.chk_inb_auto_frame.setChecked(False)
                            win.spin_inb_frame.setValue(clamped)
                            win.chk_inb_auto_frame.blockSignals(False)
                            win.spin_inb_frame.blockSignals(False)
                        drag["dirty"] = True
                    drag["label"] = f"In-Between • F{clamped}"
            elif kind == "handle_start":
                idx = drag["index"]
                if 0 <= idx < len(win._handles):
                    h = win._handles[idx]
                    clamped = max(f_start, min(int(h["frame_end"]) - 1, new_f))
                    if h["frame_start"] != clamped:
                        h["frame_start"] = clamped
                        win._refresh_handle_list()
                        if win.lst_handles.currentRow() == idx:
                            win.spin_hdl_f0.blockSignals(True)
                            win.spin_hdl_f0.setValue(clamped)
                            win.spin_hdl_f0.blockSignals(False)
                        drag["dirty"] = True
                    drag["label"] = f"Handle Start • F{clamped}"
            elif kind == "handle_end":
                idx = drag["index"]
                if 0 <= idx < len(win._handles):
                    h = win._handles[idx]
                    clamped = max(int(h["frame_start"]) + 1, min(f_end, new_f))
                    if h["frame_end"] != clamped:
                        h["frame_end"] = clamped
                        win._refresh_handle_list()
                        if win.lst_handles.currentRow() == idx:
                            win.spin_hdl_f1.blockSignals(True)
                            win.spin_hdl_f1.setValue(clamped)
                            win.spin_hdl_f1.blockSignals(False)
                        drag["dirty"] = True
                    drag["label"] = f"Handle End • F{clamped}"
            elif kind == "handle_weight":
                idx = drag["index"]
                if 0 <= idx < len(win._handles):
                    gy_bot = lay["y_guides"] + lay["track_h"] - 3.5
                    gy_min_top = lay["y_guides"] + 3.5
                    new_w = round(max(0.0, min(1.0, (gy_bot - my) / max(1.0, gy_bot - gy_min_top))), 2)
                    h = win._handles[idx]
                    if abs(float(h.get("weight", 1.0)) - new_w) > 1e-3:
                        h["weight"] = new_w
                        win._refresh_handle_list()
                        if win.lst_handles.currentRow() == idx and hasattr(win, "spin_hdl_weight"):
                            win.spin_hdl_weight.blockSignals(True)
                            win.spin_hdl_weight.setValue(new_w)
                            win.spin_hdl_weight.blockSignals(False)
                        drag["dirty"] = True
                    drag["label"] = f"Handle Weight • {new_w:.2f}"
            elif kind == "handle_move":
                idx = drag["index"]
                if 0 <= idx < len(win._handles):
                    delta = new_f - drag["origin_frame"]
                    dur = drag["orig_end"] - drag["orig_start"]
                    ns = max(f_start, min(f_end - dur, drag["orig_start"] + delta))
                    h = win._handles[idx]
                    if h["frame_start"] != ns or h["frame_end"] != ns + dur:
                        h["frame_start"] = ns
                        h["frame_end"] = ns + dur
                        win._refresh_handle_list()
                        if win.lst_handles.currentRow() == idx:
                            win.spin_hdl_f0.blockSignals(True)
                            win.spin_hdl_f1.blockSignals(True)
                            win.spin_hdl_f0.setValue(ns)
                            win.spin_hdl_f1.setValue(ns + dur)
                            win.spin_hdl_f0.blockSignals(False)
                            win.spin_hdl_f1.blockSignals(False)
                        drag["dirty"] = True
                    drag["label"] = f"Handle • F{ns}-F{ns + dur}"
            elif kind == "path_marker":
                idx = drag["index"]
                if 0 <= idx < len(win._path_markers):
                    clamped = max(f_start + 1, min(f_end - 1, new_f))
                    mk = win._path_markers[idx]
                    if mk["frame"] != clamped:
                        mk["frame"] = clamped
                        win._refresh_path_marker_list()
                        if win.lst_path_markers.currentRow() == idx and hasattr(win, "spin_pm_frame"):
                            win.spin_pm_frame.blockSignals(True)
                            win.spin_pm_frame.setValue(clamped)
                            win.spin_pm_frame.blockSignals(False)
                        drag["dirty"] = True
                    drag["label"] = f"Path Marker • F{clamped}"
            elif kind == "feel_key":
                clamped = max(f_start, min(f_end, new_f))
                cur_kf = drag["cur_frame"]
                if clamped != cur_kf:
                    node = win._ensure_feel_ctrl_node(create=False)
                    if _move_feel_keyframes_all(node, cur_kf, clamped):
                        drag["cur_frame"] = clamped
                        drag["dirty"] = True
                        _maya_set_frame(clamped)
                    drag["label"] = f"Feel Key • F{clamped}"
            elif kind == "feel_axis_key":
                clamped = max(f_start, min(f_end, new_f))
                cur_kf = drag["cur_frame"]
                axis = drag["axis"]
                sy = float(drag.get("sy", lay["y_sub_top"]))
                sub_h = float(drag.get("sub_h", lay["sub_h"]))
                new_val = self._y_to_feel_val(my, sy, sub_h)
                node = win._ensure_feel_ctrl_node(create=False)
                if _edit_single_feel_keyframe(node, axis, cur_kf, clamped, new_val=new_val):
                    drag["cur_frame"] = clamped
                    drag["dirty"] = True
                    _maya_set_frame(clamped)
                    win._sync_feel_from_node(clamped, read_values=True)
                drag["label"] = f"{_FEEL_AXIS_LABELS.get(axis, axis)} • F{clamped} ({new_val:+.2f})"
            elif kind == "foot_ik_key":
                clamped = max(f_start, min(f_end, new_f))
                cur_kf = drag["cur_frame"]
                new_val = self._y_to_ik_val(my, lay["y_foot_ik"], lay["track_h"])
                node = win._ensure_feel_ctrl_node(create=False)
                if _edit_foot_ik_keyframe(node, cur_kf, clamped, new_val=new_val):
                    drag["cur_frame"] = clamped
                    drag["dirty"] = True
                    _maya_set_frame(clamped)
                    win._sync_feel_from_node(clamped, read_values=True)
                drag["label"] = f"Foot IK • F{clamped} ({new_val:.2f})"
            elif kind == "regen_start":
                clamped = max(f_start, min(int(win.spin_regen_end.value()) - 1, new_f))
                if win.spin_regen_start.value() != clamped:
                    win.spin_regen_start.setValue(clamped)
                    drag["dirty"] = True
                drag["label"] = f"Regen Start • F{clamped}"
            elif kind == "regen_end":
                clamped = max(int(win.spin_regen_start.value()) + 1, min(f_end, new_f))
                if win.spin_regen_end.value() != clamped:
                    win.spin_regen_end.setValue(clamped)
                    drag["dirty"] = True
                drag["label"] = f"Regen End • F{clamped}"

            self.update()
            return

        _, hit = self._hit_test(mx, my)
        if hit != self._hover:
            self._hover = hit
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is None:
            return
        drag = self._drag
        self._drag = None
        should_regen = (
            event.button() == QtCore.Qt.LeftButton
            and bool(drag.get("dirty", False))
            and drag.get("kind") != "ruler"
            and self._auto_generate
        )
        self.update()
        if should_regen:
            self._trigger_auto_gen()

    def leaveEvent(self, event) -> None:
        if self._hover is not None:
            self._hover = None
            self.update()
        super().leaveEvent(event)


class TimingStripDockWidget(MayaQWidgetDockableMixin, QtWidgets.QWidget):
    """Dockable Maya workspaceControl container hosting TimingStripCanvas."""

    OBJECT_NAME = "MLInbetweenerTimingStripWorkspaceControl"
    WINDOW_TITLE = "ML Inbetweener — Timing Strip"
    visibilityChanged = QtCore.Signal(bool)

    def __init__(self, main_window, parent=None):
        super().__init__(parent=parent)
        self.setObjectName(self.OBJECT_NAME)
        self.setWindowTitle(self.WINDOW_TITLE)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(0)

        self.canvas = TimingStripCanvas(main_window, parent=self)
        self.canvas.closeRequested.connect(self.close_panel)
        lay.addWidget(self.canvas)

    def show_docked(self) -> None:
        """Shows the Timing Strip docked at the bottom of Maya (or standalone outside Maya)."""
        if _HAS_MAYA_MIXIN and cmds is not None:
            ctrl_name = f"{self.OBJECT_NAME}WorkspaceControl"
            if cmds.workspaceControl(ctrl_name, q=True, exists=True):
                cmds.workspaceControl(ctrl_name, e=True, visible=True, restore=True)
            else:
                self.show(dockable=True, area="bottom", floating=False)
        else:
            self.show()
            self.raise_()
        self.canvas.update()
        self.visibilityChanged.emit(True)

    def close_panel(self) -> None:
        if _HAS_MAYA_MIXIN and cmds is not None:
            ctrl_name = f"{self.OBJECT_NAME}WorkspaceControl"
            if cmds.workspaceControl(ctrl_name, q=True, exists=True):
                cmds.workspaceControl(ctrl_name, e=True, visible=False)
        self.hide()
        self.visibilityChanged.emit(False)

    def is_panel_open(self) -> bool:
        if _HAS_MAYA_MIXIN and cmds is not None:
            ctrl_name = f"{self.OBJECT_NAME}WorkspaceControl"
            if cmds.workspaceControl(ctrl_name, q=True, exists=True):
                return bool(cmds.workspaceControl(ctrl_name, q=True, visible=True))
        return self.isVisible()

    def refresh(self) -> None:
        if self.is_panel_open():
            self.canvas.update()

    def closeEvent(self, event) -> None:
        self.visibilityChanged.emit(False)
        super().closeEvent(event)
