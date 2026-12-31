"""Interactive 4-Track 3D Viewport Bottom Timing Strip HUD for ML Motion Inbetweener (Blender 3.6-5.x).

Displays and lets animators directly drag-retime:
  1. Poses  (Blue diamonds)  : Start, In-Betweens (with live m/s segment speed pills), End
  2. Guides (Teal trapezoids): 3D Effector Handle spans & Ease-In/Out ramps (slide or resize edges)
  3. Path   (Gold triangles) : Floor Path Timing Markers + Hold bars
  4. Feel   (Amber diamonds) : Motion Feel F-Curve keyframes (click to jump, drag to retime, +Key)
  + Translucent Green Regen Range overlay with draggable left/right handles & draggable Playhead.
"""

import math
from typing import Dict, List, Optional, Tuple

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

_HUD_HANDLER_KEY = "_INBTW_TIMING_STRIP_HANDLER"
_HUD_ACTIVE_KEY = "_INBTW_TIMING_STRIP_ACTIVE"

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

_HUD_STATE: Dict[str, object] = {
    "hover": None,        # dict describing hovered item
    "drag": None,         # dict describing active drag
    "mouse": (-1.0, -1.0),
    "rect": None,         # (x0, y0, w, h) in region pixels
    "hitboxes": [],       # list of hit dicts rebuilt each draw
    "buttons": [],        # header/track buttons rebuilt each draw
    "area_ptr": 0,        # owner SpaceView3D area pointer (so HUD only renders in 1 viewport)
    "auto_generate": False,  # off by default; triggers Generate after finishing a timing edit
    "feel_expanded": False,  # expand Feel track to show individual 12D axis keyframe sub-tracks
}


def _find_owner_area_and_window_region(wm):
    """Finds the single VIEW_3D area that owns the HUD and its main WINDOW region."""
    target_ptr = _HUD_STATE.get("area_ptr", 0)
    if not target_ptr or wm is None:
        return None, None
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D" and area.as_pointer() == target_ptr:
                win_reg = next((r for r in area.regions if r.type == "WINDOW"), None)
                return area, win_reg
    return None, None


def _get_2d_shader():
    return gpu.shader.from_builtin("UNIFORM_COLOR")


def _draw_rect(shader, x: float, y: float, w: float, h: float, color: Tuple[float, float, float, float]) -> None:
    verts = ((x, y), (x + w, y), (x + w, y + h), (x, y), (x + w, y + h), (x, y + h))
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "TRIS", {"pos": verts}).draw(shader)


def _draw_rect_outline(
    shader, x: float, y: float, w: float, h: float, color: Tuple[float, float, float, float], width: float = 1.0
) -> None:
    verts = (
        (x, y), (x + w, y),
        (x + w, y), (x + w, y + h),
        (x + w, y + h), (x, y + h),
        (x, y + h), (x, y),
    )
    gpu.state.line_width_set(width)
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "LINES", {"pos": verts}).draw(shader)


def _draw_line(
    shader, x0: float, y0: float, x1: float, y1: float, color: Tuple[float, float, float, float], width: float = 1.0
) -> None:
    gpu.state.line_width_set(width)
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "LINES", {"pos": ((x0, y0), (x1, y1))}).draw(shader)


def _draw_diamond(
    shader, cx: float, cy: float, r: float, fill: Tuple[float, float, float, float], outline: Optional[Tuple[float, float, float, float]] = None
) -> None:
    pts = ((cx, cy + r), (cx + r, cy), (cx, cy - r), (cx - r, cy))
    tris = (pts[0], pts[1], pts[2], pts[0], pts[2], pts[3])
    shader.bind()
    shader.uniform_float("color", fill)
    batch_for_shader(shader, "TRIS", {"pos": tris}).draw(shader)
    if outline is not None:
        lines = (pts[0], pts[1], pts[1], pts[2], pts[2], pts[3], pts[3], pts[0])
        gpu.state.line_width_set(1.4)
        shader.uniform_float("color", outline)
        batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)


def _draw_triangle_up(
    shader, cx: float, cy: float, r: float, fill: Tuple[float, float, float, float], outline: Optional[Tuple[float, float, float, float]] = None
) -> None:
    pts = ((cx, cy + r), (cx + r * 0.92, cy - r * 0.8), (cx - r * 0.92, cy - r * 0.8))
    shader.bind()
    shader.uniform_float("color", fill)
    batch_for_shader(shader, "TRIS", {"pos": pts}).draw(shader)
    if outline is not None:
        lines = (pts[0], pts[1], pts[1], pts[2], pts[2], pts[0])
        gpu.state.line_width_set(1.3)
        shader.uniform_float("color", outline)
        batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)


def _draw_trapezoid(
    shader,
    x0: float,
    x1: float,
    x_in: float,
    x_out: float,
    y_bot: float,
    y_top: float,
    fill: Tuple[float, float, float, float],
    outline: Tuple[float, float, float, float],
) -> None:
    p0 = (x0, y_bot)
    p1 = (x_in, y_top)
    p2 = (x_out, y_top)
    p3 = (x1, y_bot)
    tris = (p0, p1, p2, p0, p2, p3)
    shader.bind()
    shader.uniform_float("color", fill)
    batch_for_shader(shader, "TRIS", {"pos": tris}).draw(shader)
    lines = (p0, p1, p1, p2, p2, p3, p3, p0)
    gpu.state.line_width_set(1.4)
    shader.uniform_float("color", outline)
    batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)


def _draw_text(
    x: float, y: float, text: str, size_px: int, color: Tuple[float, float, float, float]
) -> Tuple[float, float]:
    font_id = 0
    blf.size(font_id, max(9, int(round(size_px))))
    blf.color(font_id, color[0], color[1], color[2], color[3])
    blf.position(font_id, x, y, 0)
    blf.draw(font_id, text)
    return blf.dimensions(font_id, text)


def _iter_scene_fcurves(scene):
    """Yields all F-Curves on Scene across Blender 3.6-4.3 and 4.4+/5.x Slotted Actions."""
    ad = scene.animation_data
    if ad is None or ad.action is None:
        return
    action = ad.action
    fcurves = None
    if hasattr(action, "layers") and hasattr(action, "slots"):
        slot = getattr(ad, "action_slot", None) or next(
            (sl for sl in action.slots if sl.target_id_type == "SCENE"), None
        )
        if slot is not None and len(action.layers) > 0 and len(action.layers[0].strips) > 0:
            cbag = action.layers[0].strips[0].channelbag(slot)
            if cbag is not None:
                fcurves = cbag.fcurves
    else:
        fcurves = action.fcurves

    if fcurves is None:
        return
    for fc in fcurves:
        yield fc


def _iter_scene_feel_fcurves(scene):
    """Yields all Motion Feel F-Curves on Scene across Blender 3.6-4.3 and 4.4+/5.x Slotted Actions."""
    valid_paths = set()
    for k in _FEEL_AXIS_KEYS:
        valid_paths.add(f"inbetweener_settings.{k}")
        valid_paths.add(f"inbetweener_settings.use_{k}")
    for fc in _iter_scene_fcurves(scene):
        if fc.data_path in valid_paths:
            yield fc


def _find_foot_ik_fcurve(scene):
    """Returns the Scene F-Curve for inbetweener_settings.foot_ik_weight, or None."""
    for fc in _iter_scene_fcurves(scene):
        if fc.data_path == "inbetweener_settings.foot_ik_weight":
            return fc
    return None


def _collect_foot_ik_keyframes(scene) -> List[Tuple[int, float]]:
    fc = _find_foot_ik_fcurve(scene)
    if fc is None:
        return []
    pts = [(int(round(kp.co.x)), max(0.0, min(1.0, float(kp.co.y)))) for kp in fc.keyframe_points]
    pts.sort(key=lambda t: t[0])
    return pts


def _edit_foot_ik_keyframe(
    scene, old_frame: int, new_frame: int, new_val: Optional[float] = None
) -> bool:
    fc = _find_foot_ik_fcurve(scene)
    if fc is None:
        return False
    dx = float(new_frame - old_frame)
    changed = False
    for kp in fc.keyframe_points:
        if int(round(kp.co.x)) == old_frame:
            if dx != 0.0:
                kp.co.x += dx
                kp.handle_left.x += dx
                kp.handle_right.x += dx
                changed = True
            if new_val is not None:
                clamped_v = max(0.0, min(1.0, float(new_val)))
                dy = clamped_v - float(kp.co.y)
                if abs(dy) > 1e-4:
                    kp.co.y = clamped_v
                    kp.handle_left.y += dy
                    kp.handle_right.y += dy
                    changed = True
    if changed:
        fc.update()
    return changed


def _delete_foot_ik_keyframe(scene, frame: int) -> bool:
    fc = _find_foot_ik_fcurve(scene)
    if fc is None:
        return False
    to_remove = [kp for kp in fc.keyframe_points if int(round(kp.co.x)) == frame]
    for kp in reversed(to_remove):
        fc.keyframe_points.remove(kp)
    if to_remove:
        fc.update()
        return True
    return False


def _ik_val_to_y(val: float, y_track: float, track_h: float, ui_scale: float) -> float:
    pad = 4.5 * ui_scale
    uh = max(4.0, track_h - 2.0 * pad)
    t = max(0.0, min(1.0, float(val)))
    return y_track + pad + t * uh


def _y_to_ik_val(y: float, y_track: float, track_h: float, ui_scale: float) -> float:
    pad = 4.5 * ui_scale
    uh = max(4.0, track_h - 2.0 * pad)
    return round(max(0.0, min(1.0, (y - (y_track + pad)) / uh)), 2)


def _collect_feel_keyframe_frames(scene) -> List[int]:
    """Returns sorted unique integer frames that hold at least one Motion Feel keyframe."""
    frames = set()
    for fc in _iter_scene_feel_fcurves(scene):
        for kp in fc.keyframe_points:
            frames.add(int(round(kp.co.x)))
    return sorted(frames)


def _move_feel_keyframes(scene, old_frame: int, new_frame: int) -> None:
    """Shifts all Motion Feel keyframes at old_frame to new_frame (preserving handle offsets)."""
    if old_frame == new_frame:
        return
    delta = float(new_frame - old_frame)
    for fc in _iter_scene_feel_fcurves(scene):
        changed = False
        for kp in fc.keyframe_points:
            if int(round(kp.co.x)) == old_frame:
                kp.co.x += delta
                kp.handle_left.x += delta
                kp.handle_right.x += delta
                changed = True
        if changed:
            fc.update()


def _collect_feel_axis_keyframes(scene) -> Dict[str, List[Tuple[int, float]]]:
    """Returns {axis_key: [(frame, value), ...]} for each of the 12 Motion Feel axes."""
    result: Dict[str, List[Tuple[int, float]]] = {k: [] for k in _FEEL_AXIS_KEYS}
    path_to_axis = {f"inbetweener_settings.{k}": k for k in _FEEL_AXIS_KEYS}
    for fc in _iter_scene_feel_fcurves(scene):
        axis = path_to_axis.get(fc.data_path)
        if axis is None:
            continue
        pts = [(int(round(kp.co.x)), float(kp.co.y)) for kp in fc.keyframe_points]
        pts.sort(key=lambda t: t[0])
        result[axis] = pts
    return result


def _draw_polyline(
    shader, pts: List[Tuple[float, float]], color: Tuple[float, float, float, float], width: float = 1.5
) -> None:
    if len(pts) < 2:
        return
    segs = []
    for i in range(len(pts) - 1):
        segs.append(pts[i])
        segs.append(pts[i + 1])
    gpu.state.line_width_set(width)
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "LINES", {"pos": segs}).draw(shader)


def _feel_val_to_y(val: float, sy: float, sub_h: float, ui_scale: float) -> float:
    pad = 3.5 * ui_scale
    uh = max(4.0, sub_h - 2.0 * pad)
    t = (max(-2.5, min(2.5, float(val))) + 2.5) / 5.0
    return sy + pad + t * uh


def _y_to_feel_val(y: float, sy: float, sub_h: float, ui_scale: float) -> float:
    pad = 3.5 * ui_scale
    uh = max(4.0, sub_h - 2.0 * pad)
    t = max(0.0, min(1.0, (y - (sy + pad)) / uh))
    return round(-2.5 + t * 5.0, 2)


def _collect_feel_axis_fcurves(scene) -> Dict[str, object]:
    """Returns {axis_key: fcurve} for each of the 12 Motion Feel axes that has an F-Curve."""
    result: Dict[str, object] = {}
    path_to_axis = {f"inbetweener_settings.{k}": k for k in _FEEL_AXIS_KEYS}
    for fc in _iter_scene_feel_fcurves(scene):
        axis = path_to_axis.get(fc.data_path)
        if axis is not None:
            result[axis] = fc
    return result


def _edit_single_feel_keyframe(
    scene, axis: str, old_frame: int, new_frame: int, new_val: Optional[float] = None
) -> bool:
    """Shifts a single Motion Feel axis keyframe in time (X) and optionally intensity (Y)."""
    target_path = f"inbetweener_settings.{axis}"
    dx = float(new_frame - old_frame)
    edited = False
    for fc in _iter_scene_feel_fcurves(scene):
        if fc.data_path != target_path:
            continue
        changed = False
        for kp in fc.keyframe_points:
            if int(round(kp.co.x)) == old_frame:
                if dx != 0.0:
                    kp.co.x += dx
                    kp.handle_left.x += dx
                    kp.handle_right.x += dx
                    changed = True
                if new_val is not None:
                    clamped_v = max(-2.5, min(2.5, float(new_val)))
                    dy = clamped_v - float(kp.co.y)
                    if abs(dy) > 1e-4:
                        kp.co.y = clamped_v
                        kp.handle_left.y += dy
                        kp.handle_right.y += dy
                        changed = True
        if changed:
            fc.update()
            edited = True
    return edited


def _move_single_feel_keyframe(scene, axis: str, old_frame: int, new_frame: int) -> None:
    """Shifts a single Motion Feel axis keyframe from old_frame to new_frame."""
    _edit_single_feel_keyframe(scene, axis, old_frame, new_frame, new_val=None)


def _delete_feel_keyframes(scene, frame: int) -> bool:
    """Deletes all Motion Feel keyframes at the given integer frame."""
    removed = False
    for fc in _iter_scene_feel_fcurves(scene):
        to_remove = [kp for kp in fc.keyframe_points if int(round(kp.co.x)) == frame]
        for kp in reversed(to_remove):
            fc.keyframe_points.remove(kp)
            removed = True
        if to_remove:
            fc.update()
    return removed


def _delete_single_feel_keyframe(scene, axis: str, frame: int) -> bool:
    """Deletes the keyframe at `frame` on a single Motion Feel axis F-Curve."""
    target_path = f"inbetweener_settings.{axis}"
    removed = False
    for fc in _iter_scene_feel_fcurves(scene):
        if fc.data_path != target_path:
            continue
        to_remove = [kp for kp in fc.keyframe_points if int(round(kp.co.x)) == frame]
        for kp in reversed(to_remove):
            fc.keyframe_points.remove(kp)
            removed = True
        if to_remove:
            fc.update()
    return removed


def _pose_world_hip_xy(arm_obj) -> Optional[Tuple[float, float]]:
    """Returns approximate world (x, y) of an armature's Hips bone (or object origin) for speed pills."""
    if arm_obj is None:
        return None
    try:
        pb = arm_obj.pose.bones.get("Hips") or (arm_obj.pose.bones[0] if len(arm_obj.pose.bones) > 0 else None)
        if pb is not None:
            wh = arm_obj.matrix_world @ pb.head
            return (float(wh.x), float(wh.y))
        return (float(arm_obj.location.x), float(arm_obj.location.y))
    except Exception:
        return None


def _compute_layout(region, ui_scale: float, feel_expanded: bool = False) -> dict:
    """Computes responsive bottom-docked HUD geometry in 3D Viewport region pixels."""
    rw, rh = float(region.width), float(region.height)
    pad_outer = 14.0 * ui_scale
    # Leave comfortable side margins so T-panel / N-panel don't overlap the HUD.
    hud_w = min(max(440.0 * ui_scale, rw - 90.0 * ui_scale), 940.0 * ui_scale)
    hud_w = min(hud_w, max(260.0, rw - 2.0 * pad_outer))

    header_h = 28.0 * ui_scale
    ruler_h = 22.0 * ui_scale
    track_h = 28.0 * ui_scale
    footer_pad = 8.0 * ui_scale
    num_sub = len(_FEEL_AXIS_KEYS) if feel_expanded else 0
    sub_h = 22.0 * ui_scale if feel_expanded else 0.0
    if feel_expanded:
        max_sub_total = max(120.0, rh - (header_h + ruler_h + 5.0 * track_h + footer_pad + 56.0 * ui_scale))
        sub_h = min(sub_h, max_sub_total / float(len(_FEEL_AXIS_KEYS)))
    sub_total_h = num_sub * sub_h
    hud_h = header_h + ruler_h + 5.0 * track_h + sub_total_h + footer_pad

    x0 = 0.5 * (rw - hud_w)
    y0 = max(12.0 * ui_scale, 16.0 * ui_scale)
    label_w = 82.0 * ui_scale
    track_x0 = x0 + label_w + 8.0 * ui_scale
    track_x1 = x0 + hud_w - 14.0 * ui_scale

    y_sub_base = y0 + footer_pad
    y_feel = y_sub_base + sub_total_h
    y_foot_ik = y_feel + track_h
    y_path = y_foot_ik + track_h
    y_guides = y_path + track_h
    y_poses = y_guides + track_h
    y_ruler = y_poses + track_h
    y_header = y_ruler + ruler_h

    return {
        "x0": x0, "y0": y0, "w": hud_w, "h": hud_h,
        "header_h": header_h, "ruler_h": ruler_h, "track_h": track_h,
        "sub_h": sub_h, "feel_expanded": feel_expanded,
        "label_w": label_w, "track_x0": track_x0, "track_x1": track_x1,
        "y_tracks_bottom": y_sub_base,
        "y_feel": y_feel, "y_foot_ik": y_foot_ik, "y_path": y_path, "y_guides": y_guides,
        "y_poses": y_poses, "y_ruler": y_ruler, "y_header": y_header,
        "ui_scale": ui_scale,
    }


def _frame_to_x(frame: float, f_start: int, f_end: int, lay: dict) -> float:
    span = max(1, f_end - f_start)
    t = max(0.0, min(1.0, (float(frame) - float(f_start)) / float(span)))
    return lay["track_x0"] + t * (lay["track_x1"] - lay["track_x0"])


def _x_to_frame(x: float, f_start: int, f_end: int, lay: dict) -> int:
    span_px = max(1.0, lay["track_x1"] - lay["track_x0"])
    t = max(0.0, min(1.0, (x - lay["track_x0"]) / span_px))
    return int(round(f_start + t * (f_end - f_start)))


def _draw_timing_strip_overlay() -> None:
    """POST_PIXEL draw callback rendering the 4-track interactive Timing Strip HUD."""
    if not bpy.app.driver_namespace.get(_HUD_ACTIVE_KEY, False):
        return
    context = bpy.context
    area = getattr(context, "area", None)
    region = getattr(context, "region", None)
    scene = getattr(context, "scene", None)
    if area is None or region is None or scene is None or region.width < 300 or region.height < 180:
        return
    # Draw ONLY in the single 3D Viewport that activated the HUD (not duplicate viewports in Animation workspace).
    owner_ptr = _HUD_STATE.get("area_ptr", 0)
    if owner_ptr and area.as_pointer() != owner_ptr:
        return
    s = getattr(scene, "inbetweener_settings", None)
    if s is None:
        return

    try:
        ui_scale = 1.0
        prefs = getattr(context, "preferences", None)
        if prefs is not None and hasattr(prefs, "system"):
            ui_scale = max(0.75, min(2.0, float(getattr(prefs.system, "ui_scale", 1.0))))

        feel_expanded = bool(_HUD_STATE.get("feel_expanded", False))
        lay = _compute_layout(region, ui_scale, feel_expanded=feel_expanded)
        _HUD_STATE["rect"] = (lay["x0"], lay["y0"], lay["w"], lay["h"])
        hitboxes: List[dict] = []
        buttons: List[dict] = []

        f_start = int(s.clip_start)
        f_end = max(f_start + 1, int(s.clip_end))
        fps = float(scene.render.fps or 30.0)
        cur_f = int(scene.frame_current)
        hover = _HUD_STATE.get("hover")
        drag = _HUD_STATE.get("drag")

        shader = _get_2d_shader()
        gpu.state.blend_set("ALPHA")

        # 1. Outer drop shadow + dark translucent panel + subtle border.
        _draw_rect(shader, lay["x0"] + 3.0, lay["y0"] - 3.0, lay["w"], lay["h"], (0.0, 0.0, 0.0, 0.42))
        _draw_rect(shader, lay["x0"], lay["y0"], lay["w"], lay["h"], (0.11, 0.12, 0.14, 0.90))
        _draw_rect(shader, lay["x0"], lay["y_header"], lay["w"], lay["header_h"], (0.14, 0.15, 0.18, 0.95))
        _draw_rect_outline(shader, lay["x0"], lay["y0"], lay["w"], lay["h"], (0.28, 0.31, 0.37, 0.92), width=1.2)

        # Alternating track lane backgrounds & left track labels.
        track_defs = [
            ("Poses",  lay["y_poses"],  (0.30, 0.64, 1.00, 1.0)),
            ("Guides", lay["y_guides"], (0.18, 0.83, 0.75, 1.0)),
            ("Path",    lay["y_path"],    (0.96, 0.69, 0.25, 1.0)),
            ("Foot IK", lay["y_foot_ik"], (0.76, 0.44, 0.98, 1.0)),
            ("Feel",    lay["y_feel"],    (0.96, 0.62, 0.05, 1.0)),
        ]
        for idx, (t_name, ty, t_col) in enumerate(track_defs):
            bg = (0.13, 0.14, 0.17, 0.75) if idx % 2 == 0 else (0.10, 0.11, 0.13, 0.75)
            _draw_rect(shader, lay["x0"] + 1.0, ty, lay["w"] - 2.0, lay["track_h"], bg)
            _draw_line(shader, lay["x0"] + 1.0, ty, lay["x0"] + lay["w"] - 1.0, ty, (0.20, 0.22, 0.26, 0.65), 1.0)
            _draw_rect(shader, lay["x0"] + 5.0, ty + 5.0 * ui_scale, 3.0 * ui_scale, lay["track_h"] - 10.0 * ui_scale, t_col)
            _draw_text(lay["x0"] + 13.0 * ui_scale, ty + 7.5 * ui_scale, t_name, int(11 * ui_scale), (0.84, 0.87, 0.92, 0.95))

        if feel_expanded:
            sub_h = lay["sub_h"]
            for a_idx in range(len(_FEEL_AXIS_KEYS)):
                sy = lay["y_feel"] - (a_idx + 1) * sub_h
                s_bg = (0.11, 0.12, 0.14, 0.82) if a_idx % 2 == 0 else (0.09, 0.10, 0.12, 0.82)
                _draw_rect(shader, lay["x0"] + 1.0, sy, lay["w"] - 2.0, sub_h, s_bg)
                _draw_line(shader, lay["x0"] + 1.0, sy, lay["x0"] + lay["w"] - 1.0, sy, (0.18, 0.20, 0.24, 0.55), 1.0)

        # Divider between label column and timeline area.
        _draw_line(
            shader,
            lay["track_x0"] - 4.0 * ui_scale,
            lay["y_tracks_bottom"],
            lay["track_x0"] - 4.0 * ui_scale,
            lay["y_header"],
            (0.24, 0.26, 0.31, 0.85),
            1.0,
        )

        # 2. Regen Range Overlay (Green rectangular outline, no fill, with left/right resize arrows).
        if s.use_regen_range:
            rx0 = _frame_to_x(s.regen_start, f_start, f_end, lay)
            rx1 = _frame_to_x(s.regen_end, f_start, f_end, lay)
            band_y0 = lay["y_tracks_bottom"]
            band_h = lay["y_ruler"] - band_y0
            _draw_rect_outline(shader, rx0, band_y0, max(2.0, rx1 - rx0), band_h, (0.20, 0.88, 0.45, 0.92), width=2.0)

            # Small left/right resize arrows on the range edges so users know they can drag to edit.
            ry_mid = band_y0 + 0.5 * band_h
            aw = 6.5 * ui_scale
            ah = 5.0 * ui_scale
            l_active = (
                (drag is not None and drag.get("kind") == "regen_start")
                or (hover is not None and hover.get("kind") == "regen_start")
            )
            r_active = (
                (drag is not None and drag.get("kind") == "regen_end")
                or (hover is not None and hover.get("kind") == "regen_end")
            )
            l_col = (0.55, 1.0, 0.72, 1.0) if l_active else (0.20, 0.88, 0.45, 0.95)
            r_col = (0.55, 1.0, 0.72, 1.0) if r_active else (0.20, 0.88, 0.45, 0.95)
            # Left arrow (<) pointing outward on left edge
            l_tri = ((rx0 - aw - 1.5 * ui_scale, ry_mid), (rx0 - 1.0 * ui_scale, ry_mid + ah), (rx0 - 1.0 * ui_scale, ry_mid - ah))
            shader.bind()
            shader.uniform_float("color", l_col)
            batch_for_shader(shader, "TRIS", {"pos": l_tri}).draw(shader)
            # Right arrow (>) pointing outward on right edge
            r_tri = ((rx1 + aw + 1.5 * ui_scale, ry_mid), (rx1 + 1.0 * ui_scale, ry_mid + ah), (rx1 + 1.0 * ui_scale, ry_mid - ah))
            shader.uniform_float("color", r_col)
            batch_for_shader(shader, "TRIS", {"pos": r_tri}).draw(shader)

            hitboxes.append({
                "kind": "regen_start", "x0": rx0 - aw - 4.0, "x1": rx0 + 6.0,
                "y0": band_y0, "y1": lay["y_ruler"],
                "label": f"Regen Start • F{s.regen_start} • Drag edge",
            })
            hitboxes.append({
                "kind": "regen_end", "x0": rx1 - 6.0, "x1": rx1 + aw + 4.0,
                "y0": band_y0, "y1": lay["y_ruler"],
                "label": f"Regen End • F{s.regen_end} • Drag edge",
            })

        # 3. Ruler ticks & frame labels.
        span = max(1, f_end - f_start)
        step_f = 5 if span <= 40 else (10 if span <= 100 else (15 if span <= 180 else 30))
        tick_frames = [f_start] + [f for f in range(((f_start // step_f) + 1) * step_f, f_end, step_f)] + [f_end]
        for tf in tick_frames:
            tx = _frame_to_x(tf, f_start, f_end, lay)
            _draw_line(shader, tx, lay["y_ruler"], tx, lay["y_ruler"] + 5.0 * ui_scale, (0.50, 0.54, 0.62, 0.85), 1.0)
            _draw_line(shader, tx, lay["y_tracks_bottom"], tx, lay["y_ruler"], (0.22, 0.24, 0.29, 0.30), 1.0)
            _draw_text(tx - 6.0 * ui_scale, lay["y_ruler"] + 7.0 * ui_scale, str(tf), int(10 * ui_scale), (0.68, 0.72, 0.80, 0.90))

        # Ruler hitbox for playhead scrubbing.
        hitboxes.append({
            "kind": "ruler", "x0": lay["track_x0"] - 4.0, "x1": lay["track_x1"] + 4.0,
            "y0": lay["y_ruler"], "y1": lay["y_header"],
            "label": "Drag to scrub Playhead",
        })

        # 4. Track 1: POSES (Start, In-Betweens, End + live m/s segment speed pills).
        py = lay["y_poses"] + 0.5 * lay["track_h"]
        pose_nodes: List[Tuple[int, str, Optional[Tuple[float, float]], Optional[int]]] = []
        pose_nodes.append((f_start, "Start", _pose_world_hip_xy(s.start_armature), None))
        for idx, item in enumerate(s.inbetweens):
            if item.armature is None and not item.snapshot_json:
                continue
            mf = max(f_start + 1, min(f_end - 1, int(item.frame)))
            nm = item.armature.name if item.armature is not None else (item.snapshot_label or f"InB_{idx+1}")
            pose_nodes.append((mf, nm, _pose_world_hip_xy(item.armature), idx))
        pose_nodes.append((f_end, "End", _pose_world_hip_xy(s.end_armature), None))
        pose_nodes.sort(key=lambda t: t[0])

        # Draw connecting line + segment speed pills between consecutive poses.
        if len(pose_nodes) >= 2:
            x_first = _frame_to_x(pose_nodes[0][0], f_start, f_end, lay)
            x_last = _frame_to_x(pose_nodes[-1][0], f_start, f_end, lay)
            _draw_line(shader, x_first, py, x_last, py, (0.30, 0.64, 1.0, 0.45), 2.0)

            for i in range(len(pose_nodes) - 1):
                f_a, _, xy_a, _ = pose_nodes[i]
                f_b, _, xy_b, _ = pose_nodes[i + 1]
                df = max(1, f_b - f_a)
                xa = _frame_to_x(f_a, f_start, f_end, lay)
                xb = _frame_to_x(f_b, f_start, f_end, lay)
                seg_w = xb - xa
                if xy_a is not None and xy_b is not None and seg_w > 54.0 * ui_scale:
                    dist_m = math.hypot(xy_b[0] - xy_a[0], xy_b[1] - xy_a[1])
                    spd = dist_m / (df / max(fps, 1.0))
                    if df < 6 or spd > 4.5:
                        pill_col = (0.85, 0.26, 0.26, 0.85)
                    elif spd > 2.2:
                        pill_col = (0.82, 0.56, 0.16, 0.85)
                    else:
                        pill_col = (0.16, 0.44, 0.62, 0.82)
                    spd_txt = f"{spd:.1f} m/s"
                    blf.size(0, int(9 * ui_scale))
                    tw, th = blf.dimensions(0, spd_txt)
                    pw = tw + 10.0 * ui_scale
                    ph = 14.0 * ui_scale
                    mx = 0.5 * (xa + xb) - 0.5 * pw
                    my = py - 0.5 * ph
                    _draw_rect(shader, mx, my, pw, ph, pill_col)
                    _draw_text(mx + 5.0 * ui_scale, my + 3.0 * ui_scale, spd_txt, int(9 * ui_scale), (0.97, 0.98, 1.0, 1.0))

        # Draw pose diamonds (Start, In-Betweens, End — all selectable & draggable!).
        r_d = 6.5 * ui_scale
        for pf, pname, _, inb_idx in pose_nodes:
            px = _frame_to_x(pf, f_start, f_end, lay)
            is_start = (inb_idx is None and pname == "Start")
            is_end = (inb_idx is None and pname == "End")
            kind = "start_pose" if is_start else ("end_pose" if is_end else "inbetween")
            is_sel = (inb_idx is not None and inb_idx == s.active_inbetween_idx)
            is_hov = (
                hover is not None
                and hover.get("kind") == kind
                and (inb_idx is None or hover.get("index") == inb_idx)
            )
            fill = (0.55, 0.82, 1.0, 1.0) if (is_sel or is_hov) else ((0.30, 0.64, 1.0, 1.0) if inb_idx is not None else (0.24, 0.50, 0.82, 0.95))
            out_c = (1.0, 1.0, 1.0, 1.0) if (is_sel or is_hov) else (0.10, 0.14, 0.20, 1.0)
            _draw_diamond(shader, px, py, r_d if inb_idx is not None else r_d * 0.9, fill, out_c)
            hb = {
                "kind": kind,
                "x0": px - r_d - 4.0, "x1": px + r_d + 4.0,
                "y0": lay["y_poses"], "y1": lay["y_poses"] + lay["track_h"],
                "label": f"{pname} • F{pf} • Click to select / Drag to retime",
            }
            if inb_idx is not None:
                hb["index"] = inb_idx
            hitboxes.append(hb)

        # 5. Track 2: GUIDES (3D Effector Handle trapezoids with Ease-In/Out ramps & visual Weight height).
        gy_bot = lay["y_guides"] + 3.5 * ui_scale
        gy_max = lay["y_guides"] + lay["track_h"] - 3.5 * ui_scale
        for h_idx, h in enumerate(s.handles):
            if not h.enabled:
                continue
            hs = max(f_start, min(f_end, int(h.frame_start)))
            he = max(hs + 1, min(f_end, int(h.frame_end)))
            h_in = min(he, hs + max(0, int(h.ease_in)))
            h_out = max(h_in, he - max(0, int(h.ease_out)))
            h_w = max(0.0, min(1.0, float(h.weight)))
            gy_top = gy_bot + max(0.10, h_w) * (gy_max - gy_bot)
            x0_h = _frame_to_x(hs, f_start, f_end, lay)
            x1_h = _frame_to_x(he, f_start, f_end, lay)
            xin_h = _frame_to_x(h_in, f_start, f_end, lay)
            xout_h = _frame_to_x(h_out, f_start, f_end, lay)
            is_sel = (h_idx == s.active_handle_idx)
            w_hov = (
                (hover is not None and hover.get("kind") == "handle_weight" and hover.get("index") == h_idx)
                or (drag is not None and drag.get("kind") == "handle_weight" and drag.get("index") == h_idx)
            )
            fill = (0.18, 0.83, 0.75, 0.42 if is_sel else 0.28)
            out_c = (0.35, 0.96, 0.88, 1.0) if is_sel else (0.18, 0.83, 0.75, 0.85)
            _draw_trapezoid(shader, x0_h, x1_h, xin_h, xout_h, gy_bot, gy_top, fill, out_c)
            # Highlighted top weight line + small up/down arrows so users know they can drag vertically for Weight.
            w_col = (1.0, 1.0, 1.0, 1.0) if w_hov else (0.55, 1.0, 0.94, 0.95)
            _draw_line(shader, xin_h, gy_top, xout_h, gy_top, w_col, 2.4 if w_hov else 1.8)
            wx_mid = 0.5 * (xin_h + xout_h)
            if (xout_h - xin_h) >= 10.0 * ui_scale:
                aw_g = 3.2 * ui_scale
                ah_g = 3.0 * ui_scale
                up_tri = ((wx_mid, gy_top + ah_g + 1.5 * ui_scale), (wx_mid - aw_g, gy_top + 1.2 * ui_scale), (wx_mid + aw_g, gy_top + 1.2 * ui_scale))
                dn_tri = ((wx_mid, gy_top - ah_g - 1.5 * ui_scale), (wx_mid - aw_g, gy_top - 1.2 * ui_scale), (wx_mid + aw_g, gy_top - 1.2 * ui_scale))
                shader.bind()
                shader.uniform_float("color", w_col)
                batch_for_shader(shader, "TRIS", {"pos": up_tri + dn_tri}).draw(shader)
            eff_short = str(h.effector).upper().replace("LEFT_", "L.").replace("RIGHT_", "R.").replace("_", " ").title()
            if (x1_h - x0_h) > 36.0 * ui_scale:
                _draw_text(0.5 * (x0_h + x1_h) - 16.0 * ui_scale, gy_bot + 3.0 * ui_scale, eff_short, int(9 * ui_scale), (0.94, 1.0, 0.98, 1.0))

            # Left edge, right edge, top weight edge, and body hitboxes.
            hitboxes.append({
                "kind": "handle_start", "index": h_idx,
                "x0": x0_h - 6.0, "x1": x0_h + 6.0,
                "y0": lay["y_guides"], "y1": lay["y_guides"] + lay["track_h"],
                "label": f"{eff_short} Start • F{hs} • Drag edge",
            })
            hitboxes.append({
                "kind": "handle_end", "index": h_idx,
                "x0": x1_h - 6.0, "x1": x1_h + 6.0,
                "y0": lay["y_guides"], "y1": lay["y_guides"] + lay["track_h"],
                "label": f"{eff_short} End • F{he} • Drag edge",
            })
            hitboxes.append({
                "kind": "handle_weight", "index": h_idx,
                "x0": x0_h + 6.0, "x1": max(x0_h + 7.0, x1_h - 6.0),
                "y0": gy_top - 4.5 * ui_scale, "y1": gy_top + 4.5 * ui_scale,
                "label": f"{eff_short} Weight • {h_w:.2f} • Drag up/down",
            })
            hitboxes.append({
                "kind": "handle_move", "index": h_idx,
                "x0": x0_h + 6.0, "x1": max(x0_h + 7.0, x1_h - 6.0),
                "y0": lay["y_guides"], "y1": lay["y_guides"] + lay["track_h"],
                "label": f"{eff_short} • F{hs}-F{he} (W:{h_w:.2f}) • Drag slide / Top edge weight",
            })

        # 6. Track 3: PATH (Path Timing Markers + Hold bars).
        pty = lay["y_path"] + 0.5 * lay["track_h"]
        for m_idx, mk in enumerate(s.path_markers):
            if not mk.enabled:
                continue
            mf = max(f_start, min(f_end, int(mk.frame)))
            mx = _frame_to_x(mf, f_start, f_end, lay)
            hold_f = max(0, int(mk.hold_frames))
            if hold_f > 0:
                mx_end = _frame_to_x(min(f_end, mf + hold_f), f_start, f_end, lay)
                _draw_rect(shader, mx, pty - 3.5 * ui_scale, max(2.0, mx_end - mx), 7.0 * ui_scale, (0.96, 0.69, 0.25, 0.55))
            is_sel = (m_idx == s.active_path_marker_idx)
            _draw_triangle_up(
                shader, mx, pty, 6.5 * ui_scale,
                (1.0, 0.80, 0.35, 1.0) if is_sel else (0.96, 0.69, 0.25, 0.95),
                (1.0, 1.0, 1.0, 1.0) if is_sel else (0.18, 0.13, 0.05, 1.0),
            )
            hitboxes.append({
                "kind": "path_marker", "index": m_idx,
                "x0": mx - 8.0, "x1": mx + 8.0,
                "y0": lay["y_path"], "y1": lay["y_path"] + lay["track_h"],
                "label": f"Path Marker • F{mf} ({int(round(mk.progress*100))}%" + (f", Hold {hold_f}f" if hold_f else "") + ") • Drag to retime",
            })

        # 6b. Track 4: FOOT IK (Keyable Foot-Lock IK Weight [0.0..1.0] curve + 2D draggable keyframes + "+Key").
        ik_y = lay["y_foot_ik"]
        ik_h = lay["track_h"]
        ik_on = bool(s.foot_ik)
        ik_fc = _find_foot_ik_fcurve(scene)
        ik_kfs = _collect_foot_ik_keyframes(scene)
        y_ik_zero = _ik_val_to_y(0.0, ik_y, ik_h, ui_scale)
        _draw_line(shader, lay["track_x0"], y_ik_zero, lay["track_x1"], y_ik_zero, (0.28, 0.30, 0.36, 0.35), 1.0)
        if ik_fc is not None and len(ik_kfs) >= 2:
            n_samples = min(90, max(20, f_end - f_start + 1))
            ik_pts = []
            for si in range(n_samples):
                sf = f_start + (float(si) / float(n_samples - 1)) * float(f_end - f_start)
                sv = max(0.0, min(1.0, float(ik_fc.evaluate(sf))))
                ik_pts.append((_frame_to_x(sf, f_start, f_end, lay), _ik_val_to_y(sv, ik_y, ik_h, ui_scale)))
            _draw_polyline(shader, ik_pts, (0.80, 0.48, 1.0, 0.92) if ik_on else (0.50, 0.40, 0.58, 0.45), width=1.8)
        else:
            flat_v = ik_kfs[0][1] if len(ik_kfs) == 1 else float(getattr(s, "foot_ik_weight", 1.0))
            flat_y = _ik_val_to_y(flat_v if ik_on else 0.0, ik_y, ik_h, ui_scale)
            _draw_line(
                shader, lay["track_x0"], flat_y, lay["track_x1"], flat_y,
                (0.76, 0.44, 0.98, 0.45) if ik_on else (0.45, 0.40, 0.50, 0.25),
                1.4,
            )
        for kf, kval in ik_kfs:
            if kf < f_start or kf > f_end:
                continue
            kx = _frame_to_x(kf, f_start, f_end, lay)
            ky = _ik_val_to_y(kval, ik_y, ik_h, ui_scale)
            is_cur = (kf == cur_f)
            is_hov = (hover is not None and hover.get("kind") == "foot_ik_key" and hover.get("frame") == kf)
            _draw_diamond(
                shader, kx, ky, 5.8 * ui_scale,
                (0.90, 0.65, 1.0, 1.0) if (is_cur or is_hov) else ((0.76, 0.44, 0.98, 0.95) if ik_on else (0.52, 0.44, 0.60, 0.70)),
                (1.0, 1.0, 1.0, 1.0) if (is_cur or is_hov) else (0.16, 0.08, 0.22, 1.0),
            )
            hitboxes.append({
                "kind": "foot_ik_key", "frame": kf, "val": kval,
                "x0": kx - 7.5, "x1": kx + 7.5,
                "y0": ky - 7.5, "y1": ky + 7.5,
                "label": f"Foot IK • F{kf} ({kval:.2f}) • Drag 2D / MMB Delete",
                "delete_label": f"Foot IK key @ F{kf}",
            })
        # Small "+Key" button inside the Foot IK label cell.
        ikb_w = 28.0 * ui_scale
        ikb_h = 16.0 * ui_scale
        ikb_x = lay["x0"] + lay["label_w"] - ikb_w - 2.0 * ui_scale
        ikb_y = ik_y + 0.5 * (ik_h - ikb_h)
        _draw_rect(shader, ikb_x, ikb_y, ikb_w, ikb_h, (0.58, 0.30, 0.78, 0.85))
        _draw_text(ikb_x + 3.5 * ui_scale, ikb_y + 3.5 * ui_scale, "+Key", int(9 * ui_scale), (1.0, 0.96, 1.0, 1.0))
        buttons.append({"action": "key_foot_ik", "x0": ikb_x, "x1": ikb_x + ikb_w, "y0": ikb_y, "y1": ikb_y + ikb_h})

        # 7. Track 5: FEEL (Motion Feel F-Curve keyframes + quick "+Key" button).
        fy = lay["y_feel"] + 0.5 * lay["track_h"]
        feel_frames = _collect_feel_keyframe_frames(scene)
        if len(feel_frames) >= 2:
            fx_first = _frame_to_x(feel_frames[0], f_start, f_end, lay)
            fx_last = _frame_to_x(feel_frames[-1], f_start, f_end, lay)
            _draw_line(shader, fx_first, fy, fx_last, fy, (0.96, 0.62, 0.05, 0.45), 1.8)
        for ff in feel_frames:
            if ff < f_start or ff > f_end:
                continue
            fx = _frame_to_x(ff, f_start, f_end, lay)
            is_cur = (ff == cur_f)
            is_hov = (hover is not None and hover.get("kind") == "feel_key" and hover.get("frame") == ff)
            _draw_diamond(
                shader, fx, fy, 6.2 * ui_scale,
                (1.0, 0.78, 0.25, 1.0) if (is_cur or is_hov) else (0.96, 0.62, 0.05, 0.95),
                (1.0, 1.0, 1.0, 1.0) if (is_cur or is_hov) else (0.20, 0.12, 0.02, 1.0),
            )
            hitboxes.append({
                "kind": "feel_key", "frame": ff,
                "x0": fx - 8.0, "x1": fx + 8.0,
                "y0": lay["y_feel"], "y1": lay["y_feel"] + lay["track_h"],
                "label": f"Feel Key • F{ff} • Drag / MMB Delete",
                "delete_label": f"All Feel keys @ F{ff}",
            })

        # Small "+Key" button & expand/collapse 12D toggle inside the Feel label cell.
        kb_w = 28.0 * ui_scale
        kb_h = 16.0 * ui_scale
        kb_x = lay["x0"] + lay["label_w"] - kb_w - 2.0 * ui_scale
        kb_y = lay["y_feel"] + 0.5 * (lay["track_h"] - kb_h)
        _draw_rect(shader, kb_x, kb_y, kb_w, kb_h, (0.85, 0.52, 0.06, 0.85))
        _draw_text(kb_x + 3.5 * ui_scale, kb_y + 3.5 * ui_scale, "+Key", int(9 * ui_scale), (1.0, 0.98, 0.92, 1.0))
        buttons.append({"action": "key_feel", "x0": kb_x, "x1": kb_x + kb_w, "y0": kb_y, "y1": kb_y + kb_h})

        # Expand/collapse 12D indicator arrow on the Feel label ("Feel" area before +Key)
        exp_cx = kb_x - 8.0 * ui_scale
        exp_cy = lay["y_feel"] + 0.5 * lay["track_h"]
        es = 3.8 * ui_scale
        if feel_expanded:
            exp_tri = ((exp_cx - es, exp_cy + es * 0.6), (exp_cx + es, exp_cy + es * 0.6), (exp_cx, exp_cy - es * 0.8))
        else:
            exp_tri = ((exp_cx - es * 0.6, exp_cy + es), (exp_cx + es * 0.8, exp_cy), (exp_cx - es * 0.6, exp_cy - es))
        shader.bind()
        shader.uniform_float("color", (0.98, 0.78, 0.35, 0.95) if feel_expanded else (0.72, 0.76, 0.82, 0.90))
        batch_for_shader(shader, "TRIS", {"pos": exp_tri}).draw(shader)
        buttons.append({
            "action": "toggle_feel_expand",
            "x0": lay["x0"] + 4.0, "x1": kb_x - 2.0,
            "y0": lay["y_feel"], "y1": lay["y_feel"] + lay["track_h"],
        })

        # 7b. Expanded 12D Feel sub-tracks (intensity curves + 2D draggable keyframes per axis).
        if feel_expanded:
            axis_kfs = _collect_feel_axis_keyframes(scene)
            axis_fcs = _collect_feel_axis_fcurves(scene)
            sub_h = lay["sub_h"]
            for a_idx, axis_key in enumerate(_FEEL_AXIS_KEYS):
                sy = lay["y_feel"] - (a_idx + 1) * sub_h
                y_zero = _feel_val_to_y(0.0, sy, sub_h, ui_scale)
                axis_on = bool(getattr(s, f"use_{axis_key}", False))
                bar_col = (0.96, 0.65, 0.12, 0.95) if axis_on else (0.42, 0.38, 0.32, 0.65)
                _draw_rect(shader, lay["x0"] + 11.0 * ui_scale, sy + 4.0 * ui_scale, 2.5 * ui_scale, sub_h - 8.0 * ui_scale, bar_col)
                albl = _FEEL_AXIS_LABELS.get(axis_key, axis_key)
                _draw_text(
                    lay["x0"] + 17.0 * ui_scale, sy + 5.5 * ui_scale, albl,
                    int(9 * ui_scale),
                    (0.86, 0.88, 0.92, 0.95) if axis_on else (0.55, 0.58, 0.64, 0.80),
                )

                # Subtle 0.0 center baseline across the track lane
                _draw_line(shader, lay["track_x0"], y_zero, lay["track_x1"], y_zero, (0.28, 0.30, 0.36, 0.42), 1.0)

                # Draw evaluated intensity curve polyline (or static line if no keyframes)
                fc = axis_fcs.get(axis_key)
                pts = axis_kfs.get(axis_key, [])
                if fc is not None and len(pts) >= 2:
                    n_samples = min(90, max(20, f_end - f_start + 1))
                    curve_pts = []
                    for si in range(n_samples):
                        sf = f_start + (float(si) / float(n_samples - 1)) * float(f_end - f_start)
                        sv = fc.evaluate(sf)
                        curve_pts.append((_frame_to_x(sf, f_start, f_end, lay), _feel_val_to_y(sv, sy, sub_h, ui_scale)))
                    c_col = (0.98, 0.68, 0.14, 0.88) if axis_on else (0.56, 0.46, 0.30, 0.50)
                    _draw_polyline(shader, curve_pts, c_col, width=1.6)
                elif len(pts) == 1:
                    ky_flat = _feel_val_to_y(pts[0][1], sy, sub_h, ui_scale)
                    _draw_line(shader, lay["track_x0"], ky_flat, lay["track_x1"], ky_flat, (0.96, 0.65, 0.12, 0.40 if axis_on else 0.22), 1.2)

                for kf, kval in pts:
                    if kf < f_start or kf > f_end:
                        continue
                    kx = _frame_to_x(kf, f_start, f_end, lay)
                    ky = _feel_val_to_y(kval, sy, sub_h, ui_scale)
                    is_hov = (
                        hover is not None
                        and hover.get("kind") == "feel_axis_key"
                        and hover.get("axis") == axis_key
                        and hover.get("frame") == kf
                    )
                    is_cur = (kf == cur_f)
                    k_fill = (1.0, 0.84, 0.35, 1.0) if (is_hov or is_cur) else ((0.96, 0.64, 0.10, 0.98) if axis_on else (0.58, 0.46, 0.28, 0.82))
                    k_out = (1.0, 1.0, 1.0, 1.0) if (is_hov or is_cur) else (0.18, 0.12, 0.04, 1.0)
                    _draw_diamond(shader, kx, ky, 4.4 * ui_scale, k_fill, k_out)
                    hitboxes.append({
                        "kind": "feel_axis_key", "axis": axis_key, "frame": kf,
                        "sy": sy, "sub_h": sub_h,
                        "x0": kx - 7.0, "x1": kx + 7.0,
                        "y0": ky - 7.0, "y1": ky + 7.0,
                        "label": f"{albl} • F{kf} ({kval:+.2f}) • Drag X=Time Y=Intensity / MMB Del",
                        "delete_label": f"{albl} key @ F{kf}",
                    })

        # 8. Vertical Playhead line across Ruler + all tracks (including expanded 12D Feel).
        if f_start <= cur_f <= f_end:
            cx_play = _frame_to_x(cur_f, f_start, f_end, lay)
            _draw_line(shader, cx_play, lay["y_tracks_bottom"], cx_play, lay["y_header"], (0.95, 0.97, 1.0, 0.92), 1.6)
            _draw_rect(shader, cx_play - 14.0 * ui_scale, lay["y_header"] - 1.0, 28.0 * ui_scale, 13.0 * ui_scale, (0.28, 0.64, 1.0, 0.95))
            _draw_text(cx_play - 10.0 * ui_scale, lay["y_header"] + 2.0 * ui_scale, f"F{cur_f}", int(9 * ui_scale), (1.0, 1.0, 1.0, 1.0))

        # 9. Header text, hover tooltip, Auto Gen checkbox, Generate button, and Close (X) button.
        hy_txt = lay["y_header"] + 8.0 * ui_scale
        _draw_text(lay["x0"] + 12.0 * ui_scale, hy_txt, f"Timing Strip  (F{f_start}-{f_end})", int(11 * ui_scale), (0.92, 0.95, 1.0, 1.0))

        # Close button [X]
        cls_s = 18.0 * ui_scale
        cls_x = lay["x0"] + lay["w"] - cls_s - 6.0 * ui_scale
        cls_y = lay["y_header"] + 0.5 * (lay["header_h"] - cls_s)
        _draw_rect(shader, cls_x, cls_y, cls_s, cls_s, (0.30, 0.32, 0.38, 0.90))
        _draw_text(cls_x + 5.0 * ui_scale, cls_y + 4.0 * ui_scale, "x", int(11 * ui_scale), (0.92, 0.94, 0.98, 1.0))
        buttons.append({"action": "close", "x0": cls_x, "x1": cls_x + cls_s, "y0": cls_y, "y1": cls_y + cls_s})

        # Generate button [Generate]
        gen_w = 68.0 * ui_scale
        gen_h = 18.0 * ui_scale
        gen_x = cls_x - gen_w - 6.0 * ui_scale
        gen_y = cls_y
        _draw_rect(shader, gen_x, gen_y, gen_w, gen_h, (0.20, 0.54, 0.92, 0.95))
        _draw_text(gen_x + 9.0 * ui_scale, gen_y + 4.5 * ui_scale, "Generate", int(10 * ui_scale), (1.0, 1.0, 1.0, 1.0))
        buttons.append({"action": "generate", "x0": gen_x, "x1": gen_x + gen_w, "y0": gen_y, "y1": gen_y + gen_h})

        # Auto Generate checkbox [[ ] Auto Gen] (off by default)
        auto_gen = bool(_HUD_STATE.get("auto_generate", False))
        ag_w = 78.0 * ui_scale
        ag_h = 18.0 * ui_scale
        ag_x = gen_x - ag_w - 6.0 * ui_scale
        ag_y = cls_y
        _draw_rect(shader, ag_x, ag_y, ag_w, ag_h, (0.16, 0.28, 0.22, 0.92) if auto_gen else (0.18, 0.20, 0.24, 0.88))
        _draw_rect_outline(
            shader, ag_x, ag_y, ag_w, ag_h,
            (0.28, 0.80, 0.50, 0.95) if auto_gen else (0.34, 0.37, 0.44, 0.85),
            width=1.0,
        )
        cb_s = 10.0 * ui_scale
        cb_x = ag_x + 5.0 * ui_scale
        cb_y = ag_y + 0.5 * (ag_h - cb_s)
        _draw_rect(shader, cb_x, cb_y, cb_s, cb_s, (0.20, 0.78, 0.44, 1.0) if auto_gen else (0.11, 0.12, 0.15, 1.0))
        _draw_rect_outline(
            shader, cb_x, cb_y, cb_s, cb_s,
            (0.75, 1.0, 0.85, 1.0) if auto_gen else (0.50, 0.54, 0.62, 0.90),
            width=1.0,
        )
        if auto_gen:
            _draw_line(shader, cb_x + 2.0 * ui_scale, cb_y + 5.0 * ui_scale, cb_x + 4.3 * ui_scale, cb_y + 2.4 * ui_scale, (0.06, 0.12, 0.08, 1.0), 1.8)
            _draw_line(shader, cb_x + 4.3 * ui_scale, cb_y + 2.4 * ui_scale, cb_x + 8.2 * ui_scale, cb_y + 7.6 * ui_scale, (0.06, 0.12, 0.08, 1.0), 1.8)
        _draw_text(
            cb_x + cb_s + 5.0 * ui_scale, ag_y + 4.5 * ui_scale,
            "Auto Gen", int(10 * ui_scale),
            (0.92, 1.0, 0.95, 1.0) if auto_gen else (0.76, 0.80, 0.86, 0.92),
        )
        buttons.append({"action": "toggle_auto_gen", "x0": ag_x, "x1": ag_x + ag_w, "y0": ag_y, "y1": ag_y + ag_h})

        # Regen Range checkbox [[ ] Range] (controls s.use_regen_range and shows/hides the green range box)
        rng_on = bool(s.use_regen_range)
        rg_w = 62.0 * ui_scale
        rg_h = 18.0 * ui_scale
        rg_x = ag_x - rg_w - 6.0 * ui_scale
        rg_y = cls_y
        _draw_rect(shader, rg_x, rg_y, rg_w, rg_h, (0.14, 0.28, 0.20, 0.92) if rng_on else (0.18, 0.20, 0.24, 0.88))
        _draw_rect_outline(
            shader, rg_x, rg_y, rg_w, rg_h,
            (0.20, 0.88, 0.45, 0.95) if rng_on else (0.34, 0.37, 0.44, 0.85),
            width=1.0,
        )
        rcb_x = rg_x + 5.0 * ui_scale
        rcb_y = rg_y + 0.5 * (rg_h - cb_s)
        _draw_rect(shader, rcb_x, rcb_y, cb_s, cb_s, (0.20, 0.88, 0.45, 1.0) if rng_on else (0.11, 0.12, 0.15, 1.0))
        _draw_rect_outline(
            shader, rcb_x, rcb_y, cb_s, cb_s,
            (0.75, 1.0, 0.85, 1.0) if rng_on else (0.50, 0.54, 0.62, 0.90),
            width=1.0,
        )
        if rng_on:
            _draw_line(shader, rcb_x + 2.0 * ui_scale, rcb_y + 5.0 * ui_scale, rcb_x + 4.3 * ui_scale, rcb_y + 2.4 * ui_scale, (0.06, 0.12, 0.08, 1.0), 1.8)
            _draw_line(shader, rcb_x + 4.3 * ui_scale, rcb_y + 2.4 * ui_scale, rcb_x + 8.2 * ui_scale, rcb_y + 7.6 * ui_scale, (0.06, 0.12, 0.08, 1.0), 1.8)
        _draw_text(
            rcb_x + cb_s + 5.0 * ui_scale, rg_y + 4.5 * ui_scale,
            "Range", int(10 * ui_scale),
            (0.92, 1.0, 0.95, 1.0) if rng_on else (0.76, 0.80, 0.86, 0.92),
        )
        buttons.append({"action": "toggle_regen_range", "x0": rg_x, "x1": rg_x + rg_w, "y0": rg_y, "y1": rg_y + rg_h})

        tip = ""
        if drag is not None and drag.get("label"):
            tip = str(drag["label"])
        elif hover is not None and hover.get("label"):
            tip = str(hover["label"])
        if tip:
            blf.size(0, int(10 * ui_scale))
            tw, _ = blf.dimensions(0, tip)
            left_bound = lay["x0"] + 158.0 * ui_scale
            right_bound = rg_x - 8.0 * ui_scale
            if right_bound - left_bound > 40.0 * ui_scale:
                tx = max(left_bound, min(right_bound - tw, 0.5 * (left_bound + right_bound - tw)))
                _draw_text(tx, hy_txt + 1.0, tip, int(10 * ui_scale), (0.62, 0.85, 1.0, 0.98))

        _HUD_STATE["hitboxes"] = hitboxes
        _HUD_STATE["buttons"] = buttons
    except Exception:
        pass
    finally:
        gpu.state.blend_set("NONE")
        gpu.state.line_width_set(1.0)


def _tag_view3d_redraw() -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def remove_timing_strip_handler() -> None:
    bpy.app.driver_namespace[_HUD_ACTIVE_KEY] = False
    prev = bpy.app.driver_namespace.pop(_HUD_HANDLER_KEY, None)
    if prev is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(prev, "WINDOW")
        except Exception:
            pass
    _HUD_STATE["hover"] = None
    _HUD_STATE["drag"] = None
    _HUD_STATE["area_ptr"] = 0
    _tag_view3d_redraw()


def is_timing_strip_active() -> bool:
    return bool(bpy.app.driver_namespace.get(_HUD_ACTIVE_KEY, False))


class INBTW_OT_TimingStripDeleteConfirm(bpy.types.Operator):
    """Confirm and delete a Timing Strip keyframe, pose, handle, or path marker."""

    bl_idname = "inbetweener.timing_strip_delete_confirm"
    bl_label = "Delete Timing Item"
    bl_options = {"INTERNAL", "UNDO"}

    kind: bpy.props.StringProperty(default="")
    index: bpy.props.IntProperty(default=-1)
    frame: bpy.props.IntProperty(default=-1)
    axis: bpy.props.StringProperty(default="")
    item_label: bpy.props.StringProperty(default="this item")

    def invoke(self, context, event):
        wm = context.window_manager
        try:
            return wm.invoke_confirm(self, event, title=f"Delete {self.item_label}?", message="Confirm deletion from Timing Strip.")
        except TypeError:
            return wm.invoke_confirm(self, event)

    def execute(self, context):
        s = getattr(context.scene, "inbetweener_settings", None)
        if s is None:
            return {"CANCELLED"}
        changed = False
        if self.kind == "inbetween" and 0 <= self.index < len(s.inbetweens):
            s.inbetweens.remove(self.index)
            s.active_inbetween_idx = min(max(0, s.active_inbetween_idx), max(0, len(s.inbetweens) - 1))
            changed = True
        elif self.kind in ("handle_start", "handle_end", "handle_weight", "handle_move") and 0 <= self.index < len(s.handles):
            s.handles.remove(self.index)
            s.active_handle_idx = min(max(0, s.active_handle_idx), max(0, len(s.handles) - 1))
            changed = True
        elif self.kind == "path_marker" and 0 <= self.index < len(s.path_markers):
            s.path_markers.remove(self.index)
            s.active_path_marker_idx = min(max(0, s.active_path_marker_idx), max(0, len(s.path_markers) - 1))
            changed = True
        elif self.kind == "feel_key" and self.frame >= 0:
            changed = _delete_feel_keyframes(context.scene, self.frame)
        elif self.kind == "feel_axis_key" and self.axis and self.frame >= 0:
            changed = _delete_single_feel_keyframe(context.scene, self.axis, self.frame)
        elif self.kind == "foot_ik_key" and self.frame >= 0:
            changed = _delete_foot_ik_keyframe(context.scene, self.frame)

        if changed:
            _tag_view3d_redraw()
            if bool(_HUD_STATE.get("auto_generate", False)):
                try:
                    bpy.ops.inbetweener.generate("INVOKE_DEFAULT")
                except Exception:
                    pass
            return {"FINISHED"}
        return {"CANCELLED"}


class INBTW_OT_TimingStripHUD(bpy.types.Operator):
    """Toggle the interactive 4-track Timing Strip HUD at the bottom of the 3D Viewport."""

    bl_idname = "inbetweener.timing_strip_hud"
    bl_label = "Toggle Timing Strip HUD"
    bl_description = "Show/hide the interactive 4-track Timing Strip HUD (Poses, Guides, Path & Feel) in the 3D Viewport"

    def _hit_test(self, mx: float, my: float) -> Tuple[Optional[dict], Optional[dict]]:
        for b in _HUD_STATE.get("buttons", []):
            if b["x0"] <= mx <= b["x1"] and b["y0"] <= my <= b["y1"]:
                return b, None
        for h in _HUD_STATE.get("hitboxes", []):
            if h["x0"] <= mx <= h["x1"] and h["y0"] <= my <= h["y1"]:
                return None, h
        return None, None

    def _inside_hud(self, mx: float, my: float) -> bool:
        rect = _HUD_STATE.get("rect")
        if rect is None:
            return False
        x0, y0, w, h = rect
        return (x0 <= mx <= x0 + w) and (y0 <= my <= y0 + h)

    def _select_armature(self, context, arm_obj) -> None:
        if arm_obj is None or arm_obj.name not in bpy.data.objects:
            return
        try:
            if context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            bpy.ops.object.select_all(action="DESELECT")
            arm_obj.select_set(True)
            context.view_layer.objects.active = arm_obj
        except Exception:
            pass

    def modal(self, context, event):
        if not bpy.app.driver_namespace.get(_HUD_ACTIVE_KEY, False):
            remove_timing_strip_handler()
            return {"CANCELLED"}

        s = getattr(context.scene, "inbetweener_settings", None)
        owner_area, win_region = _find_owner_area_and_window_region(context.window_manager)
        if s is None or owner_area is None or win_region is None:
            remove_timing_strip_handler()
            return {"CANCELLED"}

        # Always compute mouse coordinates in the owner VIEW_3D WINDOW region (works even when invoked from N-panel!).
        mx = float(event.mouse_x - win_region.x)
        my = float(event.mouse_y - win_region.y)
        _HUD_STATE["mouse"] = (mx, my)
        ui_scale = 1.0
        prefs = getattr(context, "preferences", None)
        if prefs is not None and hasattr(prefs, "system"):
            ui_scale = max(0.75, min(2.0, float(getattr(prefs.system, "ui_scale", 1.0))))
        lay = _compute_layout(win_region, ui_scale, feel_expanded=bool(_HUD_STATE.get("feel_expanded", False)))
        f_start = int(s.clip_start)
        f_end = max(f_start + 1, int(s.clip_end))

        drag = _HUD_STATE.get("drag")
        if drag is not None:
            if event.type in ("LEFTMOUSE", "RIGHTMOUSE", "ESC") and event.value == "RELEASE":
                should_regen = (
                    event.type == "LEFTMOUSE"
                    and bool(drag.get("dirty", False))
                    and drag.get("kind") != "ruler"
                    and bool(_HUD_STATE.get("auto_generate", False))
                )
                _HUD_STATE["drag"] = None
                _tag_view3d_redraw()
                if should_regen:
                    try:
                        bpy.ops.inbetweener.generate("INVOKE_DEFAULT")
                    except Exception:
                        pass
                return {"RUNNING_MODAL"}
            if event.type == "MOUSEMOVE":
                # Allow dragging Start/End beyond current range smoothly using unclamped pixel-to-frame mapping.
                span_px = max(1.0, lay["track_x1"] - lay["track_x0"])
                raw_f = int(round(f_start + ((mx - lay["track_x0"]) / span_px) * (f_end - f_start)))
                new_f = max(f_start, min(f_end, raw_f))
                kind = drag["kind"]
                if kind == "ruler":
                    context.scene.frame_set(new_f)
                    drag["label"] = f"Playhead • F{new_f}"
                elif kind == "start_pose":
                    clamped = max(1, min(f_end - 5, raw_f))
                    if s.clip_start != clamped:
                        s.clip_start = clamped
                        drag["dirty"] = True
                    drag["label"] = f"Start Pose • F{clamped}"
                elif kind == "end_pose":
                    clamped = max(f_start + 5, min(1200, raw_f))
                    if s.clip_end != clamped or s.auto_duration:
                        s.auto_duration = False
                        s.clip_end = clamped
                        drag["dirty"] = True
                    drag["label"] = f"End Pose • F{clamped}"
                elif kind == "inbetween":
                    idx = drag["index"]
                    if 0 <= idx < len(s.inbetweens):
                        clamped = max(f_start + 1, min(f_end - 1, new_f))
                        if s.inbetweens[idx].frame != clamped or s.inbetweens[idx].auto_frame:
                            s.inbetweens[idx].auto_frame = False
                            s.inbetweens[idx].frame = clamped
                            drag["dirty"] = True
                        drag["label"] = f"In-Between • F{clamped}"
                elif kind == "handle_start":
                    idx = drag["index"]
                    if 0 <= idx < len(s.handles):
                        clamped = max(f_start, min(int(s.handles[idx].frame_end) - 1, new_f))
                        if s.handles[idx].frame_start != clamped:
                            s.handles[idx].frame_start = clamped
                            drag["dirty"] = True
                        drag["label"] = f"Handle Start • F{clamped}"
                elif kind == "handle_end":
                    idx = drag["index"]
                    if 0 <= idx < len(s.handles):
                        clamped = max(int(s.handles[idx].frame_start) + 1, min(f_end, new_f))
                        if s.handles[idx].frame_end != clamped:
                            s.handles[idx].frame_end = clamped
                            drag["dirty"] = True
                        drag["label"] = f"Handle End • F{clamped}"
                elif kind == "handle_weight":
                    idx = drag["index"]
                    if 0 <= idx < len(s.handles):
                        gy_bot = lay["y_guides"] + 3.5 * ui_scale
                        gy_max = lay["y_guides"] + lay["track_h"] - 3.5 * ui_scale
                        new_w = round(max(0.0, min(1.0, (my - gy_bot) / max(1.0, gy_max - gy_bot))), 2)
                        if abs(float(s.handles[idx].weight) - new_w) > 1e-3:
                            s.handles[idx].weight = new_w
                            drag["dirty"] = True
                        drag["label"] = f"Handle Weight • {new_w:.2f}"
                elif kind == "handle_move":
                    idx = drag["index"]
                    if 0 <= idx < len(s.handles):
                        delta = new_f - drag["origin_frame"]
                        dur = drag["orig_end"] - drag["orig_start"]
                        ns = max(f_start, min(f_end - dur, drag["orig_start"] + delta))
                        if s.handles[idx].frame_start != ns or s.handles[idx].frame_end != ns + dur:
                            s.handles[idx].frame_start = ns
                            s.handles[idx].frame_end = ns + dur
                            drag["dirty"] = True
                        drag["label"] = f"Handle • F{ns}-F{ns + dur}"
                elif kind == "path_marker":
                    idx = drag["index"]
                    if 0 <= idx < len(s.path_markers):
                        clamped = max(f_start + 1, min(f_end - 1, new_f))
                        if s.path_markers[idx].frame != clamped:
                            s.path_markers[idx].frame = clamped
                            drag["dirty"] = True
                        drag["label"] = f"Path Marker • F{clamped}"
                elif kind == "feel_key":
                    clamped = max(f_start, min(f_end, new_f))
                    cur_kf = drag["cur_frame"]
                    if clamped != cur_kf:
                        _move_feel_keyframes(context.scene, cur_kf, clamped)
                        drag["cur_frame"] = clamped
                        drag["dirty"] = True
                        context.scene.frame_set(clamped)
                        drag["label"] = f"Feel Key • F{clamped}"
                elif kind == "feel_axis_key":
                    clamped = max(f_start, min(f_end, new_f))
                    cur_kf = drag["cur_frame"]
                    axis = drag["axis"]
                    sy = float(drag.get("sy", lay["y_feel"] - lay["sub_h"]))
                    sub_h = float(drag.get("sub_h", lay["sub_h"]))
                    new_val = _y_to_feel_val(my, sy, sub_h, ui_scale)
                    if _edit_single_feel_keyframe(context.scene, axis, cur_kf, clamped, new_val=new_val):
                        drag["cur_frame"] = clamped
                        drag["dirty"] = True
                        context.scene.frame_set(clamped)
                    drag["label"] = f"{_FEEL_AXIS_LABELS.get(axis, axis)} • F{clamped} ({new_val:+.2f})"
                elif kind == "foot_ik_key":
                    clamped = max(f_start, min(f_end, new_f))
                    cur_kf = drag["cur_frame"]
                    new_val = _y_to_ik_val(my, lay["y_foot_ik"], lay["track_h"], ui_scale)
                    if _edit_foot_ik_keyframe(context.scene, cur_kf, clamped, new_val=new_val):
                        drag["cur_frame"] = clamped
                        drag["dirty"] = True
                        context.scene.frame_set(clamped)
                    drag["label"] = f"Foot IK • F{clamped} ({new_val:.2f})"
                elif kind == "regen_start":
                    clamped = max(f_start, min(int(s.regen_end) - 1, new_f))
                    if s.regen_start != clamped:
                        s.regen_start = clamped
                        drag["dirty"] = True
                    drag["label"] = f"Regen Start • F{clamped}"
                elif kind == "regen_end":
                    clamped = max(int(s.regen_start) + 1, min(f_end, new_f))
                    if s.regen_end != clamped:
                        s.regen_end = clamped
                        drag["dirty"] = True
                    drag["label"] = f"Regen End • F{clamped}"
                _tag_view3d_redraw()
                return {"RUNNING_MODAL"}
            return {"RUNNING_MODAL"}

        if not self._inside_hud(mx, my):
            if _HUD_STATE.get("hover") is not None:
                _HUD_STATE["hover"] = None
                _tag_view3d_redraw()
            return {"PASS_THROUGH"}

        btn, hit = self._hit_test(mx, my)
        if event.type == "MOUSEMOVE":
            _HUD_STATE["hover"] = hit
            _tag_view3d_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "MIDDLEMOUSE" and event.value == "PRESS":
            if hit is not None:
                kind = hit["kind"]
                if kind in ("inbetween", "handle_start", "handle_end", "handle_weight", "handle_move", "path_marker", "feel_key", "feel_axis_key", "foot_ik_key"):
                    lbl = str(hit.get("delete_label") or hit.get("label", "item").split("•")[0].strip())
                    try:
                        bpy.ops.inbetweener.timing_strip_delete_confirm(
                            "INVOKE_DEFAULT",
                            kind=kind,
                            index=int(hit.get("index", -1)),
                            frame=int(hit.get("frame", -1)),
                            axis=str(hit.get("axis", "")),
                            item_label=lbl,
                        )
                    except Exception:
                        pass
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if btn is not None:
                act = btn["action"]
                if act == "close":
                    remove_timing_strip_handler()
                    return {"FINISHED"}
                elif act == "toggle_auto_gen":
                    _HUD_STATE["auto_generate"] = not bool(_HUD_STATE.get("auto_generate", False))
                    _tag_view3d_redraw()
                    return {"RUNNING_MODAL"}
                elif act == "toggle_regen_range":
                    s.use_regen_range = not bool(s.use_regen_range)
                    _tag_view3d_redraw()
                    return {"RUNNING_MODAL"}
                elif act == "toggle_feel_expand":
                    _HUD_STATE["feel_expanded"] = not bool(_HUD_STATE.get("feel_expanded", False))
                    _tag_view3d_redraw()
                    return {"RUNNING_MODAL"}
                elif act == "generate":
                    try:
                        bpy.ops.inbetweener.generate("INVOKE_DEFAULT")
                    except Exception:
                        pass
                    return {"RUNNING_MODAL"}
                elif act == "key_feel":
                    bpy.ops.inbetweener.keyframe_style("INVOKE_DEFAULT")
                    _tag_view3d_redraw()
                    return {"RUNNING_MODAL"}
                elif act == "key_foot_ik":
                    bpy.ops.inbetweener.keyframe_foot_ik("INVOKE_DEFAULT")
                    _tag_view3d_redraw()
                    return {"RUNNING_MODAL"}
                return {"RUNNING_MODAL"}

            if hit is not None:
                kind = hit["kind"]
                click_f = _x_to_frame(mx, f_start, f_end, lay)
                drag_info = {"kind": kind, "label": hit.get("label", "")}
                if kind == "ruler":
                    context.scene.frame_set(click_f)
                elif kind == "start_pose":
                    self._select_armature(context, s.start_armature)
                    context.scene.frame_set(f_start)
                elif kind == "end_pose":
                    self._select_armature(context, s.end_armature)
                    context.scene.frame_set(f_end)
                elif kind == "inbetween":
                    idx = hit["index"]
                    s.active_inbetween_idx = idx
                    drag_info["index"] = idx
                    if 0 <= idx < len(s.inbetweens):
                        self._select_armature(context, s.inbetweens[idx].armature)
                        context.scene.frame_set(int(s.inbetweens[idx].frame))
                elif kind in ("handle_start", "handle_end", "handle_weight"):
                    s.active_handle_idx = hit["index"]
                    drag_info["index"] = hit["index"]
                elif kind == "handle_weight":
                    idx = drag["index"]
                    if 0 <= idx < len(s.handles):
                        gy_bot = lay["y_guides"] + 3.5 * ui_scale
                        gy_max = lay["y_guides"] + lay["track_h"] - 3.5 * ui_scale
                        new_w = round(max(0.0, min(1.0, (my - gy_bot) / max(1.0, gy_max - gy_bot))), 2)
                        if abs(float(s.handles[idx].weight) - new_w) > 1e-3:
                            s.handles[idx].weight = new_w
                            drag["dirty"] = True
                        drag["label"] = f"Handle Weight • {new_w:.2f}"
                elif kind == "handle_move":
                    idx = hit["index"]
                    s.active_handle_idx = idx
                    drag_info.update({
                        "index": idx,
                        "origin_frame": click_f,
                        "orig_start": int(s.handles[idx].frame_start),
                        "orig_end": int(s.handles[idx].frame_end),
                    })
                elif kind == "path_marker":
                    s.active_path_marker_idx = hit["index"]
                    drag_info["index"] = hit["index"]
                elif kind == "feel_key":
                    ff = hit["frame"]
                    context.scene.frame_set(ff)
                    drag_info["cur_frame"] = ff
                elif kind == "feel_axis_key":
                    ff = hit["frame"]
                    context.scene.frame_set(ff)
                    drag_info["cur_frame"] = ff
                    drag_info["axis"] = hit["axis"]
                    drag_info["sy"] = hit["sy"]
                    drag_info["sub_h"] = hit["sub_h"]
                elif kind == "foot_ik_key":
                    ff = hit["frame"]
                    context.scene.frame_set(ff)
                    drag_info["cur_frame"] = ff
                _HUD_STATE["drag"] = drag_info
                _tag_view3d_redraw()
                return {"RUNNING_MODAL"}
            return {"RUNNING_MODAL"}

        return {"PASS_THROUGH"}

    def invoke(self, context, event):
        if is_timing_strip_active():
            remove_timing_strip_handler()
            return {"FINISHED"}
        remove_timing_strip_handler()
        # Bind strictly to the single VIEW_3D area where the user clicked the toggle button.
        area = context.area if (context.area and context.area.type == "VIEW_3D") else next(
            (a for a in context.screen.areas if a.type == "VIEW_3D"), None
        )
        if area is None:
            self.report({"WARNING"}, "No 3D Viewport found for Timing Strip HUD.")
            return {"CANCELLED"}
        _HUD_STATE["area_ptr"] = area.as_pointer()
        bpy.app.driver_namespace[_HUD_ACTIVE_KEY] = True
        bpy.app.driver_namespace[_HUD_HANDLER_KEY] = bpy.types.SpaceView3D.draw_handler_add(
            _draw_timing_strip_overlay, (), "WINDOW", "POST_PIXEL"
        )
        context.window_manager.modal_handler_add(self)
        _tag_view3d_redraw()
        return {"RUNNING_MODAL"}
