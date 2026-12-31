"""5-tab PySide2/PySide6 UI for ML Motion Inbetweener inside Maya (Maya 2022-2026).

Feature parity with ``blender/blender_inbetweener_ui.py``:
  - Tab 1 (Poses)    : Canonical Rigs OR Target Rig single-rig workflow (Capture/Restore + Live Timeline),
                       per-body-group constraint weights, Snap In-Between, viewport selection sync
  - Tab 2 (Guides)   : 3D Effector Handles (auto-effector spawn, Snap, Ease In/Out, Trajectory),
                       Floor Path Curve (1-click Spawn Path, Timing Markers, Snap to Selected, live m/s speed)
  - Tab 3 (Feel)     : Curated Feel presets, Auto All reset, auto-pin sliders on drag, collapsible Advanced axes
  - Tab 4 (Mapping)  : Custom Target Rig Auto-Map, templates, Save/Load presets, Capture T-Pose, FK/IK slots,
                       validation badges, instant Retarget Generated_Motion Now
  - Tab 5 (Settings) : Solver/Chaining/Foot-Lock IK, Browse buttons for custom paths, QSettings persistence
  - Sticky Footer    : Full vs Range splice mode, Sync Playback Range, dynamic Generate + Next Seed, worker badge
"""

import math
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from maya import cmds

import ml_inbetweener
from ml_inbetweener import maya_bridge
from ml_inbetweener.mapping_tab import MappingTabWidget, _CollapsibleSection
from ml_inbetweener.qt_compat import QtCore, QtGui, QtWidgets, get_icon, get_maya_main_window
from ml_inbetweener.style import apply_theme
from ml_inbetweener.timing_strip_widget import TimingStripDockWidget
from ml_inbetweener.viewport_guides import ViewportGuidesManager
from ml_inbetweener.worker_client import (
    IS_BUNDLED_RELEASE,
    MODULE_ROOT,
    REPO_ROOT,
    WORKER,
    default_ui_paths,
    load_local_skeleton_meta,
    resolve_runtime_config,
)

# Shared Motion Feel axes & presets (matching blender/blender_inbetweener_ui.py).
PRIMARY_MOTION_AXES = (
    ("body_energy", "Body Energy", "Leg & torso drive (- subdued, + vigorous)"),
    ("arm_energy", "Arm Energy", "Arm swing activity (- quiet/still, + vigorous swing)"),
    ("bounce", "Bounce", "Vertical pelvis spring (- flat/heavy, + bouncy/light)"),
    ("stiffness", "Stiffness", "Timing sharpness (- smooth/fluid, + snappy/abrupt)"),
    ("sway", "Swagger / Sway", "Hip & shoulder roll/twist (- straight/rigid, + loose/swagger)"),
    ("crouch", "Crouch", "Hip height (- deep crouch, + tall/on-toes)"),
)
ADVANCED_MOTION_AXES = (
    ("torso_lean", "Torso Lean", "Spine pitch (- leaned back, + hunched forward)"),
    ("foot_lift", "Foot Lift", "Swing foot clearance (- shuffling/dragging, + high knees)"),
    ("stance_width", "Stance Width", "Lateral ankle spacing (- narrow/tightrope, + wide)"),
    ("asymmetry", "Limp / Asym", "Signed L/R limp (- favor left, 0 symmetric, + favor right)"),
    ("arm_spread", "Arm Spread", "Wrist distance from torso (- tucked/close, + outstretched/wide)"),
)
CURATED_FEEL_PRESETS = (
    ("None", "Auto (None)", {}),
    ("HappySkip", "Happy / Skip", {"bounce": 2.4, "foot_lift": 2.4, "crouch": 1.3, "arm_energy": 1.5, "arm_spread": -0.6}),
    ("Marching", "Marching", {"arm_energy": 2.4, "arm_spread": -1.4, "body_energy": 1.3, "foot_lift": 1.6, "torso_lean": -1.0, "step_size": -0.2}),
    ("HighKnees", "High Knees", {"foot_lift": 2.5, "body_energy": 2.1, "arm_energy": 0.1, "arm_spread": 0.2, "crouch": 0.9, "step_size": 0.5}),
    ("HopBouncy", "Hop / Bouncy", {"bounce": 2.5, "body_energy": 1.2, "stiffness": 0.8, "step_size": -0.9}),
    ("ProudStrut", "Proud / Strut", {"torso_lean": -1.4, "stiffness": -0.7, "arm_energy": 0.8, "sway": 1.2, "arm_spread": -0.4}),
    ("SwaggerLoose", "Swagger / Loose", {"sway": 2.2, "stiffness": -0.8, "torso_lean": -0.8, "step_size": 0.5, "arm_spread": 0.6}),
    ("AngryDrive", "Angry / Heavy Drive", {"arm_energy": 2.1, "arm_spread": -0.5, "body_energy": 0.3, "foot_lift": -0.6, "bounce": -0.3, "stiffness": 0.4}),
    ("Depressed", "Depressed / Slumped", {"body_energy": -0.7, "arm_energy": -0.8, "bounce": -0.4, "foot_lift": -0.5, "torso_lean": 0.6}),
    ("OldHunched", "Old / Hunched", {"torso_lean": 2.5, "step_size": -0.6, "arm_energy": -0.9, "arm_spread": -1.5, "stance_width": -0.7, "body_energy": -0.6}),
    ("SneakyCrouch", "Sneaky / Crouched", {"crouch": -2.2, "torso_lean": 2.0, "arm_energy": -0.8, "body_energy": -0.4, "sway": -0.5}),
    ("TiptoeLight", "Tiptoe / Light", {"crouch": 1.6, "stiffness": 0.4, "arm_energy": -0.5, "step_size": -0.2}),
    ("RoboticStiff", "Robotic / Stiff", {"stiffness": 0.8, "sway": -0.8, "step_size": -1.0, "body_energy": -0.7, "foot_lift": -0.6, "bounce": -0.4, "arm_spread": -1.8}),
    ("WideHeavy", "Wide / Heavy Stance", {"stance_width": 2.4, "stiffness": 0.7, "arm_energy": -0.4, "body_energy": -0.5, "arm_spread": 0.8}),
    ("BigStrides", "Big Strides", {"step_size": 1.1, "body_energy": 0.6, "crouch": -0.9, "bounce": 1.2}),
    ("LimpLeft", "Limp (Favor Left)", {"asymmetry": -0.6, "stiffness": 0.7, "foot_lift": -0.5, "body_energy": -0.5}),
    ("LimpRight", "Limp (Favor Right)", {"asymmetry": 0.6, "stiffness": 0.7, "foot_lift": -0.5, "body_energy": -0.5}),
)
EFFECTOR_OPTIONS = (
    ("head", "Head"),
    ("left_hand", "Left Hand"),
    ("right_hand", "Right Hand"),
    ("left_foot", "Left Foot"),
    ("right_foot", "Right Foot"),
)
EFFECTOR_LABELS = dict(EFFECTOR_OPTIONS)
EASE_OPTIONS = (
    ("SMOOTH", "Smooth (S-Curve)"),
    ("LINEAR", "Linear"),
    ("EASE_IN", "Ease In (Quad)"),
    ("EASE_OUT", "Ease Out (Quad)"),
    ("CUBIC", "Cubic (Steep S)"),
)
BODY_WEIGHT_SPECS = (
    ("root_weight", "Root Pos"),
    ("spine_weight", "Hips & Spine"),
    ("head_weight", "Neck & Head"),
    ("left_arm_weight", "Left Arm"),
    ("right_arm_weight", "Right Arm"),
    ("left_leg_weight", "Left Leg"),
    ("right_leg_weight", "Right Leg"),
)

_WINDOW_INSTANCE = None


def default_body_weights() -> Dict[str, float]:
    return {k: 1.0 for k, _ in BODY_WEIGHT_SPECS}


def _bone_group_for_name(bone_name: str) -> str:
    low = bone_name.lower()
    if "neck" in low or "head" in low:
        return "head"
    if "left" in low and any(k in low for k in ("collar", "shoulder", "arm", "elbow", "wrist", "hand")):
        return "left_arm"
    if "right" in low and any(k in low for k in ("collar", "shoulder", "arm", "elbow", "wrist", "hand")):
        return "right_arm"
    if "left" in low and any(k in low for k in ("hip", "thigh", "upleg", "knee", "ankle", "foot", "toe")):
        return "left_leg"
    if "right" in low and any(k in low for k in ("hip", "thigh", "upleg", "knee", "ankle", "foot", "toe")):
        return "right_leg"
    return "spine"


def bone_weights_from_group_dict(weights: Dict[str, float], bone_names) -> Dict[str, float]:
    """Expands per-body-group weights into per-canonical-bone weights matching Blender's solver schema."""
    return {bn: float(weights.get(f"{_bone_group_for_name(bn)}_weight", 1.0)) for bn in bone_names}


def _selected_joint_or_transform(prefer_joint: bool = True) -> str:
    sel = cmds.ls(selection=True, long=True) or []
    if not sel:
        return ""
    node = sel[0]
    if prefer_joint and cmds.nodeType(node) != "joint":
        children = cmds.listRelatives(node, children=True, fullPath=True, type="joint") or []
        if children:
            return children[0]
    return node


def _maya_fps() -> float:
    unit = str(cmds.currentUnit(q=True, time=True)).lower()
    mapping = {"game": 15.0, "film": 24.0, "pal": 25.0, "ntsc": 30.0, "show": 48.0, "palf": 50.0, "ntscf": 60.0}
    if unit in mapping:
        return mapping[unit]
    if unit.endswith("fps"):
        try:
            return float(unit[:-3])
        except ValueError:
            pass
    return 30.0


class _BodyWeightsWidget(QtWidgets.QWidget):
    """Compact 2-column grid of per-body-group constraint weight spinboxes [0..1]."""

    weightsChanged = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._spins: Dict[str, QtWidgets.QDoubleSpinBox] = {}
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(3)

        for idx, (key, label) in enumerate(BODY_WEIGHT_SPECS):
            row = idx // 2
            col = (idx % 2) * 2
            lbl = QtWidgets.QLabel(label + ":")
            lbl.setStyleSheet("font-size: 16px;")
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setSingleStep(0.1)
            sp.setDecimals(2)
            sp.setValue(1.0)
            sp.setFixedWidth(76)
            sp.setToolTip(f"{label} constraint weight: 0.0 = free, 0.5 = soft guide, 1.0 = exact pose lock")
            sp.valueChanged.connect(self.weightsChanged.emit)
            grid.addWidget(lbl, row, col)
            grid.addWidget(sp, row, col + 1)
            self._spins[key] = sp

    def get_weights(self) -> Dict[str, float]:
        return {k: float(sp.value()) for k, sp in self._spins.items()}

    def set_weights(self, weights: Dict[str, float]) -> None:
        for k, sp in self._spins.items():
            sp.blockSignals(True)
            sp.setValue(float(weights.get(k, 1.0)))
            sp.blockSignals(False)


class _FloatSliderRow(QtWidgets.QWidget):
    """Compact labeled checkbox + slider + spinbox + Key button for one Motion Feel axis."""

    valueEdited = QtCore.Signal(str)
    keyRequested = QtCore.Signal(str)

    def __init__(self, key: str, label: str, tooltip: str = "", min_val: float = -2.5, max_val: float = 2.5, parent=None):
        super().__init__(parent)
        self.key = key
        self._scale = 100.0
        self._suppress_auto_pin = False
        self._key_state = "none"

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(4)

        self.chk = QtWidgets.QCheckBox(label)
        self.chk.setFixedWidth(160)
        self.chk.setToolTip(f"Pin/unpin {label}: {tooltip or label}")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(int(min_val * self._scale), int(max_val * self._scale))
        self.slider.setValue(0)
        self.slider.setToolTip(tooltip or label)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setRange(min_val, max_val)
        self.spin.setSingleStep(0.1)
        self.spin.setDecimals(2)
        self.spin.setFixedWidth(76)
        self.spin.setToolTip(tooltip or label)
        self.btn_key = QtWidgets.QPushButton("K")
        self.btn_key.setFixedWidth(30)
        self.btn_key.setToolTip(
            f"Set keyframe for '{label}' at the current Maya frame (creates ML_Inbetweener_Feel_CTRL for Graph Editor animation)"
        )
        self.btn_key.clicked.connect(lambda: self.keyRequested.emit(self.key))

        lay.addWidget(self.chk)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        lay.addWidget(self.btn_key)

        self.slider.valueChanged.connect(self._on_slider)
        self.spin.valueChanged.connect(self._on_spin)
        self.chk.toggled.connect(self._on_toggle)
        self._on_toggle(False)

    def _auto_pin(self) -> None:
        if not self._suppress_auto_pin and not self.chk.isChecked():
            self.chk.blockSignals(True)
            self.chk.setChecked(True)
            self.chk.blockSignals(False)
            self._on_toggle(True)

    def _on_slider(self, val: int) -> None:
        self._auto_pin()
        self.spin.blockSignals(True)
        self.spin.setValue(val / self._scale)
        self.spin.blockSignals(False)
        if not self._suppress_auto_pin:
            self.valueEdited.emit(self.key)

    def _on_spin(self, val: float) -> None:
        self._auto_pin()
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(val * self._scale)))
        self.slider.blockSignals(False)
        if not self._suppress_auto_pin:
            self.valueEdited.emit(self.key)

    def _on_toggle(self, checked: bool) -> None:
        # Keep slider/spin interactive so dragging automatically pins the axis (matching Blender UX).
        style = "" if checked else "color: #888e96;"
        self.chk.setStyleSheet("font-weight: bold;" if checked else style)
        self._apply_key_visuals()
        if not self._suppress_auto_pin:
            self.valueEdited.emit(self.key)

    def _apply_key_visuals(self) -> None:
        checked = self.chk.isChecked()
        if self._key_state == "on_key":
            self.spin.setStyleSheet("border: 1.5px solid #e03131; background-color: #3d2426; color: #ffffff;")
            self.btn_key.setStyleSheet("background-color: #a61e22; border-color: #ff6b6b; color: #ffffff; font-weight: bold;")
        elif self._key_state == "animated":
            self.spin.setStyleSheet("border: 1px solid #c97a7e; background-color: #35282a;" + ("" if checked else " color: #b8bec5;"))
            self.btn_key.setStyleSheet("background-color: #5c3236; border-color: #c97a7e; color: #f8d7da;")
        else:
            self.spin.setStyleSheet("" if checked else "color: #888e96;")
            self.btn_key.setStyleSheet("")

    def set_key_state(self, state: str) -> None:
        self._key_state = state if state in ("on_key", "animated", "none") else "none"
        self._apply_key_visuals()

    def set_state(self, enabled: bool, value: float) -> None:
        self._suppress_auto_pin = True
        try:
            self.chk.setChecked(bool(enabled))
            self.spin.setValue(float(value))
            self.slider.blockSignals(True)
            self.slider.setValue(int(round(float(value) * self._scale)))
            self.slider.blockSignals(False)
        finally:
            self._suppress_auto_pin = False
        self._on_toggle(bool(enabled))

    def get_state(self) -> dict:
        return {"enabled": bool(self.chk.isChecked()), "value": float(self.spin.value())}


class _BusyProgressDialog(QtWidgets.QDialog):
    """Modal busy popup with indeterminate progress bar and live stage messages (auto-closes when done)."""

    def __init__(self, parent=None, title: str = "ML Motion Inbetweener"):
        super().__init__(parent)
        self._allow_close = False
        self.setWindowTitle(title)
        self.setWindowModality(QtCore.Qt.ApplicationModal)
        self.setFixedWidth(440)
        flags = (
            (self.windowFlags() | QtCore.Qt.CustomizeWindowHint | QtCore.Qt.WindowTitleHint)
            & ~QtCore.Qt.WindowCloseButtonHint
            & ~QtCore.Qt.WindowContextHelpButtonHint
        )
        self.setWindowFlags(flags)
        apply_theme(self)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)

        hdr = QtWidgets.QHBoxLayout()
        self.lbl_stage = QtWidgets.QLabel("Working...")
        self.lbl_stage.setStyleSheet("font-weight: bold; font-size: 20px;")
        self.lbl_elapsed = QtWidgets.QLabel("0.0s")
        self.lbl_elapsed.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.lbl_elapsed.setStyleSheet("color: #9aa0a6;")
        hdr.addWidget(self.lbl_stage, 1)
        hdr.addWidget(self.lbl_elapsed)
        lay.addLayout(hdr)

        self.lbl_detail = QtWidgets.QLabel("")
        self.lbl_detail.setWordWrap(True)
        self.lbl_detail.setStyleSheet("color: #b8bec5;")
        lay.addWidget(self.lbl_detail)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(12)
        lay.addWidget(self.progress)

    def set_status(self, stage: str, detail: str = "") -> None:
        self.lbl_stage.setText(stage)
        self.lbl_detail.setText(detail)
        self.lbl_detail.setVisible(bool(detail))

    def update_elapsed(self, elapsed_s: float) -> None:
        self.lbl_elapsed.setText(f"{elapsed_s:.1f}s")

    def finish_and_close(self) -> None:
        self._allow_close = True
        self.close()
        self.deleteLater()

    def keyPressEvent(self, event) -> None:
        if event.key() == QtCore.Qt.Key_Escape and not self._allow_close:
            event.ignore()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if not self._allow_close:
            event.ignore()
            return
        super().closeEvent(event)


def _closest_point_on_polyline_2d(
    px: float,
    pz: float,
    pts_xz: Sequence[Sequence[float]],
) -> Tuple[float, float, float]:
    """Returns ``(dist_m, closest_x, closest_z)`` from ``(px, pz)`` to a 2D XZ polyline."""
    best_d2 = float("inf")
    best_x, best_z = float(pts_xz[0][0]), float(pts_xz[0][1])
    for i in range(len(pts_xz) - 1):
        ax, az = float(pts_xz[i][0]), float(pts_xz[i][1])
        bx, bz = float(pts_xz[i + 1][0]), float(pts_xz[i + 1][1])
        dx, dz = bx - ax, bz - az
        seg2 = dx * dx + dz * dz
        t = 0.0 if seg2 <= 1e-10 else max(0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / seg2))
        cx, cz = ax + t * dx, az + t * dz
        d2 = (px - cx) ** 2 + (pz - cz) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_x, best_z = cx, cz
    return math.sqrt(best_d2), best_x, best_z


class _PreGenerateDialog(QtWidgets.QDialog):
    """Pre-generation resolution dialog mirroring Blender's ``INBTW_OT_Generate`` prompt.

    Handles missing Target Rig Start/End snapshots, uncaptured canonical In-Betweens,
    Path Curve vs Pose conflicts, and proportional timing adjustments in one modal step.
    """

    def __init__(
        self,
        parent,
        missing_poses: List[str],
        clip_start: int,
        clip_end: int,
        uncap_inb_labels: List[Tuple[int, str]],
        target_rig_short: str,
        conflicts: List[dict],
        timing_plan: dict,
        can_capture_canonical: bool = False,
        canon_start_label: str = "",
        canon_end_label: str = "",
        conflicts_canonical: Optional[List[dict]] = None,
        conflicts_timeline: Optional[List[dict]] = None,
        timing_plan_canonical: Optional[dict] = None,
        timing_plan_timeline: Optional[dict] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Generate Motion — Pre-Check")
        self.setMinimumWidth(460)
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)
        apply_theme(self)

        self._missing_poses = list(missing_poses)
        self._can_capture_canonical = bool(can_capture_canonical)
        self._clip_start = int(clip_start)
        self._clip_end = int(clip_end)
        self._target_rig_short = str(target_rig_short or "Target Rig")
        self._canon_start_label = str(canon_start_label or "Start_Pose")
        self._canon_end_label = str(canon_end_label or "End_Pose")
        self._uncap_indices = [idx for idx, _ in uncap_inb_labels]
        self._conflicts_canonical = list(conflicts if conflicts_canonical is None else conflicts_canonical)
        self._conflicts_timeline = list(conflicts if conflicts_timeline is None else conflicts_timeline)
        self._timing_plan_canonical = dict(timing_plan or {}) if timing_plan_canonical is None else dict(timing_plan_canonical or {})
        self._timing_plan_timeline = dict(timing_plan or {}) if timing_plan_timeline is None else dict(timing_plan_timeline or {})

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        # Section A: Missing Target Rig Start/End poses
        self.bg_missing = QtWidgets.QButtonGroup(self)
        self.rb_cap_canon = QtWidgets.QRadioButton("Retarget Canonical Start/End onto Target Rig")
        self.rb_cap_tl = QtWidgets.QRadioButton("Capture Missing Pose(s) from Timeline")
        self.rb_enable_tl = QtWidgets.QRadioButton("Enable 'Read Directly From Timeline'")
        self.rb_use_canon = QtWidgets.QRadioButton("Switch to Canonical Rigs (Retarget Output)")
        if self._missing_poses:
            mbox = QtWidgets.QGroupBox("Target Rig Start/End pose(s) not captured")
            mlay = QtWidgets.QVBoxLayout(mbox)
            mlay.setSpacing(4)
            self.lbl_missing = QtWidgets.QLabel("")
            self.lbl_missing.setWordWrap(True)
            self.lbl_missing.setStyleSheet("color: #f6ad55; font-size: 16px;")
            mlay.addWidget(self.lbl_missing)

            self.rb_cap_canon.setToolTip("Retarget existing Canonical Start/End pose(s) onto your Target Rig at their exact scene positions")
            self.rb_cap_tl.setToolTip("Capture missing Start/End snapshots from Target Rig at Clip Start / Clip End")
            self.rb_enable_tl.setToolTip("Read Start & End directly from keyframed Target Rig timeline (preserves outer keys)")
            self.rb_use_canon.setToolTip("Generate from Canonical Start/End skeletons and retarget output onto Target Rig")
            buttons = (
                (self.rb_cap_canon, self.rb_cap_tl, self.rb_enable_tl, self.rb_use_canon)
                if self._can_capture_canonical
                else (self.rb_cap_tl, self.rb_enable_tl, self.rb_use_canon)
            )
            if self._can_capture_canonical:
                self.rb_cap_canon.setChecked(True)
            else:
                self.rb_cap_tl.setChecked(True)
            for rb in buttons:
                self.bg_missing.addButton(rb)
                mlay.addWidget(rb)
                rb.toggled.connect(self._update_visibility)
            lay.addWidget(mbox)

        # Wrapper for sections B/C/D (hidden when switching to Canonical Rigs, matching Blender)
        self.tail_container = QtWidgets.QWidget()
        tlay = QtWidgets.QVBoxLayout(self.tail_container)
        tlay.setContentsMargins(0, 0, 0, 0)
        tlay.setSpacing(8)

        # Section B: Uncaptured Canonical In-Betweens
        self.chk_cap_inbs = QtWidgets.QCheckBox("Capture Canonical In-Between(s) onto Target Rig")
        self.chk_cap_inbs.setChecked(True)
        if uncap_inb_labels:
            ubox = QtWidgets.QGroupBox("Canonical In-Between(s) not captured on Target Rig")
            ulay = QtWidgets.QVBoxLayout(ubox)
            ulay.setSpacing(4)
            self.chk_cap_inbs.toggled.connect(self._update_visibility)
            ulay.addWidget(self.chk_cap_inbs)
            self.lbl_uncap_list = QtWidgets.QLabel(
                "\n".join(f"• {lbl} -> {target_rig_short} (same pose & path spot)" for _, lbl in uncap_inb_labels[:6])
            )
            self.lbl_uncap_list.setStyleSheet("color: #9aa0a6; font-size: 16px;")
            ulay.addWidget(self.lbl_uncap_list)
            tlay.addWidget(ubox)

        # Section C: Path vs Pose Conflicts
        self.cbox = QtWidgets.QGroupBox("Pose(s) conflict with Path Curve")
        clay = QtWidgets.QVBoxLayout(self.cbox)
        clay.setSpacing(4)
        self.lbl_conflicts = QtWidgets.QLabel("")
        self.lbl_conflicts.setWordWrap(True)
        self.lbl_conflicts.setStyleSheet("color: #f6ad55; font-size: 16px;")
        clay.addWidget(self.lbl_conflicts)
        self.rb_move_path = QtWidgets.QRadioButton("Move Pose(s) to Path")
        self.rb_fit_path = QtWidgets.QRadioButton("Fit Path Curve to Start/End")
        self.rb_soften_root = QtWidgets.QRadioButton("Ignore Pose Root (Follow Path)")
        self.rb_continue = QtWidgets.QRadioButton("Continue Anyway")
        self.rb_move_path.setChecked(True)
        self.bg_conflict = QtWidgets.QButtonGroup(self)
        for rb in (self.rb_move_path, self.rb_fit_path, self.rb_soften_root, self.rb_continue):
            self.bg_conflict.addButton(rb)
            clay.addWidget(rb)
        tlay.addWidget(self.cbox)

        # Section D: Proportional Timing Adjustment
        self.chk_rescale_inbs = QtWidgets.QCheckBox("Adjust In-Between Timing Proportionally")
        self.chk_rescale_inbs.setChecked(True)
        self.chk_rescale_hdls = QtWidgets.QCheckBox("Adjust Handle & Marker Timing Proportionally")
        self.chk_rescale_hdls.setChecked(True)
        self.tpbox = QtWidgets.QGroupBox("Clip Length Changed")
        tplay = QtWidgets.QVBoxLayout(self.tpbox)
        tplay.setSpacing(4)
        tplay.addWidget(self.chk_rescale_inbs)
        self.lbl_tp_inbs = QtWidgets.QLabel("")
        self.lbl_tp_inbs.setStyleSheet("color: #9aa0a6; font-size: 16px;")
        tplay.addWidget(self.lbl_tp_inbs)
        tplay.addWidget(self.chk_rescale_hdls)
        self.lbl_tp_hdls = QtWidgets.QLabel("")
        self.lbl_tp_hdls.setStyleSheet("color: #9aa0a6; font-size: 16px;")
        tplay.addWidget(self.lbl_tp_hdls)
        tlay.addWidget(self.tpbox)

        lay.addWidget(self.tail_container)

        # Buttons
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        ok_btn = btns.button(QtWidgets.QDialogButtonBox.Ok)
        if ok_btn is not None:
            ok_btn.setText("Generate")
            ok_btn.setIcon(get_icon("ml_inbetweener.png"))
            ok_btn.setProperty("role", "primary")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

        self._update_visibility()

    def _update_visibility(self) -> None:
        use_canon_cap = bool(self._missing_poses and self._can_capture_canonical and self.rb_cap_canon.isChecked())
        if self._missing_poses and hasattr(self, "lbl_missing"):
            lines = []
            if "START" in self._missing_poses:
                if use_canon_cap:
                    lines.append(f"• Start: {self._canon_start_label} -> {self._target_rig_short} (same pose & position)")
                else:
                    lines.append(f"• Missing Start Pose (Timeline F{self._clip_start})")
            if "END" in self._missing_poses:
                if use_canon_cap:
                    lines.append(f"• End: {self._canon_end_label} -> {self._target_rig_short} (same pose & position)")
                else:
                    lines.append(f"• Missing End Pose (Timeline F{self._clip_end})")
            self.lbl_missing.setText("\n".join(lines))

        switching_canon = bool(self._missing_poses) and self.rb_use_canon.isChecked()
        self.tail_container.setVisible(not switching_canon)
        if hasattr(self, "lbl_uncap_list"):
            self.lbl_uncap_list.setVisible(self.chk_cap_inbs.isChecked())

        inc_uncap = bool(self._uncap_indices and self.chk_cap_inbs.isChecked())
        raw_conflicts = self._conflicts_canonical if use_canon_cap else self._conflicts_timeline
        active_c = [
            c for c in raw_conflicts
            if c.get("kind") != "INBETWEEN"
            or int(c.get("idx", -1)) not in self._uncap_indices
            or inc_uncap
        ]
        self.cbox.setVisible(bool(active_c))
        if active_c:
            lines = []
            for c in active_c:
                if c.get("kind") == "ENDPOINT":
                    lines.append(f"• {c['name']}")
                else:
                    lines.append(f"• {c['name']} is {c['dist_m']:.2f}m off the path")
            self.lbl_conflicts.setText("\n".join(lines))

        tp = self._timing_plan_canonical if use_canon_cap else self._timing_plan_timeline
        if tp and tp.get("items"):
            self.tpbox.setVisible(True)
            self.tpbox.setTitle(f"Clip length changed ({tp['prev_frames']}f -> ~{tp['est_frames']}f)")
            inb_items = [it for it in tp["items"] if it["kind"] == "INBETWEEN"]
            hdl_items = [it for it in tp["items"] if it["kind"] != "INBETWEEN"]
            self.chk_rescale_inbs.setVisible(bool(inb_items))
            self.lbl_tp_inbs.setVisible(bool(inb_items))
            if inb_items:
                self.lbl_tp_inbs.setText("\n".join(f"• {it['label']}: {it['old']} -> {it['new']}" for it in inb_items[:6]))
            self.chk_rescale_hdls.setVisible(bool(hdl_items))
            self.lbl_tp_hdls.setVisible(bool(hdl_items))
            if hdl_items:
                self.lbl_tp_hdls.setText("\n".join(f"• {it['label']}: {it['old']} -> {it['new']}" for it in hdl_items[:6]))
        else:
            self.tpbox.setVisible(False)
        self.adjustSize()

    def result_choices(self) -> dict:
        missing_action = "CAPTURE_TIMELINE"
        if self._can_capture_canonical and self.rb_cap_canon.isChecked():
            missing_action = "CAPTURE_CANONICAL"
        elif self.rb_enable_tl.isChecked():
            missing_action = "ENABLE_TIMELINE"
        elif self.rb_use_canon.isChecked():
            missing_action = "USE_CANONICAL"

        conflict_action = "MOVE_TO_PATH"
        if self.rb_fit_path.isChecked():
            conflict_action = "FIT_PATH"
        elif self.rb_soften_root.isChecked():
            conflict_action = "SOFTEN_ROOT"
        elif self.rb_continue.isChecked():
            conflict_action = "CONTINUE"

        return {
            "missing_pose_action": missing_action,
            "capture_canonical_inbetweens": bool(self.chk_cap_inbs.isChecked()),
            "conflict_action": conflict_action,
            "rescale_inbetween_timing": bool(self.chk_rescale_inbs.isChecked()),
            "rescale_handle_timing": bool(self.chk_rescale_hdls.isChecked()),
        }


class MLInbetweenerWindow(QtWidgets.QDialog):
    """Main Maya UI window for ML Motion Inbetweener (5 tabs + sticky footer)."""

    WINDOW_TITLE = "ML Motion Inbetweener"
    OBJECT_NAME = "MLInbetweenerMainWindow"
    SETTINGS_ORG = "MLInbetweener"
    SETTINGS_APP = "MayaPlugin"

    def __init__(self, parent=None):
        super().__init__(parent or get_maya_main_window())
        self.setObjectName(self.OBJECT_NAME)
        self.setWindowTitle(self.WINDOW_TITLE)
        self.setWindowIcon(get_icon("ml_inbetweener.png"))
        self.resize(620, 820)
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)

        # Scene workflow state
        self._inbetweens: List[dict] = []
        self._handles: List[dict] = []
        self._path_markers: List[dict] = []
        self._axis_rows: Dict[str, _FloatSliderRow] = {}
        self._cached_meta: Optional[dict] = None
        self._updating_preset = False

        # Target Rig single-rig pose snapshots & timing reference
        self._target_start_snap: Optional[dict] = None
        self._target_end_snap: Optional[dict] = None
        self._captured_end_from_canonical: bool = False
        self._last_timing_ref_frames: int = 0

        # Native-Maya 3D viewport guides (zero custom Maya plugins)
        self._guides = ViewportGuidesManager()
        self._guide_refresh_timer = QtCore.QTimer(self)
        self._guide_refresh_timer.setSingleShot(True)
        self._guide_refresh_timer.setInterval(30)
        self._guide_refresh_timer.timeout.connect(self._rebuild_viewport_guides)
        self._script_jobs: List[int] = []
        self._was_editing_path: bool = False
        self._timing_strip: Optional[TimingStripDockWidget] = None

        self._build_ui()
        apply_theme(self)
        self._load_settings()
        self._refresh_all_dynamic_ui()
        self._install_maya_script_jobs()

        # Ensure initial size fits all 6 tabs horizontally and the full Poses tab vertically without scrollbars.
        self.tabs.tabBar().adjustSize()
        self._poses_page.adjustSize()
        self._footer_box.adjustSize()
        tab_bar_w = self.tabs.tabBar().sizeHint().width() + 36
        poses_h = self._poses_page.sizeHint().height()
        tab_h = self.tabs.tabBar().sizeHint().height()
        footer_h = self._footer_box.sizeHint().height()
        ideal_h = poses_h + tab_h + footer_h + 52
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            avail_h = screen.availableGeometry().height()
            ideal_h = min(ideal_h, max(640, avail_h - 64))
        self.resize(max(740, tab_bar_w), max(840, ideal_h))

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.tabs = QtWidgets.QTabWidget()
        self.mapping_tab = MappingTabWidget(
            get_runtime_cfg=self._runtime_cfg,
            get_skeleton_meta=self._get_skeleton_meta,
            run_with_progress=self._run_with_progress,
            parent=self,
        )
        self.mapping_tab.mappingChanged.connect(self._on_mapping_state_changed)
        self.mapping_tab.retargetRequested.connect(self._on_retarget_generated_now)

        self.tabs.addTab(self._build_tab_poses(), get_icon("bookmark-24.png"), "Poses")
        self.tabs.addTab(self._build_tab_guides(), get_icon("edit-pencil-24.png"), "Guides")
        self.tabs.addTab(self._build_tab_feel(), get_icon("sun-24.png"), "Feel")
        self.tabs.addTab(self.mapping_tab, get_icon("connect-24.png"), "Mapping")
        self.tabs.addTab(self._build_tab_settings(), get_icon("settings-24.png"), "Settings")
        self.tabs.addTab(self._build_tab_about(), get_icon("info-24.png"), "About")
        self.tabs.setIconSize(QtCore.QSize(18, 18))
        root.addWidget(self.tabs, 1)

        self._footer_box = self._build_footer()
        root.addWidget(self._footer_box)

    def _build_tab_poses(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        page = QtWidgets.QWidget()
        self._poses_page = page
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # Pose Source Switcher (shown only when Target Rig Mapping is enabled & assigned)
        self.pose_source_bar = QtWidgets.QWidget()
        ps_lay = QtWidgets.QHBoxLayout(self.pose_source_bar)
        ps_lay.setContentsMargins(0, 0, 0, 0)
        self.rb_src_target = QtWidgets.QRadioButton("Target Rig Poses")
        self.rb_src_target.setToolTip("Pose and capture Start, End, and In-Betweens directly on your mapped custom Target Rig")
        self.rb_src_canon = QtWidgets.QRadioButton("Canonical Rigs")
        self.rb_src_canon.setToolTip("Pose standalone canonical skeletons (Start_Pose, End_Pose, InBetween) and retarget the result")
        self.rb_src_target.setChecked(True)
        self.rb_src_target.toggled.connect(self._refresh_poses_mode_ui)
        ps_lay.addWidget(self.rb_src_target)
        ps_lay.addWidget(self.rb_src_canon)
        ps_lay.addStretch(1)
        self.pose_source_bar.setVisible(False)
        lay.addWidget(self.pose_source_bar)

        # --- Target Rig Boundary Pose Box ---
        self.target_pose_box = QtWidgets.QGroupBox("Target Rig Poses")
        tp_lay = QtWidgets.QVBoxLayout(self.target_pose_box)
        tp_lay.setSpacing(5)

        self.chk_target_timeline = QtWidgets.QCheckBox("Read Directly From Timeline")
        self.chk_target_timeline.setToolTip("Read Start (Clip Start F) & End (Clip End F) live from keyframed Target Rig timeline; keys outside range stay intact")
        self.chk_target_timeline.toggled.connect(self._refresh_poses_mode_ui)
        tp_lay.addWidget(self.chk_target_timeline)

        self.lbl_target_tl_info = QtWidgets.QLabel("")
        self.lbl_target_tl_info.setWordWrap(True)
        self.lbl_target_tl_info.setStyleSheet("color: #8ab4f8; font-size: 16px; padding: 4px; background: rgba(138,180,248,0.08); border-radius: 3px;")
        self.lbl_target_tl_info.setVisible(False)
        tp_lay.addWidget(self.lbl_target_tl_info)

        self.target_snap_container = QtWidgets.QWidget()
        ts_lay = QtWidgets.QVBoxLayout(self.target_snap_container)
        ts_lay.setContentsMargins(0, 0, 0, 0)
        ts_lay.setSpacing(4)

        r_ts = QtWidgets.QHBoxLayout()
        self.btn_cap_start = QtWidgets.QPushButton("Capture Start Pose")
        self.btn_cap_start.setIcon(get_icon("bookmark-24.png"))
        self.btn_cap_start.clicked.connect(lambda: self._on_capture_target_pose("START"))
        self.btn_rst_start = QtWidgets.QPushButton("Restore")
        self.btn_rst_start.setIcon(get_icon("restart-24.png"))
        self.btn_rst_start.setFixedWidth(105)
        self.btn_rst_start.setEnabled(False)
        self.btn_rst_start.clicked.connect(lambda: self._on_restore_target_pose("START"))
        r_ts.addWidget(self.btn_cap_start, 1)
        r_ts.addWidget(self.btn_rst_start)
        ts_lay.addLayout(r_ts)

        r_te = QtWidgets.QHBoxLayout()
        self.btn_cap_end = QtWidgets.QPushButton("Capture End Pose")
        self.btn_cap_end.setIcon(get_icon("bookmark-24.png"))
        self.btn_cap_end.clicked.connect(lambda: self._on_capture_target_pose("END"))
        self.btn_rst_end = QtWidgets.QPushButton("Restore")
        self.btn_rst_end.setIcon(get_icon("restart-24.png"))
        self.btn_rst_end.setFixedWidth(105)
        self.btn_rst_end.setEnabled(False)
        self.btn_rst_end.clicked.connect(lambda: self._on_restore_target_pose("END"))
        r_te.addWidget(self.btn_cap_end, 1)
        r_te.addWidget(self.btn_rst_end)
        ts_lay.addLayout(r_te)

        self.btn_cap_both_tl = QtWidgets.QPushButton("Capture Both From Timeline (F1 & F90)")
        self.btn_cap_both_tl.setIcon(get_icon("clock-24.png"))
        self.btn_cap_both_tl.clicked.connect(lambda: self._on_capture_target_pose("RANGE"))
        ts_lay.addWidget(self.btn_cap_both_tl)

        self.btn_cap_both_canon = QtWidgets.QPushButton("Retarget Both From Canonical Rigs")
        self.btn_cap_both_canon.setIcon(get_icon("connect-24.png"))
        self.btn_cap_both_canon.setToolTip("Retarget Canonical Start and End poses onto Target Rig at their exact scene positions")
        self.btn_cap_both_canon.clicked.connect(lambda: self._on_capture_target_pose("CANONICAL_BOTH"))
        self.btn_cap_both_canon.setVisible(False)
        ts_lay.addWidget(self.btn_cap_both_canon)

        tp_lay.addWidget(self.target_snap_container)
        self.target_pose_box.setVisible(False)
        lay.addWidget(self.target_pose_box)

        # --- Canonical Rigs Boundary Pose Box ---
        self.canon_pose_box = QtWidgets.QGroupBox("Start & End Poses")
        se_lay = QtWidgets.QVBoxLayout(self.canon_pose_box)
        se_lay.setSpacing(5)

        spawn_row = QtWidgets.QHBoxLayout()
        btn_spawn_start = QtWidgets.QPushButton("Spawn Start + End Rigs")
        btn_spawn_start.setIcon(get_icon("spawn-rig-24.png"))
        btn_spawn_start.clicked.connect(self._on_spawn_start_end_rigs)
        btn_spawn_one = QtWidgets.QPushButton("Spawn Single Rig")
        btn_spawn_one.setIcon(get_icon("spawn-rig-24.png"))
        btn_spawn_one.clicked.connect(self._on_spawn_single_rig)
        spawn_row.addWidget(btn_spawn_start)
        spawn_row.addWidget(btn_spawn_one)
        se_lay.addLayout(spawn_row)

        se_form = QtWidgets.QFormLayout()
        self.ed_start_rig = QtWidgets.QLineEdit()
        self.ed_start_rig.setPlaceholderText("Select Start Hips joint -> Use Sel")
        self.ed_start_rig.setToolTip("Root Hips joint of the Start Pose skeleton")
        btn_pick_start = QtWidgets.QPushButton("Use Sel")
        btn_pick_start.setIcon(get_icon("search-24.png"))
        btn_pick_start.setToolTip("Assign currently selected joint/rig as Start Pose")
        btn_pick_start.clicked.connect(lambda: self._pick_selected_into(self.ed_start_rig, True))
        r_start = QtWidgets.QHBoxLayout()
        r_start.addWidget(self.ed_start_rig, 1)
        r_start.addWidget(btn_pick_start)
        se_form.addRow("Start Rig:", r_start)

        self.ed_end_rig = QtWidgets.QLineEdit()
        self.ed_end_rig.setPlaceholderText("Select End Hips joint -> Use Sel")
        self.ed_end_rig.setToolTip("Root Hips joint of the End Pose skeleton")
        btn_pick_end = QtWidgets.QPushButton("Use Sel")
        btn_pick_end.setIcon(get_icon("search-24.png"))
        btn_pick_end.setToolTip("Assign currently selected joint/rig as End Pose")
        btn_pick_end.clicked.connect(lambda: self._pick_selected_into(self.ed_end_rig, True))
        r_end = QtWidgets.QHBoxLayout()
        r_end.addWidget(self.ed_end_rig, 1)
        r_end.addWidget(btn_pick_end)
        se_form.addRow("End Rig:", r_end)
        se_lay.addLayout(se_form)
        lay.addWidget(self.canon_pose_box)

        # --- Shared Soft End Pose Weights ---
        ew_box = QtWidgets.QGroupBox("End Pose Constraint Weights")
        ew_lay = QtWidgets.QVBoxLayout(ew_box)
        ew_lay.setSpacing(4)
        self.chk_end_weights = QtWidgets.QCheckBox("Soft End Pose Weights (0 = free, 0.5 = soft, 1 = lock)")
        self.chk_end_weights.setToolTip("Enable per-body-group weights on the End Pose so specific limbs can stay soft or free instead of hard-locked")
        self.end_weights_widget = _BodyWeightsWidget()
        self.end_weights_widget.setVisible(False)
        self.chk_end_weights.toggled.connect(self.end_weights_widget.setVisible)
        ew_lay.addWidget(self.chk_end_weights)
        ew_lay.addWidget(self.end_weights_widget)
        lay.addWidget(ew_box)

        # --- In-Between Poses (works in both Target Rig & Canonical mode) ---
        inb_box = QtWidgets.QGroupBox("In-Between Poses (Optional)")
        inb_lay = QtWidgets.QVBoxLayout(inb_box)
        inb_lay.setSpacing(5)

        # Canonical action row
        self.inb_canon_btns = QtWidgets.QWidget()
        ic_lay = QtWidgets.QHBoxLayout(self.inb_canon_btns)
        ic_lay.setContentsMargins(0, 0, 0, 0)
        btn_add_inb = QtWidgets.QPushButton("Add Sel")
        btn_add_inb.setIcon(get_icon("plus-24.png"))
        btn_add_inb.clicked.connect(self._on_add_inbetween_selected)
        btn_dup_inb = QtWidgets.QPushButton("Dup Start")
        btn_dup_inb.setIcon(get_icon("duplicate-24.png"))
        btn_dup_inb.clicked.connect(self._on_dup_start_inbetween)
        btn_snap_inb = QtWidgets.QPushButton("Snap")
        btn_snap_inb.setIcon(get_icon("snap-24.png"))
        btn_snap_inb.setToolTip("Copy Generated_Motion's pose at the current frame onto the selected In-Between rig")
        btn_snap_inb.clicked.connect(self._on_snap_inbetween)
        btn_del_inb = QtWidgets.QPushButton("Remove")
        btn_del_inb.setIcon(get_icon("trash-24.png"))
        btn_del_inb.clicked.connect(self._on_remove_inbetween)
        ic_lay.addWidget(btn_add_inb)
        ic_lay.addWidget(btn_dup_inb)
        ic_lay.addWidget(btn_snap_inb)
        ic_lay.addWidget(btn_del_inb)
        inb_lay.addWidget(self.inb_canon_btns)

        # Target Rig action row
        self.inb_target_btns = QtWidgets.QWidget()
        it_lay = QtWidgets.QHBoxLayout(self.inb_target_btns)
        it_lay.setContentsMargins(0, 0, 0, 0)
        btn_cap_inb_add = QtWidgets.QPushButton("Capture")
        btn_cap_inb_add.setIcon(get_icon("plus-24.png"))
        btn_cap_inb_add.setToolTip("Capture current Target Rig pose as a new In-Between")
        btn_cap_inb_add.clicked.connect(lambda: self._on_capture_target_pose("INBETWEEN_ADD"))
        btn_cap_inb_upd = QtWidgets.QPushButton("Re-Capture")
        btn_cap_inb_upd.setIcon(get_icon("bookmark-24.png"))
        btn_cap_inb_upd.clicked.connect(lambda: self._on_capture_target_pose("INBETWEEN_ACTIVE"))
        btn_rst_inb = QtWidgets.QPushButton("Restore")
        btn_rst_inb.setIcon(get_icon("restart-24.png"))
        btn_rst_inb.clicked.connect(lambda: self._on_restore_target_pose("INBETWEEN_ACTIVE"))
        btn_del_inb_t = QtWidgets.QPushButton("Remove")
        btn_del_inb_t.setIcon(get_icon("trash-24.png"))
        btn_del_inb_t.clicked.connect(self._on_remove_inbetween)
        it_lay.addWidget(btn_cap_inb_add)
        it_lay.addWidget(btn_cap_inb_upd)
        it_lay.addWidget(btn_rst_inb)
        it_lay.addWidget(btn_del_inb_t)
        self.inb_target_btns.setVisible(False)
        inb_lay.addWidget(self.inb_target_btns)

        self.lst_inbetweens = QtWidgets.QListWidget()
        self.lst_inbetweens.setMaximumHeight(96)
        self.lst_inbetweens.currentRowChanged.connect(self._on_select_inbetween)
        inb_lay.addWidget(self.lst_inbetweens)

        # Active in-between settings
        inb_f_row = QtWidgets.QHBoxLayout()
        self.chk_inb_auto_frame = QtWidgets.QCheckBox("Auto Frame")
        self.chk_inb_auto_frame.setChecked(True)
        self.chk_inb_auto_frame.setToolTip("Place the In-Between automatically along the timeline based on spatial distance between Start and End")
        self.spin_inb_frame = QtWidgets.QSpinBox()
        self.spin_inb_frame.setRange(2, 1200)
        self.spin_inb_frame.setValue(30)
        self.spin_inb_frame.setEnabled(False)
        self.spin_inb_frame.setToolTip("Exact target Maya frame where this In-Between pose must be reached")
        inb_f_row.addWidget(self.chk_inb_auto_frame)
        inb_f_row.addWidget(QtWidgets.QLabel("Frame:"))
        inb_f_row.addWidget(self.spin_inb_frame)
        inb_f_row.addStretch(1)
        inb_lay.addLayout(inb_f_row)

        self.inb_weights_widget = _BodyWeightsWidget()
        inb_lay.addWidget(self.inb_weights_widget)

        self.chk_inb_auto_frame.toggled.connect(self._on_edit_inbetween)
        self.spin_inb_frame.valueChanged.connect(self._on_edit_inbetween)
        self.inb_weights_widget.weightsChanged.connect(self._on_edit_inbetween)

        lay.addWidget(inb_box)
        lay.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _build_tab_guides(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # 3D Effector Handles (matches Blender tab order: Handles first, then Floor Path Curve)
        h_box = QtWidgets.QGroupBox("3D Effector Handles (Locators)")
        h_lay = QtWidgets.QVBoxLayout(h_box)
        h_lay.setSpacing(5)

        h_btns = QtWidgets.QHBoxLayout()
        btn_spawn_hdl = QtWidgets.QPushButton("Spawn")
        btn_spawn_hdl.setIcon(get_icon("spawn-handle-24.png"))
        btn_spawn_hdl.setToolTip("Spawn a handle Locator at the character's effector on the current frame")
        btn_spawn_hdl.clicked.connect(self._on_spawn_handle)
        btn_add_hdl = QtWidgets.QPushButton("Add Sel")
        btn_add_hdl.setIcon(get_icon("plus-24.png"))
        btn_add_hdl.clicked.connect(self._on_add_handle_selected)
        btn_snap_hdl = QtWidgets.QPushButton("Snap")
        btn_snap_hdl.setIcon(get_icon("snap-24.png"))
        btn_snap_hdl.setToolTip("Snap the active handle Locator onto the character's effector at the current frame")
        btn_snap_hdl.clicked.connect(self._on_snap_handle)
        btn_del_hdl = QtWidgets.QPushButton("Remove")
        btn_del_hdl.setIcon(get_icon("trash-24.png"))
        btn_del_hdl.clicked.connect(self._on_remove_handle)
        h_btns.addWidget(btn_spawn_hdl)
        h_btns.addWidget(btn_add_hdl)
        h_btns.addWidget(btn_snap_hdl)
        h_btns.addWidget(btn_del_hdl)
        h_lay.addLayout(h_btns)

        self.lst_handles = QtWidgets.QListWidget()
        self.lst_handles.setMaximumHeight(96)
        self.lst_handles.currentRowChanged.connect(self._on_select_handle)
        h_lay.addWidget(self.lst_handles)

        h_grid = QtWidgets.QGridLayout()
        self.cmb_hdl_eff = QtWidgets.QComboBox()
        for key, lbl in EFFECTOR_OPTIONS:
            self.cmb_hdl_eff.addItem(lbl, key)
        self.cmb_hdl_eff.setToolTip("Character effector (hand, foot, or head) guided toward this 3D locator")
        self.cmb_hdl_mode = QtWidgets.QComboBox()
        self.cmb_hdl_mode.addItem("Static", "HOLD")
        self.cmb_hdl_mode.addItem("Trajectory", "TRAJECTORY")
        self.cmb_hdl_mode.setToolTip("Static: hold at the locator's current world position. Trajectory: sample animated locator position per frame.")
        self.spin_hdl_f0 = QtWidgets.QSpinBox()
        self.spin_hdl_f0.setRange(1, 1200)
        self.spin_hdl_f0.setValue(15)
        self.spin_hdl_f0.setToolTip("First frame where this 3D handle begins pulling the effector")
        self.spin_hdl_f1 = QtWidgets.QSpinBox()
        self.spin_hdl_f1.setRange(1, 1200)
        self.spin_hdl_f1.setValue(35)
        self.spin_hdl_f1.setToolTip("Last frame where this 3D handle influences the effector")
        self.spin_hdl_ein = QtWidgets.QSpinBox()
        self.spin_hdl_ein.setRange(0, 60)
        self.spin_hdl_ein.setValue(8)
        self.spin_hdl_ein.setToolTip("Number of frames to smoothly ramp handle weight from 0 up to full strength")
        self.spin_hdl_eout = QtWidgets.QSpinBox()
        self.spin_hdl_eout.setRange(0, 60)
        self.spin_hdl_eout.setValue(8)
        self.spin_hdl_eout.setToolTip("Number of frames to smoothly ramp handle weight from full strength back down to 0")
        self.spin_hdl_w = QtWidgets.QDoubleSpinBox()
        self.spin_hdl_w.setRange(0.0, 1.0)
        self.spin_hdl_w.setSingleStep(0.1)
        self.spin_hdl_w.setValue(0.9)
        self.spin_hdl_w.setToolTip("Peak guidance strength (0 = off, 1 = strict contact/lock)")
        self.cmb_hdl_ease = QtWidgets.QComboBox()
        for key, lbl in EASE_OPTIONS:
            self.cmb_hdl_ease.addItem(lbl, key)
        self.cmb_hdl_ease.setToolTip("Easing curve shape used for the Ease In and Ease Out ramps")

        h_grid.addWidget(QtWidgets.QLabel("Effector:"), 0, 0)
        h_grid.addWidget(self.cmb_hdl_eff, 0, 1)
        h_grid.addWidget(QtWidgets.QLabel("Mode:"), 0, 2)
        h_grid.addWidget(self.cmb_hdl_mode, 0, 3)
        h_grid.addWidget(QtWidgets.QLabel("Start F:"), 1, 0)
        h_grid.addWidget(self.spin_hdl_f0, 1, 1)
        h_grid.addWidget(QtWidgets.QLabel("End F:"), 1, 2)
        h_grid.addWidget(self.spin_hdl_f1, 1, 3)
        h_grid.addWidget(QtWidgets.QLabel("Ease In:"), 2, 0)
        h_grid.addWidget(self.spin_hdl_ein, 2, 1)
        h_grid.addWidget(QtWidgets.QLabel("Ease Out:"), 2, 2)
        h_grid.addWidget(self.spin_hdl_eout, 2, 3)
        h_grid.addWidget(QtWidgets.QLabel("Ease:"), 3, 0)
        h_grid.addWidget(self.cmb_hdl_ease, 3, 1)
        h_grid.addWidget(QtWidgets.QLabel("Weight:"), 3, 2)
        h_grid.addWidget(self.spin_hdl_w, 3, 3)

        for w in (self.cmb_hdl_eff, self.cmb_hdl_mode, self.cmb_hdl_ease):
            w.currentIndexChanged.connect(self._on_edit_handle)
        for w in (self.spin_hdl_f0, self.spin_hdl_f1, self.spin_hdl_ein, self.spin_hdl_eout, self.spin_hdl_w):
            w.valueChanged.connect(self._on_edit_handle)

        h_lay.addLayout(h_grid)
        lay.addWidget(h_box)

        # Floor Path Curve
        p_box = QtWidgets.QGroupBox("Floor Path Curve (Maya NURBS Curve)")
        p_lay = QtWidgets.QVBoxLayout(p_box)
        p_lay.setSpacing(5)

        r_curve = QtWidgets.QHBoxLayout()
        btn_spawn_curve = QtWidgets.QPushButton("Spawn")
        btn_spawn_curve.setIcon(get_icon("spawn-path-24.png"))
        btn_spawn_curve.setToolTip("Create an editable Motion_Path NURBS floor curve connecting Start, In-Betweens, and End")
        btn_spawn_curve.clicked.connect(self._on_spawn_path_curve)
        self.ed_path_curve = QtWidgets.QLineEdit()
        self.ed_path_curve.setPlaceholderText("Optional NURBS curve")
        self.ed_path_curve.setToolTip("Maya NURBS floor curve guiding the character's travel trajectory (right-click curve -> Control Vertex to reshape)")
        self.ed_path_curve.textChanged.connect(lambda _t: self._refresh_path_speed_label())
        btn_pick_curve = QtWidgets.QPushButton("Use Sel")
        btn_pick_curve.setIcon(get_icon("search-24.png"))
        btn_pick_curve.setToolTip("Use currently selected Maya NURBS curve as the Floor Path")
        btn_pick_curve.clicked.connect(lambda: self._pick_selected_into(self.ed_path_curve, False))
        btn_clr_curve = QtWidgets.QPushButton("Clear")
        btn_clr_curve.setIcon(get_icon("close-24.png"))
        btn_clr_curve.setToolTip("Clear the Floor Path Curve assignment")
        btn_clr_curve.clicked.connect(self.ed_path_curve.clear)
        r_curve.addWidget(btn_spawn_curve)
        r_curve.addWidget(self.ed_path_curve, 1)
        r_curve.addWidget(btn_pick_curve)
        r_curve.addWidget(btn_clr_curve)
        p_lay.addLayout(r_curve)

        r_pctrl = QtWidgets.QHBoxLayout()
        self.spin_path_strength = QtWidgets.QDoubleSpinBox()
        self.spin_path_strength.setRange(0.0, 1.0)
        self.spin_path_strength.setSingleStep(0.1)
        self.spin_path_strength.setValue(0.75)
        self.spin_path_strength.setToolTip("How tightly the root follows the NURBS floor curve (0 = ignore path, 1 = strict tracking)")
        self.chk_auto_turn = QtWidgets.QCheckBox("Auto-Turn Pelvis Along Path")
        self.chk_auto_turn.setToolTip("Automatically orient pelvis heading along the path tangent direction")
        self.chk_auto_turn.setChecked(True)
        r_pctrl.addWidget(QtWidgets.QLabel("Strength:"))
        r_pctrl.addWidget(self.spin_path_strength)
        r_pctrl.addWidget(self.chk_auto_turn, 1)
        p_lay.addLayout(r_pctrl)

        # Path Timing Markers
        pm_hdr = QtWidgets.QHBoxLayout()
        self.lbl_pm_hdr = QtWidgets.QLabel("Path Timing (Constant Speed)")
        self.lbl_pm_hdr.setStyleSheet("font-weight: bold; font-size: 16px;")
        btn_add_pm = QtWidgets.QPushButton("Add")
        btn_add_pm.setIcon(get_icon("plus-24.png"))
        btn_add_pm.clicked.connect(self._on_add_path_marker)
        btn_del_pm = QtWidgets.QPushButton("Remove")
        btn_del_pm.setIcon(get_icon("trash-24.png"))
        btn_del_pm.clicked.connect(self._on_remove_path_marker)
        btn_clr_pm = QtWidgets.QPushButton("Reset")
        btn_clr_pm.setIcon(get_icon("restart-24.png"))
        btn_clr_pm.clicked.connect(self._on_clear_path_markers)
        pm_hdr.addWidget(self.lbl_pm_hdr, 1)
        pm_hdr.addWidget(btn_add_pm)
        pm_hdr.addWidget(btn_del_pm)
        pm_hdr.addWidget(btn_clr_pm)
        p_lay.addLayout(pm_hdr)

        self.lst_path_markers = QtWidgets.QListWidget()
        self.lst_path_markers.setMaximumHeight(82)
        self.lst_path_markers.currentRowChanged.connect(self._on_select_path_marker)
        p_lay.addWidget(self.lst_path_markers)

        pm_grid = QtWidgets.QGridLayout()
        self.spin_pm_frame = QtWidgets.QSpinBox()
        self.spin_pm_frame.setRange(2, 1199)
        self.spin_pm_frame.setValue(30)
        self.spin_pm_frame.setToolTip("Frame at which the character arrives at this curve position")
        self.spin_pm_hold = QtWidgets.QSpinBox()
        self.spin_pm_hold.setRange(0, 300)
        self.spin_pm_hold.setValue(0)
        self.spin_pm_hold.setToolTip("Number of frames to pause/hold at this spot on the path (Auto Duration automatically expands to fit holds)")
        self.spin_pm_pos = QtWidgets.QDoubleSpinBox()
        self.spin_pm_pos.setRange(0.0, 100.0)
        self.spin_pm_pos.setSingleStep(5.0)
        self.spin_pm_pos.setSuffix("%")
        self.spin_pm_pos.setValue(50.0)
        self.spin_pm_pos.setToolTip("Arc-length progress along the Floor Path Curve (0% = start, 100% = end)")
        btn_snap_pm = QtWidgets.QPushButton("Snap")
        btn_snap_pm.setIcon(get_icon("snap-24.png"))
        btn_snap_pm.setToolTip("Set marker Pos% to closest point on curve to currently selected Maya object")
        btn_snap_pm.clicked.connect(self._on_snap_path_marker_to_selected)
        self.cmb_pm_ease = QtWidgets.QComboBox()
        self.cmb_pm_ease.addItem("Smooth", "SMOOTH")
        self.cmb_pm_ease.addItem("Linear", "LINEAR")
        self.cmb_pm_ease.setToolTip("Timing interpolation into this marker (Smooth S-curve or Linear constant speed)")

        pm_grid.addWidget(QtWidgets.QLabel("Frame:"), 0, 0)
        pm_grid.addWidget(self.spin_pm_frame, 0, 1)
        pm_grid.addWidget(QtWidgets.QLabel("Hold:"), 0, 2)
        pm_grid.addWidget(self.spin_pm_hold, 0, 3)
        pm_grid.addWidget(QtWidgets.QLabel("Pos:"), 1, 0)
        pos_row = QtWidgets.QHBoxLayout()
        pos_row.setContentsMargins(0, 0, 0, 0)
        pos_row.addWidget(self.spin_pm_pos, 1)
        pos_row.addWidget(btn_snap_pm)
        pm_grid.addLayout(pos_row, 1, 1)
        pm_grid.addWidget(QtWidgets.QLabel("Ease:"), 1, 2)
        pm_grid.addWidget(self.cmb_pm_ease, 1, 3)
        for w in (self.spin_pm_frame, self.spin_pm_hold, self.spin_pm_pos):
            w.valueChanged.connect(self._on_edit_path_marker)
        self.cmb_pm_ease.currentIndexChanged.connect(self._on_edit_path_marker)
        p_lay.addLayout(pm_grid)

        self.lbl_pm_speed = QtWidgets.QLabel("")
        self.lbl_pm_speed.setStyleSheet("color: #9aa0a6; font-size: 16px;")
        self.lbl_pm_speed.setVisible(False)
        p_lay.addWidget(self.lbl_pm_speed)

        lay.addWidget(p_box)
        lay.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _build_tab_feel(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(inner)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # Preset + CFG + Auto All header
        top_box = QtWidgets.QGroupBox("Motion Feel Preset & Strength")
        top_lay = QtWidgets.QVBoxLayout(top_box)
        top_lay.setSpacing(5)

        hdr = QtWidgets.QHBoxLayout()
        self.cmb_preset = QtWidgets.QComboBox()
        for key, label, _ in CURATED_FEEL_PRESETS:
            self.cmb_preset.addItem(label, key)
        self.cmb_preset.setToolTip("Apply a curated Motion Feel preset to the axes below")
        self.cmb_preset.currentIndexChanged.connect(self._on_preset_changed)
        btn_auto_all = QtWidgets.QPushButton("Auto All")
        btn_auto_all.setIcon(get_icon("restart-24.png"))
        btn_auto_all.setToolTip("Unpin all Motion Feel axes and return to Auto")
        btn_auto_all.clicked.connect(self._on_reset_auto_motion)
        hdr.addWidget(QtWidgets.QLabel("Feel:"))
        hdr.addWidget(self.cmb_preset, 1)
        hdr.addWidget(btn_auto_all)
        top_lay.addLayout(hdr)

        top_form = QtWidgets.QFormLayout()
        self.spin_cfg = QtWidgets.QDoubleSpinBox()
        self.spin_cfg.setRange(1.0, 4.0)
        self.spin_cfg.setSingleStep(0.1)
        self.spin_cfg.setValue(1.75)
        self.spin_cfg.setToolTip("Classifier-Free Guidance strength: higher values push the motion stronger toward the pinned Feel axes")
        top_form.addRow("Feel Strength (CFG):", self.spin_cfg)

        self.cmb_step_mode = QtWidgets.QComboBox()
        self.cmb_step_mode.addItem("Auto", "auto")
        self.cmb_step_mode.addItem("Relative Step Size", "size")
        self.cmb_step_mode.addItem("Target Step Count", "count")
        self.cmb_step_mode.setToolTip("Control stride cadence: Auto, Relative Step Size (-2.5 short to +2.5 long), or exact Target Step Count")
        self.spin_step_size = QtWidgets.QDoubleSpinBox()
        self.spin_step_size.setRange(-2.5, 2.5)
        self.spin_step_size.setSingleStep(0.1)
        self.spin_step_size.setToolTip("Relative stride length (-2.5 = tiny shuffling steps, 0 = neutral, +2.5 = long bounding strides)")
        self.spin_step_size.valueChanged.connect(lambda _v: self._on_feel_axis_edited("step_size"))
        self.btn_key_step = QtWidgets.QPushButton("K")
        self.btn_key_step.setFixedWidth(30)
        self.btn_key_step.setToolTip("Set keyframe for Relative Step Size at current Maya frame")
        self.btn_key_step.clicked.connect(lambda: self._on_key_feel_axis("step_size"))
        self.spin_target_steps = QtWidgets.QSpinBox()
        self.spin_target_steps.setRange(1, 40)
        self.spin_target_steps.setValue(4)
        self.spin_target_steps.setToolTip("Desired number of footsteps across the clip")
        step_row = QtWidgets.QHBoxLayout()
        step_row.addWidget(self.cmb_step_mode, 1)
        step_row.addWidget(self.spin_step_size)
        step_row.addWidget(self.btn_key_step)
        step_row.addWidget(self.spin_target_steps)
        self.cmb_step_mode.currentIndexChanged.connect(self._on_step_mode_changed)
        self._on_step_mode_changed()
        top_form.addRow("Step Timing:", step_row)
        top_lay.addLayout(top_form)

        # Keyframe toolbar (mirrors Blender's keyable Motion Feel curves using ML_Inbetweener_Feel_CTRL)
        kf_row = QtWidgets.QHBoxLayout()
        btn_key_all = QtWidgets.QPushButton("Key Feel")
        btn_key_all.setIcon(get_icon("bookmark-24.png"))
        btn_key_all.setToolTip("Set Maya keyframes on all pinned (or animated) Feel axes at the current frame")
        btn_key_all.clicked.connect(self._on_key_all_feel)
        btn_sel_feel = QtWidgets.QPushButton("Graph Ctrl")
        btn_sel_feel.setIcon(get_icon("edit-pencil-24.png"))
        btn_sel_feel.setToolTip("Select ML_Inbetweener_Feel_CTRL so you can edit Feel animation curves in Maya's Graph Editor & Channel Box")
        btn_sel_feel.clicked.connect(self._on_select_feel_ctrl)
        btn_clr_keys = QtWidgets.QPushButton("Clear Keys")
        btn_clr_keys.setIcon(get_icon("trash-24.png"))
        btn_clr_keys.setToolTip("Delete all animation keyframes from ML_Inbetweener_Feel_CTRL")
        btn_clr_keys.clicked.connect(self._on_clear_feel_keys)
        self.lbl_feel_anim = QtWidgets.QLabel("")
        self.lbl_feel_anim.setStyleSheet("color: #ff8787; font-size: 15px;")
        self.lbl_feel_anim.setVisible(False)
        kf_row.addWidget(btn_key_all)
        kf_row.addWidget(btn_sel_feel)
        kf_row.addWidget(btn_clr_keys)
        kf_row.addStretch(1)
        top_lay.addLayout(kf_row)
        top_lay.addWidget(self.lbl_feel_anim)
        lay.addWidget(top_box)

        # Primary axes
        prim_box = QtWidgets.QGroupBox("Primary Feel Axes")
        prim_lay = QtWidgets.QVBoxLayout(prim_box)
        prim_lay.setSpacing(2)
        for key, lbl, tip in PRIMARY_MOTION_AXES:
            row = _FloatSliderRow(key, lbl, tooltip=tip)
            row.valueEdited.connect(self._on_feel_axis_edited)
            row.keyRequested.connect(self._on_key_feel_axis)
            self._axis_rows[key] = row
            prim_lay.addWidget(row)
        lay.addWidget(prim_box)

        # Collapsible Advanced axes (collapsed by default like Blender)
        self.sec_adv_feel = _CollapsibleSection("Advanced Feel Axes", expanded=False)
        for key, lbl, tip in ADVANCED_MOTION_AXES:
            row = _FloatSliderRow(key, lbl, tooltip=tip)
            row.valueEdited.connect(self._on_feel_axis_edited)
            row.keyRequested.connect(self._on_key_feel_axis)
            self._axis_rows[key] = row
            self.sec_adv_feel.content_layout.addWidget(row)
        lay.addWidget(self.sec_adv_feel)

        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _build_tab_settings(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # Solver settings
        s_box = QtWidgets.QGroupBox("Solver & Post-Process")
        s_form = QtWidgets.QFormLayout(s_box)
        self.spin_steps = QtWidgets.QSpinBox()
        self.spin_steps.setRange(4, 64)
        self.spin_steps.setValue(20)
        self.spin_steps.setToolTip("Number of flow-matching ODE denoising steps (16-24 is fast and crisp; higher adds refinement)")
        self.chk_foot_ik = QtWidgets.QCheckBox("3-Pass Foot-Lock IK")
        self.chk_foot_ik.setChecked(True)
        self.chk_foot_ik.setToolTip("Post-process contact feet with 3-pass analytical IK to eliminate foot sliding and floor penetration")
        self.spin_foot_ik_weight = QtWidgets.QDoubleSpinBox()
        self.spin_foot_ik_weight.setRange(0.0, 1.0)
        self.spin_foot_ik_weight.setSingleStep(0.05)
        self.spin_foot_ik_weight.setDecimals(2)
        self.spin_foot_ik_weight.setValue(1.0)
        self.spin_foot_ik_weight.setFixedWidth(72)
        self.spin_foot_ik_weight.setToolTip("Keyable Foot-Lock IK strength (0.0 = free for jumps/flips, 1.0 = full floor lock)")
        self.btn_key_foot_ik = QtWidgets.QPushButton("K")
        self.btn_key_foot_ik.setFixedWidth(26)
        self.btn_key_foot_ik.setToolTip("Keyframe Foot-Lock IK weight at the current Maya frame (on ML_Inbetweener_Feel_CTRL)")
        self.chk_foot_ik.toggled.connect(self.spin_foot_ik_weight.setEnabled)
        self.chk_foot_ik.toggled.connect(self.btn_key_foot_ik.setEnabled)
        self.spin_foot_ik_weight.valueChanged.connect(self._on_foot_ik_weight_edited)
        self.btn_key_foot_ik.clicked.connect(self._on_key_foot_ik)
        self.chk_boundary_ease = QtWidgets.QCheckBox("Smooth Boundary Easing")
        self.chk_boundary_ease.setChecked(True)
        self.chk_boundary_ease.setToolTip("Blend any residual seam delta gently across adjacent frames while keeping boundary poses exact")
        self.spin_ease_frames = QtWidgets.QSpinBox()
        self.spin_ease_frames.setRange(0, 16)
        self.spin_ease_frames.setValue(6)
        self.spin_ease_frames.setToolTip("Number of frames used to ease seam transitions around locked poses")
        self.chk_boundary_ease.toggled.connect(self.spin_ease_frames.setEnabled)
        self.chk_chaining = QtWidgets.QCheckBox("Multi-Window Chaining (>120f)")
        self.chk_chaining.setChecked(True)
        self.chk_chaining.setToolTip("Automatically chain overlapping windows so clips longer than 120 frames generate seamlessly")
        self.spin_overlap = QtWidgets.QSpinBox()
        self.spin_overlap.setRange(2, 8)
        self.spin_overlap.setValue(4)
        self.spin_overlap.setToolTip("Overlap frame count shared between chained windows and local Range splices")
        self.chk_chaining.toggled.connect(self.spin_overlap.setEnabled)

        s_form.addRow("ODE Steps:", self.spin_steps)
        ik_row = QtWidgets.QHBoxLayout()
        ik_row.addWidget(self.chk_foot_ik)
        ik_row.addWidget(QtWidgets.QLabel("Weight:"))
        ik_row.addWidget(self.spin_foot_ik_weight)
        ik_row.addWidget(self.btn_key_foot_ik)
        s_form.addRow(ik_row)
        e_row = QtWidgets.QHBoxLayout()
        e_row.addWidget(self.chk_boundary_ease)
        e_row.addWidget(self.spin_ease_frames)
        s_form.addRow(e_row)
        c_row = QtWidgets.QHBoxLayout()
        c_row.addWidget(self.chk_chaining)
        c_row.addWidget(QtWidgets.QLabel("Overlap:"))
        c_row.addWidget(self.spin_overlap)
        s_form.addRow(c_row)
        lay.addWidget(s_box)

        # Engine & Model
        e_box = QtWidgets.QGroupBox("Engine & Model")
        e_form = QtWidgets.QFormLayout(e_box)

        self.cmb_device = QtWidgets.QComboBox()
        self.cmb_device.addItem("Auto (GPU)", "auto")
        self.cmb_device.addItem("CPU Only", "cpu")
        self.cmb_device.setToolTip("Choose GPU acceleration (DirectML/CUDA) or CPU-only inference")
        e_form.addRow("Worker Device:", self.cmb_device)

        self.cmb_up_axis = QtWidgets.QComboBox()
        self.cmb_up_axis.addItem("Auto (Scene)", "auto")
        self.cmb_up_axis.addItem("Y-Up", "y")
        self.cmb_up_axis.addItem("Z-Up", "z")
        self.cmb_up_axis.setToolTip("World up-axis used for spawning, extracting, baking, and viewport guides (Auto follows Maya's Up Axis setting)")
        self.cmb_up_axis.currentIndexChanged.connect(self._on_up_axis_changed)
        e_form.addRow("Up Axis:", self.cmb_up_axis)

        if IS_BUNDLED_RELEASE:
            self.lbl_bundled = QtWidgets.QLabel("Bundled ONNX Engine (Ready)")
            self.lbl_bundled.setStyleSheet("color: #66d17a; font-weight: bold;")
            e_form.addRow(self.lbl_bundled)

        self.chk_custom_paths = QtWidgets.QCheckBox("Custom / Developer Paths")
        self.chk_custom_paths.setChecked(not IS_BUNDLED_RELEASE)
        self.chk_custom_paths.setToolTip("Override the bundled ONNX runtime/model with custom Python, ONNX, or PyTorch .pt checkpoint paths")
        e_form.addRow(self.chk_custom_paths)

        self.dev_container = QtWidgets.QWidget()
        dev_form = QtWidgets.QFormLayout(self.dev_container)
        dev_form.setContentsMargins(0, 0, 0, 0)

        def _browse_row(
            default_text: str,
            is_dir: bool = False,
            filt: str = "All Files (*.*)",
            tooltip: str = "",
            on_picked: Optional[Callable[[str], None]] = None,
        ) -> Tuple[QtWidgets.QLineEdit, QtWidgets.QHBoxLayout]:
            ed = QtWidgets.QLineEdit(default_text)
            if tooltip:
                ed.setToolTip(tooltip)
            btn = QtWidgets.QPushButton()
            btn.setIcon(get_icon("folder-24.png" if is_dir else "opened-folder-24.png"))
            btn.setIconSize(QtCore.QSize(16, 16))
            btn.setFixedWidth(34)
            btn.setToolTip("Browse folder..." if is_dir else "Browse file...")

            def _browse():
                raw = ed.text().strip()
                base = Path(self.ed_proj_dir.text().strip() or str(REPO_ROOT)) if hasattr(self, "ed_proj_dir") else REPO_ROOT
                start_p = (Path(raw) if Path(raw).is_absolute() else (base / raw)) if raw else base
                start = str(start_p if start_p.exists() else base)
                if is_dir:
                    p = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder", start)
                else:
                    p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select File", start, filt)
                if p:
                    ed.setText(p)
                    if on_picked is not None:
                        on_picked(p)
                    self._save_settings()

            btn.clicked.connect(_browse)
            r = QtWidgets.QHBoxLayout()
            r.setContentsMargins(0, 0, 0, 0)
            r.addWidget(ed, 1)
            r.addWidget(btn)
            return ed, r

        def _on_model_picked(picked_path: str) -> None:
            p = Path(picked_path)
            if p.suffix.lower() == ".onnx":
                sib = p.parent / "model_meta.json"
                if sib.is_file():
                    self.ed_meta.setText(str(sib))

        def_py, def_proj, def_model, def_meta = default_ui_paths()
        self.ed_python, r_py = _browse_row(
            def_py,
            is_dir=False,
            filt="Executables (*.exe);;All Files (*.*)",
            tooltip="Python executable with ONNX Runtime or PyTorch (bundled release uses runtime/python.exe)",
        )
        self.ed_proj_dir, r_pr = _browse_row(
            def_proj,
            is_dir=True,
            tooltip="Root folder containing inference/worker.py (the release module folder or source repo root)",
        )
        self.ed_model, r_md = _browse_row(
            def_model,
            is_dir=False,
            filt="Models (*.onnx *.pt);;All Files (*.*)",
            tooltip="Path to model.onnx (bundled release: model/model.onnx) or a PyTorch .pt checkpoint",
            on_picked=_on_model_picked,
        )
        self.ed_meta, r_mt = _browse_row(
            def_meta,
            is_dir=False,
            filt="Metadata (*.json *.pt);;All Files (*.*)",
            tooltip="Skeleton & style metadata: releases bundle model/model_meta.json (no .pt dataset needed); raw PyTorch .pt checkpoints use a dataset .pt",
        )
        dev_form.addRow("Python:", r_py)
        dev_form.addRow("Project Dir:", r_pr)
        dev_form.addRow("Model (.onnx/.pt):", r_md)
        dev_form.addRow("Model Meta (.json/.pt):", r_mt)
        e_form.addRow(self.dev_container)

        self.chk_custom_paths.toggled.connect(self.dev_container.setVisible)
        self.dev_container.setVisible(self.chk_custom_paths.isChecked())

        self.chk_save_bvh = QtWidgets.QCheckBox("Also Export BVH to Temp Folder")
        self.chk_save_bvh.setToolTip("Also write the generated motion to a temporary BVH file in addition to baking directly in Maya")
        e_form.addRow(self.chk_save_bvh)

        self.btn_stop_worker = QtWidgets.QPushButton("Stop Background Worker")
        self.btn_stop_worker.setIcon(get_icon("close-24.png"))
        self.btn_stop_worker.setProperty("role", "danger")
        self.btn_stop_worker.clicked.connect(self._on_stop_worker)
        e_form.addRow(self.btn_stop_worker)

        lay.addWidget(e_box)
        lay.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _resolve_release_version(self) -> str:
        from ml_inbetweener.worker_client import MODULE_ROOT
        mod_file = MODULE_ROOT / "ml_inbetweener.mod"
        if mod_file.is_file():
            try:
                for line in mod_file.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 3 and parts[0] == "+" and parts[1] == "ml_inbetweener":
                        return parts[2]
            except Exception:
                pass
        return str(getattr(ml_inbetweener, "__version__", "1.0.0"))

    def _build_tab_about(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        ver = self._resolve_release_version()

        # Header card (2x larger typography for main title, info, and description)
        hdr_box = QtWidgets.QGroupBox()
        hdr_box.setObjectName("HeroCard")
        hdr_lay = QtWidgets.QVBoxLayout(hdr_box)
        hdr_lay.setContentsMargins(14, 14, 14, 14)
        hdr_lay.setSpacing(8)

        title_row = QtWidgets.QHBoxLayout()
        title_row.setSpacing(10)
        self.lbl_about_icon = QtWidgets.QLabel()
        self.lbl_about_icon.setPixmap(get_icon("ml_inbetweener.png").pixmap(44, 44))
        lbl_title = QtWidgets.QLabel("ML Motion Inbetweener")
        lbl_title.setStyleSheet("font-size: 28px; font-weight: bold;")
        title_row.addWidget(self.lbl_about_icon)
        title_row.addWidget(lbl_title, 1)
        hdr_lay.addLayout(title_row)

        lbl_meta = QtWidgets.QLabel(
            f"<b>Release:</b> v{ver}  &nbsp;·&nbsp;  <b>Author:</b> Mauro Lopez<br>"
            "<b>License:</b> GNU GPL v3.0 (Code) &nbsp;·&nbsp; CC BY 4.0 (Weights)"
        )
        lbl_meta.setWordWrap(True)
        lbl_meta.setStyleSheet("color: #8ab4f8; font-size: 18px;")
        hdr_lay.addWidget(lbl_meta)

        lbl_desc = QtWidgets.QLabel(
            "Neural character motion in-betweening tool for Autodesk Maya & Blender. "
            "Generates stylized locomotion and transitions between key poses with interactive "
            "Motion Feel controls, Floor Path Curves, 3D Effector Handles, 3-Pass Foot-Lock IK, "
            "and automatic custom character rig retargeting."
        )
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("color: #d4d8df; font-size: 20px;")
        hdr_lay.addWidget(lbl_desc)
        lay.addWidget(hdr_box)

        def _link_btn(text: str, icon_name: str, url: str, tooltip: str = "") -> QtWidgets.QPushButton:
            btn = QtWidgets.QPushButton(f"  {text}")
            btn.setIcon(get_icon(icon_name))
            btn.setIconSize(QtCore.QSize(20, 20))
            btn.setMinimumHeight(34)
            btn.setToolTip(tooltip or url)
            btn.clicked.connect(lambda: webbrowser.open(url))
            return btn

        # Project & Documentation links
        proj_box = QtWidgets.QGroupBox("Project & Documentation")
        proj_lay = QtWidgets.QVBoxLayout(proj_box)
        proj_lay.setSpacing(6)
        proj_lay.addWidget(
            _link_btn(
                "GitHub Repository",
                "github.png",
                "https://github.com/lopezmauro/ml-Inbetweener",
                "Open GitHub repository (source code, releases, and issues)",
            )
        )
        proj_lay.addWidget(
            _link_btn(
                "Documentation / Wiki",
                "document-24.png",
                "https://github.com/lopezmauro/ml-Inbetweener/wiki",
                "Open Project Wiki & user guide",
            )
        )
        lay.addWidget(proj_box)

        # Contact & Social links
        contact_box = QtWidgets.QGroupBox("Contact")
        contact_lay = QtWidgets.QHBoxLayout(contact_box)
        contact_lay.setSpacing(8)
        contact_lay.addWidget(
            _link_btn(
                "LinkedIn",
                "linkedin-24.png",
                "https://www.linkedin.com/in/mauro-lopez-gimenez/",
                "Mauro Lopez on LinkedIn",
            )
        )
        contact_lay.addWidget(
            _link_btn(
                "Bluesky",
                "bluesky.png",
                "https://bsky.app/profile/vincentzaraek.bsky.social",
                "@vincentzaraek.bsky.social on Bluesky",
            )
        )
        lay.addWidget(contact_box)

        lay.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _build_footer(self) -> QtWidgets.QWidget:
        box = QtWidgets.QGroupBox()
        box.setObjectName("FooterBox")
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(5)

        # Row 1: Range toggle | Auto Duration + Scale | Seed
        row1 = QtWidgets.QHBoxLayout()
        self.chk_regen_range = QtWidgets.QCheckBox("Range")
        self.chk_regen_range.setToolTip("Locally regenerate only the selected Start-End frame range of Generated_Motion")
        self.chk_regen_range.toggled.connect(self._refresh_footer_ui)

        self.chk_auto_dur = QtWidgets.QCheckBox("Auto Duration")
        self.chk_auto_dur.setChecked(True)
        self.chk_auto_dur.setToolTip("Automatically estimate clip frame count from travel distance and path hold frames")
        self.chk_auto_dur.toggled.connect(self._refresh_footer_ui)
        self.lbl_dur_scale = QtWidgets.QLabel("Scale:")
        self.spin_dur_scale = QtWidgets.QDoubleSpinBox()
        self.spin_dur_scale.setRange(0.5, 1.5)
        self.spin_dur_scale.setSingleStep(0.05)
        self.spin_dur_scale.setValue(1.0)
        self.spin_dur_scale.setFixedWidth(76)
        self.spin_dur_scale.setToolTip("Multiplier on Auto Duration travel length (<1.0 faster/shorter, >1.0 slower/longer)")
        self.spin_dur_scale.valueChanged.connect(self._refresh_footer_ui)

        self.spin_seed = QtWidgets.QSpinBox()
        self.spin_seed.setRange(0, 999999)
        self.spin_seed.setValue(42)
        self.spin_seed.setFixedWidth(92)
        self.spin_seed.setToolTip("Random seed controlling motion variation (change or click Next Seed for a new take)")

        row1.addWidget(self.chk_regen_range)
        row1.addWidget(self.chk_auto_dur)
        row1.addWidget(self.lbl_dur_scale)
        row1.addWidget(self.spin_dur_scale)
        row1.addStretch(1)
        row1.addWidget(QtWidgets.QLabel("Seed:"))
        row1.addWidget(self.spin_seed)
        lay.addLayout(row1)

        # Row 2: Start / End frames + Sync Playback Range
        row2 = QtWidgets.QHBoxLayout()
        self.spin_clip_start = QtWidgets.QSpinBox()
        self.spin_clip_start.setRange(1, 100000)
        self.spin_clip_start.setValue(1)
        self.spin_clip_start.setToolTip("Start frame of the generated clip in Maya's timeline")
        self.spin_clip_start.valueChanged.connect(self._refresh_footer_ui)

        self.spin_clip_end = QtWidgets.QSpinBox()
        self.spin_clip_end.setRange(16, 100000)
        self.spin_clip_end.setValue(90)
        self.spin_clip_end.setToolTip("End frame of the generated clip (active when Auto Duration is unchecked)")
        self.spin_clip_end.valueChanged.connect(self._refresh_footer_ui)

        self.spin_regen_start = QtWidgets.QSpinBox()
        self.spin_regen_start.setRange(1, 100000)
        self.spin_regen_start.setValue(10)
        self.spin_regen_start.setVisible(False)
        self.spin_regen_start.setToolTip("Start frame of the local regeneration splice range")
        self.spin_regen_start.valueChanged.connect(self._refresh_footer_ui)

        self.spin_regen_end = QtWidgets.QSpinBox()
        self.spin_regen_end.setRange(2, 100000)
        self.spin_regen_end.setValue(60)
        self.spin_regen_end.setVisible(False)
        self.spin_regen_end.setToolTip("End frame of the local regeneration splice range")
        self.spin_regen_end.valueChanged.connect(self._refresh_footer_ui)

        btn_sync_range = QtWidgets.QPushButton("Sync")
        btn_sync_range.setIcon(get_icon("clock-24.png"))
        btn_sync_range.setFixedWidth(86)
        btn_sync_range.setToolTip("Sync Start / End frames from Maya's active playback range")
        btn_sync_range.clicked.connect(self._on_sync_playback_range)

        row2.addWidget(QtWidgets.QLabel("Start:"))
        row2.addWidget(self.spin_clip_start, 1)
        row2.addWidget(self.spin_regen_start, 1)
        row2.addWidget(QtWidgets.QLabel("End:"))
        row2.addWidget(self.spin_clip_end, 1)
        row2.addWidget(self.spin_regen_end, 1)
        row2.addWidget(btn_sync_range)
        lay.addLayout(row2)

        # Row 3: Unified Generate + Next Seed
        row3 = QtWidgets.QHBoxLayout()
        self.btn_generate = QtWidgets.QPushButton("Generate Motion")
        self.btn_generate.setIcon(get_icon("ml_inbetweener.png"))
        self.btn_generate.setIconSize(QtCore.QSize(22, 22))
        self.btn_generate.setProperty("role", "primary")
        self.btn_generate.setMinimumHeight(44)
        self.btn_generate.setToolTip("Generate full clip or locally regenerate the selected Start-End frame range (auto-warms worker)")
        self.btn_generate.clicked.connect(lambda: self._run_generate(increment_seed=False))

        self.btn_next_seed = QtWidgets.QPushButton("Next Seed")
        self.btn_next_seed.setIcon(get_icon("restart-24.png"))
        self.btn_next_seed.setMinimumHeight(44)
        self.btn_next_seed.setToolTip("Next Seed: increment Seed (+1) and generate a new motion variation")
        self.btn_next_seed.clicked.connect(lambda: self._run_generate(increment_seed=True))

        row3.addWidget(self.btn_generate, 3)
        row3.addWidget(self.btn_next_seed, 1)
        lay.addLayout(row3)

        # Row 3b: Open / Close Dockable Timing Strip button
        self.btn_timing_strip = QtWidgets.QPushButton("Open Timing Strip")
        self.btn_timing_strip.setIcon(get_icon("clock-24.png"))
        self.btn_timing_strip.setCheckable(True)
        self.btn_timing_strip.setChecked(False)
        self.btn_timing_strip.setMinimumHeight(30)
        self.btn_timing_strip.setToolTip(
            "Open or close the dockable 4-track Timing Strip (Poses, Guides, Path & 12D Feel)"
        )
        self.btn_timing_strip.clicked.connect(self._on_toggle_timing_strip)
        lay.addWidget(self.btn_timing_strip)

        # Row 4: Status + Viewport Guides toggle + Worker status indicator
        row4 = QtWidgets.QHBoxLayout()
        self.lbl_status = QtWidgets.QLabel("Ready")
        self.lbl_status.setStyleSheet("font-size: 16px;")
        self.btn_toggle_guides = QtWidgets.QPushButton("Guides")
        self.btn_toggle_guides.setCheckable(True)
        self.btn_toggle_guides.setChecked(True)
        self.btn_toggle_guides.setMinimumHeight(26)
        self.btn_toggle_guides.setToolTip(
            "Toggle native-Maya 3D viewport guides (ML_Inbetweener_Guides_GRP).\n"
            "Turning off removes the guide group cleanly."
        )
        self.btn_toggle_guides.toggled.connect(self._on_toggle_viewport_guides)
        self.lbl_worker = QtWidgets.QLabel("Worker: Idle")
        self.lbl_worker.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.lbl_worker.setStyleSheet("font-size: 16px; color: #9aa0a6;")
        row4.addWidget(self.lbl_status, 1)
        row4.addWidget(self.btn_toggle_guides)
        row4.addWidget(self.lbl_worker)
        lay.addLayout(row4)

        return box

    # ------------------------------------------------------------------
    # Settings Persistence (QSettings)
    # ------------------------------------------------------------------

    def _load_settings(self) -> None:
        st = QtCore.QSettings(self.SETTINGS_ORG, self.SETTINGS_APP)
        def_py, def_proj, def_model, def_meta = default_ui_paths()
        saved_root = str(st.value("installed_module_root", "") or "")
        same_install = bool(saved_root) and Path(saved_root).resolve() == MODULE_ROOT.resolve()

        if same_install:
            if st.contains("python_exe"):
                val = str(st.value("python_exe", def_py) or "").strip()
                if val and (val == "python" or Path(val).exists()):
                    self.ed_python.setText(val)
            if st.contains("proj_dir"):
                val = str(st.value("proj_dir", def_proj) or "").strip()
                if val and Path(val).is_dir():
                    self.ed_proj_dir.setText(val)
            if st.contains("model_path"):
                val = str(st.value("model_path", def_model) or "").strip()
                cand = Path(val) if Path(val).is_absolute() else (Path(self.ed_proj_dir.text().strip() or def_proj) / val)
                if val and cand.exists():
                    self.ed_model.setText(val)
            if st.contains("meta_path"):
                val = str(st.value("meta_path", def_meta) or "").strip()
                cand = Path(val) if Path(val).is_absolute() else (Path(self.ed_proj_dir.text().strip() or def_proj) / val)
                if val and cand.exists():
                    self.ed_meta.setText(val)
            if st.contains("use_custom_paths") and IS_BUNDLED_RELEASE:
                self.chk_custom_paths.setChecked(str(st.value("use_custom_paths", "false")).lower() == "true")
        else:
            # New or moved installation folder: reset path fields to match this module cleanly.
            self.ed_python.setText(def_py)
            self.ed_proj_dir.setText(def_proj)
            self.ed_model.setText(def_model)
            self.ed_meta.setText(def_meta)
            self.chk_custom_paths.setChecked(not IS_BUNDLED_RELEASE)

        if st.contains("device"):
            idx = self.cmb_device.findData(str(st.value("device", "auto")))
            if idx >= 0:
                self.cmb_device.setCurrentIndex(idx)
        up_axis = str(st.value("up_axis", "auto") or "auto").lower()
        idx_up = self.cmb_up_axis.findData(up_axis)
        if idx_up >= 0:
            self.cmb_up_axis.blockSignals(True)
            self.cmb_up_axis.setCurrentIndex(idx_up)
            self.cmb_up_axis.blockSignals(False)
        maya_bridge.set_up_axis_override(str(self.cmb_up_axis.currentData() or "auto"))
        if st.contains("show_viewport_guides"):
            self.btn_toggle_guides.setChecked(str(st.value("show_viewport_guides", "true")).lower() != "false")

    def _on_up_axis_changed(self, _index: int = -1) -> None:
        maya_bridge.set_up_axis_override(str(self.cmb_up_axis.currentData() or "auto"))
        self._save_settings()
        self._schedule_guides_refresh()

    def _save_settings(self) -> None:
        st = QtCore.QSettings(self.SETTINGS_ORG, self.SETTINGS_APP)
        st.setValue("installed_module_root", str(MODULE_ROOT.resolve()))
        st.setValue("python_exe", self.ed_python.text().strip())
        st.setValue("proj_dir", self.ed_proj_dir.text().strip())
        st.setValue("model_path", self.ed_model.text().strip())
        st.setValue("meta_path", self.ed_meta.text().strip())
        st.setValue("device", str(self.cmb_device.currentData() or "auto"))
        st.setValue("up_axis", str(self.cmb_up_axis.currentData() or "auto"))
        st.setValue("use_custom_paths", bool(self.chk_custom_paths.isChecked()))
        st.setValue("show_viewport_guides", bool(self.btn_toggle_guides.isChecked()))

    def _install_maya_script_jobs(self) -> None:
        self._remove_maya_script_jobs()
        try:
            self._script_jobs.append(cmds.scriptJob(event=["timeChanged", self._on_maya_time_changed]))
            self._script_jobs.append(cmds.scriptJob(event=["SelectionChanged", self._on_maya_selection_changed]))
            cur_f = int(round(float(cmds.currentTime(q=True))))
            self._sync_feel_from_node(cur_f, read_values=True)
        except Exception:
            pass

    def _remove_maya_script_jobs(self) -> None:
        for jid in self._script_jobs:
            try:
                if cmds.scriptJob(exists=jid):
                    cmds.scriptJob(kill=jid, force=True)
            except Exception:
                pass
        self._script_jobs.clear()

    def _on_toggle_viewport_guides(self, checked: bool) -> None:
        if checked:
            self._schedule_guides_refresh()
        else:
            self._guide_refresh_timer.stop()
            self._guides.clear()

    def _on_toggle_timing_strip(self, checked: bool) -> None:
        if self._timing_strip is None:
            self._timing_strip = TimingStripDockWidget(self, parent=get_maya_main_window())
            self._timing_strip.visibilityChanged.connect(self._on_timing_strip_visibility_changed)
        if checked:
            self._timing_strip.show_docked()
        else:
            self._timing_strip.close_panel()

    def _on_timing_strip_visibility_changed(self, visible: bool) -> None:
        if hasattr(self, "btn_timing_strip"):
            self.btn_timing_strip.blockSignals(True)
            self.btn_timing_strip.setChecked(visible)
            self.btn_timing_strip.setText("Close Timing Strip" if visible else "Open Timing Strip")
            self.btn_timing_strip.blockSignals(False)

    def _refresh_timing_strip(self) -> None:
        if self._timing_strip is not None:
            self._timing_strip.refresh()

    def _schedule_guides_refresh(self) -> None:
        self._refresh_timing_strip()
        if hasattr(self, "btn_toggle_guides") and not self.btn_toggle_guides.isChecked():
            return
        self._guide_refresh_timer.start()

    def _rebuild_viewport_guides(self) -> None:
        if not self.btn_toggle_guides.isChecked():
            self._guides.clear()
            return
        curve_node = self.ed_path_curve.text().strip()
        total_s = maya_bridge.get_curve_arc_length_m(curve_node) if (curve_node and cmds.objExists(curve_node)) else 0.0
        clip_range = self._estimate_path_clip_range(curve_len_m=total_s if total_s > 0.05 else None)
        try:
            self._guides.rebuild({
                "enabled": True,
                "path_curve": curve_node,
                "path_markers": self._path_markers,
                "active_path_marker_idx": self.lst_path_markers.currentRow(),
                "path_clip_range": clip_range,
                "handles": self._handles,
                "active_handle_idx": self.lst_handles.currentRow(),
                "effector_labels": EFFECTOR_LABELS,
                "inbetweens": self._inbetweens,
                "active_inbetween_idx": self.lst_inbetweens.currentRow(),
                "is_target_mode": self._is_target_pose_mode(),
            })
        except Exception:
            pass

    def _on_maya_time_changed(self) -> None:
        try:
            cur_f = int(round(float(cmds.currentTime(q=True))))
            if self.btn_toggle_guides.isChecked():
                self._guides.update_playhead(cur_f)
            self._sync_feel_from_node(cur_f)
            self._refresh_timing_strip()
        except Exception:
            pass

    def _on_maya_selection_changed(self) -> None:
        if not self.btn_toggle_guides.isChecked():
            return
        try:
            curve_node = self.ed_path_curve.text().strip()
            if curve_node:
                short_curve = curve_node.rsplit("|", 1)[-1]
                sel = cmds.ls(selection=True, long=True) or []
                hl = cmds.ls(hilite=True, long=True) or []
                editing = any(
                    s == curve_node
                    or s.startswith(f"{curve_node}.")
                    or f"|{short_curve}." in s
                    or s.endswith(f"|{short_curve}")
                    for s in (sel + hl)
                )
                if editing:
                    self._was_editing_path = True
                elif self._was_editing_path:
                    self._was_editing_path = False
                    self._schedule_guides_refresh()
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self._guide_refresh_timer.stop()
        if self._timing_strip is not None:
            try:
                self._timing_strip.close_panel()
            except Exception:
                pass
        self._remove_maya_script_jobs()
        self._save_settings()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Dynamic UI Refresh Helpers
    # ------------------------------------------------------------------

    def _is_target_pose_mode(self) -> bool:
        return bool(self.mapping_tab.has_mapped_target() and self.rb_src_target.isChecked())

    def _on_mapping_state_changed(self) -> None:
        cur_rig = self.mapping_tab.target_rig_name()
        if cur_rig:
            if self._target_start_snap is not None and self._target_start_snap.get("rig_name") != cur_rig:
                self._target_start_snap = None
            if self._target_end_snap is not None and self._target_end_snap.get("rig_name") != cur_rig:
                self._target_end_snap = None
            for item in self._inbetweens:
                isnap = item.get("snapshot")
                if isnap is not None and isnap.get("rig_name") != cur_rig:
                    item["snapshot"] = None
                    item["snapshot_label"] = ""
        self._refresh_all_dynamic_ui()

    def _refresh_all_dynamic_ui(self) -> None:
        self._refresh_poses_mode_ui()
        self._refresh_footer_ui()
        self._refresh_worker_badge()
        self._refresh_path_speed_label()

    def _refresh_poses_mode_ui(self) -> None:
        has_mapped = self.mapping_tab.has_mapped_target()
        self.pose_source_bar.setVisible(has_mapped)
        target_mode = self._is_target_pose_mode()
        self.target_pose_box.setVisible(target_mode)
        self.canon_pose_box.setVisible(not target_mode)
        self.inb_target_btns.setVisible(target_mode)
        self.inb_canon_btns.setVisible(not target_mode)

        c0 = int(self.spin_clip_start.value())
        c1 = int(self.spin_clip_end.value())
        if target_mode:
            short = self.mapping_tab.target_rig_name().rsplit("|", 1)[-1]
            self.target_pose_box.setTitle(f"Target Rig Poses ({short})")
            live_tl = self.chk_target_timeline.isChecked()
            self.lbl_target_tl_info.setVisible(live_tl)
            self.target_snap_container.setVisible(not live_tl)
            self.lbl_target_tl_info.setText(
                f"Reads F{c0} (Start) -> F{c1} (End) live from timeline.\n"
                "Keys outside this range are preserved; Start/End stay exact."
            )
            if self._target_start_snap is not None:
                self.btn_cap_start.setText(f"Start Pose (F{self._target_start_snap['frame']})")
                self.btn_cap_start.setIcon(get_icon("checkmark-24.png"))
                self.btn_rst_start.setEnabled(True)
            else:
                self.btn_cap_start.setText("Capture Start Pose")
                self.btn_cap_start.setIcon(get_icon("bookmark-24.png"))
                self.btn_rst_start.setEnabled(False)
            if self._target_end_snap is not None:
                self.btn_cap_end.setText(f"End Pose (F{self._target_end_snap['frame']})")
                self.btn_cap_end.setIcon(get_icon("checkmark-24.png"))
                self.btn_rst_end.setEnabled(True)
            else:
                self.btn_cap_end.setText("Capture End Pose")
                self.btn_cap_end.setIcon(get_icon("bookmark-24.png"))
                self.btn_rst_end.setEnabled(False)
            self.btn_cap_both_tl.setText(f"Capture Both From Timeline (F{c0} & F{c1})")
            s_rig = self.ed_start_rig.text().strip()
            e_rig = self.ed_end_rig.text().strip()
            has_canon_both = bool(s_rig and e_rig and cmds.objExists(s_rig) and cmds.objExists(e_rig))
            self.btn_cap_both_canon.setVisible(has_canon_both)
        self._refresh_inbetween_list()

    def _refresh_footer_ui(self) -> None:
        has_gen = maya_bridge.find_existing_generated_rig() is not None
        self.mapping_tab.set_has_generated_motion(has_gen)

        in_range = bool(self.chk_regen_range.isChecked() and has_gen)
        auto_dur = bool(self.chk_auto_dur.isChecked())
        self.chk_auto_dur.setVisible(not in_range)
        self.lbl_dur_scale.setVisible((not in_range) and auto_dur)
        self.spin_dur_scale.setVisible((not in_range) and auto_dur)

        self.spin_clip_start.setVisible(not in_range)
        self.spin_clip_end.setVisible(not in_range)
        self.spin_clip_end.setEnabled(not auto_dur)
        self.spin_regen_start.setVisible(in_range)
        self.spin_regen_end.setVisible(in_range)

        c0 = int(self.spin_clip_start.value())
        c1 = int(self.spin_clip_end.value())
        if in_range:
            btn_lbl = f"Generate Range (F{int(self.spin_regen_start.value())}-F{int(self.spin_regen_end.value())})"
        elif auto_dur:
            btn_lbl = f"Generate Motion (F{c0}+)" if c0 > 1 else "Generate Motion"
        else:
            btn_lbl = f"Generate Motion (F{c0}-F{c1})"
        self.btn_generate.setText(btn_lbl)

        # Keep Target Rig timeline labels synchronized with clip_start/clip_end
        if self._is_target_pose_mode():
            self.lbl_target_tl_info.setText(
                f"Reads F{c0} (Start) -> F{c1} (End) live from timeline.\n"
                "Keys outside this range are preserved; Start/End stay exact."
            )
            self.btn_cap_both_tl.setText(f"Capture Both From Timeline (F{c0} & F{c1})")
        self._refresh_path_speed_label()

    def _refresh_worker_badge(self) -> None:
        alive = WORKER.is_alive()
        dot = "●" if alive else "○"
        color = "#66d17a" if alive else "#9aa0a6"
        self.lbl_worker.setText(f"{dot} {WORKER.status}")
        self.lbl_worker.setStyleSheet(f"font-size: 16px; color: {color};")
        self.btn_stop_worker.setEnabled(alive)

    # ------------------------------------------------------------------
    # Runtime & Worker Progress Helpers
    # ------------------------------------------------------------------

    def _runtime_cfg(self):
        return resolve_runtime_config(
            use_custom_paths=self.chk_custom_paths.isChecked(),
            custom_python=self.ed_python.text(),
            custom_project_dir=self.ed_proj_dir.text(),
            custom_model_path=self.ed_model.text(),
            custom_meta_path=self.ed_meta.text(),
        )

    def _run_with_progress(
        self,
        initial_stage: str,
        initial_detail: str,
        worker_fn: Callable[[Callable[[str, str], None]], object],
        on_main_thread: Optional[Callable[[object, Callable[[str, str], None]], object]] = None,
        show_dialog: bool = True,
    ):
        """Runs a blocking worker task in a background thread with a wait cursor and optional modal popup."""
        state = {
            "stage": initial_stage,
            "detail": initial_detail,
            "result": None,
            "error": None,
            "done": False,
        }
        state_lock = threading.Lock()

        def _report_from_worker(stage: str, detail: str = "") -> None:
            with state_lock:
                state["stage"] = stage
                state["detail"] = detail

        def _thread_main() -> None:
            try:
                state["result"] = worker_fn(_report_from_worker)
            except Exception as exc:
                state["error"] = exc
            finally:
                state["done"] = True

        dlg = _BusyProgressDialog(self, title=self.WINDOW_TITLE) if show_dialog else None
        if dlg is not None:
            dlg.set_status(initial_stage, initial_detail)
        self.lbl_status.setText(initial_stage)

        self.btn_generate.setEnabled(False)
        self.btn_next_seed.setEnabled(False)
        QtWidgets.QApplication.setOverrideCursor(QtGui.QCursor(QtCore.Qt.WaitCursor))
        try:
            cmds.waitCursor(state=True)
        except Exception:
            pass

        t0 = time.perf_counter()
        try:
            if dlg is not None:
                dlg.show()
                if self.isVisible():
                    geo = self.frameGeometry()
                    dlg.move(
                        geo.center().x() - dlg.width() // 2,
                        geo.center().y() - dlg.height() // 2,
                    )
            QtWidgets.QApplication.processEvents()

            worker_thread = threading.Thread(target=_thread_main, daemon=True)
            worker_thread.start()

            loop = QtCore.QEventLoop()
            timer = QtCore.QTimer(dlg or self)
            timer.setInterval(35)

            def _poll() -> None:
                with state_lock:
                    stage = state["stage"]
                    detail = state["detail"]
                if dlg is not None:
                    dlg.set_status(stage, detail)
                    dlg.update_elapsed(time.perf_counter() - t0)
                self.lbl_status.setText(stage)
                self._refresh_worker_badge()
                if state["done"]:
                    timer.stop()
                    loop.quit()

            timer.timeout.connect(_poll)
            timer.start()
            exec_loop = getattr(loop, "exec", None) or loop.exec_
            exec_loop()
            worker_thread.join(timeout=1.0)

            if state["error"] is not None:
                raise state["error"]

            result = state["result"]
            if on_main_thread is not None:
                def _report_main(stage: str, detail: str = "") -> None:
                    if dlg is not None:
                        dlg.set_status(stage, detail)
                        dlg.update_elapsed(time.perf_counter() - t0)
                    self.lbl_status.setText(stage)
                    QtWidgets.QApplication.processEvents()

                return on_main_thread(result, _report_main)
            return result
        finally:
            if dlg is not None:
                dlg.finish_and_close()
            QtWidgets.QApplication.restoreOverrideCursor()
            try:
                cmds.waitCursor(state=False)
            except Exception:
                pass
            self.btn_generate.setEnabled(True)
            self.btn_next_seed.setEnabled(True)
            self._refresh_worker_badge()

    def _get_skeleton_meta(self) -> dict:
        if self._cached_meta is not None:
            return self._cached_meta
        py_exe, worker_dir, model_payload, err = self._runtime_cfg()
        if err:
            raise RuntimeError(err)
        local_meta = load_local_skeleton_meta(model_payload)
        if local_meta is not None:
            self._cached_meta = local_meta
            return local_meta

        needs_start = WORKER.needs_start(py_exe, worker_dir)

        def _fetch_meta(report):
            if WORKER.needs_start(py_exe, worker_dir):
                report(
                    "Starting inference worker...",
                    "Initializing the background engine.\nOne-time setup — subsequent runs will be much faster.",
                )
                WORKER.ensure_started(py_exe, worker_dir)
            report(
                "Loading skeleton metadata...",
                "Reading joint hierarchy and style stats from dataset.",
            )
            return WORKER.request(py_exe, worker_dir, {"cmd": "list_styles", **model_payload})

        resp = self._run_with_progress(
            "Starting inference worker..." if needs_start else "Loading skeleton metadata...",
            "Initializing the background engine.\nOne-time setup — subsequent runs will be much faster." if needs_start else "",
            _fetch_meta,
            show_dialog=needs_start,
        )
        self._cached_meta = resp
        return resp

    # ------------------------------------------------------------------
    # Tab 1: Poses Handlers (Canonical + Target Rig)
    # ------------------------------------------------------------------

    def _pick_selected_into(self, line_edit: QtWidgets.QLineEdit, prefer_joint: bool) -> None:
        node = _selected_joint_or_transform(prefer_joint=prefer_joint)
        if node:
            line_edit.setText(node)

    def _on_spawn_single_rig(self) -> None:
        try:
            meta = self._get_skeleton_meta()
            root = maya_bridge.spawn_reference_skeleton(meta, name_prefix="Pose_Rig")
            self.lbl_status.setText(f"Spawned {root.rsplit('|', 1)[-1]}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, str(exc))

    def _on_spawn_start_end_rigs(self) -> None:
        try:
            meta = self._get_skeleton_meta()
            start_jnt = maya_bridge.spawn_reference_skeleton(meta, name_prefix="Start_Pose", offset_m=(0.0, 0.0, 0.0))
            end_jnt = maya_bridge.spawn_reference_skeleton(meta, name_prefix="End_Pose", offset_m=(0.0, 0.0, 2.5))
            self.ed_start_rig.setText(start_jnt)
            self.ed_end_rig.setText(end_jnt)
            self.lbl_status.setText("Spawned Start_Pose & End_Pose (2.5m apart)")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, str(exc))

    def _on_capture_target_pose(self, slot: str) -> None:
        try:
            meta = self._get_skeleton_meta()
            _, profile, rig_desc = self.mapping_tab.ensure_calibrated(meta)
            short = self.mapping_tab.target_rig_name().rsplit("|", 1)[-1]
            cur_f = int(round(float(cmds.currentTime(q=True))))

            if slot == "RANGE":
                f0 = max(1, int(self.spin_clip_start.value()))
                f1 = max(f0 + 1, int(self.spin_clip_end.value()))
                self._target_start_snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=f0)
                self._target_end_snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=f1)
                self.lbl_status.setText(f"Captured Start (F{f0}) & End (F{f1}) from {short}")
            elif slot == "CANONICAL_BOTH":
                s_rig = self.ed_start_rig.text().strip()
                e_rig = self.ed_end_rig.text().strip()
                if not s_rig or not e_rig or not cmds.objExists(s_rig) or not cmds.objExists(e_rig):
                    QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, "Assign valid Canonical Start and End rigs first.")
                    return
                py_exe, worker_dir, _, err = self._resolve_runtime_config()
                if err:
                    QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, err)
                    return
                calib_id, profile, rig_desc = self.mapping_tab.ensure_calibrated(meta)
                f0 = max(1, int(self.spin_clip_start.value()))
                f1 = max(f0 + 1, int(self.spin_clip_end.value()))
                self._target_start_snap = maya_bridge.capture_target_pose_from_canonical(
                    worker=WORKER, python_exe=py_exe, worker_dir=worker_dir,
                    calib_id=calib_id, profile=profile, rig_desc=rig_desc,
                    canon_root_joint=s_rig, meta=meta, frame=f0,
                )
                self._target_end_snap = maya_bridge.capture_target_pose_from_canonical(
                    worker=WORKER, python_exe=py_exe, worker_dir=worker_dir,
                    calib_id=calib_id, profile=profile, rig_desc=rig_desc,
                    canon_root_joint=e_rig, meta=meta, frame=f1,
                )
                self.lbl_status.setText(
                    f"Retargeted {s_rig.rsplit('|', 1)[-1]} & {e_rig.rsplit('|', 1)[-1]} onto {short}"
                )
            elif slot == "START":
                self._target_start_snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc)
                self.lbl_status.setText(f"Captured Start pose (F{cur_f}) from {short}")
            elif slot == "END":
                self._target_end_snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc)
                self.lbl_status.setText(f"Captured End pose (F{cur_f}) from {short}")
            elif slot == "INBETWEEN_ADD":
                snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc)
                self._inbetweens.append({
                    "rig": "",
                    "snapshot": snap,
                    "snapshot_label": f"{short} F{cur_f}",
                    "auto_frame": False,
                    "frame": max(2, min(1200, cur_f)),
                    "weights": default_body_weights(),
                })
                self._refresh_inbetween_list()
                self.lst_inbetweens.setCurrentRow(len(self._inbetweens) - 1)
                self.lbl_status.setText(f"Captured In-Between at F{cur_f}")
            elif slot == "INBETWEEN_ACTIVE":
                row = self.lst_inbetweens.currentRow()
                if not (0 <= row < len(self._inbetweens)):
                    return
                snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc)
                item = self._inbetweens[row]
                item["snapshot"] = snap
                item["snapshot_label"] = f"{short} F{cur_f}"
                if not item["auto_frame"]:
                    item["frame"] = max(2, min(1200, cur_f))
                self._refresh_inbetween_list()
                self._on_select_inbetween(row)
                self.lbl_status.setText(f"Updated In-Between from F{cur_f}")
            self._refresh_poses_mode_ui()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, f"Capture failed:\n{exc}")

    def _on_restore_target_pose(self, slot: str) -> None:
        try:
            rig_desc = self.mapping_tab.ensure_rig_descriptor()
            snap = None
            if slot == "START":
                snap = self._target_start_snap
            elif slot == "END":
                snap = self._target_end_snap
            elif slot == "INBETWEEN_ACTIVE":
                row = self.lst_inbetweens.currentRow()
                if 0 <= row < len(self._inbetweens):
                    snap = self._inbetweens[row].get("snapshot")
            if snap is None:
                QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "No pose captured for this slot yet.")
                return
            maya_bridge.restore_target_rig_snapshot(rig_desc, snap)
            self.lbl_status.setText(f"Restored pose (F{snap.get('frame', '?')})")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, f"Restore failed:\n{exc}")

    def _refresh_inbetween_list(self) -> None:
        cur = self.lst_inbetweens.currentRow()
        self.lst_inbetweens.blockSignals(True)
        self.lst_inbetweens.clear()
        for item in self._inbetweens:
            if item.get("snapshot") is not None:
                label = item.get("snapshot_label") or f"Target F{item['snapshot'].get('frame', '?')}"
            else:
                label = item["rig"].rsplit("|", 1)[-1] if item.get("rig") else "(Unassigned)"
            ftxt = "Auto" if item["auto_frame"] else f"F{item['frame']}"
            w = item["weights"]
            rw = float(w.get("root_weight", 1.0))
            self.lst_inbetweens.addItem(f"{label}  [{ftxt} | R:{rw:.1f}]")
        if 0 <= cur < len(self._inbetweens):
            self.lst_inbetweens.setCurrentRow(cur)
        self.lst_inbetweens.blockSignals(False)
        self._schedule_guides_refresh()

    def _on_add_inbetween_selected(self) -> None:
        node = _selected_joint_or_transform(prefer_joint=True)
        if not node:
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "Select an In-Between skeleton root joint first.")
            return
        self._inbetweens.append({
            "rig": node,
            "snapshot": None,
            "snapshot_label": "",
            "auto_frame": True,
            "frame": 30,
            "weights": default_body_weights(),
        })
        self._refresh_inbetween_list()
        self.lst_inbetweens.setCurrentRow(len(self._inbetweens) - 1)

    def _on_dup_start_inbetween(self) -> None:
        src = self.ed_start_rig.text().strip()
        if not src or not cmds.objExists(src):
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "Assign a valid Start Rig first.")
            return
        dup = maya_bridge.duplicate_pose_rig(src, name_prefix=f"InBetween_{len(self._inbetweens) + 1}")
        self._inbetweens.append({
            "rig": dup,
            "snapshot": None,
            "snapshot_label": "",
            "auto_frame": True,
            "frame": 30,
            "weights": default_body_weights(),
        })
        self._refresh_inbetween_list()
        self.lst_inbetweens.setCurrentRow(len(self._inbetweens) - 1)

    def _on_snap_inbetween(self) -> None:
        row = self.lst_inbetweens.currentRow()
        if not (0 <= row < len(self._inbetweens)):
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "Select an In-Between row first.")
            return
        src = maya_bridge.find_existing_generated_rig() or self.ed_start_rig.text().strip() or self.ed_end_rig.text().strip()
        if not src or not cmds.objExists(src):
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, "No Generated_Motion or Start/End skeleton found to snap from.")
            return
        try:
            meta = self._get_skeleton_meta()
            item = self._inbetweens[row]
            cur_f = max(2, int(round(float(cmds.currentTime(q=True)))))
            if not item.get("rig") or not cmds.objExists(item["rig"]):
                item["rig"] = maya_bridge.duplicate_pose_rig(src, name_prefix=f"InBetween_F{cur_f}")
            else:
                maya_bridge.snap_inbetween_from_rig(src, item["rig"], meta)
            item["auto_frame"] = False
            item["frame"] = cur_f
            self._refresh_inbetween_list()
            self._on_select_inbetween(row)
            self.lbl_status.setText(f"Snapped In-Between to F{cur_f}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, f"Snap failed:\n{exc}")

    def _on_remove_inbetween(self) -> None:
        row = self.lst_inbetweens.currentRow()
        if 0 <= row < len(self._inbetweens):
            self._inbetweens.pop(row)
            self._refresh_inbetween_list()

    def _on_select_inbetween(self, row: int) -> None:
        if not (0 <= row < len(self._inbetweens)):
            return
        item = self._inbetweens[row]
        for w in (self.chk_inb_auto_frame, self.spin_inb_frame):
            w.blockSignals(True)
        self.chk_inb_auto_frame.setChecked(item["auto_frame"])
        self.spin_inb_frame.setValue(item["frame"])
        self.spin_inb_frame.setEnabled(not item["auto_frame"])
        self.inb_weights_widget.set_weights(item["weights"])
        for w in (self.chk_inb_auto_frame, self.spin_inb_frame):
            w.blockSignals(False)

        # Viewport selection sync for canonical In-Between rig (matches Blender)
        rig = item.get("rig", "")
        if rig and cmds.objExists(rig):
            try:
                cmds.select(rig, replace=True)
            except Exception:
                pass
        self._schedule_guides_refresh()

    def _on_edit_inbetween(self) -> None:
        row = self.lst_inbetweens.currentRow()
        if not (0 <= row < len(self._inbetweens)):
            return
        item = self._inbetweens[row]
        item["auto_frame"] = self.chk_inb_auto_frame.isChecked()
        self.spin_inb_frame.setEnabled(not item["auto_frame"])
        item["frame"] = int(self.spin_inb_frame.value())
        item["weights"] = self.inb_weights_widget.get_weights()
        self._refresh_inbetween_list()

    # ------------------------------------------------------------------
    # Tab 2: Guides Handlers (3D Handles + Floor Path Curve + Timing)
    # ------------------------------------------------------------------

    def _active_reference_rig_for_guides(self) -> Tuple[Optional[str], Optional[dict], Optional[dict]]:
        """Returns ``(root_joint, profile, rig_desc)`` for effector handle spawning/snapping."""
        if self._is_target_pose_mode() and self.mapping_tab.rig_desc is not None:
            return None, self.mapping_tab.build_profile(), self.mapping_tab.rig_desc
        gen = maya_bridge.find_existing_generated_rig()
        if gen:
            return gen, None, None
        s = self.ed_start_rig.text().strip()
        if s and cmds.objExists(s):
            return s, None, None
        e = self.ed_end_rig.text().strip()
        if e and cmds.objExists(e):
            return e, None, None
        return None, None, None

    def _refresh_handle_list(self) -> None:
        cur = self.lst_handles.currentRow()
        self.lst_handles.blockSignals(True)
        self.lst_handles.clear()
        for h in self._handles:
            short = h["target"].rsplit("|", 1)[-1]
            eff_lbl = EFFECTOR_LABELS.get(h["effector"], h["effector"])
            mode_tag = "Traj" if h["mode"] == "TRAJECTORY" else "Stat"
            self.lst_handles.addItem(
                f"{eff_lbl} -> {short}  [F{h['frame_start']}-F{h['frame_end']} | {mode_tag} | W:{h['weight']:.2f}]"
            )
        if 0 <= cur < len(self._handles):
            self.lst_handles.setCurrentRow(cur)
        self.lst_handles.blockSignals(False)
        self._schedule_guides_refresh()

    def _on_spawn_handle(self) -> None:
        used = {h["effector"] for h in self._handles}
        eff = next((k for k in ("right_hand", "left_hand", "head", "right_foot", "left_foot") if k not in used), "right_hand")
        ref_root, prof, rdesc = self._active_reference_rig_for_guides()
        pos_ui = maya_bridge.find_effector_world_pos_ui(ref_root, eff, profile=prof, rig_desc=rdesc)
        cur_f = max(2, int(round(float(cmds.currentTime(q=True)))))
        eff_tag = EFFECTOR_LABELS.get(eff, eff).replace(" ", "")
        loc = maya_bridge.spawn_handle_locator(f"Handle_{eff_tag}", near_joint=ref_root, world_pos_ui=pos_ui)
        self._handles.append({
            "effector": eff,
            "target": loc,
            "mode": "HOLD",
            "frame_start": max(2, cur_f - 10),
            "frame_end": min(1199, cur_f + 10),
            "weight": 0.9,
            "ease_mode": "SMOOTH",
            "ease_in": 8,
            "ease_out": 8,
        })
        self._refresh_handle_list()
        self.lst_handles.setCurrentRow(len(self._handles) - 1)

    def _on_add_handle_selected(self) -> None:
        node = _selected_joint_or_transform(prefer_joint=False)
        if not node:
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "Select a Locator or Transform first.")
            return
        eff = self.cmb_hdl_eff.currentData() or "right_hand"
        cur_f = max(2, int(round(float(cmds.currentTime(q=True)))))
        self._handles.append({
            "effector": eff,
            "target": node,
            "mode": "HOLD",
            "frame_start": max(2, cur_f - 10),
            "frame_end": min(1199, cur_f + 10),
            "weight": 0.9,
            "ease_mode": "SMOOTH",
            "ease_in": 8,
            "ease_out": 8,
        })
        self._refresh_handle_list()
        self.lst_handles.setCurrentRow(len(self._handles) - 1)

    def _on_snap_handle(self) -> None:
        row = self.lst_handles.currentRow()
        if not (0 <= row < len(self._handles)):
            return
        h = self._handles[row]
        ref_root, prof, rdesc = self._active_reference_rig_for_guides()
        pos_ui = maya_bridge.find_effector_world_pos_ui(ref_root, h["effector"], profile=prof, rig_desc=rdesc)
        if pos_ui is None:
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "No character rig found to snap handle to.")
            return
        if not h["target"] or not cmds.objExists(h["target"]):
            eff_tag = EFFECTOR_LABELS.get(h["effector"], h["effector"]).replace(" ", "")
            h["target"] = maya_bridge.spawn_handle_locator(f"Handle_{eff_tag}", world_pos_ui=pos_ui)
            self._refresh_handle_list()
        else:
            cmds.xform(h["target"], ws=True, translation=tuple(pos_ui))
        self.lbl_status.setText(f"Snapped handle to {EFFECTOR_LABELS.get(h['effector'], h['effector'])}")

    def _on_remove_handle(self) -> None:
        row = self.lst_handles.currentRow()
        if 0 <= row < len(self._handles):
            self._handles.pop(row)
            self._refresh_handle_list()

    def _on_select_handle(self, row: int) -> None:
        if not (0 <= row < len(self._handles)):
            return
        h = self._handles[row]
        widgets = (
            self.cmb_hdl_eff, self.cmb_hdl_mode, self.spin_hdl_f0, self.spin_hdl_f1,
            self.spin_hdl_ein, self.spin_hdl_eout, self.spin_hdl_w, self.cmb_hdl_ease,
        )
        for w in widgets:
            w.blockSignals(True)
        self.cmb_hdl_eff.setCurrentIndex(max(0, self.cmb_hdl_eff.findData(h["effector"])))
        self.cmb_hdl_mode.setCurrentIndex(max(0, self.cmb_hdl_mode.findData(h["mode"])))
        self.spin_hdl_f0.setValue(h["frame_start"])
        self.spin_hdl_f1.setValue(h["frame_end"])
        self.spin_hdl_ein.setValue(int(h.get("ease_in", 8)))
        self.spin_hdl_eout.setValue(int(h.get("ease_out", 8)))
        self.spin_hdl_w.setValue(h["weight"])
        self.cmb_hdl_ease.setCurrentIndex(max(0, self.cmb_hdl_ease.findData(h["ease_mode"])))
        for w in widgets:
            w.blockSignals(False)

        if h["target"] and cmds.objExists(h["target"]):
            try:
                cmds.select(h["target"], replace=True)
            except Exception:
                pass
        self._schedule_guides_refresh()

    def _on_edit_handle(self) -> None:
        row = self.lst_handles.currentRow()
        if not (0 <= row < len(self._handles)):
            return
        h = self._handles[row]
        h["effector"] = self.cmb_hdl_eff.currentData()
        h["mode"] = self.cmb_hdl_mode.currentData()
        h["frame_start"] = int(self.spin_hdl_f0.value())
        h["frame_end"] = max(h["frame_start"], int(self.spin_hdl_f1.value()))
        h["ease_in"] = int(self.spin_hdl_ein.value())
        h["ease_out"] = int(self.spin_hdl_eout.value())
        h["weight"] = float(self.spin_hdl_w.value())
        h["ease_mode"] = self.cmb_hdl_ease.currentData()
        self._refresh_handle_list()

    def _on_spawn_path_curve(self) -> None:
        anchors: List[List[float]] = []
        floor_y = 0.0
        try:
            if self._is_target_pose_mode():
                if self.chk_target_timeline.isChecked():
                    meta = self._get_skeleton_meta()
                    _, prof, rdesc = self.mapping_tab.ensure_calibrated(meta)
                    c0 = max(1, int(self.spin_clip_start.value()))
                    c1 = max(c0 + 1, int(self.spin_clip_end.value()))
                    s0 = maya_bridge.capture_target_rig_snapshot(prof, rdesc, frame=c0)
                    s1 = maya_bridge.capture_target_rig_snapshot(prof, rdesc, frame=c1)
                    anchors.append([s0["hips_xz_m"][0], floor_y, s0["hips_xz_m"][1]])
                    for item in self._inbetweens:
                        if item.get("snapshot"):
                            xz = item["snapshot"]["hips_xz_m"]
                            anchors.append([xz[0], floor_y, xz[1]])
                    anchors.append([s1["hips_xz_m"][0], floor_y, s1["hips_xz_m"][1]])
                elif self._target_start_snap and self._target_end_snap:
                    s0, s1 = self._target_start_snap, self._target_end_snap
                    anchors.append([s0["hips_xz_m"][0], floor_y, s0["hips_xz_m"][1]])
                    for item in self._inbetweens:
                        if item.get("snapshot"):
                            xz = item["snapshot"]["hips_xz_m"]
                            anchors.append([xz[0], floor_y, xz[1]])
                    anchors.append([s1["hips_xz_m"][0], floor_y, s1["hips_xz_m"][1]])
            else:
                s_rig = self.ed_start_rig.text().strip()
                e_rig = self.ed_end_rig.text().strip()
                if s_rig and e_rig and cmds.objExists(s_rig) and cmds.objExists(e_rig):
                    scale_m = maya_bridge.get_scene_unit_to_meters()
                    z_up = maya_bridge._is_maya_z_up()

                    def _root_bvh(j):
                        p = cmds.xform(j, q=True, ws=True, rp=True)
                        return maya_bridge._maya_pos_to_bvh_m(p, scale_m, z_up)

                    anchors.append(_root_bvh(s_rig))
                    for item in self._inbetweens:
                        if item.get("rig") and cmds.objExists(item["rig"]):
                            anchors.append(_root_bvh(item["rig"]))
                    anchors.append(_root_bvh(e_rig))

            curve = maya_bridge.spawn_path_curve(anchors, floor_y_m=floor_y, name="Motion_Path")
            self.ed_path_curve.setText(curve)
            self.lbl_status.setText(f"Spawned {curve.rsplit('|', 1)[-1]}")
            self._refresh_path_speed_label()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, f"Spawn Path failed:\n{exc}")

    def _estimate_path_clip_range(self, curve_len_m: Optional[float] = None) -> Tuple[int, int]:
        c0 = max(1, int(self.spin_clip_start.value()))
        if not self.chk_auto_dur.isChecked():
            return c0, max(c0 + 15, int(self.spin_clip_end.value()))
        arc_m = curve_len_m if (curve_len_m is not None and curve_len_m > 0.05) else 2.5
        travel_f = max(24, int(round((arc_m / 1.15) * 30.0 * float(self.spin_dur_scale.value()))))
        active_m = [m for m in self._path_markers if m.get("enabled", True)]
        extra_hold = sum(max(0, int(m.get("hold_frames", 0))) for m in active_m)
        min_end_rel = (
            max(int(m["frame"]) + max(0, int(m.get("hold_frames", 0))) for m in active_m) - c0 + 12
            if active_m
            else 0
        )
        est_f = max(24, min(1200, max(travel_f + extra_hold, min_end_rel)))
        return c0, c0 + est_f - 1

    def _refresh_path_marker_list(self) -> None:
        cur = self.lst_path_markers.currentRow()
        self.lst_path_markers.blockSignals(True)
        self.lst_path_markers.clear()
        for m in self._path_markers:
            pct = int(round(float(m["progress"]) * 100.0))
            if int(m["hold_frames"]) > 0:
                f1 = int(m["frame"]) + int(m["hold_frames"])
                self.lst_path_markers.addItem(f"F{m['frame']}-F{f1} (Hold {m['hold_frames']}f)  •  {pct}%")
            else:
                self.lst_path_markers.addItem(f"F{m['frame']}  •  {pct}%  [{m['ease'].title()}]")
        if 0 <= cur < len(self._path_markers):
            self.lst_path_markers.setCurrentRow(cur)
        self.lst_path_markers.blockSignals(False)

        n_m = len(self._path_markers)
        self.lbl_pm_hdr.setText(
            f"Path Timing ({n_m} Marker{'s' if n_m != 1 else ''})" if n_m else "Path Timing (Constant Speed)"
        )
        self._refresh_path_speed_label()

    def _refresh_path_speed_label(self) -> None:
        self._schedule_guides_refresh()
        row = self.lst_path_markers.currentRow()
        curve_node = self.ed_path_curve.text().strip()
        if not (0 <= row < len(self._path_markers)) or not curve_node or not cmds.objExists(curve_node):
            self.lbl_pm_speed.setVisible(False)
            return
        total_s = maya_bridge.get_curve_arc_length_m(curve_node)
        if total_s < 0.05:
            self.lbl_pm_speed.setVisible(False)
            return
        m = self._path_markers[row]
        c0, c1 = self._estimate_path_clip_range(curve_len_m=total_s)
        xs, ys, _ = maya_bridge.build_path_marker_knots(self._path_markers, c0, c1)
        mf0 = max(c0 + 1, min(c1 - 1, int(m["frame"])))
        mf1 = min(c1 - 1, mf0 + max(0, int(m["hold_frames"])))
        v_in, v_out = None, None
        for k in range(len(xs) - 1):
            dt = max(xs[k + 1] - xs[k], 1.0) / 30.0
            spd = abs(ys[k + 1] - ys[k]) * total_s / dt
            if abs(xs[k + 1] - mf0) < 0.6:
                v_in = spd
            if abs(xs[k] - mf1) < 0.6:
                v_out = spd

        def _tag(v: float) -> str:
            if v < 0.15:
                return f"{v:.1f}m/s Pause"
            if v < 1.9:
                return f"{v:.1f}m/s Walk"
            if v < 3.6:
                return f"{v:.1f}m/s Run"
            return f"{v:.1f}m/s Fast!"

        parts = []
        if v_in is not None:
            parts.append(f"In: {_tag(v_in)}")
        if v_out is not None:
            parts.append(f"Out: {_tag(v_out)}")
        if self.chk_auto_dur.isChecked():
            parts.append(f"(Auto ~F{c0}-F{c1})")
        if parts:
            fast_warn = (v_in or 0.0) > 4.2 or (v_out or 0.0) > 4.2
            self.lbl_pm_speed.setText("  |  ".join(parts))
            self.lbl_pm_speed.setStyleSheet(
                "color: #ff6b6b; font-weight: bold; font-size: 16px;" if fast_warn else "color: #9aa0a6; font-size: 16px;"
            )
            self.lbl_pm_speed.setVisible(True)
        else:
            self.lbl_pm_speed.setVisible(False)

    def _on_add_path_marker(self) -> None:
        curve_node = self.ed_path_curve.text().strip()
        total_s = maya_bridge.get_curve_arc_length_m(curve_node) if curve_node else 0.0
        c0, c1 = self._estimate_path_clip_range(curve_len_m=total_s if total_s > 0.05 else None)
        try:
            cur_f = int(round(float(cmds.currentTime(q=True))))
        except Exception:
            cur_f = (c0 + c1) // 2
        if not (c0 < cur_f < c1):
            cur_f = (c0 + c1) // 2

        if self._path_markers:
            prog = maya_bridge.evaluate_path_markers_progress(self._path_markers, c0, c1)
            idx = max(0, min(len(prog) - 1, cur_f - c0)) if prog else 0
            u_init = float(prog[idx]) if prog else 0.5
        else:
            u_init = float(cur_f - c0) / float(max(c1 - c0, 1))

        self._path_markers.append({
            "enabled": True,
            "frame": cur_f,
            "progress": max(0.0, min(1.0, u_init)),
            "hold_frames": 0,
            "ease": "SMOOTH",
        })
        self._refresh_path_marker_list()
        self.lst_path_markers.setCurrentRow(len(self._path_markers) - 1)

    def _on_snap_path_marker_to_selected(self) -> None:
        row = self.lst_path_markers.currentRow()
        curve_node = self.ed_path_curve.text().strip()
        if not (0 <= row < len(self._path_markers)) or not curve_node or not cmds.objExists(curve_node):
            return
        sel = cmds.ls(selection=True, long=True) or []
        if not sel:
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "Select a locator, joint, or transform to project onto the path.")
            return
        u = maya_bridge.project_node_onto_curve_progress(curve_node, sel[0])
        if u is not None:
            self.spin_pm_pos.setValue(u * 100.0)

    def _on_remove_path_marker(self) -> None:
        row = self.lst_path_markers.currentRow()
        if 0 <= row < len(self._path_markers):
            self._path_markers.pop(row)
            self._refresh_path_marker_list()

    def _on_clear_path_markers(self) -> None:
        self._path_markers.clear()
        self._refresh_path_marker_list()

    def _on_select_path_marker(self, row: int) -> None:
        if not (0 <= row < len(self._path_markers)):
            self._refresh_path_speed_label()
            return
        m = self._path_markers[row]
        for w in (self.spin_pm_frame, self.spin_pm_hold, self.spin_pm_pos, self.cmb_pm_ease):
            w.blockSignals(True)
        self.spin_pm_frame.setValue(int(m["frame"]))
        self.spin_pm_hold.setValue(int(m["hold_frames"]))
        self.spin_pm_pos.setValue(float(m["progress"]) * 100.0)
        self.cmb_pm_ease.setCurrentIndex(max(0, self.cmb_pm_ease.findData(m["ease"])))
        for w in (self.spin_pm_frame, self.spin_pm_hold, self.spin_pm_pos, self.cmb_pm_ease):
            w.blockSignals(False)
        self._refresh_path_speed_label()

    def _on_edit_path_marker(self) -> None:
        row = self.lst_path_markers.currentRow()
        if not (0 <= row < len(self._path_markers)):
            return
        m = self._path_markers[row]
        m["frame"] = int(self.spin_pm_frame.value())
        m["hold_frames"] = int(self.spin_pm_hold.value())
        m["progress"] = max(0.0, min(1.0, float(self.spin_pm_pos.value()) / 100.0))
        m["ease"] = str(self.cmb_pm_ease.currentData() or "SMOOTH")
        self._refresh_path_marker_list()

    # ------------------------------------------------------------------
    # Tab 3: Feel Handlers + Native Maya Keyable Feel Controller
    # ------------------------------------------------------------------

    FEEL_CTRL_NODE = "ML_Inbetweener_Feel_CTRL"

    def _ensure_feel_ctrl_node(self, create: bool = True) -> Optional[str]:
        """Returns (optionally creating) the Maya ``network`` node storing keyable Feel channels."""
        node = self.FEEL_CTRL_NODE
        if not cmds.objExists(node):
            if not create:
                return None
            node = cmds.createNode("network", name=node)
        for key in list(self._axis_rows.keys()) + ["step_size"]:
            if not cmds.attributeQuery(key, node=node, exists=True):
                cmds.addAttr(node, longName=key, attributeType="double", min=-2.5, max=2.5, defaultValue=0.0, keyable=True)
            if key != "step_size":
                use_attr = f"use_{key}"
                if not cmds.attributeQuery(use_attr, node=node, exists=True):
                    cmds.addAttr(node, longName=use_attr, attributeType="bool", defaultValue=False, keyable=True)
        if not cmds.attributeQuery("foot_ik_weight", node=node, exists=True):
            cmds.addAttr(node, longName="foot_ik_weight", attributeType="double", min=0.0, max=1.0, defaultValue=1.0, keyable=True)
        return node

    def _on_foot_ik_weight_edited(self) -> None:
        if self._updating_preset:
            return
        node = self._ensure_feel_ctrl_node(create=False)
        if node is None:
            return
        try:
            cur_f = float(cmds.currentTime(q=True))
            val = float(self.spin_foot_ik_weight.value())
            cmds.setAttr(f"{node}.foot_ik_weight", val)
            if bool(cmds.autoKeyframe(q=True, state=True)) and (cmds.keyframe(f"{node}.foot_ik_weight", q=True, keyframeCount=True) or 0) > 0:
                cmds.setKeyframe(node, attribute="foot_ik_weight", time=cur_f, value=val)
            self._sync_feel_from_node(int(round(cur_f)), read_values=False)
        except Exception:
            pass

    def _on_key_foot_ik(self) -> None:
        node = self._ensure_feel_ctrl_node(create=True)
        if node is None:
            return
        cur_f = float(cmds.currentTime(q=True))
        val = float(self.spin_foot_ik_weight.value())
        cmds.setKeyframe(node, attribute="foot_ik_weight", time=cur_f, value=val)
        self.lbl_status.setText(f"Keyed Foot-Lock IK = {val:.2f} at F{int(round(cur_f))}")
        self._sync_feel_from_node(int(round(cur_f)), read_values=False)

    def _on_feel_axis_edited(self, key: str) -> None:
        if self._updating_preset:
            return
        node = self._ensure_feel_ctrl_node(create=False)
        if node is None:
            return
        try:
            cur_f = float(cmds.currentTime(q=True))
            auto_k = bool(cmds.autoKeyframe(q=True, state=True))
            if key == "step_size":
                val = float(self.spin_step_size.value())
                cmds.setAttr(f"{node}.step_size", val)
                if auto_k and (cmds.keyframe(f"{node}.step_size", q=True, keyframeCount=True) or 0) > 0:
                    cmds.setKeyframe(node, attribute="step_size", time=cur_f, value=val)
            elif key in self._axis_rows:
                st = self._axis_rows[key].get_state()
                cmds.setAttr(f"{node}.{key}", float(st["value"]))
                cmds.setAttr(f"{node}.use_{key}", bool(st["enabled"]))
                if auto_k and (cmds.keyframe(f"{node}.{key}", q=True, keyframeCount=True) or 0) > 0:
                    cmds.setKeyframe(node, attribute=key, time=cur_f, value=float(st["value"]))
                    cmds.setKeyframe(node, attribute=f"use_{key}", time=cur_f, value=1.0 if st["enabled"] else 0.0)
            self._sync_feel_from_node(int(round(cur_f)), read_values=False)
        except Exception:
            pass

    def _on_key_feel_axis(self, key: str) -> None:
        node = self._ensure_feel_ctrl_node(create=True)
        if node is None:
            return
        cur_f = float(cmds.currentTime(q=True))
        if key == "step_size":
            val = float(self.spin_step_size.value())
            cmds.setKeyframe(node, attribute="step_size", time=cur_f, value=val)
            self.lbl_status.setText(f"Keyed Step Size = {val:.2f} at F{int(round(cur_f))}")
        elif key in self._axis_rows:
            row = self._axis_rows[key]
            st = row.get_state()
            if not st["enabled"]:
                row.set_state(True, st["value"])
                st = row.get_state()
            cmds.setKeyframe(node, attribute=key, time=cur_f, value=float(st["value"]))
            cmds.setKeyframe(node, attribute=f"use_{key}", time=cur_f, value=1.0 if st["enabled"] else 0.0)
            self.lbl_status.setText(f"Keyed {key} = {st['value']:.2f} at F{int(round(cur_f))}")
        self._sync_feel_from_node(int(round(cur_f)), read_values=False)

    def _on_key_all_feel(self) -> None:
        node = self._ensure_feel_ctrl_node(create=True)
        if node is None:
            return
        cur_f = float(cmds.currentTime(q=True))
        count = 0
        for key, row in self._axis_rows.items():
            st = row.get_state()
            has_k = (cmds.keyframe(f"{node}.{key}", q=True, keyframeCount=True) or 0) > 0
            if st["enabled"] or has_k:
                cmds.setKeyframe(node, attribute=key, time=cur_f, value=float(st["value"]))
                cmds.setKeyframe(node, attribute=f"use_{key}", time=cur_f, value=1.0 if st["enabled"] else 0.0)
                count += 1
        if self.cmb_step_mode.currentData() == "size" or (cmds.keyframe(f"{node}.step_size", q=True, keyframeCount=True) or 0) > 0:
            cmds.setKeyframe(node, attribute="step_size", time=cur_f, value=float(self.spin_step_size.value()))
            count += 1
        self._sync_feel_from_node(int(round(cur_f)), read_values=False)
        if count:
            self.lbl_status.setText(f"Keyed {count} Feel channel(s) at F{int(round(cur_f))}")
        else:
            self.lbl_status.setText("Pin a Feel slider (or click its 'K' button) before keying")

    def _on_select_feel_ctrl(self) -> None:
        node = self._ensure_feel_ctrl_node(create=True)
        if node and cmds.objExists(node):
            cmds.select(node, replace=True)
            self.lbl_status.setText(f"Selected {node} (open Graph Editor / Channel Box)")

    def _on_clear_feel_keys(self) -> None:
        node = self._ensure_feel_ctrl_node(create=False)
        if node and cmds.objExists(node):
            cmds.cutKey(node, clear=True)
            self.lbl_status.setText("Cleared all Feel keyframes")
        self._sync_feel_from_node(int(round(float(cmds.currentTime(q=True)))), read_values=False)

    def _sync_feel_from_node(self, cur_frame: int, read_values: bool = True) -> None:
        """Evaluates Maya Feel animation curves at ``cur_frame`` and updates slider visuals."""
        node = self._ensure_feel_ctrl_node(create=False)
        if node is None:
            for row in self._axis_rows.values():
                row.set_key_state("none")
            if hasattr(self, "btn_key_step"):
                self.btn_key_step.setStyleSheet("")
            if hasattr(self, "btn_key_foot_ik"):
                self.btn_key_foot_ik.setStyleSheet("")
            if hasattr(self, "lbl_feel_anim"):
                self.lbl_feel_anim.setVisible(False)
            return

        anim_curves = 0
        self._updating_preset = True
        try:
            for key, row in self._axis_rows.items():
                attr = f"{node}.{key}"
                k_times = cmds.keyframe(attr, q=True, timeChange=True) or []
                if len(k_times) >= 2:
                    anim_curves += 1
                if k_times:
                    on_k = any(abs(float(t) - float(cur_frame)) < 1e-3 for t in k_times)
                    row.set_key_state("on_key" if on_k else "animated")
                    if read_values:
                        v = float(cmds.getAttr(attr, time=cur_frame))
                        use_attr = f"{node}.use_{key}"
                        en = bool(cmds.getAttr(use_attr, time=cur_frame)) if cmds.attributeQuery(f"use_{key}", node=node, exists=True) else True
                        row.set_state(en, max(-2.5, min(2.5, v)))
                else:
                    row.set_key_state("none")

            s_attr = f"{node}.step_size"
            s_times = cmds.keyframe(s_attr, q=True, timeChange=True) or []
            if len(s_times) >= 2:
                anim_curves += 1
            if s_times:
                on_k = any(abs(float(t) - float(cur_frame)) < 1e-3 for t in s_times)
                self.btn_key_step.setStyleSheet(
                    "background-color: #a61e22; border-color: #ff6b6b; color: #ffffff; font-weight: bold;"
                    if on_k
                    else "background-color: #5c3236; border-color: #c97a7e; color: #f8d7da;"
                )
                if read_values:
                    self.spin_step_size.blockSignals(True)
                    self.spin_step_size.setValue(max(-2.5, min(2.5, float(cmds.getAttr(s_attr, time=cur_frame)))))
                    self.spin_step_size.blockSignals(False)
            else:
                self.btn_key_step.setStyleSheet("")

            if cmds.attributeQuery("foot_ik_weight", node=node, exists=True) and hasattr(self, "btn_key_foot_ik"):
                ik_attr = f"{node}.foot_ik_weight"
                ik_times = cmds.keyframe(ik_attr, q=True, timeChange=True) or []
                if ik_times:
                    on_k = any(abs(float(t) - float(cur_frame)) < 1e-3 for t in ik_times)
                    self.btn_key_foot_ik.setStyleSheet(
                        "background-color: #a61e22; border-color: #ff6b6b; color: #ffffff; font-weight: bold;"
                        if on_k
                        else "background-color: #5c3236; border-color: #c97a7e; color: #f8d7da;"
                    )
                    if read_values:
                        self.spin_foot_ik_weight.blockSignals(True)
                        self.spin_foot_ik_weight.setValue(max(0.0, min(1.0, float(cmds.getAttr(ik_attr, time=cur_frame)))))
                        self.spin_foot_ik_weight.blockSignals(False)
                else:
                    self.btn_key_foot_ik.setStyleSheet("")
        finally:
            self._updating_preset = False

        if anim_curves > 0:
            self.lbl_feel_anim.setText(f"Animated: {anim_curves} Feel curve{'s' if anim_curves != 1 else ''} on {node}")
            self.lbl_feel_anim.setVisible(True)
        else:
            self.lbl_feel_anim.setVisible(False)

    def _build_foot_ik_weights_payload(self, clip_start: int, frames_val: int) -> Optional[List[float]]:
        """Samples the keyable Foot-Lock IK weight animCurve on ML_Inbetweener_Feel_CTRL (or scalar weight)."""
        node = self._ensure_feel_ctrl_node(create=False)
        f0 = int(clip_start)
        if frames_val > 0:
            f1 = f0 + int(frames_val) - 1
        else:
            max_k = 0
            if node is not None and cmds.attributeQuery("foot_ik_weight", node=node, exists=True):
                kts = cmds.keyframe(f"{node}.foot_ik_weight", q=True, timeChange=True) or []
                if len(kts) >= 2:
                    max_k = int(round(max(kts))) + 1
            f1 = min(f0 + 1199, max(int(self.spin_clip_end.value()), max_k, f0 + 300))

        if node is not None and cmds.attributeQuery("foot_ik_weight", node=node, exists=True):
            attr = f"{node}.foot_ik_weight"
            if (cmds.keyframe(attr, q=True, keyframeCount=True) or 0) >= 1:
                return [round(max(0.0, min(1.0, float(cmds.getAttr(attr, time=f)))), 4) for f in range(f0, f1 + 1)]
        scalar_w = max(0.0, min(1.0, float(self.spin_foot_ik_weight.value())))
        if scalar_w < 0.9999:
            return [round(scalar_w, 4)]
        return None

    def _build_style_controls_payload(self, clip_start: int, frames_val: int) -> dict:
        """Packs current Motion Feel sliders plus any keyframed Maya animCurves (mirrors Blender)."""
        node = self._ensure_feel_ctrl_node(create=False)
        f0 = int(clip_start)
        if frames_val > 0:
            f1 = f0 + int(frames_val) - 1
        else:
            max_k = 0
            if node is not None:
                for k in list(self._axis_rows.keys()) + ["step_size"]:
                    kts = cmds.keyframe(f"{node}.{k}", q=True, timeChange=True) or []
                    if len(kts) >= 2:
                        max_k = max(max_k, int(round(max(kts))) + 1)
            f1 = min(f0 + 1199, max(int(self.spin_clip_end.value()), max_k, f0 + 300))

        controls: Dict[str, dict] = {}
        for key, row in self._axis_rows.items():
            entry = row.get_state()
            if node is not None:
                attr = f"{node}.{key}"
                if (cmds.keyframe(attr, q=True, keyframeCount=True) or 0) >= 2:
                    entry["values"] = [round(float(cmds.getAttr(attr, time=f)), 4) for f in range(f0, f1 + 1)]
                    use_attr = f"{node}.use_{key}"
                    if (cmds.keyframe(use_attr, q=True, keyframeCount=True) or 0) >= 2:
                        entry["enabled_values"] = [1 if float(cmds.getAttr(use_attr, time=f)) >= 0.5 else 0 for f in range(f0, f1 + 1)]
                    else:
                        entry["enabled"] = True
            controls[key] = entry

        if self.cmb_step_mode.currentData() == "size" and node is not None:
            s_attr = f"{node}.step_size"
            if (cmds.keyframe(s_attr, q=True, keyframeCount=True) or 0) >= 2:
                controls["step_size"] = {
                    "enabled": True,
                    "value": float(self.spin_step_size.value()),
                    "values": [round(float(cmds.getAttr(s_attr, time=f)), 4) for f in range(f0, f1 + 1)],
                }
        return controls

    def _on_preset_changed(self, idx: int) -> None:
        if self._updating_preset or not (0 <= idx < len(CURATED_FEEL_PRESETS)):
            return
        self._updating_preset = True
        try:
            _, _, coords = CURATED_FEEL_PRESETS[idx]
            for key, row in self._axis_rows.items():
                if key in coords:
                    row.set_state(True, coords[key])
                else:
                    row.set_state(False, 0.0)
            if "step_size" in coords:
                self.cmb_step_mode.setCurrentIndex(self.cmb_step_mode.findData("size"))
                self.spin_step_size.setValue(float(coords["step_size"]))
            else:
                self.cmb_step_mode.setCurrentIndex(self.cmb_step_mode.findData("auto"))
        finally:
            self._updating_preset = False

    def _on_reset_auto_motion(self) -> None:
        self._updating_preset = True
        try:
            self.cmb_preset.setCurrentIndex(0)
            for row in self._axis_rows.values():
                row.set_state(False, 0.0)
            self.cmb_step_mode.setCurrentIndex(self.cmb_step_mode.findData("auto"))
            self.spin_step_size.setValue(0.0)
        finally:
            self._updating_preset = False
        self.lbl_status.setText("Reset all Feel axes to Auto")

    def _on_step_mode_changed(self) -> None:
        mode = self.cmb_step_mode.currentData()
        self.spin_step_size.setVisible(mode == "size")
        if hasattr(self, "btn_key_step"):
            self.btn_key_step.setVisible(mode == "size")
        self.spin_target_steps.setVisible(mode == "count")

    # ------------------------------------------------------------------
    # Footer & Settings Handlers
    # ------------------------------------------------------------------

    def _on_sync_playback_range(self) -> None:
        pmin = max(1, int(round(cmds.playbackOptions(q=True, minTime=True))))
        pmax = max(pmin + 1, int(round(cmds.playbackOptions(q=True, maxTime=True))))
        if self.chk_regen_range.isChecked():
            self.spin_regen_start.setValue(pmin)
            self.spin_regen_end.setValue(pmax)
            self.lbl_status.setText(f"Synced Range to F{pmin}-F{pmax}")
        else:
            self.spin_clip_start.setValue(pmin)
            self.spin_clip_end.setValue(max(pmin + 15, pmax))
            self.lbl_status.setText(f"Synced Clip to F{pmin}-F{pmax}")

    def _on_stop_worker(self) -> None:
        WORKER.stop()
        self._cached_meta = None
        self.mapping_tab.calib_id = None
        self.mapping_tab._calib_dirty = True
        self._refresh_worker_badge()
        self.lbl_status.setText("Worker stopped")

    # ------------------------------------------------------------------
    # Retarget Existing Generated_Motion
    # ------------------------------------------------------------------

    def _on_retarget_generated_now(self) -> None:
        gen_root = maya_bridge.find_existing_generated_rig()
        if gen_root is None:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, "No Generated_Motion skeleton found. Generate motion first.")
            return
        mval = self.mapping_tab.validate()
        if mval["errors"]:
            shown = ", ".join(mval["errors"][:5])
            extra = f" (+{len(mval['errors']) - 5} more)" if len(mval["errors"]) > 5 else ""
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, f"Missing required Target Rig mapping(s):\n{shown}{extra}")
            return
        py_exe, worker_dir, _, err = self._runtime_cfg()
        if err:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, err)
            return

        t0 = time.perf_counter()
        try:
            meta = self._get_skeleton_meta()
            calib_id, _prof, rig_desc = self.mapping_tab.ensure_calibrated(meta)
            roots, local_rots, f0 = maya_bridge.extract_canonical_motion_from_maya_rig(gen_root, meta)
            motion_dict = {"root_pos_m": roots, "local_rots": local_rots}
            maya_bridge.retarget_and_bake_motion_to_maya_rig(
                worker=WORKER,
                python_exe=py_exe,
                worker_dir=worker_dir,
                calib_id=calib_id,
                motion_data=motion_dict,
                rig_desc=rig_desc,
                start_frame=f0,
                fps=_maya_fps(),
                apply_target_foot_ik=bool(self.mapping_tab.chk_apply_foot_ik.isChecked()),
                foot_ik_weights=(
                    self._build_foot_ik_weights_payload(clip_start=f0, frames_val=len(roots))
                    if self.mapping_tab.chk_apply_foot_ik.isChecked()
                    else None
                ),
                scale_root_xz=bool(self.mapping_tab.chk_scale_root_xz.isChecked()),
            )
            short = self.mapping_tab.target_rig_name().rsplit("|", 1)[-1]
            self.lbl_status.setText(f"Retargeted to {short} in {time.perf_counter() - t0:.2f}s")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self.WINDOW_TITLE, f"Retarget failed:\n{exc}")

    # ------------------------------------------------------------------
    # Generation Pipeline (Full Canonical, Target Rig, and Range Splice)
    # ------------------------------------------------------------------

    def _build_base_request(
        self,
        model_payload: dict,
        device: str,
        frames_override: Optional[int] = None,
        start_override: Optional[int] = None,
    ) -> dict:
        out_bvh = Path(tempfile.gettempdir()) / "ml_inbetweener" / "pred_maya.bvh"
        out_bvh.parent.mkdir(parents=True, exist_ok=True)
        clip_start = int(start_override) if start_override is not None else max(1, int(self.spin_clip_start.value()))
        if frames_override is not None:
            frames_val = int(frames_override)
        else:
            frames_val = 0 if self.chk_auto_dur.isChecked() else max(16, int(self.spin_clip_end.value()) - clip_start + 1)
        style_controls = self._build_style_controls_payload(clip_start=clip_start, frames_val=frames_val)

        return {
            **model_payload,
            "out_bvh": str(out_bvh),
            "write_bvh": bool(self.chk_save_bvh.isChecked()) if frames_override is None else False,
            "return_motion_data": True,
            "device": device,
            "style": "None",
            "style_controls": style_controls,
            "step_mode": str(self.cmb_step_mode.currentData() or "auto"),
            "step_size": float(self.spin_step_size.value()),
            "target_steps": int(self.spin_target_steps.value()),
            "frames": frames_val,
            "duration_scale": float(self.spin_dur_scale.value()),
            "enable_chaining": bool(self.chk_chaining.isChecked()),
            "chain_overlap": int(self.spin_overlap.value()),
            "auto_turn_path": bool(self.chk_auto_turn.isChecked()),
            "cfg": float(self.spin_cfg.value()),
            "steps": int(self.spin_steps.value()),
            "seed": int(self.spin_seed.value()),
            "boundary_ease": bool(self.chk_boundary_ease.isChecked()),
            "ease_frames": int(self.spin_ease_frames.value()),
            "foot_ik": bool(self.chk_foot_ik.isChecked()),
            "foot_ik_weight": float(self.spin_foot_ik_weight.value()),
            **(
                {"foot_ik_weights": ik_w}
                if self.chk_foot_ik.isChecked()
                and (ik_w := self._build_foot_ik_weights_payload(clip_start=clip_start, frames_val=frames_val)) is not None
                else {}
            ),
        }

    def _build_curve_payload(
        self,
        clip_start: int,
        u_range: Optional[Tuple[float, float]] = None,
        override_clip_end: Optional[int] = None,
    ) -> Optional[dict]:
        curve_node = self.ed_path_curve.text().strip()
        if not curve_node or float(self.spin_path_strength.value()) <= 0.0:
            return None
        curve_payload = maya_bridge.sample_maya_curve_bvh(curve_node, u_range=u_range)
        if curve_payload is None:
            return None
        curve_payload["strength"] = float(self.spin_path_strength.value())
        if self._path_markers and u_range is None:
            if override_clip_end is not None:
                c_end = max(clip_start + 15, int(override_clip_end))
            elif self.chk_auto_dur.isChecked():
                pts_xz = curve_payload.get("points_xz_m", [])
                arc_m = sum(
                    ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
                    for a, b in zip(pts_xz[:-1], pts_xz[1:])
                )
                _, c_end = self._estimate_path_clip_range(curve_len_m=arc_m)
            else:
                c_end = max(clip_start + 15, int(self.spin_clip_end.value()))
            prog = maya_bridge.evaluate_path_markers_progress(self._path_markers, clip_start, c_end)
            if prog is not None:
                curve_payload["progress"] = prog
            active_m = [m for m in self._path_markers if m.get("enabled", True)]
            if active_m:
                curve_payload["extra_hold_frames"] = sum(max(0, int(m.get("hold_frames", 0))) for m in active_m)
                curve_payload["min_frames_for_markers"] = (
                    max(int(m["frame"]) + max(0, int(m.get("hold_frames", 0))) for m in active_m) - clip_start + 12
                )
        return curve_payload

    # ------------------------------------------------------------------
    # Pre-Generate Checks & Resolution (mirrors Blender's Generate Dialog)
    # ------------------------------------------------------------------

    def _get_missing_target_poses(self) -> List[str]:
        if self.chk_regen_range.isChecked() or not self._is_target_pose_mode() or self.chk_target_timeline.isChecked():
            return []
        missing: List[str] = []
        if self._target_start_snap is None:
            missing.append("START")
        if self._target_end_snap is None:
            missing.append("END")
        return missing

    def _get_uncaptured_canonical_inbetweens(self) -> List[Tuple[int, str]]:
        if self.chk_regen_range.isChecked() or not self._is_target_pose_mode():
            return []
        out: List[Tuple[int, str]] = []
        for idx, item in enumerate(self._inbetweens):
            rig = item.get("rig", "")
            if item.get("snapshot") is None and rig and cmds.objExists(rig):
                out.append((idx, rig.rsplit("|", 1)[-1]))
        return out

    def _can_capture_missing_from_canonical(self, missing: List[str]) -> bool:
        if not missing:
            return False
        s_rig = self.ed_start_rig.text().strip()
        e_rig = self.ed_end_rig.text().strip()
        for slot in missing:
            if slot == "START" and (not s_rig or not cmds.objExists(s_rig)):
                return False
            if slot == "END" and (not e_rig or not cmds.objExists(e_rig)):
                return False
        return True

    def _find_path_pose_conflicts(
        self,
        profile: Optional[dict] = None,
        rig_desc: Optional[dict] = None,
        allow_timeline_fallback: bool = False,
        allow_canonical_fallback: bool = False,
        include_uncaptured_inbetweens: bool = False,
        threshold_m: float = 0.35,
    ) -> List[dict]:
        curve_node = self.ed_path_curve.text().strip()
        if not curve_node or not cmds.objExists(curve_node) or float(self.spin_path_strength.value()) <= 1e-4:
            return []
        sampled = maya_bridge.sample_maya_curve_bvh(curve_node)
        if sampled is None or len(sampled.get("points_xz_m", ())) < 2:
            return []
        pts_xz = sampled["points_xz_m"]
        conflicts: List[dict] = []
        target_mode = self._is_target_pose_mode()

        scale_m = maya_bridge.get_scene_unit_to_meters()
        z_up = maya_bridge._is_maya_z_up()

        def _canon_xz(jnt: str) -> Tuple[float, float]:
            p = maya_bridge._maya_pos_to_bvh_m(cmds.xform(jnt, q=True, ws=True, rp=True), scale_m, z_up)
            return float(p[0]), float(p[2])

        # 1. Start / End endpoints vs Path Curve endpoints
        if not self.chk_regen_range.isChecked():
            start_xz = end_xz = None
            if target_mode and profile is not None and rig_desc is not None:
                c0 = max(1, int(self.spin_clip_start.value()))
                c1 = max(c0 + 15, int(self.spin_clip_end.value()))
                if self.chk_target_timeline.isChecked():
                    s0 = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=c0)
                    s1 = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=c1)
                    start_xz = (float(s0["hips_xz_m"][0]), float(s0["hips_xz_m"][1]))
                    end_xz = (float(s1["hips_xz_m"][0]), float(s1["hips_xz_m"][1]))
                else:
                    s_rig = self.ed_start_rig.text().strip()
                    e_rig = self.ed_end_rig.text().strip()
                    if self._target_start_snap is not None:
                        start_xz = (float(self._target_start_snap["hips_xz_m"][0]), float(self._target_start_snap["hips_xz_m"][1]))
                    elif allow_canonical_fallback and s_rig and cmds.objExists(s_rig):
                        start_xz = _canon_xz(s_rig)
                    elif allow_timeline_fallback:
                        s0 = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=c0)
                        start_xz = (float(s0["hips_xz_m"][0]), float(s0["hips_xz_m"][1]))

                    if self._target_end_snap is not None:
                        end_xz = (float(self._target_end_snap["hips_xz_m"][0]), float(self._target_end_snap["hips_xz_m"][1]))
                    elif allow_canonical_fallback and e_rig and cmds.objExists(e_rig):
                        end_xz = _canon_xz(e_rig)
                    elif allow_timeline_fallback:
                        s1 = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=c1)
                        end_xz = (float(s1["hips_xz_m"][0]), float(s1["hips_xz_m"][1]))
            elif not target_mode:
                s_rig = self.ed_start_rig.text().strip()
                e_rig = self.ed_end_rig.text().strip()
                if s_rig and e_rig and cmds.objExists(s_rig) and cmds.objExists(e_rig):
                    start_xz = _canon_xz(s_rig)
                    end_xz = _canon_xz(e_rig)

            if start_xz is not None and end_xz is not None:
                d_start = math.hypot(start_xz[0] - pts_xz[0][0], start_xz[1] - pts_xz[0][1])
                d_end = math.hypot(end_xz[0] - pts_xz[-1][0], end_xz[1] - pts_xz[-1][1])
                if d_start > 0.50 or d_end > 0.50:
                    conflicts.append({
                        "kind": "ENDPOINT",
                        "idx": -1,
                        "name": f"Path endpoints vs Start/End (start {d_start:.2f}m, end {d_end:.2f}m off)",
                        "dist_m": max(d_start, d_end),
                        "start_xz": start_xz,
                        "end_xz": end_xz,
                        "path_start_xz": (float(pts_xz[0][0]), float(pts_xz[0][1])),
                        "path_end_xz": (float(pts_xz[-1][0]), float(pts_xz[-1][1])),
                        "dx_start": float(pts_xz[0][0]) - start_xz[0],
                        "dz_start": float(pts_xz[0][1]) - start_xz[1],
                        "dx_end": float(pts_xz[-1][0]) - end_xz[0],
                        "dz_end": float(pts_xz[-1][1]) - end_xz[1],
                    })

        # 2. Active In-Betweens vs closest point on Path Curve
        for idx, item in enumerate(self._inbetweens):
            if float(item["weights"].get("root_weight", 1.0)) <= 0.1:
                continue
            if target_mode:
                if item.get("snapshot") is not None:
                    px, pz = float(item["snapshot"]["hips_xz_m"][0]), float(item["snapshot"]["hips_xz_m"][1])
                    label = item.get("snapshot_label") or f"Target InBetween {idx + 1}"
                elif include_uncaptured_inbetweens and item.get("rig") and cmds.objExists(item["rig"]):
                    px, pz = _canon_xz(item["rig"])
                    label = item["rig"].rsplit("|", 1)[-1]
                else:
                    continue
            else:
                rig = item.get("rig", "")
                if not rig or not cmds.objExists(rig):
                    continue
                px, pz = _canon_xz(rig)
                label = rig.rsplit("|", 1)[-1]
            dist_m, cx, cz = _closest_point_on_polyline_2d(px, pz, pts_xz)
            if dist_m > threshold_m:
                conflicts.append({
                    "kind": "INBETWEEN",
                    "idx": idx,
                    "name": label,
                    "dist_m": dist_m,
                    "dx": cx - px,
                    "dz": cz - pz,
                })
        return conflicts

    def _estimate_upcoming_clip_frames(
        self,
        profile: Optional[dict] = None,
        rig_desc: Optional[dict] = None,
        missing_pose_action: Optional[str] = None,
    ) -> int:
        c0 = max(1, int(self.spin_clip_start.value()))
        c1 = max(c0 + 15, int(self.spin_clip_end.value()))
        target_mode = self._is_target_pose_mode() and (missing_pose_action != "USE_CANONICAL")
        if target_mode and self.chk_target_timeline.isChecked():
            return max(16, c1 - c0 + 1)
        if not self.chk_auto_dur.isChecked():
            return max(16, c1 - c0 + 1)

        leg_scale = self.mapping_tab.leg_scale() if target_mode else 1.0
        dist_m = 0.0
        curve_node = self.ed_path_curve.text().strip()
        if curve_node and cmds.objExists(curve_node) and float(self.spin_path_strength.value()) > 1e-4:
            arc_m = maya_bridge.get_curve_arc_length_m(curve_node)
            if arc_m > 0.05:
                dist_m = arc_m / leg_scale if target_mode else arc_m

        if dist_m < 1e-3:
            scale_m = maya_bridge.get_scene_unit_to_meters()
            z_up = maya_bridge._is_maya_z_up()

            def _canon_xz(jnt: str) -> Tuple[float, float]:
                p = maya_bridge._maya_pos_to_bvh_m(cmds.xform(jnt, q=True, ws=True, rp=True), scale_m, z_up)
                return float(p[0]), float(p[2])

            s_rig = self.ed_start_rig.text().strip()
            e_rig = self.ed_end_rig.text().strip()
            p0 = p1 = None
            if target_mode:
                if self._target_start_snap is not None:
                    p0 = self._target_start_snap["hips_xz_m"]
                elif missing_pose_action == "CAPTURE_CANONICAL" and s_rig and cmds.objExists(s_rig):
                    p0 = _canon_xz(s_rig)
                elif missing_pose_action in ("CAPTURE_TIMELINE", "ENABLE_TIMELINE") and profile is not None and rig_desc is not None:
                    p0 = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=c0)["hips_xz_m"]

                if self._target_end_snap is not None:
                    p1 = self._target_end_snap["hips_xz_m"]
                elif missing_pose_action == "CAPTURE_CANONICAL" and e_rig and cmds.objExists(e_rig):
                    p1 = _canon_xz(e_rig)
                elif missing_pose_action in ("CAPTURE_TIMELINE", "ENABLE_TIMELINE") and profile is not None and rig_desc is not None:
                    p1 = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=c1)["hips_xz_m"]

                if p0 is not None and p1 is not None:
                    dist_m = math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])) / leg_scale
            elif s_rig and e_rig and cmds.objExists(s_rig) and cmds.objExists(e_rig):
                p0 = _canon_xz(s_rig)
                p1 = _canon_xz(e_rig)
                dist_m = math.hypot(p1[0] - p0[0], p1[1] - p0[1])

        if dist_m > 0.05:
            max_f = 1200 if self.chk_chaining.isChecked() else 120
            return max(24, min(max_f, int(round((dist_m / 1.15) * 30.0 * float(self.spin_dur_scale.value())))))
        return max(16, c1 - c0 + 1)

    def _find_timing_adjustments(self, est_frames: int, include_uncaptured_inbetweens: bool = False) -> dict:
        if self.chk_regen_range.isChecked() or not self.mapping_tab.is_mapping_enabled():
            return {}
        prev_frames = int(self._last_timing_ref_frames)
        if prev_frames < 16:
            gen_root = maya_bridge.find_existing_generated_rig()
            if gen_root is not None:
                f0, f1 = maya_bridge.get_rig_frame_range(gen_root)
                prev_frames = max(0, f1 - f0 + 1)
        if prev_frames < 16 or est_frames < 16:
            return {}
        ratio = float(est_frames) / float(prev_frames)
        if abs(ratio - 1.0) <= 0.15:
            return {}

        c0 = max(1, int(self.spin_clip_start.value()))
        denom_old = max(prev_frames - 1, 1)
        denom_new = max(est_frames - 1, 1)

        def _remap(f_old: int) -> int:
            u = max(0.0, min(1.0, (int(f_old) - c0) / float(denom_old)))
            return max(c0 + 1, min(c0 + denom_new - 1, c0 + int(round(u * denom_new))))

        target_mode = self._is_target_pose_mode()
        items = []
        for idx, item in enumerate(self._inbetweens):
            if item["auto_frame"]:
                continue
            if target_mode and item.get("snapshot") is None:
                if not (include_uncaptured_inbetweens and item.get("rig") and cmds.objExists(item["rig"])):
                    continue
            if (not target_mode) and (not item.get("rig") or not cmds.objExists(item["rig"])):
                continue
            old_f = int(item["frame"])
            new_f = _remap(old_f)
            pct = int(round(max(0.0, min(1.0, (old_f - c0) / float(denom_old))) * 100.0))
            lbl = item.get("snapshot_label") or (item["rig"].rsplit("|", 1)[-1] if item.get("rig") else f"InBetween {idx + 1}")
            items.append({
                "kind": "INBETWEEN", "idx": idx, "label": lbl,
                "old": f"F{old_f} ({pct}%)", "new": f"F{new_f}",
                "old_f": old_f, "new_f": new_f,
            })

        for idx, h in enumerate(self._handles):
            if not h.get("target") or not cmds.objExists(h["target"]):
                continue
            nf0 = _remap(h["frame_start"])
            nf1 = max(nf0, _remap(h["frame_end"]))
            p0 = int(round(max(0.0, min(1.0, (int(h["frame_start"]) - c0) / float(denom_old))) * 100.0))
            p1 = int(round(max(0.0, min(1.0, (int(h["frame_end"]) - c0) / float(denom_old))) * 100.0))
            lbl = EFFECTOR_LABELS.get(h["effector"], h["effector"])
            items.append({
                "kind": "HANDLE", "idx": idx, "label": f"{lbl} Handle",
                "old": f"F{h['frame_start']}-F{h['frame_end']} ({p0}%-{p1}%)", "new": f"F{nf0}-F{nf1}",
                "new_f0": nf0, "new_f1": nf1,
                "new_ease_in": max(0, int(round(int(h.get("ease_in", 8)) * ratio))),
                "new_ease_out": max(0, int(round(int(h.get("ease_out", 8)) * ratio))),
            })

        for idx, mk in enumerate(self._path_markers):
            if not mk.get("enabled", True):
                continue
            nf = _remap(mk["frame"])
            items.append({
                "kind": "MARKER", "idx": idx, "label": f"Path Marker {idx + 1}",
                "old": f"F{mk['frame']}", "new": f"F{nf}",
                "new_f": nf, "new_hold": max(0, int(round(int(mk.get("hold_frames", 0)) * ratio))),
            })

        if not items:
            return {}
        return {"prev_frames": prev_frames, "est_frames": est_frames, "ratio": ratio, "items": items}

    def _check_and_resolve_pre_generate(self, py_exe: str, worker_dir: str) -> bool:
        """Shows Blender-style pre-generate dialog when poses, path, or timing need resolution. Returns False if cancelled."""
        self._captured_end_from_canonical = False
        missing = self._get_missing_target_poses()
        can_cap_canon = self._can_capture_missing_from_canonical(missing)
        uncap_inbs = self._get_uncaptured_canonical_inbetweens()
        profile = rig_desc = None
        calib_id = None
        meta = None

        if self._is_target_pose_mode():
            meta = self._get_skeleton_meta()
            calib_id, profile, rig_desc = self.mapping_tab.ensure_calibrated(meta)

        conflicts_tl = self._find_path_pose_conflicts(
            profile=profile,
            rig_desc=rig_desc,
            allow_timeline_fallback=bool(missing),
            include_uncaptured_inbetweens=bool(uncap_inbs),
        )
        if can_cap_canon:
            conflicts_canon = self._find_path_pose_conflicts(
                profile=profile,
                rig_desc=rig_desc,
                allow_canonical_fallback=True,
                include_uncaptured_inbetweens=bool(uncap_inbs),
            )
            conflicts = conflicts_canon
            est_canon = self._estimate_upcoming_clip_frames(profile=profile, rig_desc=rig_desc, missing_pose_action="CAPTURE_CANONICAL")
            est_tl = self._estimate_upcoming_clip_frames(profile=profile, rig_desc=rig_desc, missing_pose_action="CAPTURE_TIMELINE")
            tp_canon = self._find_timing_adjustments(est_canon, include_uncaptured_inbetweens=bool(uncap_inbs))
            tp_tl = self._find_timing_adjustments(est_tl, include_uncaptured_inbetweens=bool(uncap_inbs))
            timing_plan = tp_canon
        else:
            conflicts_canon = conflicts_tl
            conflicts = conflicts_tl
            est_f = self._estimate_upcoming_clip_frames(
                profile=profile,
                rig_desc=rig_desc,
                missing_pose_action="CAPTURE_TIMELINE" if missing else None,
            )
            tp_tl = self._find_timing_adjustments(est_f, include_uncaptured_inbetweens=bool(uncap_inbs))
            tp_canon = tp_tl
            timing_plan = tp_tl

        if not (missing or uncap_inbs or conflicts or timing_plan):
            return True

        c0 = max(1, int(self.spin_clip_start.value()))
        c1 = max(c0 + 15, int(self.spin_clip_end.value()))
        tgt_short = self.mapping_tab.target_rig_name().rsplit("|", 1)[-1] or "Target Rig"
        s_rig = self.ed_start_rig.text().strip()
        e_rig = self.ed_end_rig.text().strip()

        dlg = _PreGenerateDialog(
            parent=self,
            missing_poses=missing,
            clip_start=c0,
            clip_end=c1,
            uncap_inb_labels=uncap_inbs,
            target_rig_short=tgt_short,
            conflicts=conflicts,
            timing_plan=timing_plan,
            can_capture_canonical=can_cap_canon,
            canon_start_label=s_rig.rsplit("|", 1)[-1] if s_rig else "",
            canon_end_label=e_rig.rsplit("|", 1)[-1] if e_rig else "",
            conflicts_canonical=conflicts_canon,
            conflicts_timeline=conflicts_tl,
            timing_plan_canonical=tp_canon,
            timing_plan_timeline=tp_tl,
        )
        exec_fn = getattr(dlg, "exec", None) or dlg.exec_
        if exec_fn() != QtWidgets.QDialog.Accepted:
            return False

        choices = dlg.result_choices()
        switched_to_canonical = False
        active_conflicts = conflicts

        # 1. Missing Start/End pose resolution
        if missing:
            act = choices["missing_pose_action"]
            if act == "CAPTURE_CANONICAL" and can_cap_canon and profile is not None and rig_desc is not None:
                active_conflicts = conflicts_canon
                if meta is None:
                    meta = self._get_skeleton_meta()
                if calib_id is None:
                    calib_id, profile, rig_desc = self.mapping_tab.ensure_calibrated(meta)
                if "START" in missing and s_rig and cmds.objExists(s_rig):
                    self._target_start_snap = maya_bridge.capture_target_pose_from_canonical(
                        worker=WORKER, python_exe=py_exe, worker_dir=worker_dir,
                        calib_id=calib_id, profile=profile, rig_desc=rig_desc,
                        canon_root_joint=s_rig, meta=meta, frame=c0,
                    )
                if "END" in missing and e_rig and cmds.objExists(e_rig):
                    self._target_end_snap = maya_bridge.capture_target_pose_from_canonical(
                        worker=WORKER, python_exe=py_exe, worker_dir=worker_dir,
                        calib_id=calib_id, profile=profile, rig_desc=rig_desc,
                        canon_root_joint=e_rig, meta=meta, frame=c1,
                    )
                    self._captured_end_from_canonical = True
            elif act == "CAPTURE_TIMELINE" and profile is not None and rig_desc is not None:
                active_conflicts = conflicts_tl
                if "START" in missing:
                    self._target_start_snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=c0)
                if "END" in missing:
                    self._target_end_snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=c1)
            elif act == "ENABLE_TIMELINE":
                active_conflicts = conflicts_tl
                self.chk_target_timeline.setChecked(True)
            elif act == "USE_CANONICAL":
                self.rb_src_canon.setChecked(True)
                switched_to_canonical = True

        # 2. Capture uncaptured Canonical In-Betweens onto Target Rig
        captured_inb_indices = set()
        if (not switched_to_canonical) and uncap_inbs and choices["capture_canonical_inbetweens"]:
            if meta is None:
                meta = self._get_skeleton_meta()
            if calib_id is None or profile is None or rig_desc is None:
                calib_id, profile, rig_desc = self.mapping_tab.ensure_calibrated(meta)
            for idx, lbl in uncap_inbs:
                item = self._inbetweens[idx]
                snap = maya_bridge.capture_target_pose_from_canonical(
                    worker=WORKER,
                    python_exe=py_exe,
                    worker_dir=worker_dir,
                    calib_id=calib_id,
                    profile=profile,
                    rig_desc=rig_desc,
                    canon_root_joint=item["rig"],
                    meta=meta,
                    frame=int(item["frame"]),
                )
                item["snapshot"] = snap
                item["snapshot_label"] = f"{lbl} ({tgt_short}) F{item['frame']}"
                captured_inb_indices.add(idx)

        # 3. Path vs Pose conflict resolution
        c_act = choices["conflict_action"]
        target_mode = self._is_target_pose_mode()
        if (not switched_to_canonical) and active_conflicts and c_act != "CONTINUE":
            curve_node = self.ed_path_curve.text().strip()
            for c in active_conflicts:
                if c.get("kind") == "ENDPOINT":
                    if c_act == "FIT_PATH" and curve_node:
                        if maya_bridge.fit_maya_curve_to_endpoints_xz(curve_node, c["start_xz"], c["end_xz"]) and captured_inb_indices:
                            ps, pe = c["path_start_xz"], c["path_end_xz"]
                            ss, se = c["start_xz"], c["end_xz"]
                            len_old = math.hypot(pe[0] - ps[0], pe[1] - ps[1])
                            len_new = math.hypot(se[0] - ss[0], se[1] - ss[1])
                            if len_old > 1e-4 and len_new > 1e-4 and profile is not None and rig_desc is not None:
                                sc = len_new / len_old
                                d_ang = math.atan2(se[1] - ss[1], se[0] - ss[0]) - math.atan2(pe[1] - ps[1], pe[0] - ps[0])
                                ca, sa = math.cos(d_ang) * sc, math.sin(d_ang) * sc
                                for i_idx in captured_inb_indices:
                                    it = self._inbetweens[i_idx]
                                    isnap = it.get("snapshot")
                                    if isnap is not None:
                                        ox, oz = float(isnap["hips_xz_m"][0]), float(isnap["hips_xz_m"][1])
                                        dx0, dz0 = ox - ps[0], oz - ps[1]
                                        nx = ss[0] + ca * dx0 - sa * dz0
                                        nz = ss[1] + sa * dx0 + ca * dz0
                                        it["snapshot"] = maya_bridge.shift_target_rig_snapshot_xz(
                                            profile, rig_desc, isnap, nx - ox, nz - oz
                                        )
                    elif c_act == "MOVE_TO_PATH":
                        dx_s, dz_s = float(c["dx_start"]), float(c["dz_start"])
                        dx_e, dz_e = float(c["dx_end"]), float(c["dz_end"])
                        if target_mode and profile is not None and rig_desc is not None:
                            if self.chk_target_timeline.isChecked():
                                orig_t = cmds.currentTime(q=True)
                                try:
                                    for fk, dxk, dzk in ((c0, dx_s, dz_s), (c1, dx_e, dz_e)):
                                        if abs(dxk) < 1e-4 and abs(dzk) < 1e-4:
                                            continue
                                        sn = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=fk)
                                        sh = maya_bridge.shift_target_rig_snapshot_xz(profile, rig_desc, sn, dxk, dzk)
                                        cmds.currentTime(fk, edit=True, update=True)
                                        maya_bridge.restore_target_rig_snapshot(rig_desc, sh)
                                        node_paths = rig_desc.get("node_paths", {})
                                        for cname in sh.get("ctrl_transforms", {}):
                                            dag = node_paths.get(cname)
                                            if dag and cmds.objExists(dag):
                                                for attr in ("tx", "ty", "tz"):
                                                    if not cmds.getAttr(f"{dag}.{attr}", lock=True):
                                                        cmds.setKeyframe(dag, attribute=attr, time=fk)
                                finally:
                                    cmds.currentTime(orig_t, edit=True, update=True)
                            else:
                                if self._target_start_snap is not None and (abs(dx_s) > 1e-4 or abs(dz_s) > 1e-4):
                                    self._target_start_snap = maya_bridge.shift_target_rig_snapshot_xz(
                                        profile, rig_desc, self._target_start_snap, dx_s, dz_s
                                    )
                                if self._target_end_snap is not None and (abs(dx_e) > 1e-4 or abs(dz_e) > 1e-4):
                                    self._target_end_snap = maya_bridge.shift_target_rig_snapshot_xz(
                                        profile, rig_desc, self._target_end_snap, dx_e, dz_e
                                    )
                        else:
                            maya_bridge.shift_canonical_rig_xz(self.ed_start_rig.text().strip(), dx_s, dz_s)
                            maya_bridge.shift_canonical_rig_xz(self.ed_end_rig.text().strip(), dx_e, dz_e)
                    elif c_act == "SOFTEN_ROOT":
                        self.chk_end_weights.setChecked(True)
                        ew = self.end_weights_widget.get_weights()
                        ew["root_weight"] = 0.0
                        self.end_weights_widget.set_weights(ew)
                    continue

                idx = int(c["idx"])
                if not (0 <= idx < len(self._inbetweens)):
                    continue
                item = self._inbetweens[idx]
                if c_act == "MOVE_TO_PATH":
                    if target_mode and item.get("snapshot") is not None and profile is not None and rig_desc is not None:
                        item["snapshot"] = maya_bridge.shift_target_rig_snapshot_xz(
                            profile, rig_desc, item["snapshot"], float(c["dx"]), float(c["dz"])
                        )
                    elif (not target_mode) and item.get("rig"):
                        maya_bridge.shift_canonical_rig_xz(item["rig"], float(c["dx"]), float(c["dz"]))
                elif c_act == "SOFTEN_ROOT":
                    item["weights"]["root_weight"] = 0.0

        # 4. Proportional timing adjustments (re-evaluated after conflict resolution)
        if not switched_to_canonical:
            post_est = self._estimate_upcoming_clip_frames()
            final_plan = self._find_timing_adjustments(post_est)
            if final_plan:
                apply_inb = bool(choices["rescale_inbetween_timing"])
                apply_hdl = bool(choices["rescale_handle_timing"])
                for it in final_plan["items"]:
                    kind, idx = it["kind"], int(it["idx"])
                    if kind == "INBETWEEN" and apply_inb and 0 <= idx < len(self._inbetweens):
                        item = self._inbetweens[idx]
                        old_f = int(it.get("old_f", item["frame"]))
                        new_f = int(it["new_f"])
                        item["frame"] = new_f
                        old_sfx = f" F{old_f}"
                        if item.get("snapshot_label", "").endswith(old_sfx):
                            item["snapshot_label"] = item["snapshot_label"][: -len(old_sfx)] + f" F{new_f}"
                    elif kind == "HANDLE" and apply_hdl and 0 <= idx < len(self._handles):
                        h = self._handles[idx]
                        h["frame_start"] = int(it["new_f0"])
                        h["frame_end"] = max(h["frame_start"], int(it["new_f1"]))
                        h["ease_in"] = min(60, int(it["new_ease_in"]))
                        h["ease_out"] = min(60, int(it["new_ease_out"]))
                    elif kind == "MARKER" and apply_hdl and 0 <= idx < len(self._path_markers):
                        mk = self._path_markers[idx]
                        mk["frame"] = int(it["new_f"])
                        mk["hold_frames"] = min(300, int(it["new_hold"]))
                self._last_timing_ref_frames = int(final_plan["est_frames"])
            elif timing_plan:
                self._last_timing_ref_frames = post_est

        self._refresh_all_dynamic_ui()
        self._refresh_handle_list()
        self._refresh_path_marker_list()
        return True

    def _run_generate(self, increment_seed: bool = False) -> None:
        self._save_settings()
        py_exe, worker_dir, model_payload, err = self._runtime_cfg()
        if err:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, err)
            return

        if self.mapping_tab.is_mapping_enabled():
            mval = self.mapping_tab.validate()
            if mval["errors"]:
                shown = ", ".join(mval["errors"][:5])
                extra = f" (+{len(mval['errors']) - 5} more)" if len(mval["errors"]) > 5 else ""
                QtWidgets.QMessageBox.warning(
                    self, self.WINDOW_TITLE, f"Target Rig Mapping is enabled, but required slots are missing:\n{shown}{extra}"
                )
                return

        use_range = bool(self.chk_regen_range.isChecked() and maya_bridge.find_existing_generated_rig() is not None)
        if not use_range:
            try:
                if not self._check_and_resolve_pre_generate(py_exe, worker_dir):
                    return
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, self.WINDOW_TITLE, f"Pre-generate check failed:\n{exc}")
                return

        if increment_seed:
            self.spin_seed.setValue((int(self.spin_seed.value()) + 1) % 1000000)

        if use_range:
            self._run_generate_range(py_exe, worker_dir, model_payload)
        else:
            self._run_generate_full(py_exe, worker_dir, model_payload)

    def _run_generate_range(self, py_exe: str, worker_dir: str, model_payload: dict) -> None:
        gen_root = maya_bridge.find_existing_generated_rig()
        if gen_root is None:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, "Generate a full clip first before using Range mode.")
            return
        try:
            meta = self._get_skeleton_meta()
            act_start, act_end = maya_bridge.get_rig_frame_range(gen_root)
            if act_end <= act_start:
                raise RuntimeError(f"Generated_Motion has invalid frame range F{act_start}-F{act_end}.")

            p_start = max(act_start, min(act_end - 1, int(self.spin_regen_start.value())))
            p_end = max(p_start + 1, min(act_end, int(self.spin_regen_end.value())))
            overlap_pad = max(4, int(self.spin_overlap.value()))
            pad_pre = min(overlap_pad, p_start - act_start)
            pad_post = min(overlap_pad, act_end - p_end)
            while (p_end + pad_post) - (p_start - pad_pre) + 1 < 24 and (
                pad_pre < p_start - act_start or pad_post < act_end - p_end
            ):
                if pad_pre < p_start - act_start:
                    pad_pre += 1
                if (p_end + pad_post) - (p_start - pad_pre) + 1 < 24 and pad_post < act_end - p_end:
                    pad_post += 1

            span_start = p_start - pad_pre
            span_end = p_end + pad_post
            span_len = span_end - span_start + 1

            orig_time = cmds.currentTime(q=True)
            inbetween_payload = []
            try:
                cmds.currentTime(span_start, edit=True, update=True)
                start_pose = maya_bridge.extract_rig_pose_bvh(gen_root, meta)
                cmds.currentTime(span_end, edit=True, update=True)
                end_pose = maya_bridge.extract_rig_pose_bvh(gen_root, meta)

                lock_frames = list(range(span_start + 1, p_start)) + list(range(p_end + 1, span_end))
                for lf_global in lock_frames:
                    cmds.currentTime(lf_global, edit=True, update=True)
                    inbetween_payload.append({
                        "pose": maya_bridge.extract_rig_pose_bvh(gen_root, meta),
                        "auto_frame": False,
                        "frame": lf_global - span_start + 1,
                        "root_weight": 1.0,
                        "bone_weights": None,
                    })
            finally:
                cmds.currentTime(orig_time, edit=True, update=True)

            # Include manual fixed-frame canonical In-Betweens inside [p_start, p_end]
            for item in self._inbetweens:
                rig = item.get("rig", "")
                if rig and cmds.objExists(rig) and (not item["auto_frame"]) and (p_start <= int(item["frame"]) <= p_end):
                    pose_data = maya_bridge.extract_rig_pose_bvh(rig, meta)
                    inbetween_payload.append({
                        "pose": pose_data,
                        "auto_frame": False,
                        "frame": int(item["frame"]) - span_start + 1,
                        "root_weight": float(item["weights"].get("root_weight", 1.0)),
                        "bone_weights": bone_weights_from_group_dict(item["weights"], pose_data["local_rots"]),
                    })

            device = str(self.cmb_device.currentData() or "auto")
            req = self._build_base_request(model_payload, device, frames_override=span_len, start_override=span_start)
            req.update({
                "start_pose": start_pose,
                "end_pose": end_pose,
                "end_root_weight": 1.0,
                "end_bone_weights": None,
                "inbetweens": inbetween_payload,
            })

            u0 = float(span_start - act_start) / float(max(act_end - act_start, 1))
            u1 = float(span_end - act_start) / float(max(act_end - act_start, 1))
            curve_payload = self._build_curve_payload(span_start, u_range=(u0, u1))
            if curve_payload is not None:
                req["path_curve"] = curve_payload
            if self._handles:
                h_payload = maya_bridge.sample_maya_handles_payload(
                    self._handles, clip_start=span_start, frame_window=(p_start, p_end)
                )
                if h_payload:
                    req["handles"] = h_payload

            def _bake_range(resp, report):
                motion = resp.get("motion")
                if motion is None:
                    raise RuntimeError("Worker did not return motion payload.")
                report("Splicing keyframes...", f"Updating F{p_start}-F{p_end} on Generated_Motion.")
                maya_bridge.bake_motion_to_maya_rig(
                    gen_root, motion, start_frame=span_start, keep_start=p_start, keep_end=p_end
                )
                if self.mapping_tab.has_mapped_target():
                    report("Retargeting to Target Rig...", "Updating mapped Target Rig controls.")
                    calib_id, _prof, rig_desc = self.mapping_tab.ensure_calibrated(meta)
                    roots, local_rots, f0 = maya_bridge.extract_canonical_motion_from_maya_rig(gen_root, meta)
                    maya_bridge.retarget_and_bake_motion_to_maya_rig(
                        worker=WORKER,
                        python_exe=py_exe,
                        worker_dir=worker_dir,
                        calib_id=calib_id,
                        motion_data={"root_pos_m": roots, "local_rots": local_rots},
                        rig_desc=rig_desc,
                        start_frame=f0,
                        fps=_maya_fps(),
                        apply_target_foot_ik=bool(self.mapping_tab.chk_apply_foot_ik.isChecked()),
                        foot_ik_weights=(
                            self._build_foot_ik_weights_payload(clip_start=f0, frames_val=len(roots))
                            if self.mapping_tab.chk_apply_foot_ik.isChecked()
                            else None
                        ),
                        scale_root_xz=bool(self.mapping_tab.chk_scale_root_xz.isChecked()),
                        splice_existing=bool(self._is_target_pose_mode() and self.chk_target_timeline.isChecked()),
                    )
                cmds.currentTime(orig_time, edit=True, update=True)
                return resp

            resp = self._execute_infer_request(py_exe, worker_dir, model_payload, device, req, _bake_range)
            elapsed_s = float(resp.get("elapsed_ms", 0.0)) / 1000.0
            self.lbl_status.setText(f"Spliced F{p_start}-F{p_end} ({span_len}f ctx) in {elapsed_s:.2f}s")
            self._refresh_all_dynamic_ui()
        except Exception as exc:
            self.lbl_status.setText("Error (see Script Editor)")
            self._refresh_worker_badge()
            QtWidgets.QMessageBox.critical(self, self.WINDOW_TITLE, f"Range regeneration failed:\n{exc}")

    def _run_generate_full(self, py_exe: str, worker_dir: str, model_payload: dict) -> None:
        target_mode = self._is_target_pose_mode()
        clip_start = max(1, int(self.spin_clip_start.value()))
        device = str(self.cmb_device.currentData() or "auto")

        try:
            meta = self._get_skeleton_meta()
            target_mode_meta: Optional[dict] = None
            calib_id: Optional[str] = None
            rig_desc: Optional[dict] = None
            curve_payload = self._build_curve_payload(clip_start)
            handles_payload = (
                maya_bridge.sample_maya_handles_payload(self._handles, clip_start=clip_start)
                if self._handles
                else None
            )

            if target_mode:
                calib_id, profile, rig_desc = self.mapping_tab.ensure_calibrated(meta)
                if self.chk_target_timeline.isChecked():
                    f_end = max(clip_start + 15, int(self.spin_clip_end.value()))
                    start_snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=clip_start)
                    end_snap = maya_bridge.capture_target_rig_snapshot(profile, rig_desc, frame=f_end)
                else:
                    if self._target_start_snap is None or self._target_end_snap is None:
                        QtWidgets.QMessageBox.warning(
                            self,
                            self.WINDOW_TITLE,
                            "Capture Start and End poses in the Poses tab (or enable 'Read Directly From Timeline').",
                        )
                        return
                    start_snap = self._target_start_snap
                    end_snap = self._target_end_snap

                # Convert Start pose (+ scale path_curve & handles into canonical 100STYLE meters in one call)
                raw_handles = list(handles_payload) if handles_payload else None
                start_resp = maya_bridge.extract_target_rig_pose_canonical(
                    worker=WORKER,
                    python_exe=py_exe,
                    worker_dir=worker_dir,
                    calib_id=calib_id,
                    profile=profile,
                    rig_desc=rig_desc,
                    meta=meta,
                    path_curve=curve_payload,
                    handles=handles_payload,
                    posed_pos=start_snap["deform_pos"],
                    posed_rot=start_snap["deform_rot"],
                )
                start_pose = start_resp["pose"]
                if "scaled_path_curve" in start_resp:
                    curve_payload = start_resp["scaled_path_curve"]
                if "scaled_handles" in start_resp:
                    handles_payload = start_resp["scaled_handles"]

                end_resp = maya_bridge.extract_target_rig_pose_canonical(
                    worker=WORKER,
                    python_exe=py_exe,
                    worker_dir=worker_dir,
                    calib_id=calib_id,
                    profile=profile,
                    rig_desc=rig_desc,
                    meta=meta,
                    posed_pos=end_snap["deform_pos"],
                    posed_rot=end_snap["deform_rot"],
                )
                end_pose = end_resp["pose"]

                inbetween_payload = []
                inb_locks = []
                for item in self._inbetweens:
                    isnap = item.get("snapshot")
                    if isnap is None:
                        continue
                    iresp = maya_bridge.extract_target_rig_pose_canonical(
                        worker=WORKER,
                        python_exe=py_exe,
                        worker_dir=worker_dir,
                        calib_id=calib_id,
                        profile=profile,
                        rig_desc=rig_desc,
                        meta=meta,
                        posed_pos=isnap["deform_pos"],
                        posed_rot=isnap["deform_rot"],
                    )
                    pose_data = iresp["pose"]
                    w_dict = item["weights"]
                    b_weights = bone_weights_from_group_dict(w_dict, pose_data["local_rots"])
                    rw = float(w_dict.get("root_weight", 1.0))
                    rel_f = int(item["frame"]) - clip_start + 1
                    inbetween_payload.append({
                        "pose": pose_data,
                        "auto_frame": bool(item["auto_frame"]),
                        "frame": rel_f,
                        "root_weight": rw,
                        "bone_weights": b_weights,
                    })
                    if (not item["auto_frame"]) and rw >= 0.999 and all(v >= 0.999 for v in b_weights.values()):
                        inb_locks.append((rel_f - 1, isnap["ctrl_transforms"]))

                target_mode_meta = {
                    "anchor_start_xz_m": tuple(start_snap["hips_xz_m"]),
                    "start_ctrl": start_snap["ctrl_transforms"],
                    "end_ctrl": end_snap["ctrl_transforms"],
                    "end_is_hard": not bool(self.chk_end_weights.isChecked()),
                    "inb_locks": inb_locks,
                    "raw_handles": raw_handles,
                    "splice_existing": bool(self.chk_target_timeline.isChecked()),
                }
            else:
                start_rig = self.ed_start_rig.text().strip()
                end_rig = self.ed_end_rig.text().strip()
                if not start_rig or not end_rig or not cmds.objExists(start_rig) or not cmds.objExists(end_rig):
                    QtWidgets.QMessageBox.warning(
                        self,
                        self.WINDOW_TITLE,
                        "Please assign valid Start Rig and End Rig joints in the Poses tab (or click 'Spawn Start + End Rigs').",
                    )
                    return
                start_pose = maya_bridge.extract_rig_pose_bvh(start_rig, meta)
                end_pose = maya_bridge.extract_rig_pose_bvh(end_rig, meta)
                inbetween_payload = []
                for item in self._inbetweens:
                    rig = item.get("rig", "")
                    if not rig or not cmds.objExists(rig):
                        continue
                    pose_data = maya_bridge.extract_rig_pose_bvh(rig, meta)
                    w_dict = item["weights"]
                    inbetween_payload.append({
                        "pose": pose_data,
                        "auto_frame": bool(item["auto_frame"]),
                        "frame": int(item["frame"]) - clip_start + 1,
                        "root_weight": float(w_dict.get("root_weight", 1.0)),
                        "bone_weights": bone_weights_from_group_dict(w_dict, pose_data["local_rots"]),
                    })

            end_w_dict = self.end_weights_widget.get_weights()
            end_root_w = float(end_w_dict.get("root_weight", 1.0)) if self.chk_end_weights.isChecked() else 1.0
            end_bone_w = (
                bone_weights_from_group_dict(end_w_dict, end_pose["local_rots"])
                if self.chk_end_weights.isChecked()
                else None
            )

            # In live Timeline mode, force exact frame count [clip_start..clip_end] when Auto Dur is off or on.
            frames_override = (
                max(16, int(self.spin_clip_end.value()) - clip_start + 1)
                if (target_mode and self.chk_target_timeline.isChecked())
                else None
            )
            req = self._build_base_request(model_payload, device, frames_override=frames_override)
            req.update({
                "start_pose": start_pose,
                "end_pose": end_pose,
                "end_root_weight": end_root_w,
                "end_bone_weights": end_bone_w,
                "inbetweens": inbetween_payload,
            })
            if curve_payload is not None:
                req["path_curve"] = curve_payload
            if handles_payload:
                req["handles"] = handles_payload

            def _bake_full(resp, report):
                motion = resp.get("motion")
                if motion is None:
                    raise RuntimeError("Worker did not return motion payload.")
                report("Baking keyframes...", "Writing generated animation curves onto Maya skeleton.")
                gen_root = maya_bridge.find_or_create_generated_rig(meta, rig_name="Generated_Motion")
                maya_bridge.bake_motion_to_maya_rig(gen_root, motion, start_frame=clip_start)

                if self.mapping_tab.has_mapped_target():
                    report("Retargeting to Target Rig...", "Applying FK/IK retargeting to mapped Maya controls.")
                    cid, _prof, rdesc = (
                        (calib_id, None, rig_desc)
                        if (calib_id and rig_desc)
                        else self.mapping_tab.ensure_calibrated(meta)
                    )
                    num_f = len(motion["root_pos_m"])
                    tmeta = target_mode_meta or {}
                    locked_frames: List[int] = []
                    boundary_locks: List[Tuple[int, dict]] = []
                    if tmeta.get("start_ctrl"):
                        locked_frames.append(0)
                        boundary_locks.append((0, tmeta["start_ctrl"]))
                    if tmeta.get("end_ctrl") and tmeta.get("end_is_hard", True):
                        locked_frames.append(num_f - 1)
                        boundary_locks.append((num_f - 1, tmeta["end_ctrl"]))
                    for inb_f_idx, inb_ctrl in tmeta.get("inb_locks", []):
                        if 0 < int(inb_f_idx) < num_f - 1:
                            locked_frames.append(int(inb_f_idx))
                            boundary_locks.append((int(inb_f_idx), inb_ctrl))

                    use_scale_xz = True if target_mode_meta is not None else bool(self.mapping_tab.chk_scale_root_xz.isChecked())
                    maya_bridge.retarget_and_bake_motion_to_maya_rig(
                        worker=WORKER,
                        python_exe=py_exe,
                        worker_dir=worker_dir,
                        calib_id=cid,
                        motion_data=motion,
                        rig_desc=rdesc,
                        start_frame=clip_start,
                        fps=_maya_fps(),
                        apply_target_foot_ik=bool(self.mapping_tab.chk_apply_foot_ik.isChecked()),
                        foot_ik_weights=(
                            self._build_foot_ik_weights_payload(clip_start=clip_start, frames_val=num_f)
                            if self.mapping_tab.chk_apply_foot_ik.isChecked()
                            else None
                        ),
                        scale_root_xz=use_scale_xz,
                        anchor_start_xz_m=tmeta.get("anchor_start_xz_m"),
                        locked_frames=locked_frames,
                        target_handles=tmeta.get("raw_handles"),
                        splice_existing=bool(tmeta.get("splice_existing", False)),
                        boundary_ctrl_locks=boundary_locks or None,
                        boundary_ease_frames=int(self.spin_ease_frames.value()) if self.chk_boundary_ease.isChecked() else 0,
                    )
                return resp

            resp = self._execute_infer_request(py_exe, worker_dir, model_payload, device, req, _bake_full)
            elapsed_s = float(resp.get("elapsed_ms", 0.0)) / 1000.0
            n_frames = int(resp["frames"])
            n_win = int(resp.get("num_windows", 1))
            clip_end = clip_start + n_frames - 1

            self.spin_clip_end.blockSignals(True)
            self.spin_clip_end.setValue(min(100000, max(clip_start + 15, clip_end)))
            self.spin_clip_end.blockSignals(False)
            if getattr(self, "_captured_end_from_canonical", False) and self._target_end_snap is not None:
                self._target_end_snap["frame"] = int(self.spin_clip_end.value())
                self._captured_end_from_canonical = False
            self.spin_regen_end.blockSignals(True)
            self.spin_regen_end.setValue(min(max(clip_start + 1, int(self.spin_regen_end.value())), clip_end))
            self.spin_regen_end.blockSignals(False)
            self.spin_regen_start.blockSignals(True)
            self.spin_regen_start.setValue(min(max(clip_start, int(self.spin_regen_start.value())), int(self.spin_regen_end.value()) - 1))
            self.spin_regen_start.blockSignals(False)

            self._last_timing_ref_frames = int(n_frames)
            win_tag = f" ({n_win}w)" if n_win > 1 else ""
            self.lbl_status.setText(f"Baked {n_frames}f{win_tag} in {elapsed_s:.2f}s [{str(resp.get('device', '')).upper()}]")
            self._refresh_all_dynamic_ui()
        except Exception as exc:
            self.lbl_status.setText("Error (see Script Editor)")
            self._refresh_worker_badge()
            QtWidgets.QMessageBox.critical(self, self.WINDOW_TITLE, f"Generation failed:\n{exc}")

    def _execute_infer_request(
        self,
        py_exe: str,
        worker_dir: str,
        model_payload: dict,
        device: str,
        req: dict,
        on_main_thread: Callable,
    ) -> dict:
        needs_start = WORKER.needs_start(py_exe, worker_dir)
        needs_load = needs_start or not WORKER.is_model_loaded(model_payload, device)
        if needs_start:
            init_stage = "Starting inference worker..."
            init_detail = "Initializing the background engine.\nOne-time setup — subsequent runs will be much faster."
        elif needs_load:
            init_stage = "Loading neural motion model..."
            init_detail = "Loading model weights onto your GPU/CPU.\nOne-time setup — subsequent runs will be much faster."
        else:
            init_stage = "Generating motion..."
            init_detail = "Running flow-matching solver & Foot-Lock IK..."

        def _worker_task(report):
            if WORKER.needs_start(py_exe, worker_dir):
                report(
                    "Starting inference worker...",
                    "Initializing the background engine.\nOne-time setup — subsequent runs will be much faster.",
                )
                WORKER.ensure_started(py_exe, worker_dir)
            if not WORKER.is_model_loaded(model_payload, device):
                report(
                    "Loading neural motion model...",
                    "Loading model weights onto your GPU/CPU.\nOne-time setup — subsequent runs will be much faster.",
                )
                WORKER.preload(py_exe, worker_dir, model_payload, device=device)
            report(
                "Generating motion...",
                "Running flow-matching solver & Foot-Lock IK...",
            )
            return WORKER.request(py_exe, worker_dir, {"cmd": "infer", "request": req})

        return self._run_with_progress(
            init_stage,
            init_detail,
            _worker_task,
            on_main_thread=on_main_thread,
            show_dialog=needs_load,
        )


def show_window() -> MLInbetweenerWindow:
    global _WINDOW_INSTANCE
    if _WINDOW_INSTANCE is not None:
        try:
            _WINDOW_INSTANCE.close()
            _WINDOW_INSTANCE.deleteLater()
        except Exception:
            pass
    _WINDOW_INSTANCE = MLInbetweenerWindow()
    _WINDOW_INSTANCE.show()
    _WINDOW_INSTANCE.raise_()
    return _WINDOW_INSTANCE
