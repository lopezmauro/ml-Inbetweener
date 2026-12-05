"""4-tab PySide2/PySide6 UI for ML Motion Inbetweener inside Maya (Maya 2022-2026)."""

import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from maya import cmds

from ml_inbetweener import maya_bridge
from ml_inbetweener.qt_compat import QtCore, QtGui, QtWidgets, get_maya_main_window
from ml_inbetweener.worker_client import (
    IS_BUNDLED_RELEASE,
    REPO_ROOT,
    WORKER,
    load_local_skeleton_meta,
    resolve_runtime_config,
)

# Shared Motion Feel axes & presets (matching blender/blender_inbetweener_ui.py).
PRIMARY_MOTION_AXES = (
    ("body_energy", "Body Energy"),
    ("arm_energy", "Arm Energy"),
    ("bounce", "Bounce"),
    ("stiffness", "Stiffness"),
    ("sway", "Swagger / Sway"),
    ("crouch", "Crouch"),
)
ADVANCED_MOTION_AXES = (
    ("torso_lean", "Torso Lean"),
    ("foot_lift", "Foot Lift"),
    ("stance_width", "Stance Width"),
    ("asymmetry", "Limp / Asym"),
    ("arm_spread", "Arm Spread"),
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
EASE_OPTIONS = (
    ("SMOOTH", "Smooth (S-Curve)"),
    ("LINEAR", "Linear"),
    ("EASE_IN", "Ease In (Quad)"),
    ("EASE_OUT", "Ease Out (Quad)"),
    ("CUBIC", "Cubic (Steep S)"),
)

_WINDOW_INSTANCE = None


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


class _FloatSliderRow(QtWidgets.QWidget):
    """Compact labeled checkbox + slider + spinbox for one Motion Feel axis."""

    def __init__(self, key: str, label: str, min_val: float = -2.5, max_val: float = 2.5, parent=None):
        super().__init__(parent)
        self.key = key
        self._scale = 100.0

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 1, 0, 1)

        self.chk = QtWidgets.QCheckBox(label)
        self.chk.setFixedWidth(120)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(int(min_val * self._scale), int(max_val * self._scale))
        self.slider.setValue(0)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setRange(min_val, max_val)
        self.spin.setSingleStep(0.1)
        self.spin.setDecimals(2)
        self.spin.setFixedWidth(60)

        lay.addWidget(self.chk)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)

        self.slider.valueChanged.connect(self._on_slider)
        self.spin.valueChanged.connect(self._on_spin)
        self.chk.toggled.connect(self._on_toggle)
        self._on_toggle(False)

    def _on_slider(self, val: int) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(val / self._scale)
        self.spin.blockSignals(False)

    def _on_spin(self, val: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(val * self._scale)))
        self.slider.blockSignals(False)

    def _on_toggle(self, checked: bool) -> None:
        self.slider.setEnabled(checked)
        self.spin.setEnabled(checked)

    def set_state(self, enabled: bool, value: float) -> None:
        self.chk.setChecked(bool(enabled))
        self.spin.setValue(float(value))

    def get_state(self) -> dict:
        return {"enabled": bool(self.chk.isChecked()), "value": float(self.spin.value())}


class _BusyProgressDialog(QtWidgets.QDialog):
    """Modal busy popup with indeterminate progress bar and live stage messages (auto-closes when done)."""

    def __init__(self, parent=None, title: str = "ML Motion Inbetweener"):
        super().__init__(parent)
        self._allow_close = False
        self.setWindowTitle(title)
        self.setWindowModality(QtCore.Qt.ApplicationModal)
        self.setFixedWidth(360)
        flags = (
            (self.windowFlags() | QtCore.Qt.CustomizeWindowHint | QtCore.Qt.WindowTitleHint)
            & ~QtCore.Qt.WindowCloseButtonHint
            & ~QtCore.Qt.WindowContextHelpButtonHint
        )
        self.setWindowFlags(flags)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)

        hdr = QtWidgets.QHBoxLayout()
        self.lbl_stage = QtWidgets.QLabel("Working...")
        self.lbl_stage.setStyleSheet("font-weight: bold; font-size: 13px;")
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


class MLInbetweenerWindow(QtWidgets.QDialog):
    """Main Maya UI window for ML Motion Inbetweener."""

    WINDOW_TITLE = "ML Motion Inbetweener"
    OBJECT_NAME = "MLInbetweenerMainWindow"

    def __init__(self, parent=None):
        super().__init__(parent or get_maya_main_window())
        self.setObjectName(self.OBJECT_NAME)
        self.setWindowTitle(self.WINDOW_TITLE)
        self.resize(460, 680)
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)

        self._inbetweens: List[dict] = []
        self._handles: List[dict] = []
        self._path_markers: List[dict] = []
        self._axis_rows: Dict[str, _FloatSliderRow] = {}
        self._cached_meta: Optional[dict] = None
        self._updating_preset = False

        self._build_ui()
        self._refresh_worker_badge()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_tab_poses(), "Poses")
        self.tabs.addTab(self._build_tab_guides(), "Guides")
        self.tabs.addTab(self._build_tab_feel(), "Feel")
        self.tabs.addTab(self._build_tab_settings(), "Settings")
        root.addWidget(self.tabs, 1)

        root.addWidget(self._build_footer())

    def _build_tab_poses(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)

        # Quick Rig Spawner
        spawn_row = QtWidgets.QHBoxLayout()
        btn_spawn_start = QtWidgets.QPushButton("Spawn Start + End Rigs")
        btn_spawn_start.clicked.connect(self._on_spawn_start_end_rigs)
        btn_spawn_one = QtWidgets.QPushButton("Spawn Single Rig")
        btn_spawn_one.clicked.connect(self._on_spawn_single_rig)
        spawn_row.addWidget(btn_spawn_start)
        spawn_row.addWidget(btn_spawn_one)
        lay.addLayout(spawn_row)

        # Start / End pickers
        se_box = QtWidgets.QGroupBox("Start & End Poses")
        se_form = QtWidgets.QFormLayout(se_box)

        self.ed_start_rig = QtWidgets.QLineEdit()
        self.ed_start_rig.setPlaceholderText("Select Start Hips joint -> Use Sel")
        btn_pick_start = QtWidgets.QPushButton("Use Sel")
        btn_pick_start.clicked.connect(lambda: self._pick_selected_into(self.ed_start_rig, True))
        r_start = QtWidgets.QHBoxLayout()
        r_start.addWidget(self.ed_start_rig, 1)
        r_start.addWidget(btn_pick_start)
        se_form.addRow("Start Rig:", r_start)

        self.ed_end_rig = QtWidgets.QLineEdit()
        self.ed_end_rig.setPlaceholderText("Select End Hips joint -> Use Sel")
        btn_pick_end = QtWidgets.QPushButton("Use Sel")
        btn_pick_end.clicked.connect(lambda: self._pick_selected_into(self.ed_end_rig, True))
        r_end = QtWidgets.QHBoxLayout()
        r_end.addWidget(self.ed_end_rig, 1)
        r_end.addWidget(btn_pick_end)
        se_form.addRow("End Rig:", r_end)

        self.chk_end_weights = QtWidgets.QCheckBox("Soft End Pose Weights")
        self.spin_end_root_w = QtWidgets.QDoubleSpinBox()
        self.spin_end_root_w.setRange(0.0, 1.0)
        self.spin_end_root_w.setSingleStep(0.1)
        self.spin_end_root_w.setValue(1.0)
        self.spin_end_root_w.setEnabled(False)
        self.chk_end_weights.toggled.connect(self.spin_end_root_w.setEnabled)
        r_ew = QtWidgets.QHBoxLayout()
        r_ew.addWidget(self.chk_end_weights)
        r_ew.addWidget(QtWidgets.QLabel("Root W:"))
        r_ew.addWidget(self.spin_end_root_w)
        se_form.addRow(r_ew)
        lay.addWidget(se_box)

        # In-Between Poses
        inb_box = QtWidgets.QGroupBox("In-Between Poses (Optional)")
        inb_lay = QtWidgets.QVBoxLayout(inb_box)

        inb_btns = QtWidgets.QHBoxLayout()
        btn_add_inb = QtWidgets.QPushButton("+ Add Selected")
        btn_add_inb.clicked.connect(self._on_add_inbetween_selected)
        btn_dup_inb = QtWidgets.QPushButton("+ Duplicate Start")
        btn_dup_inb.clicked.connect(self._on_dup_start_inbetween)
        btn_del_inb = QtWidgets.QPushButton("Remove")
        btn_del_inb.clicked.connect(self._on_remove_inbetween)
        inb_btns.addWidget(btn_add_inb)
        inb_btns.addWidget(btn_dup_inb)
        inb_btns.addWidget(btn_del_inb)
        inb_lay.addLayout(inb_btns)

        self.lst_inbetweens = QtWidgets.QListWidget()
        self.lst_inbetweens.setMaximumHeight(110)
        self.lst_inbetweens.currentRowChanged.connect(self._on_select_inbetween)
        inb_lay.addWidget(self.lst_inbetweens)

        # Active in-between settings
        inb_edit = QtWidgets.QGridLayout()
        self.chk_inb_auto_frame = QtWidgets.QCheckBox("Auto Frame")
        self.chk_inb_auto_frame.setChecked(True)
        self.spin_inb_frame = QtWidgets.QSpinBox()
        self.spin_inb_frame.setRange(2, 1200)
        self.spin_inb_frame.setValue(30)
        self.spin_inb_root_w = QtWidgets.QDoubleSpinBox()
        self.spin_inb_root_w.setRange(0.0, 1.0)
        self.spin_inb_root_w.setSingleStep(0.1)
        self.spin_inb_root_w.setValue(1.0)
        self.spin_inb_body_w = QtWidgets.QDoubleSpinBox()
        self.spin_inb_body_w.setRange(0.0, 1.0)
        self.spin_inb_body_w.setSingleStep(0.1)
        self.spin_inb_body_w.setValue(1.0)

        inb_edit.addWidget(self.chk_inb_auto_frame, 0, 0)
        inb_edit.addWidget(QtWidgets.QLabel("Frame:"), 0, 1)
        inb_edit.addWidget(self.spin_inb_frame, 0, 2)
        inb_edit.addWidget(QtWidgets.QLabel("Root W:"), 1, 0)
        inb_edit.addWidget(self.spin_inb_root_w, 1, 1)
        inb_edit.addWidget(QtWidgets.QLabel("Pose W:"), 1, 2)
        inb_edit.addWidget(self.spin_inb_body_w, 1, 3)

        self.chk_inb_auto_frame.toggled.connect(self._on_edit_inbetween)
        self.spin_inb_frame.valueChanged.connect(self._on_edit_inbetween)
        self.spin_inb_root_w.valueChanged.connect(self._on_edit_inbetween)
        self.spin_inb_body_w.valueChanged.connect(self._on_edit_inbetween)
        inb_lay.addLayout(inb_edit)

        lay.addWidget(inb_box)
        lay.addStretch(1)
        return page

    def _build_tab_guides(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)

        # Floor Path Curve
        p_box = QtWidgets.QGroupBox("Floor Path Curve (Maya NURBS Curve)")
        p_form = QtWidgets.QFormLayout(p_box)

        self.ed_path_curve = QtWidgets.QLineEdit()
        self.ed_path_curve.setPlaceholderText("Optional NURBS curve")
        btn_pick_curve = QtWidgets.QPushButton("Use Sel")
        btn_pick_curve.clicked.connect(lambda: self._pick_selected_into(self.ed_path_curve, False))
        btn_clr_curve = QtWidgets.QPushButton("Clear")
        btn_clr_curve.clicked.connect(self.ed_path_curve.clear)
        r_curve = QtWidgets.QHBoxLayout()
        r_curve.addWidget(self.ed_path_curve, 1)
        r_curve.addWidget(btn_pick_curve)
        r_curve.addWidget(btn_clr_curve)
        p_form.addRow("Curve:", r_curve)

        self.spin_path_strength = QtWidgets.QDoubleSpinBox()
        self.spin_path_strength.setRange(0.0, 1.0)
        self.spin_path_strength.setSingleStep(0.1)
        self.spin_path_strength.setValue(0.75)
        self.chk_auto_turn = QtWidgets.QCheckBox("Auto-Turn Pelvis Along Path")
        self.chk_auto_turn.setChecked(True)
        p_form.addRow("Strength:", self.spin_path_strength)
        p_form.addRow(self.chk_auto_turn)

        # Path Timing Markers (Start=0% -> End=100% automatic)
        pm_btns = QtWidgets.QHBoxLayout()
        btn_add_pm = QtWidgets.QPushButton("+ Add Marker")
        btn_add_pm.clicked.connect(self._on_add_path_marker)
        btn_del_pm = QtWidgets.QPushButton("Remove")
        btn_del_pm.clicked.connect(self._on_remove_path_marker)
        btn_clr_pm = QtWidgets.QPushButton("Reset")
        btn_clr_pm.clicked.connect(self._on_clear_path_markers)
        pm_btns.addWidget(btn_add_pm)
        pm_btns.addWidget(btn_del_pm)
        pm_btns.addWidget(btn_clr_pm)
        p_form.addRow("Timing:", pm_btns)

        self.lst_path_markers = QtWidgets.QListWidget()
        self.lst_path_markers.setMaximumHeight(82)
        self.lst_path_markers.currentRowChanged.connect(self._on_select_path_marker)
        p_form.addRow(self.lst_path_markers)

        pm_grid = QtWidgets.QGridLayout()
        self.spin_pm_frame = QtWidgets.QSpinBox()
        self.spin_pm_frame.setRange(2, 1199)
        self.spin_pm_frame.setValue(30)
        self.spin_pm_hold = QtWidgets.QSpinBox()
        self.spin_pm_hold.setRange(0, 300)
        self.spin_pm_hold.setValue(0)
        self.spin_pm_pos = QtWidgets.QDoubleSpinBox()
        self.spin_pm_pos.setRange(0.0, 100.0)
        self.spin_pm_pos.setSingleStep(5.0)
        self.spin_pm_pos.setSuffix("%")
        self.spin_pm_pos.setValue(50.0)
        self.cmb_pm_ease = QtWidgets.QComboBox()
        self.cmb_pm_ease.addItem("Smooth", "SMOOTH")
        self.cmb_pm_ease.addItem("Linear", "LINEAR")
        pm_grid.addWidget(QtWidgets.QLabel("Frame:"), 0, 0)
        pm_grid.addWidget(self.spin_pm_frame, 0, 1)
        pm_grid.addWidget(QtWidgets.QLabel("Hold:"), 0, 2)
        pm_grid.addWidget(self.spin_pm_hold, 0, 3)
        pm_grid.addWidget(QtWidgets.QLabel("Pos:"), 1, 0)
        pm_grid.addWidget(self.spin_pm_pos, 1, 1)
        pm_grid.addWidget(QtWidgets.QLabel("Ease:"), 1, 2)
        pm_grid.addWidget(self.cmb_pm_ease, 1, 3)
        for w in (self.spin_pm_frame, self.spin_pm_hold, self.spin_pm_pos):
            w.valueChanged.connect(self._on_edit_path_marker)
        self.cmb_pm_ease.currentIndexChanged.connect(self._on_edit_path_marker)
        p_form.addRow(pm_grid)
        lay.addWidget(p_box)

        # 3D Effector Handles
        h_box = QtWidgets.QGroupBox("3D Effector Handles (Locators)")
        h_lay = QtWidgets.QVBoxLayout(h_box)

        h_btns = QtWidgets.QHBoxLayout()
        btn_spawn_hdl = QtWidgets.QPushButton("+ Spawn Handle Locator")
        btn_spawn_hdl.clicked.connect(self._on_spawn_handle)
        btn_add_hdl = QtWidgets.QPushButton("+ Add Selected")
        btn_add_hdl.clicked.connect(self._on_add_handle_selected)
        btn_del_hdl = QtWidgets.QPushButton("Remove")
        btn_del_hdl.clicked.connect(self._on_remove_handle)
        h_btns.addWidget(btn_spawn_hdl)
        h_btns.addWidget(btn_add_hdl)
        h_btns.addWidget(btn_del_hdl)
        h_lay.addLayout(h_btns)

        self.lst_handles = QtWidgets.QListWidget()
        self.lst_handles.setMaximumHeight(110)
        self.lst_handles.currentRowChanged.connect(self._on_select_handle)
        h_lay.addWidget(self.lst_handles)

        h_grid = QtWidgets.QGridLayout()
        self.cmb_hdl_eff = QtWidgets.QComboBox()
        for key, lbl in EFFECTOR_OPTIONS:
            self.cmb_hdl_eff.addItem(lbl, key)
        self.cmb_hdl_mode = QtWidgets.QComboBox()
        self.cmb_hdl_mode.addItem("Static", "HOLD")
        self.cmb_hdl_mode.addItem("Trajectory (Animated)", "TRAJECTORY")
        self.spin_hdl_f0 = QtWidgets.QSpinBox()
        self.spin_hdl_f0.setRange(1, 1200)
        self.spin_hdl_f0.setValue(15)
        self.spin_hdl_f1 = QtWidgets.QSpinBox()
        self.spin_hdl_f1.setRange(1, 1200)
        self.spin_hdl_f1.setValue(35)
        self.spin_hdl_w = QtWidgets.QDoubleSpinBox()
        self.spin_hdl_w.setRange(0.0, 1.0)
        self.spin_hdl_w.setSingleStep(0.1)
        self.spin_hdl_w.setValue(0.9)
        self.cmb_hdl_ease = QtWidgets.QComboBox()
        for key, lbl in EASE_OPTIONS:
            self.cmb_hdl_ease.addItem(lbl, key)

        h_grid.addWidget(QtWidgets.QLabel("Effector:"), 0, 0)
        h_grid.addWidget(self.cmb_hdl_eff, 0, 1)
        h_grid.addWidget(QtWidgets.QLabel("Mode:"), 0, 2)
        h_grid.addWidget(self.cmb_hdl_mode, 0, 3)
        h_grid.addWidget(QtWidgets.QLabel("Start F:"), 1, 0)
        h_grid.addWidget(self.spin_hdl_f0, 1, 1)
        h_grid.addWidget(QtWidgets.QLabel("End F:"), 1, 2)
        h_grid.addWidget(self.spin_hdl_f1, 1, 3)
        h_grid.addWidget(QtWidgets.QLabel("Weight:"), 2, 0)
        h_grid.addWidget(self.spin_hdl_w, 2, 1)
        h_grid.addWidget(QtWidgets.QLabel("Ease:"), 2, 2)
        h_grid.addWidget(self.cmb_hdl_ease, 2, 3)

        for w in (self.cmb_hdl_eff, self.cmb_hdl_mode, self.cmb_hdl_ease):
            w.currentIndexChanged.connect(self._on_edit_handle)
        for w in (self.spin_hdl_f0, self.spin_hdl_f1, self.spin_hdl_w):
            w.valueChanged.connect(self._on_edit_handle)

        h_lay.addLayout(h_grid)
        lay.addWidget(h_box)
        lay.addStretch(1)
        return page

    def _build_tab_feel(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(inner)

        # Preset + CFG
        top_box = QtWidgets.QGroupBox("Motion Feel Preset & Strength")
        top_form = QtWidgets.QFormLayout(top_box)

        self.cmb_preset = QtWidgets.QComboBox()
        for key, label, _ in CURATED_FEEL_PRESETS:
            self.cmb_preset.addItem(label, key)
        self.cmb_preset.currentIndexChanged.connect(self._on_preset_changed)
        top_form.addRow("Preset:", self.cmb_preset)

        self.spin_cfg = QtWidgets.QDoubleSpinBox()
        self.spin_cfg.setRange(1.0, 4.0)
        self.spin_cfg.setSingleStep(0.1)
        self.spin_cfg.setValue(1.75)
        top_form.addRow("Style Scale (CFG):", self.spin_cfg)

        self.cmb_step_mode = QtWidgets.QComboBox()
        self.cmb_step_mode.addItem("Auto", "auto")
        self.cmb_step_mode.addItem("Relative Step Size", "size")
        self.cmb_step_mode.addItem("Target Step Count", "count")
        self.spin_step_size = QtWidgets.QDoubleSpinBox()
        self.spin_step_size.setRange(-2.5, 2.5)
        self.spin_step_size.setSingleStep(0.1)
        self.spin_target_steps = QtWidgets.QSpinBox()
        self.spin_target_steps.setRange(1, 40)
        self.spin_target_steps.setValue(4)
        step_row = QtWidgets.QHBoxLayout()
        step_row.addWidget(self.cmb_step_mode, 1)
        step_row.addWidget(self.spin_step_size)
        step_row.addWidget(self.spin_target_steps)
        self.cmb_step_mode.currentIndexChanged.connect(self._on_step_mode_changed)
        self._on_step_mode_changed()
        top_form.addRow("Step Timing:", step_row)
        lay.addWidget(top_box)

        # Primary axes
        prim_box = QtWidgets.QGroupBox("Primary Feel Axes")
        prim_lay = QtWidgets.QVBoxLayout(prim_box)
        for key, lbl in PRIMARY_MOTION_AXES:
            row = _FloatSliderRow(key, lbl)
            self._axis_rows[key] = row
            prim_lay.addWidget(row)
        lay.addWidget(prim_box)

        # Advanced axes
        adv_box = QtWidgets.QGroupBox("Advanced Feel Axes")
        adv_lay = QtWidgets.QVBoxLayout(adv_box)
        for key, lbl in ADVANCED_MOTION_AXES:
            row = _FloatSliderRow(key, lbl)
            self._axis_rows[key] = row
            adv_lay.addWidget(row)
        lay.addWidget(adv_box)

        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _build_tab_settings(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)

        # Solver settings
        s_box = QtWidgets.QGroupBox("Solver & Post-Process")
        s_form = QtWidgets.QFormLayout(s_box)
        self.spin_steps = QtWidgets.QSpinBox()
        self.spin_steps.setRange(4, 64)
        self.spin_steps.setValue(20)
        self.chk_foot_ik = QtWidgets.QCheckBox("3-Pass Foot-Lock IK")
        self.chk_foot_ik.setChecked(True)
        self.chk_boundary_ease = QtWidgets.QCheckBox("Smooth Boundary Easing")
        self.chk_boundary_ease.setChecked(True)
        self.spin_ease_frames = QtWidgets.QSpinBox()
        self.spin_ease_frames.setRange(0, 16)
        self.spin_ease_frames.setValue(6)
        self.chk_chaining = QtWidgets.QCheckBox("Multi-Window Chaining (>120f)")
        self.chk_chaining.setChecked(True)
        self.spin_overlap = QtWidgets.QSpinBox()
        self.spin_overlap.setRange(2, 8)
        self.spin_overlap.setValue(4)

        s_form.addRow("ODE Steps:", self.spin_steps)
        s_form.addRow(self.chk_foot_ik)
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
        e_form.addRow("Worker Device:", self.cmb_device)

        if IS_BUNDLED_RELEASE:
            self.lbl_bundled = QtWidgets.QLabel("Bundled ONNX Engine (Ready)")
            self.lbl_bundled.setStyleSheet("color: #66d17a; font-weight: bold;")
            e_form.addRow(self.lbl_bundled)

        self.chk_custom_paths = QtWidgets.QCheckBox("Custom / Developer Paths")
        self.chk_custom_paths.setChecked(not IS_BUNDLED_RELEASE)
        e_form.addRow(self.chk_custom_paths)

        self.dev_container = QtWidgets.QWidget()
        dev_form = QtWidgets.QFormLayout(self.dev_container)
        dev_form.setContentsMargins(0, 0, 0, 0)
        self.ed_python = QtWidgets.QLineEdit("python")
        self.ed_proj_dir = QtWidgets.QLineEdit(str(REPO_ROOT))
        self.ed_model = QtWidgets.QLineEdit(r"dist\model")
        self.ed_meta = QtWidgets.QLineEdit(r"data\full_100style_lafan_v2.pt")
        dev_form.addRow("Python:", self.ed_python)
        dev_form.addRow("Project Dir:", self.ed_proj_dir)
        dev_form.addRow("Model (.onnx/.pt):", self.ed_model)
        dev_form.addRow("Dataset / Meta:", self.ed_meta)
        e_form.addRow(self.dev_container)

        self.chk_custom_paths.toggled.connect(self.dev_container.setVisible)
        self.dev_container.setVisible(self.chk_custom_paths.isChecked())

        self.chk_save_bvh = QtWidgets.QCheckBox("Also Export BVH to Temp Folder")
        e_form.addRow(self.chk_save_bvh)

        btn_stop = QtWidgets.QPushButton("Stop Background Worker")
        btn_stop.clicked.connect(self._on_stop_worker)
        e_form.addRow(btn_stop)

        lay.addWidget(e_box)
        lay.addStretch(1)
        return page

    def _build_footer(self) -> QtWidgets.QWidget:
        box = QtWidgets.QGroupBox()
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(8, 6, 8, 6)

        row1 = QtWidgets.QHBoxLayout()
        self.chk_auto_dur = QtWidgets.QCheckBox("Auto Duration")
        self.chk_auto_dur.setChecked(True)
        self.spin_dur_scale = QtWidgets.QDoubleSpinBox()
        self.spin_dur_scale.setRange(0.5, 1.5)
        self.spin_dur_scale.setSingleStep(0.05)
        self.spin_dur_scale.setValue(1.0)
        self.spin_seed = QtWidgets.QSpinBox()
        self.spin_seed.setRange(0, 999999)
        self.spin_seed.setValue(42)
        row1.addWidget(self.chk_auto_dur)
        row1.addWidget(QtWidgets.QLabel("Scale:"))
        row1.addWidget(self.spin_dur_scale)
        row1.addWidget(QtWidgets.QLabel("Seed:"))
        row1.addWidget(self.spin_seed)
        lay.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        self.spin_clip_start = QtWidgets.QSpinBox()
        self.spin_clip_start.setRange(1, 100000)
        self.spin_clip_start.setValue(1)
        self.spin_clip_end = QtWidgets.QSpinBox()
        self.spin_clip_end.setRange(16, 100000)
        self.spin_clip_end.setValue(90)
        self.spin_clip_end.setEnabled(False)
        self.chk_auto_dur.toggled.connect(lambda auto: self.spin_clip_end.setEnabled(not auto))
        self.chk_auto_dur.toggled.connect(self.spin_dur_scale.setEnabled)
        row2.addWidget(QtWidgets.QLabel("Start F:"))
        row2.addWidget(self.spin_clip_start)
        row2.addWidget(QtWidgets.QLabel("End F:"))
        row2.addWidget(self.spin_clip_end)
        lay.addLayout(row2)

        row3 = QtWidgets.QHBoxLayout()
        self.btn_generate = QtWidgets.QPushButton("Generate Motion")
        self.btn_generate.setMinimumHeight(34)
        self.btn_generate.setStyleSheet("font-weight: bold;")
        self.btn_generate.clicked.connect(lambda: self._run_generate(increment_seed=False))
        self.btn_next_seed = QtWidgets.QPushButton("Next Seed")
        self.btn_next_seed.setMinimumHeight(34)
        self.btn_next_seed.clicked.connect(lambda: self._run_generate(increment_seed=True))
        row3.addWidget(self.btn_generate, 3)
        row3.addWidget(self.btn_next_seed, 1)
        lay.addLayout(row3)

        row4 = QtWidgets.QHBoxLayout()
        self.lbl_status = QtWidgets.QLabel("Ready")
        self.lbl_worker = QtWidgets.QLabel("Worker: Idle")
        self.lbl_worker.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        row4.addWidget(self.lbl_status, 1)
        row4.addWidget(self.lbl_worker)
        lay.addLayout(row4)

        return box

    # ------------------------------------------------------------------
    # Helpers & Event Handlers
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

    def _refresh_worker_badge(self) -> None:
        self.lbl_worker.setText(f"Worker: {WORKER.status}")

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

    def _refresh_inbetween_list(self) -> None:
        cur = self.lst_inbetweens.currentRow()
        self.lst_inbetweens.clear()
        for item in self._inbetweens:
            short = item["rig"].rsplit("|", 1)[-1]
            ftxt = "Auto" if item["auto_frame"] else f"F{item['frame']}"
            self.lst_inbetweens.addItem(f"{short}  [{ftxt} | R:{item['root_weight']:.1f} P:{item['body_weight']:.1f}]")
        if 0 <= cur < len(self._inbetweens):
            self.lst_inbetweens.setCurrentRow(cur)

    def _on_add_inbetween_selected(self) -> None:
        node = _selected_joint_or_transform(prefer_joint=True)
        if not node:
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "Select an In-Between skeleton root joint first.")
            return
        self._inbetweens.append({"rig": node, "auto_frame": True, "frame": 30, "root_weight": 1.0, "body_weight": 1.0})
        self._refresh_inbetween_list()
        self.lst_inbetweens.setCurrentRow(len(self._inbetweens) - 1)

    def _on_dup_start_inbetween(self) -> None:
        src = self.ed_start_rig.text().strip()
        if not src or not cmds.objExists(src):
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "Assign a valid Start Rig first.")
            return
        dup = maya_bridge.duplicate_pose_rig(src, name_prefix=f"InBetween_{len(self._inbetweens) + 1}")
        self._inbetweens.append({"rig": dup, "auto_frame": True, "frame": 30, "root_weight": 1.0, "body_weight": 1.0})
        self._refresh_inbetween_list()
        self.lst_inbetweens.setCurrentRow(len(self._inbetweens) - 1)

    def _on_remove_inbetween(self) -> None:
        row = self.lst_inbetweens.currentRow()
        if 0 <= row < len(self._inbetweens):
            self._inbetweens.pop(row)
            self._refresh_inbetween_list()

    def _on_select_inbetween(self, row: int) -> None:
        if not (0 <= row < len(self._inbetweens)):
            return
        item = self._inbetweens[row]
        for w in (self.chk_inb_auto_frame, self.spin_inb_frame, self.spin_inb_root_w, self.spin_inb_body_w):
            w.blockSignals(True)
        self.chk_inb_auto_frame.setChecked(item["auto_frame"])
        self.spin_inb_frame.setValue(item["frame"])
        self.spin_inb_frame.setEnabled(not item["auto_frame"])
        self.spin_inb_root_w.setValue(item["root_weight"])
        self.spin_inb_body_w.setValue(item["body_weight"])
        for w in (self.chk_inb_auto_frame, self.spin_inb_frame, self.spin_inb_root_w, self.spin_inb_body_w):
            w.blockSignals(False)

    def _on_edit_inbetween(self) -> None:
        row = self.lst_inbetweens.currentRow()
        if not (0 <= row < len(self._inbetweens)):
            return
        item = self._inbetweens[row]
        item["auto_frame"] = self.chk_inb_auto_frame.isChecked()
        self.spin_inb_frame.setEnabled(not item["auto_frame"])
        item["frame"] = int(self.spin_inb_frame.value())
        item["root_weight"] = float(self.spin_inb_root_w.value())
        item["body_weight"] = float(self.spin_inb_body_w.value())
        self._refresh_inbetween_list()

    def _refresh_path_marker_list(self) -> None:
        cur = self.lst_path_markers.currentRow()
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

    def _on_add_path_marker(self) -> None:
        c0 = max(1, int(self.spin_clip_start.value()))
        c1 = max(c0 + 15, int(self.spin_clip_end.value()))
        try:
            cur_f = int(round(float(cmds.currentTime(q=True))))
        except Exception:
            cur_f = (c0 + c1) // 2
        if not (c0 < cur_f < c1):
            cur_f = (c0 + c1) // 2
        u = float(cur_f - c0) / float(max(c1 - c0, 1))
        self._path_markers.append({
            "enabled": True,
            "frame": cur_f,
            "progress": max(0.0, min(1.0, u)),
            "hold_frames": 0,
            "ease": "SMOOTH",
        })
        self._refresh_path_marker_list()
        self.lst_path_markers.setCurrentRow(len(self._path_markers) - 1)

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

    def _refresh_handle_list(self) -> None:
        cur = self.lst_handles.currentRow()
        self.lst_handles.clear()
        for h in self._handles:
            short = h["target"].rsplit("|", 1)[-1]
            self.lst_handles.addItem(f"{h['effector']} -> {short}  [F{h['frame_start']}-F{h['frame_end']} | W:{h['weight']:.2f}]")
        if 0 <= cur < len(self._handles):
            self.lst_handles.setCurrentRow(cur)

    def _on_spawn_handle(self) -> None:
        eff = self.cmb_hdl_eff.currentData() or "right_hand"
        loc = maya_bridge.spawn_handle_locator(f"Handle_{eff}", near_joint=self.ed_start_rig.text().strip() or None)
        self._handles.append({
            "effector": eff,
            "target": loc,
            "mode": "HOLD",
            "frame_start": 15,
            "frame_end": 35,
            "weight": 0.9,
            "ease_mode": "SMOOTH",
            "ease_in": 4,
            "ease_out": 4,
        })
        self._refresh_handle_list()
        self.lst_handles.setCurrentRow(len(self._handles) - 1)

    def _on_add_handle_selected(self) -> None:
        node = _selected_joint_or_transform(prefer_joint=False)
        if not node:
            QtWidgets.QMessageBox.information(self, self.WINDOW_TITLE, "Select a Locator or Transform first.")
            return
        eff = self.cmb_hdl_eff.currentData() or "right_hand"
        self._handles.append({
            "effector": eff,
            "target": node,
            "mode": "HOLD",
            "frame_start": 15,
            "frame_end": 35,
            "weight": 0.9,
            "ease_mode": "SMOOTH",
            "ease_in": 4,
            "ease_out": 4,
        })
        self._refresh_handle_list()
        self.lst_handles.setCurrentRow(len(self._handles) - 1)

    def _on_remove_handle(self) -> None:
        row = self.lst_handles.currentRow()
        if 0 <= row < len(self._handles):
            self._handles.pop(row)
            self._refresh_handle_list()

    def _on_select_handle(self, row: int) -> None:
        if not (0 <= row < len(self._handles)):
            return
        h = self._handles[row]
        widgets = (self.cmb_hdl_eff, self.cmb_hdl_mode, self.spin_hdl_f0, self.spin_hdl_f1, self.spin_hdl_w, self.cmb_hdl_ease)
        for w in widgets:
            w.blockSignals(True)
        self.cmb_hdl_eff.setCurrentIndex(max(0, self.cmb_hdl_eff.findData(h["effector"])))
        self.cmb_hdl_mode.setCurrentIndex(max(0, self.cmb_hdl_mode.findData(h["mode"])))
        self.spin_hdl_f0.setValue(h["frame_start"])
        self.spin_hdl_f1.setValue(h["frame_end"])
        self.spin_hdl_w.setValue(h["weight"])
        self.cmb_hdl_ease.setCurrentIndex(max(0, self.cmb_hdl_ease.findData(h["ease_mode"])))
        for w in widgets:
            w.blockSignals(False)

    def _on_edit_handle(self) -> None:
        row = self.lst_handles.currentRow()
        if not (0 <= row < len(self._handles)):
            return
        h = self._handles[row]
        h["effector"] = self.cmb_hdl_eff.currentData()
        h["mode"] = self.cmb_hdl_mode.currentData()
        h["frame_start"] = int(self.spin_hdl_f0.value())
        h["frame_end"] = max(h["frame_start"], int(self.spin_hdl_f1.value()))
        h["weight"] = float(self.spin_hdl_w.value())
        h["ease_mode"] = self.cmb_hdl_ease.currentData()
        self._refresh_handle_list()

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

    def _on_step_mode_changed(self) -> None:
        mode = self.cmb_step_mode.currentData()
        self.spin_step_size.setVisible(mode == "size")
        self.spin_target_steps.setVisible(mode == "count")

    def _on_stop_worker(self) -> None:
        WORKER.stop()
        self._cached_meta = None
        self._refresh_worker_badge()
        self.lbl_status.setText("Worker stopped")

    # ------------------------------------------------------------------
    # Generation Pipeline
    # ------------------------------------------------------------------

    def _run_generate(self, increment_seed: bool = False) -> None:
        if increment_seed:
            self.spin_seed.setValue((int(self.spin_seed.value()) + 1) % 1000000)

        py_exe, worker_dir, model_payload, err = self._runtime_cfg()
        if err:
            QtWidgets.QMessageBox.warning(self, self.WINDOW_TITLE, err)
            return

        start_rig = self.ed_start_rig.text().strip()
        end_rig = self.ed_end_rig.text().strip()
        if not start_rig or not end_rig or not cmds.objExists(start_rig) or not cmds.objExists(end_rig):
            QtWidgets.QMessageBox.warning(
                self,
                self.WINDOW_TITLE,
                "Please assign valid Start Rig and End Rig joints in the Poses tab (or click 'Spawn Start + End Rigs').",
            )
            return

        try:
            meta = self._get_skeleton_meta()
            clip_start = max(1, int(self.spin_clip_start.value()))
            start_pose = maya_bridge.extract_rig_pose_bvh(start_rig, meta)
            end_pose = maya_bridge.extract_rig_pose_bvh(end_rig, meta)

            inbetween_payload = []
            for item in self._inbetweens:
                if not item["rig"] or not cmds.objExists(item["rig"]):
                    continue
                pose_data = maya_bridge.extract_rig_pose_bvh(item["rig"], meta)
                bw = float(item["body_weight"])
                inbetween_payload.append({
                    "pose": pose_data,
                    "auto_frame": bool(item["auto_frame"]),
                    "frame": int(item["frame"]) - clip_start + 1,
                    "root_weight": float(item["root_weight"]),
                    "bone_weights": {bn: bw for bn in pose_data["local_rots"]},
                })

            style_controls = {k: row.get_state() for k, row in self._axis_rows.items()}
            out_bvh = Path(tempfile.gettempdir()) / "ml_inbetweener" / "pred_maya.bvh"
            out_bvh.parent.mkdir(parents=True, exist_ok=True)
            device = str(self.cmb_device.currentData() or "auto")

            req = {
                **model_payload,
                "out_bvh": str(out_bvh),
                "write_bvh": bool(self.chk_save_bvh.isChecked()),
                "return_motion_data": True,
                "device": device,
                "style": "None",
                "style_controls": style_controls,
                "step_mode": str(self.cmb_step_mode.currentData() or "auto"),
                "step_size": float(self.spin_step_size.value()),
                "target_steps": int(self.spin_target_steps.value()),
                "frames": 0 if self.chk_auto_dur.isChecked() else max(16, int(self.spin_clip_end.value()) - clip_start + 1),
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
                "start_pose": start_pose,
                "end_pose": end_pose,
                "end_root_weight": float(self.spin_end_root_w.value()) if self.chk_end_weights.isChecked() else 1.0,
                "end_bone_weights": None,
                "inbetweens": inbetween_payload,
            }

            curve_node = self.ed_path_curve.text().strip()
            if curve_node and float(self.spin_path_strength.value()) > 0.0:
                curve_payload = maya_bridge.sample_maya_curve_bvh(curve_node)
                if curve_payload is not None:
                    curve_payload["strength"] = float(self.spin_path_strength.value())
                    if self._path_markers:
                        if self.chk_auto_dur.isChecked():
                            pts_xz = curve_payload.get("points_xz_m", [])
                            arc_m = sum(
                                ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
                                for a, b in zip(pts_xz[:-1], pts_xz[1:])
                            )
                            est_f = max(24, min(600, int(round((arc_m / 1.15) * 30.0 * float(self.spin_dur_scale.value())))))
                            c_end = clip_start + est_f - 1
                        else:
                            c_end = max(clip_start + 15, int(self.spin_clip_end.value()))
                        prog = maya_bridge.evaluate_path_markers_progress(self._path_markers, clip_start, c_end)
                        if prog is not None:
                            curve_payload["progress"] = prog
                    req["path_curve"] = curve_payload

            if self._handles:
                handles_payload = maya_bridge.sample_maya_handles_payload(self._handles, clip_start=clip_start)
                if handles_payload:
                    req["handles"] = handles_payload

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

            def _bake_on_main(resp, report):
                motion = resp.get("motion")
                if motion is None:
                    raise RuntimeError("Worker did not return motion payload.")
                report("Baking keyframes...", "Writing generated animation curves onto Maya skeleton.")
                gen_root = maya_bridge.find_or_create_generated_rig(meta, rig_name="Generated_Motion")
                maya_bridge.bake_motion_to_maya_rig(gen_root, motion, start_frame=clip_start)
                return resp

            resp = self._run_with_progress(
                init_stage,
                init_detail,
                _worker_task,
                on_main_thread=_bake_on_main,
                show_dialog=needs_load,
            )

            elapsed_s = float(resp.get("elapsed_ms", 0.0)) / 1000.0
            n_frames = int(resp["frames"])
            n_win = int(resp.get("num_windows", 1))
            self.lbl_status.setText(f"Baked {n_frames}f ({n_win}w) in {elapsed_s:.2f}s [{resp.get('device', '').upper()}]")
            self._refresh_worker_badge()
        except Exception as exc:
            self.lbl_status.setText("Error (see Script Editor)")
            self._refresh_worker_badge()
            QtWidgets.QMessageBox.critical(self, self.WINDOW_TITLE, f"Generation failed:\n{exc}")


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
