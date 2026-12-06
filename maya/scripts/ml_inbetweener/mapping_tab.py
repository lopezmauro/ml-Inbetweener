"""Target Rig Mapping tab & validation for ML Motion Inbetweener in Maya.

Mirrors the Mapping tab of ``blender/blender_inbetweener_ui.py``:
  - Target Rig root picker (supports Joint skeletons, NURBS Control Rigs, and HumanIK)
  - Auto-Map (checks ``mapping_templates/*.json`` first, or runs worker semantic/geometry + live micro-nudge probe)
  - Save / Load portable JSON mapping presets
  - Capture custom T-Pose reference & live calibration status banner
  - Collapsible Core / Arms (FK|IK) / Legs (FK|IK) bone slot groups with missing-required warnings & Sel pickers
  - Instant "Retarget Generated_Motion Now" action
"""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from ml_inbetweener.qt_compat import QtCore, QtWidgets, get_icon
from ml_inbetweener.worker_client import MODULE_ROOT, REPO_ROOT

MAPPING_GROUPS: Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...] = (
    ("Core", (
        ("Hips", "Hips / COG"),
        ("Chest", "Spine 1"),
        ("Chest2", "Spine 2"),
        ("Chest3", "Spine 3"),
        ("Chest4", "Chest (Top)"),
        ("Neck", "Neck"),
        ("Head", "Head"),
    )),
    ("Left Arm", (
        ("LeftCollar", "Collar"),
        ("LeftShoulder", "Upper Arm"),
        ("LeftElbow", "Forearm"),
        ("LeftWrist", "Hand / Wrist"),
    )),
    ("Right Arm", (
        ("RightCollar", "Collar"),
        ("RightShoulder", "Upper Arm"),
        ("RightElbow", "Forearm"),
        ("RightWrist", "Hand / Wrist"),
    )),
    ("Left Leg", (
        ("LeftHip", "Thigh"),
        ("LeftKnee", "Shin / Calf"),
        ("LeftAnkle", "Foot / Ankle"),
        ("LeftToe", "Toe / Ball"),
    )),
    ("Right Leg", (
        ("RightHip", "Thigh"),
        ("RightKnee", "Shin / Calf"),
        ("RightAnkle", "Foot / Ankle"),
        ("RightToe", "Toe / Ball"),
    )),
)

LIMB_UI_SPEC: Tuple[Tuple[str, str, str, str], ...] = (
    ("left_arm", "Left Arm", "Hand IK", "Elbow Pole"),
    ("right_arm", "Right Arm", "Hand IK", "Elbow Pole"),
    ("left_leg", "Left Leg", "Foot IK", "Knee Pole"),
    ("right_leg", "Right Leg", "Foot IK", "Knee Pole"),
)


def validate_target_rig_mapping(
    profile: dict,
    valid_bones: Optional[Sequence[str]] = None,
    has_target_rig: bool = True,
) -> dict:
    """Validates a Target Rig mapping profile into required ('errors') and optional ('optional') missing items."""
    out = {
        "core": {"errors": [], "optional": []},
        "arms": {"errors": [], "optional": []},
        "legs": {"errors": [], "optional": []},
        "errors": [],
        "optional": [],
    }
    if not has_target_rig:
        out["errors"].append("Target Rig")
        return out

    bset: Optional[Set[str]] = set(valid_bones) if valid_bones is not None else None
    split = bool(profile.get("split_deform_control", False))
    read_map = profile.get("read_map", {})
    write_map = profile.get("write_map", read_map)
    limb_modes = profile.get("limb_modes", {})
    ik_controls = profile.get("ik_controls", {})

    def _exists(name: str) -> bool:
        return bool(name) and (bset is None or name in bset)

    def _slot_valid(cname: str, need_write: bool) -> bool:
        rb = str(read_map.get(cname, ""))
        if not _exists(rb):
            return False
        if split and need_write:
            wb = str(write_map.get(cname, ""))
            if not _exists(wb):
                return False
        return True

    # Core: Hips, at least one Spine/Chest bone, and Head are required.
    if not _slot_valid("Hips", True):
        out["core"]["errors"].append("Hips / COG")
    spine_slots = (("Chest", "Spine 1"), ("Chest2", "Spine 2"), ("Chest3", "Spine 3"), ("Chest4", "Chest (Top)"))
    spine_ok = [c for c, _ in spine_slots if _slot_valid(c, True)]
    if not spine_ok:
        out["core"]["errors"].append("Spine / Chest")
    else:
        for cname, lbl in spine_slots:
            if cname not in spine_ok:
                out["core"]["optional"].append(lbl)
    if not _slot_valid("Neck", True):
        out["core"]["optional"].append("Neck")
    if not _slot_valid("Head", True):
        out["core"]["errors"].append("Head")

    # Arms & Legs
    limb_specs = (
        ("arms", "L ", "left_arm", "Hand IK", "Elbow Pole",
         (("LeftShoulder", "Upper Arm"), ("LeftElbow", "Forearm"), ("LeftWrist", "Wrist")),
         (("LeftCollar", "Collar"),)),
        ("arms", "R ", "right_arm", "Hand IK", "Elbow Pole",
         (("RightShoulder", "Upper Arm"), ("RightElbow", "Forearm"), ("RightWrist", "Wrist")),
         (("RightCollar", "Collar"),)),
        ("legs", "L ", "left_leg", "Foot IK", "Knee Pole",
         (("LeftHip", "Thigh"), ("LeftKnee", "Shin"), ("LeftAnkle", "Ankle")),
         (("LeftToe", "Toe"),)),
        ("legs", "R ", "right_leg", "Foot IK", "Knee Pole",
         (("RightHip", "Thigh"), ("RightKnee", "Shin"), ("RightAnkle", "Ankle")),
         (("RightToe", "Toe"),)),
    )
    for grp_key, pfx, limb_key, ik_lbl, pole_lbl, req_slots, opt_slots in limb_specs:
        is_ik = str(limb_modes.get(limb_key, "FK")).upper() == "IK"
        if is_ik:
            ctl = ik_controls.get(limb_key, {})
            if not _exists(str(ctl.get("target", ""))):
                out[grp_key]["errors"].append(f"{pfx}{ik_lbl}")
            if not _exists(str(ctl.get("pole", ""))):
                out[grp_key]["optional"].append(f"{pfx}{pole_lbl}")
        for cname, lbl in req_slots:
            if not _slot_valid(cname, need_write=not is_ik):
                out[grp_key]["errors"].append(f"{pfx}{lbl}")
        for cname, lbl in opt_slots:
            if not _slot_valid(cname, need_write=True):
                out[grp_key]["optional"].append(f"{pfx}{lbl}")

    for grp_key in ("core", "arms", "legs"):
        out["errors"].extend(out[grp_key]["errors"])
        out["optional"].extend(out[grp_key]["optional"])
    return out


class _CollapsibleSection(QtWidgets.QWidget):
    """Collapsible section with arrow toggle and right-aligned health badge."""

    def __init__(self, title: str, expanded: bool = False, parent=None):
        super().__init__(parent)
        self._title = title
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(2)

        hdr = QtWidgets.QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        self.btn_toggle = QtWidgets.QToolButton()
        self.btn_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.btn_toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.btn_toggle.setText(title)
        self.btn_toggle.setCheckable(True)
        self.btn_toggle.setChecked(expanded)
        self.btn_toggle.setAutoRaise(True)
        self.btn_toggle.setStyleSheet("font-weight: bold; text-align: left;")
        self.btn_toggle.toggled.connect(self._on_toggled)

        self.lbl_badge = QtWidgets.QLabel("")
        self.lbl_badge.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        hdr.addWidget(self.btn_toggle, 1)
        hdr.addWidget(self.lbl_badge)
        lay.addLayout(hdr)

        self.content = QtWidgets.QFrame()
        self.content.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.content_layout = QtWidgets.QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(6, 6, 6, 6)
        self.content_layout.setSpacing(3)
        self.content.setVisible(expanded)
        lay.addWidget(self.content)

    def _on_toggled(self, checked: bool) -> None:
        self.btn_toggle.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        self.content.setVisible(checked)

    def set_badge(self, grp_val: dict) -> None:
        if grp_val["errors"]:
            n = len(grp_val["errors"])
            self.lbl_badge.setText(f"Missing {n}")
            self.lbl_badge.setStyleSheet("color: #ff6b6b; font-weight: bold; font-size: 16px;")
        elif grp_val["optional"]:
            self.lbl_badge.setText("Partial")
            self.lbl_badge.setStyleSheet("color: #9aa0a6; font-size: 16px;")
        else:
            self.lbl_badge.setText("OK")
            self.lbl_badge.setStyleSheet("color: #66d17a; font-weight: bold; font-size: 16px;")


class _BoneField(QtWidgets.QWidget):
    """Editable filterable bone ComboBox + 'Sel' eyedropper button."""

    valueChanged = QtCore.Signal(str)

    def __init__(self, on_pick_selected: Callable[[], str], parent=None):
        super().__init__(parent)
        self._on_pick = on_pick_selected
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        self.combo = QtWidgets.QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.combo.setMinimumContentsLength(8)
        self.combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setToolTip("Type or pick a joint/control name from the Target Rig")
        completer = self.combo.completer()
        if completer is not None:
            completer.setFilterMode(QtCore.Qt.MatchContains)
            completer.setCaseSensitivity(QtCore.Qt.CaseInsensitive)
        self.combo.currentTextChanged.connect(self.valueChanged.emit)

        self.btn_pick = QtWidgets.QPushButton()
        self.btn_pick.setIcon(get_icon("search-24.png"))
        self.btn_pick.setIconSize(QtCore.QSize(16, 16))
        self.btn_pick.setFixedWidth(32)
        self.btn_pick.setToolTip("Assign currently selected Maya joint/control")
        self.btn_pick.clicked.connect(self._handle_pick)

        lay.addWidget(self.combo, 1)
        lay.addWidget(self.btn_pick)

    def _handle_pick(self) -> None:
        picked = self._on_pick()
        if picked:
            self.set_value(picked)

    def set_choices(self, bone_names: Sequence[str]) -> None:
        cur = self.value()
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("")
        self.combo.addItems(list(bone_names))
        self.combo.setCurrentText(cur)
        self.combo.blockSignals(False)

    def value(self) -> str:
        return self.combo.currentText().strip()

    def set_value(self, text: str) -> None:
        self.combo.blockSignals(True)
        self.combo.setCurrentText(text or "")
        self.combo.blockSignals(False)
        self.valueChanged.emit(self.value())


class MappingTabWidget(QtWidgets.QScrollArea):
    """Tab 4: Custom Maya Target Rig mapping & FK/IK retargeting controls."""

    mappingChanged = QtCore.Signal()
    retargetRequested = QtCore.Signal()

    def __init__(
        self,
        get_runtime_cfg: Callable[[], Tuple[str, str, Dict[str, str], Optional[str]]],
        get_skeleton_meta: Callable[[], dict],
        run_with_progress: Callable,
        parent=None,
    ):
        super().__init__(parent)
        self._get_runtime_cfg = get_runtime_cfg
        self._get_skeleton_meta = get_skeleton_meta
        self._run_with_progress = run_with_progress

        self.rig_desc: Optional[dict] = None
        self.calib_id: Optional[str] = None
        self._calib_dirty: bool = True
        self._template_name: str = "Custom"
        self._rig_prop_overrides: List[dict] = []
        self._custom_tpose: Optional[Tuple[dict, dict]] = None
        self._leg_scale: float = 1.0
        self._mapping_status: str = ""
        self._updating_ui: bool = False

        # Slot widgets keyed by canonical joint name: (label_widget, read_field, write_field)
        self._slot_widgets: Dict[str, Tuple[QtWidgets.QLabel, _BoneField, _BoneField]] = {}
        # Limb widgets keyed by limb key: (cmb_mode, ik_row_container, ik_label, ik_field, pole_label, pole_field)
        self._limb_widgets: Dict[str, Tuple[QtWidgets.QComboBox, QtWidgets.QWidget, QtWidgets.QLabel, _BoneField, QtWidgets.QLabel, _BoneField]] = {}

        self.setWidgetResizable(True)
        self._build_ui()

    def _build_ui(self) -> None:
        inner = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(inner)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # 1. Target Rig header box
        top_box = QtWidgets.QGroupBox("Target Rig Mapping")
        top_lay = QtWidgets.QVBoxLayout(top_box)
        top_lay.setSpacing(5)

        self.chk_use_mapping = QtWidgets.QCheckBox("Enable Target Rig Mapping")
        self.chk_use_mapping.setToolTip("Retarget generated motion onto your custom character rig (and enable Target Rig Pose mode)")
        self.chk_use_mapping.toggled.connect(self._on_mapping_option_changed)
        top_lay.addWidget(self.chk_use_mapping)

        rig_row = QtWidgets.QHBoxLayout()
        self.ed_target_rig = QtWidgets.QLineEdit()
        self.ed_target_rig.setPlaceholderText("Select character rig root / group / HIK -> Use Sel")
        self.ed_target_rig.setToolTip("Root group, skeleton joint, or HumanIK node of your custom character rig")
        self.ed_target_rig.editingFinished.connect(self._on_target_rig_changed)
        btn_pick_rig = QtWidgets.QPushButton("Use Sel")
        btn_pick_rig.setIcon(get_icon("search-24.png"))
        btn_pick_rig.setToolTip("Auto-resolve character rig root from any selected control or joint and run Auto-Map")
        btn_pick_rig.clicked.connect(self._on_pick_target_rig)
        btn_clr_rig = QtWidgets.QPushButton("Clear")
        btn_clr_rig.setIcon(get_icon("close-24.png"))
        btn_clr_rig.setToolTip("Clear Target Rig assignment and disable custom rig retargeting")
        btn_clr_rig.clicked.connect(self._on_clear_target_rig)
        rig_row.addWidget(QtWidgets.QLabel("Target Rig:"))
        rig_row.addWidget(self.ed_target_rig, 1)
        rig_row.addWidget(btn_pick_rig)
        rig_row.addWidget(btn_clr_rig)
        top_lay.addLayout(rig_row)

        # Quick action bar: Auto-Map | Save | Load
        act_row = QtWidgets.QHBoxLayout()
        self.btn_automap = QtWidgets.QPushButton("Auto-Map")
        self.btn_automap.setIcon(get_icon("wrench-24.png"))
        self.btn_automap.setProperty("role", "primary")
        self.btn_automap.setToolTip("Automatically match Target Rig joints/controls using built-in templates and neural bone matching")
        self.btn_automap.clicked.connect(self._on_auto_map)
        self.btn_save_map = QtWidgets.QPushButton("Save")
        self.btn_save_map.setIcon(get_icon("file-24.png"))
        self.btn_save_map.setToolTip("Save current rig bone/control mapping to a reusable JSON preset")
        self.btn_save_map.clicked.connect(self._on_save_preset)
        self.btn_load_map = QtWidgets.QPushButton("Load")
        self.btn_load_map.setIcon(get_icon("opened-folder-24.png"))
        self.btn_load_map.setToolTip("Load a saved rig mapping JSON preset")
        self.btn_load_map.clicked.connect(self._on_load_preset)
        act_row.addWidget(self.btn_automap, 2)
        act_row.addWidget(self.btn_save_map, 1)
        act_row.addWidget(self.btn_load_map, 1)
        top_lay.addLayout(act_row)

        self.lbl_health = QtWidgets.QLabel("Pick any character rig root, then click Auto-Map.")
        self.lbl_health.setWordWrap(True)
        self.lbl_health.setStyleSheet("color: #9aa0a6; font-size: 16px;")
        top_lay.addWidget(self.lbl_health)
        lay.addWidget(top_box)

        # 2. Retargeting options + T-Pose + Instant Re-Bake
        self.opt_box = QtWidgets.QGroupBox("Retargeting & Calibration")
        opt_lay = QtWidgets.QVBoxLayout(self.opt_box)
        opt_lay.setSpacing(4)

        self.chk_split_controls = QtWidgets.QCheckBox("Split Deform / Control Bones (Control Rig)")
        self.chk_split_controls.setToolTip("Read poses from deform skeleton joints while writing baked animation onto animator control curves")
        self.chk_split_controls.toggled.connect(self._on_split_toggled)
        opt_lay.addWidget(self.chk_split_controls)

        chk_row = QtWidgets.QHBoxLayout()
        self.chk_apply_foot_ik = QtWidgets.QCheckBox("Foot-Lock IK")
        self.chk_apply_foot_ik.setChecked(True)
        self.chk_apply_foot_ik.setToolTip("Pin stance feet to the floor during retargeting to eliminate foot sliding")
        self.chk_scale_root_xz = QtWidgets.QCheckBox("Scale Travel")
        self.chk_scale_root_xz.setChecked(True)
        self.chk_scale_root_xz.setToolTip("Scale horizontal root displacement by target-to-canonical leg height ratio")
        chk_row.addWidget(self.chk_apply_foot_ik)
        chk_row.addWidget(self.chk_scale_root_xz)
        chk_row.addStretch(1)
        opt_lay.addLayout(chk_row)

        tp_row = QtWidgets.QHBoxLayout()
        self.chk_auto_tpose = QtWidgets.QCheckBox("Auto A-Pose")
        self.chk_auto_tpose.setChecked(True)
        self.chk_auto_tpose.setToolTip("Automatically compensate arm rest drop angle when your rig's bind pose is an A-Pose instead of a T-Pose")
        self.chk_auto_tpose.toggled.connect(self._on_calibration_option_changed)
        self.btn_capture_tpose = QtWidgets.QPushButton("Capture T-Pose")
        self.btn_capture_tpose.setIcon(get_icon("bookmark-24.png"))
        self.btn_capture_tpose.setToolTip("Capture current rig pose as T-Pose calibration reference")
        self.btn_capture_tpose.clicked.connect(self._on_capture_tpose)
        self.btn_reset_tpose = QtWidgets.QPushButton("Reset")
        self.btn_reset_tpose.setIcon(get_icon("restart-24.png"))
        self.btn_reset_tpose.setToolTip("Reset T-Pose calibration back to default pose")
        self.btn_reset_tpose.setVisible(False)
        self.btn_reset_tpose.clicked.connect(self._on_reset_tpose)
        tp_row.addWidget(self.chk_auto_tpose)
        tp_row.addWidget(self.btn_capture_tpose, 1)
        tp_row.addWidget(self.btn_reset_tpose)
        opt_lay.addLayout(tp_row)

        self.btn_retarget_now = QtWidgets.QPushButton("Retarget Generated_Motion Now")
        self.btn_retarget_now.setIcon(get_icon("connect-24.png"))
        self.btn_retarget_now.setProperty("role", "accent")
        self.btn_retarget_now.setMinimumHeight(38)
        self.btn_retarget_now.setEnabled(False)
        self.btn_retarget_now.setToolTip("Retarget existing Generated_Motion clip onto Target Rig without re-running inference")
        self.btn_retarget_now.clicked.connect(self.retargetRequested.emit)
        opt_lay.addWidget(self.btn_retarget_now)
        lay.addWidget(self.opt_box)

        # 3. Column header (shown when Split Deform/Control is checked)
        self.col_hdr = QtWidgets.QWidget()
        hdr_lay = QtWidgets.QHBoxLayout(self.col_hdr)
        hdr_lay.setContentsMargins(6, 0, 6, 0)
        lbl_s = QtWidgets.QLabel("Slot")
        lbl_s.setFixedWidth(134)
        lbl_s.setStyleSheet("color: #9aa0a6; font-size: 16px;")
        lbl_r = QtWidgets.QLabel("Read (Deform)")
        lbl_r.setStyleSheet("color: #9aa0a6; font-size: 16px;")
        lbl_w = QtWidgets.QLabel("Write (Control)")
        lbl_w.setStyleSheet("color: #9aa0a6; font-size: 16px;")
        hdr_lay.addWidget(lbl_s)
        hdr_lay.addWidget(lbl_r, 1)
        hdr_lay.addWidget(lbl_w, 1)
        self.col_hdr.setVisible(False)
        lay.addWidget(self.col_hdr)

        # 4. Collapsible Bone Groups: Core, Arms, Legs
        self.sec_core = _CollapsibleSection("Core (Hips, Spine, Head)", expanded=False)
        for cname, lbl in MAPPING_GROUPS[0][1]:
            self.sec_core.content_layout.addWidget(self._make_slot_row(cname, lbl))
        lay.addWidget(self.sec_core)

        self.sec_arms = _CollapsibleSection("Arms (FK / IK)", expanded=False)
        for grp_idx, spec_idx in ((1, 0), (2, 1)):
            self.sec_arms.content_layout.addWidget(self._make_limb_box(grp_idx, spec_idx))
        lay.addWidget(self.sec_arms)

        self.sec_legs = _CollapsibleSection("Legs (FK / IK)", expanded=False)
        for grp_idx, spec_idx in ((3, 2), (4, 3)):
            self.sec_legs.content_layout.addWidget(self._make_limb_box(grp_idx, spec_idx))
        lay.addWidget(self.sec_legs)

        lay.addStretch(1)
        self.setWidget(inner)
        self._refresh_validation_ui()

    def _make_slot_row(self, canonical_name: str, label: str) -> QtWidgets.QWidget:
        row_w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(row_w)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(4)

        lbl = QtWidgets.QLabel(label)
        lbl.setFixedWidth(130)
        read_f = _BoneField(self._pick_selected_rig_node)
        write_f = _BoneField(self._pick_selected_rig_node)
        write_f.setVisible(False)

        read_f.valueChanged.connect(lambda _v, c=canonical_name: self._on_slot_edited(c, is_read=True))
        write_f.valueChanged.connect(lambda _v, c=canonical_name: self._on_slot_edited(c, is_read=False))

        lay.addWidget(lbl)
        lay.addWidget(read_f, 1)
        lay.addWidget(write_f, 1)
        self._slot_widgets[canonical_name] = (lbl, read_f, write_f)
        return row_w

    def _make_limb_box(self, grp_idx: int, spec_idx: int) -> QtWidgets.QGroupBox:
        limb_key, limb_lbl, ik_lbl, pole_lbl = LIMB_UI_SPEC[spec_idx]
        box = QtWidgets.QGroupBox(limb_lbl)
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(3)

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("Drive Mode:"))
        cmb_mode = QtWidgets.QComboBox()
        cmb_mode.addItem("FK", "FK")
        cmb_mode.addItem("IK", "IK")
        cmb_mode.setToolTip(f"Choose whether {limb_lbl} is driven via FK joint/control rotations or IK target + pole vector")
        cmb_mode.currentIndexChanged.connect(lambda _i, k=limb_key: self._on_limb_mode_changed(k))
        mode_row.addWidget(cmb_mode)
        mode_row.addStretch(1)
        lay.addLayout(mode_row)

        ik_box = QtWidgets.QWidget()
        ik_lay = QtWidgets.QVBoxLayout(ik_box)
        ik_lay.setContentsMargins(0, 2, 0, 4)
        ik_lay.setSpacing(3)

        r_ik = QtWidgets.QHBoxLayout()
        r_ik.setContentsMargins(0, 0, 0, 0)
        lbl_ik = QtWidgets.QLabel(ik_lbl)
        lbl_ik.setFixedWidth(130)
        f_ik = _BoneField(self._pick_selected_rig_node)
        f_ik.valueChanged.connect(self._on_any_slot_changed)
        r_ik.addWidget(lbl_ik)
        r_ik.addWidget(f_ik, 1)
        ik_lay.addLayout(r_ik)

        r_pole = QtWidgets.QHBoxLayout()
        r_pole.setContentsMargins(0, 0, 0, 0)
        lbl_pole = QtWidgets.QLabel(pole_lbl)
        lbl_pole.setFixedWidth(130)
        f_pole = _BoneField(self._pick_selected_rig_node)
        f_pole.valueChanged.connect(self._on_any_slot_changed)
        r_pole.addWidget(lbl_pole)
        r_pole.addWidget(f_pole, 1)
        ik_lay.addLayout(r_pole)

        ik_box.setVisible(False)
        lay.addWidget(ik_box)

        for cname, lbl in MAPPING_GROUPS[grp_idx][1]:
            lay.addWidget(self._make_slot_row(cname, lbl))

        self._limb_widgets[limb_key] = (cmb_mode, ik_box, lbl_ik, f_ik, lbl_pole, f_pole)
        return box

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_mapping_enabled(self) -> bool:
        return bool(self.chk_use_mapping.isChecked())

    def target_rig_name(self) -> str:
        return self.ed_target_rig.text().strip()

    def has_mapped_target(self) -> bool:
        from maya import cmds
        rig = self.target_rig_name()
        return bool(self.chk_use_mapping.isChecked() and rig and cmds.objExists(rig))

    def leg_scale(self) -> float:
        return max(float(self._leg_scale), 0.15)

    def set_has_generated_motion(self, has_gen: bool) -> None:
        self.btn_retarget_now.setEnabled(bool(has_gen and self.target_rig_name()))

    def build_profile(self) -> dict:
        split = bool(self.chk_split_controls.isChecked())
        read_map: Dict[str, str] = {}
        write_map: Dict[str, str] = {}
        for cname, (_, read_f, write_f) in self._slot_widgets.items():
            rb = read_f.value()
            if rb:
                read_map[cname] = rb
            wb = write_f.value() if split else rb
            if wb:
                write_map[cname] = wb
        limb_modes: Dict[str, str] = {}
        ik_controls: Dict[str, Dict[str, str]] = {}
        for limb_key, (cmb_mode, _, _, f_ik, _, f_pole) in self._limb_widgets.items():
            limb_modes[limb_key] = str(cmb_mode.currentData() or "FK").upper()
            ik_controls[limb_key] = {"target": f_ik.value(), "pole": f_pole.value()}
        return {
            "template": self._template_name or "Custom",
            "split_deform_control": split,
            "read_map": read_map,
            "write_map": write_map,
            "limb_modes": limb_modes,
            "ik_controls": ik_controls,
            "rig_prop_overrides": list(self._rig_prop_overrides),
        }

    def apply_profile(self, profile: dict) -> None:
        self._updating_ui = True
        try:
            self._template_name = str(profile.get("template", "Custom"))
            split = bool(profile.get("split_deform_control", False))
            self.chk_split_controls.setChecked(split)
            read_map = profile.get("read_map", {})
            write_map = profile.get("write_map", read_map)
            for cname, (_, read_f, write_f) in self._slot_widgets.items():
                rb = str(read_map.get(cname, ""))
                wb = str(write_map.get(cname, rb))
                read_f.set_value(rb)
                write_f.set_value(wb)
                write_f.setVisible(split)
            self.col_hdr.setVisible(split)

            limb_modes = profile.get("limb_modes", {})
            ik_controls = profile.get("ik_controls", {})
            for limb_key, (cmb_mode, ik_box, _, f_ik, _, f_pole) in self._limb_widgets.items():
                mode = "IK" if str(limb_modes.get(limb_key, "FK")).upper() == "IK" else "FK"
                cmb_mode.setCurrentIndex(max(0, cmb_mode.findData(mode)))
                ik_box.setVisible(mode == "IK")
                ctl = ik_controls.get(limb_key, {})
                f_ik.set_value(str(ctl.get("target", "")))
                f_pole.set_value(str(ctl.get("pole", "")))

            self._rig_prop_overrides = list(profile.get("rig_prop_overrides", []))
            self._calib_dirty = True
        finally:
            self._updating_ui = False
        self._refresh_validation_ui()
        self.mappingChanged.emit()

    def validate(self) -> dict:
        from maya import cmds
        rig = self.target_rig_name()
        has_rig = bool(rig and cmds.objExists(rig))
        valid_bones = list(self.rig_desc.get("bone_names", ())) if self.rig_desc else None
        return validate_target_rig_mapping(self.build_profile(), valid_bones=valid_bones, has_target_rig=has_rig)

    def ensure_rig_descriptor(self) -> dict:
        from ml_inbetweener import maya_bridge
        rig = self.target_rig_name()
        if not rig:
            raise RuntimeError("Select a Target Rig in the Mapping tab first.")
        if self.rig_desc is None or self.rig_desc.get("_root_node") != rig:
            desc = maya_bridge.build_maya_rig_descriptor(root_node=rig)
            desc["_root_node"] = rig
            self.rig_desc = desc
            self._populate_bone_choices(desc.get("bone_names", ()))
        return self.rig_desc

    def ensure_calibrated(self, meta: Optional[dict] = None) -> Tuple[str, dict, dict]:
        """Calibrates the Target Rig on the warm worker if needed and returns ``(calib_id, profile, rig_desc)``."""
        from ml_inbetweener import maya_bridge
        from ml_inbetweener.worker_client import WORKER

        rig_desc = self.ensure_rig_descriptor()
        profile = self.build_profile()
        if not self._calib_dirty and self.calib_id and WORKER.is_alive():
            return self.calib_id, profile, rig_desc

        py_exe, worker_dir, _, err = self._get_runtime_cfg()
        if err:
            raise RuntimeError(err)

        custom_pos = self._custom_tpose[0] if self._custom_tpose else None
        custom_rot = self._custom_tpose[1] if self._custom_tpose else None
        resp = maya_bridge.calibrate_maya_rig_via_worker(
            worker=WORKER,
            python_exe=py_exe,
            worker_dir=worker_dir,
            profile=profile,
            rig_desc=rig_desc,
            meta=meta,
            auto_tpose=bool(self.chk_auto_tpose.isChecked()),
            custom_rest_pos=custom_pos,
            custom_rest_rot=custom_rot,
        )
        self.calib_id = str(resp["calib_id"])
        self._calib_dirty = False
        self._update_calibration_badge(resp)
        return self.calib_id, profile, rig_desc

    # ------------------------------------------------------------------
    # Internal Handlers
    # ------------------------------------------------------------------

    def _template_dirs(self) -> List[str]:
        dirs: List[str] = []
        for cand in (MODULE_ROOT / "mapping_templates", REPO_ROOT / "mapping_templates"):
            if cand.is_dir() and str(cand) not in dirs:
                dirs.append(str(cand))
        return dirs

    def _pick_selected_rig_node(self) -> str:
        from maya import cmds
        sel = cmds.ls(selection=True, long=True) or []
        if not sel:
            QtWidgets.QMessageBox.information(self, "ML Motion Inbetweener", "Select a joint or control on your Target Rig first.")
            return ""
        long_path = sel[0]
        if self.rig_desc and self.rig_desc.get("node_paths"):
            for uname, lp in self.rig_desc["node_paths"].items():
                if lp == long_path:
                    return uname
        return long_path.rsplit("|", 1)[-1]

    def _populate_bone_choices(self, bone_names: Sequence[str]) -> None:
        sorted_names = sorted(bone_names)
        for _, read_f, write_f in self._slot_widgets.values():
            read_f.set_choices(sorted_names)
            write_f.set_choices(sorted_names)
        for _, _, _, f_ik, _, f_pole in self._limb_widgets.values():
            f_ik.set_choices(sorted_names)
            f_pole.set_choices(sorted_names)

    def _on_pick_target_rig(self) -> None:
        from maya import cmds
        from ml_inbetweener import maya_bridge

        sel = cmds.ls(selection=True, long=True) or []
        if not sel:
            QtWidgets.QMessageBox.information(
                self, "ML Motion Inbetweener", "Select any control, joint, root group, or HIK node of your character rig."
            )
            return
        root_node = maya_bridge.resolve_rig_root_node(sel[0])
        self.ed_target_rig.setText(root_node)
        self._on_target_rig_changed()
        if self.rig_desc and self.rig_desc.get("bone_names"):
            self._on_auto_map()

    def _on_clear_target_rig(self) -> None:
        self.ed_target_rig.clear()
        self.rig_desc = None
        self.calib_id = None
        self._calib_dirty = True
        self._custom_tpose = None
        self._mapping_status = ""
        self.btn_reset_tpose.setVisible(False)
        self._refresh_validation_ui()
        self.mappingChanged.emit()

    def _on_target_rig_changed(self) -> None:
        from maya import cmds
        rig = self.target_rig_name()
        self.rig_desc = None
        self.calib_id = None
        self._calib_dirty = True
        self._custom_tpose = None
        self.btn_reset_tpose.setVisible(False)
        if rig and cmds.objExists(rig):
            try:
                self.ensure_rig_descriptor()
            except Exception:
                pass
        self._refresh_validation_ui()
        self.mappingChanged.emit()

    def _on_mapping_option_changed(self) -> None:
        self._refresh_validation_ui()
        self.mappingChanged.emit()

    def _on_split_toggled(self, checked: bool) -> None:
        self.col_hdr.setVisible(checked)
        for _, _, write_f in self._slot_widgets.values():
            write_f.setVisible(checked)
        if not self._updating_ui:
            self._calib_dirty = True
            self._refresh_validation_ui()
            self.mappingChanged.emit()

    def _on_limb_mode_changed(self, limb_key: str) -> None:
        cmb_mode, ik_box, *_ = self._limb_widgets[limb_key]
        ik_box.setVisible(str(cmb_mode.currentData() or "FK") == "IK")
        if not self._updating_ui:
            self._calib_dirty = True
            self._refresh_validation_ui()
            self.mappingChanged.emit()

    def _on_slot_edited(self, canonical_name: str, is_read: bool) -> None:
        if self._updating_ui:
            return
        if is_read and not self.chk_split_controls.isChecked():
            _, read_f, write_f = self._slot_widgets[canonical_name]
            write_f.set_value(read_f.value())
        self._on_any_slot_changed()

    def _on_any_slot_changed(self, *_args) -> None:
        if self._updating_ui:
            return
        self._calib_dirty = True
        self._refresh_validation_ui()
        self.mappingChanged.emit()

    def _on_calibration_option_changed(self) -> None:
        self._calib_dirty = True
        if self.rig_desc and self.target_rig_name():
            try:
                meta = self._get_skeleton_meta()
                self.ensure_calibrated(meta)
            except Exception:
                pass

    def _on_auto_map(self) -> None:
        from maya import cmds
        from ml_inbetweener import maya_bridge
        from ml_inbetweener.worker_client import WORKER

        rig = self.target_rig_name()
        if not rig or not cmds.objExists(rig):
            QtWidgets.QMessageBox.warning(self, "ML Motion Inbetweener", "Select a valid Target Rig first.")
            return
        py_exe, worker_dir, _, err = self._get_runtime_cfg()
        if err:
            QtWidgets.QMessageBox.warning(self, "ML Motion Inbetweener", err)
            return

        try:
            meta = self._get_skeleton_meta()
            rig_desc = maya_bridge.build_maya_rig_descriptor(root_node=rig)
            rig_desc["_root_node"] = rig
            self.rig_desc = rig_desc
            self._populate_bone_choices(rig_desc.get("bone_names", ()))
            clean_desc = {k: v for k, v in rig_desc.items() if k not in ("node_paths", "_root_node")}

            # 1. Check saved templates first (mirrors Blender's Auto-Map dialog).
            tdirs = self._template_dirs()
            chosen_profile: Optional[dict] = None
            if tdirs:
                def _check_templates(report):
                    report("Checking mapping templates...", "Scanning saved presets for matching rig bones.")
                    return WORKER.request(py_exe, worker_dir, {
                        "cmd": "find_templates",
                        "bone_names": rig_desc.get("bone_names", []),
                        "template_dirs": tdirs,
                        "ik_props": rig_desc.get("ik_props", {}),
                    })
                tresp = self._run_with_progress(
                    "Checking mapping templates...",
                    "",
                    _check_templates,
                    show_dialog=WORKER.needs_start(py_exe, worker_dir),
                )
                matches = tresp.get("matches", [])
                if matches:
                    m0 = matches[0]
                    msg = QtWidgets.QMessageBox(self)
                    msg.setWindowTitle("Auto-Map Target Rig")
                    msg.setText(f"Saved template found: '{m0['name']}' ({m0.get('match_pct', 100)}% bone match)")
                    msg.setInformativeText("Choose how to map this Target Rig:")
                    btn_auto = msg.addButton("Detect Automatically", QtWidgets.QMessageBox.AcceptRole)
                    btn_tpl = msg.addButton("Use Saved Template", QtWidgets.QMessageBox.ActionRole)
                    msg.addButton(QtWidgets.QMessageBox.Cancel)
                    msg.exec_() if hasattr(msg, "exec_") else msg.exec()
                    clicked = msg.clickedButton()
                    if clicked == btn_tpl:
                        chosen_profile = m0["profile"]
                    elif clicked != btn_auto:
                        return

            if chosen_profile is None:
                def _run_automap(report):
                    report("Auto-mapping Target Rig...", "Running semantic embedding + 3D geometry solver.")
                    return WORKER.request(py_exe, worker_dir, {"cmd": "auto_map_rig", "rig_descriptor": clean_desc})

                resp = self._run_with_progress(
                    "Auto-mapping Target Rig...",
                    "Detecting skeleton & control hierarchy...",
                    _run_automap,
                    show_dialog=WORKER.needs_start(py_exe, worker_dir),
                )
                chosen_profile = resp["profile"]
                if chosen_profile.get("split_deform_control"):
                    chosen_profile = maya_bridge.probe_maya_control_rig_sensitivity(chosen_profile, rig_desc)

            self.apply_profile(chosen_profile)
            self.chk_use_mapping.setChecked(True)
            self._calib_dirty = True
            self.ensure_calibrated(meta)
            self.mappingChanged.emit()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "ML Motion Inbetweener", f"Auto-Map failed:\n{exc}")

    def _on_capture_tpose(self) -> None:
        from ml_inbetweener import maya_bridge
        try:
            rig_desc = self.ensure_rig_descriptor()
            profile = self.build_profile()
            needed: Set[str] = set(profile.get("read_map", {}).values()) | set(profile.get("write_map", {}).values())
            for ctl in profile.get("ik_controls", {}).values():
                if ctl.get("target"):
                    needed.add(ctl["target"])
                if ctl.get("pole"):
                    needed.add(ctl["pole"])
            if not needed:
                QtWidgets.QMessageBox.warning(self, "ML Motion Inbetweener", "Auto-Map or assign bones before capturing T-Pose.")
                return
            pos, rot = maya_bridge.collect_maya_rig_transforms_bvh(rig_desc.get("node_paths", {}), sorted(needed))
            self._custom_tpose = (pos, rot)
            self.btn_reset_tpose.setVisible(True)
            self._calib_dirty = True
            meta = self._get_skeleton_meta()
            self.ensure_calibrated(meta)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "ML Motion Inbetweener", f"Capture T-Pose failed:\n{exc}")

    def _on_reset_tpose(self) -> None:
        self._custom_tpose = None
        self.btn_reset_tpose.setVisible(False)
        self._calib_dirty = True
        try:
            meta = self._get_skeleton_meta()
            self.ensure_calibrated(meta)
        except Exception:
            self._refresh_validation_ui()

    def _on_save_preset(self) -> None:
        tdirs = self._template_dirs()
        start_dir = tdirs[0] if tdirs else str(REPO_ROOT)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Rig Mapping Preset", str(Path(start_dir) / "custom_rig.json"), "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            profile = self.build_profile()
            Path(path).write_text(json.dumps(profile, indent=2), encoding="utf-8")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "ML Motion Inbetweener", f"Failed to save preset:\n{exc}")

    def _on_load_preset(self) -> None:
        tdirs = self._template_dirs()
        start_dir = tdirs[0] if tdirs else str(REPO_ROOT)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Rig Mapping Preset", start_dir, "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            profile = json.loads(Path(path).read_text(encoding="utf-8"))
            self.apply_profile(profile)
            if self.target_rig_name():
                meta = self._get_skeleton_meta()
                self.ensure_calibrated(meta)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "ML Motion Inbetweener", f"Failed to load preset:\n{exc}")

    def _update_calibration_badge(self, resp: dict) -> None:
        tpl = str(resp.get("template", self._template_name or "Custom"))
        mc = int(resp.get("mapped_count", 0))
        ls = float(resp.get("leg_scale", 1.0))
        self._leg_scale = max(ls, 0.15)
        arm_drop = float(resp.get("arm_drop_deg", 0.0))
        yaw = float(resp.get("facing_yaw_deg", 0.0))
        pose_tag = "Custom T-Pose" if self._custom_tpose is not None else (
            f"A-Pose {arm_drop:.0f}°" if abs(arm_drop) > 5.0 else "T-Pose"
        )
        yaw_tag = f" · Yaw {yaw:.0f}°" if abs(yaw) > 5.0 else ""
        self._mapping_status = f"{tpl} · {mc}/23 · {ls:.2f}x · {pose_tag}{yaw_tag}"
        self._refresh_validation_ui()

    def _refresh_validation_ui(self) -> None:
        rig = self.target_rig_name()
        if not rig:
            self.lbl_health.setText("Pick any character rig root, then click Auto-Map.")
            self.lbl_health.setStyleSheet("color: #9aa0a6; font-size: 16px;")
            return

        mval = self.validate()
        self.sec_core.set_badge(mval["core"])
        self.sec_arms.set_badge(mval["arms"])
        self.sec_legs.set_badge(mval["legs"])

        valid_bones = set(self.rig_desc.get("bone_names", ())) if self.rig_desc else None
        split = bool(self.chk_split_controls.isChecked())
        no_spine = "Spine / Chest" in mval["core"]["errors"]
        core_req = {"Hips", "Head"} | ({"Chest", "Chest2", "Chest3", "Chest4"} if no_spine else set())
        arm_req = {"LeftShoulder", "LeftElbow", "LeftWrist", "RightShoulder", "RightElbow", "RightWrist"}
        leg_req = {"LeftHip", "LeftKnee", "LeftAnkle", "RightHip", "RightKnee", "RightAnkle"}

        limb_ik_map = {
            k: str(self._limb_widgets[k][0].currentData() or "FK") == "IK"
            for k in self._limb_widgets
        }

        def _is_missing(cname: str, need_write: bool) -> bool:
            _, rf, wf = self._slot_widgets[cname]
            rb = rf.value()
            r_ok = bool(rb) and (valid_bones is None or rb in valid_bones)
            wb = wf.value()
            w_ok = (not split) or (not need_write) or (bool(wb) and (valid_bones is None or wb in valid_bones))
            return not (r_ok and w_ok)

        for cname, (lbl, _, _) in self._slot_widgets.items():
            is_req = cname in core_req or cname in arm_req or cname in leg_req
            need_w = True
            if cname.startswith("Left") and cname in arm_req:
                need_w = not limb_ik_map["left_arm"]
            elif cname.startswith("Right") and cname in arm_req:
                need_w = not limb_ik_map["right_arm"]
            elif cname.startswith("Left") and cname in leg_req:
                need_w = not limb_ik_map["left_leg"]
            elif cname.startswith("Right") and cname in leg_req:
                need_w = not limb_ik_map["right_leg"]

            missing = _is_missing(cname, need_w)
            if missing and is_req:
                lbl.setStyleSheet("color: #ff6b6b; font-weight: bold;")
            elif missing:
                lbl.setStyleSheet("color: #888e96;")
            else:
                lbl.setStyleSheet("")

        for limb_key, (_, _, lbl_ik, f_ik, lbl_pole, f_pole) in self._limb_widgets.items():
            ik_v = f_ik.value()
            ik_missing = not (bool(ik_v) and (valid_bones is None or ik_v in valid_bones))
            lbl_ik.setStyleSheet("color: #ff6b6b; font-weight: bold;" if (limb_ik_map[limb_key] and ik_missing) else "")
            pole_v = f_pole.value()
            pole_missing = not (bool(pole_v) and (valid_bones is None or pole_v in valid_bones))
            lbl_pole.setStyleSheet("color: #888e96;" if (limb_ik_map[limb_key] and pole_missing) else "")

        if mval["errors"]:
            shown = ", ".join(mval["errors"][:3])
            extra = f" (+{len(mval['errors']) - 3})" if len(mval["errors"]) > 3 else ""
            self.lbl_health.setText(f"Missing required: {shown}{extra}")
            self.lbl_health.setStyleSheet("color: #ff6b6b; font-weight: bold; font-size: 16px;")
        elif self._mapping_status:
            self.lbl_health.setText(self._mapping_status)
            self.lbl_health.setStyleSheet("color: #66d17a; font-weight: bold; font-size: 16px;")
        else:
            self.lbl_health.setText("Mapping valid — ready to calibrate.")
            self.lbl_health.setStyleSheet("color: #66d17a; font-size: 16px;")
