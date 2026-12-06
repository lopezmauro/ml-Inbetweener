"""Maya Studio Dark + Electric Blue (#228be6) QSS stylesheet for ML Motion Inbetweener.

Scoped strictly to MLInbetweener dialogs so it never leaks into Maya's native interface,
and compatible with both PySide2 (Maya 2022-2024) and PySide6 (Maya 2025-2026).
"""

from pathlib import Path

from ml_inbetweener.qt_compat import resolve_icon_path

_QSS_TEMPLATE = """
QDialog, QWidget {
    background-color: #2b2d30;
    color: #e4e7ec;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 18px;
}

QScrollArea, QScrollArea > QWidget > QWidget {
    background-color: #2b2d30;
    border: none;
}

/* ---- Cards / GroupBoxes ---- */
QGroupBox {
    background-color: #33363b;
    border: 1px solid #42464f;
    border-radius: 6px;
    margin-top: 14px;
    padding: 16px 10px 10px 10px;
    font-weight: bold;
    color: #cfd5de;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    top: 2px;
    padding: 0 6px;
    background-color: #33363b;
    color: #9cb4cf;
    font-size: 16px;
    font-weight: bold;
}
QGroupBox#FooterBox {
    background-color: #26282c;
    border: 1px solid #3c414b;
    border-top: 2px solid #228be6;
    border-radius: 6px;
    margin-top: 2px;
    padding: 8px;
}
QGroupBox#HeroCard {
    background-color: #2e3238;
    border: 1px solid #228be6;
    border-radius: 8px;
    margin-top: 0px;
    padding: 12px;
}

QFrame {
    background-color: transparent;
}
QFrame[frameShape="6"] {
    background-color: #2f3237;
    border: 1px solid #40444d;
    border-radius: 5px;
}

QLabel {
    background-color: transparent;
    color: #e4e7ec;
}

/* ---- Tabs ---- */
QTabWidget::pane {
    border: 1px solid #3f434c;
    border-top: 1px solid #3f434c;
    border-radius: 5px;
    background-color: #2b2d30;
    top: -1px;
}
QTabBar::tab {
    background-color: #26282b;
    color: #9da4af;
    border: 1px solid transparent;
    border-bottom: 2px solid transparent;
    padding: 7px 11px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-weight: 500;
}
QTabBar::tab:hover {
    background-color: #32353b;
    color: #e4e7ec;
}
QTabBar::tab:selected {
    background-color: #33363b;
    color: #ffffff;
    font-weight: bold;
    border: 1px solid #3f434c;
    border-bottom: 2px solid #228be6;
}

/* ---- Buttons ---- */
QPushButton {
    background-color: #3c4047;
    color: #e6e9ef;
    border: 1px solid #4c515b;
    border-radius: 4px;
    padding: 5px 11px;
    min-height: 28px;
}
QPushButton:hover {
    background-color: #464b54;
    border-color: #228be6;
    color: #ffffff;
}
QPushButton:pressed {
    background-color: #2d3036;
    border-color: #1c7ed6;
}
QPushButton:checked {
    background-color: #1c344d;
    border-color: #228be6;
    color: #ffffff;
}
QPushButton:disabled {
    background-color: #2f3136;
    color: #6b7079;
    border-color: #3a3d44;
}

/* Hero Primary CTA (dark midnight fill so #228be6 icons stay razor-sharp and high-contrast) */
QPushButton[role="primary"] {
    background-color: #1c344d;
    color: #ffffff;
    border: 1.5px solid #228be6;
    border-radius: 5px;
    font-weight: bold;
    padding: 5px 12px;
}
QPushButton[role="primary"]:hover {
    background-color: #234263;
    border-color: #4dabf7;
}
QPushButton[role="primary"]:pressed {
    background-color: #15283c;
    border-color: #1c7ed6;
}
QPushButton[role="primary"]:disabled {
    background-color: #29333d;
    color: #6f7c8a;
    border-color: #394654;
}

/* Secondary Accent CTA */
QPushButton[role="accent"] {
    background-color: #2d3844;
    color: #dbeafe;
    border: 1px solid #3b6ea5;
    border-radius: 4px;
    font-weight: bold;
}
QPushButton[role="accent"]:hover {
    background-color: #344454;
    border-color: #228be6;
    color: #ffffff;
}

/* Subtle Danger CTA */
QPushButton[role="danger"] {
    background-color: #3b2d30;
    color: #f3c6cc;
    border: 1px solid #6b4147;
}
QPushButton[role="danger"]:hover {
    background-color: #4d3539;
    border-color: #e05a68;
    color: #ffffff;
}

QToolButton {
    background-color: transparent;
    color: #dbe1ea;
    border: none;
    padding: 3px 4px;
    border-radius: 3px;
}
QToolButton:hover {
    background-color: #3a3e45;
}

/* ---- Inputs & Combos ---- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #232528;
    color: #edf0f5;
    border: 1px solid #444953;
    border-radius: 4px;
    padding: 4px 7px;
    min-height: 26px;
    selection-background-color: #228be6;
    selection-color: #ffffff;
}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {
    border-color: #5a616e;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #228be6;
    background-color: #1f2226;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    background-color: #282a2e;
    color: #6d727c;
    border-color: #373a42;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #25272b;
    color: #e4e7ec;
    border: 1px solid #228be6;
    selection-background-color: #1c3d5e;
    selection-color: #ffffff;
    outline: 0;
}

/* ---- Lists ---- */
QListWidget {
    background-color: #232528;
    color: #e4e7ec;
    border: 1px solid #42464f;
    border-radius: 4px;
    padding: 2px;
    outline: 0;
}
QListWidget::item {
    padding: 4px 6px;
    border-radius: 3px;
}
QListWidget::item:hover {
    background-color: #2e3239;
}
QListWidget::item:selected {
    background-color: #1d3a57;
    color: #ffffff;
    border-left: 2px solid #228be6;
}

/* ---- Sliders ---- */
QSlider::groove:horizontal {
    height: 4px;
    background-color: #1f2125;
    border: 1px solid #3c4048;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background-color: #228be6;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background-color: #e8ecf2;
    border: 2px solid #228be6;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background-color: #ffffff;
    border-color: #4dabf7;
}

/* ---- Checkboxes & Radio Buttons ---- */
QCheckBox, QRadioButton {
    spacing: 6px;
    background-color: transparent;
    color: #e4e7ec;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 1px solid #525864;
    background-color: #232528;
}
QCheckBox::indicator:hover {
    border-color: #228be6;
}
QCheckBox::indicator:checked {
    border-color: #228be6;
    background-color: #1c2c3d;
    __CHECK_IMAGE__
}
QCheckBox::indicator:disabled {
    border-color: #3a3d44;
    background-color: #2a2c30;
}
QRadioButton::indicator {
    width: 17px;
    height: 17px;
    border-radius: 9px;
    border: 1px solid #525864;
    background-color: #232528;
}
QRadioButton::indicator:hover {
    border-color: #228be6;
}
QRadioButton::indicator:checked {
    border: 4px solid #228be6;
    background-color: #ffffff;
}

/* ---- Progress Bar ---- */
QProgressBar {
    background-color: #1f2125;
    border: 1px solid #3e424b;
    border-radius: 5px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #228be6;
    border-radius: 4px;
}

/* ---- Scrollbars ---- */
QScrollBar:vertical {
    background: #24262a;
    width: 8px;
    margin: 0;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #484d57;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #228be6;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
}
QScrollBar:horizontal {
    background: #24262a;
    height: 8px;
    margin: 0;
    border-radius: 4px;
}
QScrollBar::handle:horizontal {
    background: #484d57;
    min-width: 24px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
    background: #228be6;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
    width: 0px;
}

/* ---- Tooltips ---- */
QToolTip {
    background-color: #1d1f23;
    color: #edf0f5;
    border: 1px solid #228be6;
    border-radius: 4px;
    padding: 5px 8px;
}
"""


def build_stylesheet() -> str:
    """Returns the complete Maya Studio Dark + #228be6 QSS string with resolved local checkmark icon."""
    check_path = resolve_icon_path("done-24.png")
    if check_path:
        posix = Path(check_path).resolve().as_posix()
        check_rule = f'image: url("{posix}");'
    else:
        check_rule = "background-color: #228be6;"
    return _QSS_TEMPLATE.replace("__CHECK_IMAGE__", check_rule)


def apply_theme(widget) -> None:
    """Applies the scoped Maya Studio Dark + #228be6 stylesheet to a dialog or window."""
    widget.setStyleSheet(build_stylesheet())
