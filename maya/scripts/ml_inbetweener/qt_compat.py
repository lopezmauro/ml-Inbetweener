"""PySide6 / PySide2 compatibility shim and shared icon loader for Maya 2022-2026."""

from pathlib import Path
from typing import Dict

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from shiboken6 import wrapInstance

    QT_BINDING = "PySide6"
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets
    from shiboken2 import wrapInstance

    QT_BINDING = "PySide2"

_ICON_CACHE: Dict[str, "QtGui.QIcon"] = {}
_MODULE_ROOT = Path(__file__).resolve().parents[2]
_ICON_DIRS = (
    _MODULE_ROOT / "icons",
    _MODULE_ROOT.parent / "icons",
)


def resolve_icon_path(filename: str) -> str:
    """Finds an icon file inside the bundled module ``icons/`` or repo root ``icons/``."""
    for d in _ICON_DIRS:
        p = d / filename
        if p.is_file():
            return str(p)
    return ""


def get_icon(filename: str) -> "QtGui.QIcon":
    """Loads and caches a QIcon from the shared ``icons/`` folder (returns empty QIcon if missing)."""
    if filename not in _ICON_CACHE:
        path = resolve_icon_path(filename)
        _ICON_CACHE[filename] = QtGui.QIcon(path) if path else QtGui.QIcon()
    return _ICON_CACHE[filename]


def get_maya_main_window():
    """Returns Maya's main QWidget window so dialogs stay parented cleanly on top."""
    try:
        from maya import OpenMayaUI as omui

        ptr = omui.MQtUtil.mainWindow()
        if ptr is not None:
            return wrapInstance(int(ptr), QtWidgets.QWidget)
    except Exception:
        pass
    return None
