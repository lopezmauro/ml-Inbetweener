"""PySide6 / PySide2 compatibility shim for Maya 2022-2026."""

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from shiboken6 import wrapInstance

    QT_BINDING = "PySide6"
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets
    from shiboken2 import wrapInstance

    QT_BINDING = "PySide2"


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
