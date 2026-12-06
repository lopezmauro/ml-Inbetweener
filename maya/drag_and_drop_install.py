"""Drag-and-drop installer for ML Motion Inbetweener in Autodesk Maya (2022-2026).

Usage:
  1. Unzip the release folder to any permanent location on disk.
  2. Drag this file (`drag_and_drop_install.py`) directly into Maya's 3D viewport.
  3. Confirm shelf button options in the installer prompt to register the module (.mod)
     and launch the tool immediately (no restart required).
"""

import importlib
import os
import sys
import traceback
from pathlib import Path
from typing import List, Optional, Tuple


def _resolve_module_version(module_dir: Path) -> str:
    mod_file = module_dir / "ml_inbetweener.mod"
    if mod_file.is_file():
        try:
            for line in mod_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 3 and parts[0] == "+" and parts[1] == "ml_inbetweener":
                    return parts[2]
        except Exception:
            pass
    return "1.0.0"


def _ensure_fresh_module_path(scripts_dir: Path) -> None:
    """Prepends ``scripts_dir`` to ``sys.path`` and purges any stale ``ml_inbetweener`` modules & import caches."""
    scripts_str = str(scripts_dir.resolve())
    norm_target = os.path.normcase(os.path.normpath(scripts_str))

    # Remove any prior sys.path entries for this scripts_dir (slash/case variants) and prepend freshly.
    sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.normpath(p)) != norm_target]
    sys.path.insert(0, scripts_str)

    # Clear negative/stale FileFinder entries from sys.path_importer_cache (e.g. when a release folder
    # was deleted & re-extracted after Maya loaded .mod at startup).
    for cached_p in list(sys.path_importer_cache.keys()):
        if not isinstance(cached_p, str):
            continue
        norm_c = os.path.normcase(os.path.normpath(cached_p))
        if norm_c == norm_target or norm_c.startswith(norm_target + os.sep):
            sys.path_importer_cache.pop(cached_p, None)
    importlib.invalidate_caches()

    # Close any existing window & stop worker if ml_inbetweener was loaded previously.
    if "ml_inbetweener.ui" in sys.modules:
        win = getattr(sys.modules["ml_inbetweener.ui"], "_WINDOW_INSTANCE", None)
        if win is not None:
            try:
                win.close()
                win.deleteLater()
            except Exception:
                pass
    if "ml_inbetweener.worker_client" in sys.modules:
        worker = getattr(sys.modules["ml_inbetweener.worker_client"], "WORKER", None)
        if worker is not None:
            try:
                worker.stop()
            except Exception:
                pass
    for name in [m for m in sys.modules if m == "ml_inbetweener" or m.startswith("ml_inbetweener.")]:
        del sys.modules[name]


def _list_maya_shelves() -> Tuple[Optional[str], List[str], str]:
    """Returns ``(top_shelf, shelf_names, default_shelf)`` preferring Maya's 'Animation' shelf."""
    from maya import cmds, mel

    try:
        top_shelf = mel.eval("$tmpVar=$gShelfTopLevel")
        shelves = list(cmds.tabLayout(top_shelf, q=True, childArray=True) or [])
        active = str(cmds.tabLayout(top_shelf, q=True, selectTab=True) or "")
    except Exception:
        return None, [], ""

    default_shelf = next((s for s in shelves if s.lower() == "animation"), "")
    if not default_shelf:
        default_shelf = active if active in shelves else (shelves[0] if shelves else "")
    return top_shelf, shelves, default_shelf


def _prompt_install_options(shelves: List[str], default_shelf: str) -> Optional[Tuple[bool, str]]:
    """Shows the styled Maya installer prompt. Returns ``(create_shelf, target_shelf)`` or ``None`` if cancelled."""
    from ml_inbetweener.qt_compat import QtCore, QtWidgets, get_icon, get_maya_main_window
    from ml_inbetweener.style import apply_theme

    dlg = QtWidgets.QDialog(get_maya_main_window())
    dlg.setWindowTitle("Install ML Motion Inbetweener")
    dlg.setWindowIcon(get_icon("ml_inbetweener.png"))
    dlg.setMinimumWidth(460)
    dlg.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
    apply_theme(dlg)

    lay = QtWidgets.QVBoxLayout(dlg)
    lay.setContentsMargins(16, 16, 16, 16)
    lay.setSpacing(12)

    # Header
    hdr = QtWidgets.QHBoxLayout()
    hdr.setSpacing(10)
    lbl_ico = QtWidgets.QLabel()
    lbl_ico.setPixmap(get_icon("ml_inbetweener.png").pixmap(40, 40))
    title_col = QtWidgets.QVBoxLayout()
    title_col.setSpacing(2)
    lbl_title = QtWidgets.QLabel("ML Motion Inbetweener")
    lbl_title.setStyleSheet("font-size: 22px; font-weight: bold;")
    lbl_sub = QtWidgets.QLabel("Register Maya module and open the tool.")
    lbl_sub.setStyleSheet("color: #9da4af; font-size: 15px;")
    title_col.addWidget(lbl_title)
    title_col.addWidget(lbl_sub)
    hdr.addWidget(lbl_ico)
    hdr.addLayout(title_col, 1)
    lay.addLayout(hdr)

    # Shelf option card
    box = QtWidgets.QGroupBox("Shelf Button")
    blay = QtWidgets.QVBoxLayout(box)
    blay.setSpacing(8)

    chk_shelf = QtWidgets.QCheckBox("Create Shelf Button")
    chk_shelf.setChecked(bool(shelves))
    chk_shelf.setEnabled(bool(shelves))
    blay.addWidget(chk_shelf)

    srow = QtWidgets.QHBoxLayout()
    lbl_shelf = QtWidgets.QLabel("Shelf:")
    cmb_shelf = QtWidgets.QComboBox()
    cmb_shelf.addItems(shelves)
    if default_shelf:
        idx = cmb_shelf.findText(default_shelf)
        if idx >= 0:
            cmb_shelf.setCurrentIndex(idx)
    cmb_shelf.setEnabled(bool(shelves))
    chk_shelf.toggled.connect(cmb_shelf.setEnabled)
    srow.addWidget(lbl_shelf)
    srow.addWidget(cmb_shelf, 1)
    blay.addLayout(srow)
    lay.addWidget(box)

    # Action buttons: Open UI (Accept) / Cancel
    btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    ok_btn = btns.button(QtWidgets.QDialogButtonBox.Ok)
    if ok_btn is not None:
        ok_btn.setText("Open UI")
        ok_btn.setIcon(get_icon("ml_inbetweener.png"))
        ok_btn.setIconSize(QtCore.QSize(20, 20))
        ok_btn.setProperty("role", "primary")
        ok_btn.setMinimumHeight(38)
    cancel_btn = btns.button(QtWidgets.QDialogButtonBox.Cancel)
    if cancel_btn is not None:
        cancel_btn.setMinimumHeight(38)
    btns.accepted.connect(dlg.accept)
    btns.rejected.connect(dlg.reject)
    lay.addWidget(btns)

    exec_fn = getattr(dlg, "exec", None) or dlg.exec_
    if exec_fn() != QtWidgets.QDialog.Accepted:
        return None
    return bool(chk_shelf.isChecked()), str(cmb_shelf.currentText() or "")


def _install_module(module_dir: Path) -> None:
    from maya import cmds, mel

    scripts_dir = module_dir / "scripts"
    if not scripts_dir.exists():
        raise RuntimeError(f"Expected scripts folder at {scripts_dir}")

    # 1. Load fresh scripts/ from this folder so the styled prompt uses the current code & icons.
    _ensure_fresh_module_path(scripts_dir)

    top_shelf, shelves, default_shelf = _list_maya_shelves()
    choice = _prompt_install_options(shelves, default_shelf)
    if choice is None:
        return
    create_shelf, target_shelf = choice

    # 2. Write user .mod file so Maya auto-discovers this module on every startup.
    user_app_dir = Path(cmds.internalVar(userAppDir=True))
    modules_dir = user_app_dir / "modules"
    modules_dir.mkdir(parents=True, exist_ok=True)
    mod_path = modules_dir / "ml_inbetweener.mod"
    version = _resolve_module_version(module_dir)
    icons_rel = "icons" if (module_dir / "icons").is_dir() else "../icons"
    mod_path.write_text(
        f"+ ml_inbetweener {version} {module_dir.resolve().as_posix()}\nscripts: scripts\nicons: {icons_rel}\n",
        encoding="utf-8",
    )

    # 3. Optionally add (or refresh) the 'Inbetweener' button on the chosen Maya shelf.
    shelf_added = False
    if create_shelf and top_shelf and target_shelf:
        shelf_cmd = "import ml_inbetweener\nml_inbetweener.show()\n"
        icon_file = next(
            (p for p in (module_dir / "icons" / "ml_inbetweener.png", module_dir.parent / "icons" / "ml_inbetweener.png") if p.is_file()),
            None,
        )
        has_custom_icon = icon_file is not None
        shelf_icon = icon_file.resolve().as_posix() if has_custom_icon else "kinJoint.png"
        overlay_lbl = "" if has_custom_icon else "Inbtw"
        try:
            # Select target shelf first so Maya initializes lazy-loaded shelves before adding the button.
            cmds.tabLayout(top_shelf, edit=True, selectTab=target_shelf)
            try:
                mel.eval("shelfTabChange")
            except Exception:
                pass
            shelf_ref = f"{top_shelf}|{target_shelf}"
            shelf_full = cmds.shelfLayout(shelf_ref, q=True, fullPathName=True) or shelf_ref
            existing = cmds.shelfLayout(shelf_full, q=True, childArray=True) or []
            existing_btn = None
            for btn in existing:
                full_btn = f"{shelf_full}|{btn}"
                if cmds.objectTypeUI(full_btn) == "shelfButton":
                    if cmds.shelfButton(full_btn, q=True, label=True) == "Inbetweener":
                        existing_btn = full_btn
                        break
            if existing_btn is None:
                cmds.shelfButton(
                    parent=shelf_full,
                    label="Inbetweener",
                    imageOverlayLabel=overlay_lbl,
                    annotation="Launch ML Motion Inbetweener",
                    image1=shelf_icon,
                    style="iconOnly",
                    command=shelf_cmd,
                    sourceType="python",
                )
            else:
                cmds.shelfButton(
                    existing_btn,
                    edit=True,
                    image1=shelf_icon,
                    style="iconOnly",
                    imageOverlayLabel=overlay_lbl,
                    command=shelf_cmd,
                )
            shelf_added = True
        except Exception as exc:
            traceback.print_exc()
            print(f"[ML Inbetweener] Shelf button skipped: {exc}")

    # 4. Sync persisted UI settings to this newly installed folder so stale QSettings never override it.
    try:
        from ml_inbetweener.qt_compat import QtCore
        from ml_inbetweener.worker_client import IS_BUNDLED_RELEASE, MODULE_ROOT, default_ui_paths

        def_py, def_proj, def_model, def_meta = default_ui_paths()
        st = QtCore.QSettings("MLInbetweener", "MayaPlugin")
        st.setValue("installed_module_root", str(MODULE_ROOT.resolve()))
        st.setValue("python_exe", def_py)
        st.setValue("proj_dir", def_proj)
        st.setValue("model_path", def_model)
        st.setValue("meta_path", def_meta)
        st.setValue("use_custom_paths", not IS_BUNDLED_RELEASE)
        st.sync()
    except Exception:
        pass

    # 5. Launch UI immediately.
    import ml_inbetweener

    ml_inbetweener.show()
    shelf_msg = f" & added to '{target_shelf}' shelf" if shelf_added else ""
    cmds.inViewMessage(
        amg=f"Installed <hl>ML Motion Inbetweener</hl> (module registered{shelf_msg}).",
        pos="topCenter",
        fade=True,
    )


def onMayaDroppedPythonFile(*args, **kwargs) -> None:
    """Maya's built-in hook executed when a .py file is dragged into the viewport."""
    module_dir = Path(__file__).resolve().parent
    try:
        _install_module(module_dir)
    except Exception as exc:
        traceback.print_exc()
        try:
            from maya import cmds

            cmds.confirmDialog(
                title="ML Motion Inbetweener — Install Error",
                message=f"Installation failed:\n{exc}\n\nCheck Maya Script Editor for details.",
                button=["OK"],
            )
        except Exception:
            pass
    finally:
        # Remove self from sys.modules so re-dragging picks up edits without restarting Maya.
        sys.modules.pop(__name__, None)


if __name__ == "__main__":
    onMayaDroppedPythonFile()
