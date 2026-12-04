"""Drag-and-drop installer for ML Motion Inbetweener in Autodesk Maya (2022-2026).

Usage:
  1. Unzip the release folder to any permanent location on disk.
  2. Drag this file (`drag_and_drop_install.py`) directly into Maya's 3D viewport.
  3. Maya registers the module (.mod), adds an 'Inbetweener' button to the active shelf,
     and launches the tool immediately (no restart required).
"""

import sys
from pathlib import Path


def _install_module(module_dir: Path) -> None:
    from maya import cmds, mel

    scripts_dir = module_dir / "scripts"
    if not scripts_dir.exists():
        raise RuntimeError(f"Expected scripts folder at {scripts_dir}")

    # 1. Write user .mod file so Maya auto-discovers this module on every startup.
    user_app_dir = Path(cmds.internalVar(userAppDir=True))
    modules_dir = user_app_dir / "modules"
    modules_dir.mkdir(parents=True, exist_ok=True)
    mod_path = modules_dir / "ml_inbetweener.mod"
    mod_path.write_text(
        f"+ ml_inbetweener 0.3.0 {module_dir.resolve().as_posix()}\nscripts: scripts\n",
        encoding="utf-8",
    )

    # 2. Add scripts/ to current session's sys.path immediately (no Maya restart required).
    scripts_str = str(scripts_dir.resolve())
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)

    # 3. Add an 'Inbetweener' button to the active Maya shelf.
    shelf_cmd = "import ml_inbetweener\nml_inbetweener.show()\n"
    try:
        top_shelf = mel.eval("$tmpVar=$gShelfTopLevel")
        active_shelf = cmds.tabLayout(top_shelf, q=True, selectTab=True)
        existing = cmds.shelfLayout(active_shelf, q=True, childArray=True) or []
        already_present = any(
            cmds.shelfButton(btn, q=True, label=True) == "Inbetweener"
            for btn in existing
            if cmds.objectTypeUI(btn) == "shelfButton"
        )
        if not already_present:
            cmds.shelfButton(
                parent=active_shelf,
                label="Inbetweener",
                imageOverlayLabel="Inbtw",
                annotation="Launch ML Motion Inbetweener",
                image1="kinJoint.png",
                command=shelf_cmd,
                sourceType="python",
            )
    except Exception as exc:
        print(f"[ML Inbetweener] Shelf button skipped: {exc}")

    # 4. Launch UI immediately.
    import ml_inbetweener

    ml_inbetweener.show()
    cmds.inViewMessage(
        amg="Installed <hl>ML Motion Inbetweener</hl> (module registered & shelf button added).",
        pos="topCenter",
        fade=True,
    )


def onMayaDroppedPythonFile(*args, **kwargs) -> None:
    """Maya's built-in hook executed when a .py file is dragged into the viewport."""
    module_dir = Path(__file__).resolve().parent
    _install_module(module_dir)


if __name__ == "__main__":
    onMayaDroppedPythonFile()
