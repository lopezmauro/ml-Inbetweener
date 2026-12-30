"""Builds self-contained, 100%-offline Windows plug-and-play release ZIPs for Blender (and future Maya).

Bundles:
  - Pure-Python DCC plugin (Blender 3.6-4.x dual-compatible Extension/Add-on)
  - Unified pure-NumPy ``inference/`` engine (zero PyTorch / SciPy)
  - Self-contained ONNX model bundle (``model.onnx`` + ``model_meta.json`` + ``reference_rig.bvh``)
  - Official Microsoft/PSF-signed Windows Embeddable Python 3.10 + ``numpy`` + ``onnxruntime-directml``
    (GPU acceleration on NVIDIA, AMD, and Intel via Windows DirectX 12, with automatic CPU fallback)

Runs strictly on CPU so it is safe to run alongside an active GPU training session.

Examples:
    # Build directly from a trained checkpoint (exports fp16 ONNX + builds Blender zip):
    py -m packaging.build_release ^
        --ckpt checkpoints/full_100style_lafan_v2/best.pt ^
        --data_pt data/full_100style_lafan_v2.pt ^
        --version 1.0.0

    # Fast rebuild from an already-exported ONNX folder (uses cached embedded Python runtime):
    py -m packaging.build_release ^
        --model_dir dist/model ^
        --version 1.0.0
"""

import os

# Keep GPU 100% untouched (safe to run alongside active CUDA training).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

EMBED_PY_VERSION = "3.10.11"
EMBED_PY_SHORT = "310"
EMBED_PY_URL = f"https://www.python.org/ftp/python/{EMBED_PY_VERSION}/python-{EMBED_PY_VERSION}-embed-amd64.zip"

# Files copied from inference/ into the standalone release (excludes dev-only eval_val.py).
INFERENCE_RUNTIME_FILES = (
    "__init__.py",
    "backends.py",
    "chaining.py",
    "foot_ik.py",
    "math_utils.py",
    "pipeline.py",
    "retarget.py",
    "rig_vocab_emb.npz",
    "sampler.py",
    "style_controls.py",
    "worker.py",
)

MODEL_LICENSE_TEXT = """Pre-Trained Model Weights License & Dataset Attributions
========================================================

Source code in this package (Blender/Maya UI and inference engine) is licensed
under the GNU General Public License v3.0 (see LICENSE).

The bundled pre-trained neural network weights (`model/model.onnx` and
`model/model_meta.json`) are licensed under Creative Commons Attribution 4.0
International (CC BY 4.0) and are FREE FOR BOTH PERSONAL AND COMMERCIAL USE
(including commercial games, films, VFX, and client animation work), provided
appropriate attribution is preserved.

Training Dataset Attributions:
  - The 100STYLE Dataset — Ian Mason, Sebastian Starke, and Taku Komura
    (CC BY 4.0, https://www.ianxmason.com/100style/)
  - CMU Graphics Lab Motion Capture Database — The data used in this project
    was obtained from mocap.cs.cmu.edu. The database was created with funding
    from NSF EIA-0196217 (cgspeed MotionBuilder-friendly BVH conversion).
  - Open Motion Project by ACCAD / The Ohio State University
    (CC BY 3.0, https://accad.osu.edu/research/motion-lab/mocap-system-and-data)
"""


MAYA_INSTALL_README = """ML Motion Inbetweener — Autodesk Maya (Windows Plug-and-Play)
=============================================================

1. Extract this folder (`ml_inbetweener_maya`) to a permanent location on your PC
   (for example: Documents/maya/modules/ml_inbetweener_maya).
2. Open Autodesk Maya (2022, 2023, 2024, 2025, or 2026).
3. Drag and drop `drag_and_drop_install.py` directly into Maya's 3D viewport.

That's it! Maya will register the module, add an "Inbetweener" button to your active
shelf, and launch the tool immediately. No Python packages, PyTorch, or dataset files
need to be installed.

Quick Start inside Maya:
  1. Click "Spawn Start + End Rigs" in the Poses tab.
  2. Pose or move the two skeletons (and optionally add In-Betweens, a NURBS Path Curve,
     or 3D Effector Handle Locators).
  3. Pick a Motion Feel preset or tweak sliders in the Feel tab.
  4. Click "Generate Motion".

License:
  - Plugin source code: GNU GPL v3.0 (see LICENSE).
  - Pre-trained model weights: CC BY 4.0 — commercial use permitted with attribution
    (trained on 100STYLE, CMU Graphics Lab MoCap, and ACCAD; see MODEL_LICENSE.txt).
"""


def _parse_version_tuple(version: str) -> tuple:
    """Converts a semver string like '1.2.3' or '1.2.3-beta' into a 3-int tuple for Blender bl_info."""
    nums = [int(n) for n in re.findall(r"\d+", version)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def _stamp_blender_ui_version(init_py: Path, version: str) -> None:
    """Stamps ``--version`` into ``bl_info['version']`` of the staged Blender entrypoint."""
    ver_tuple = _parse_version_tuple(version)
    text = init_py.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'("version"\s*:\s*)\([^)]*\)',
        rf"\g<1>{ver_tuple}",
        text,
        count=1,
    )
    if count != 1:
        raise RuntimeError(f"Could not find bl_info['version'] in {init_py}")
    init_py.write_text(updated, encoding="utf-8")


def _stamp_maya_pkg_version(init_py: Path, version: str) -> None:
    """Stamps ``--version`` into ``__version__`` of the staged Maya package."""
    text = init_py.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'^(__version__\s*=\s*)"[^"]*"',
        rf'\g<1>"{version}"',
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise RuntimeError(f"Could not find __version__ in {init_py}")
    init_py.write_text(updated, encoding="utf-8")


def _make_blender_manifest(version: str) -> str:
    return f"""schema_version = "1.0.0"

id = "ml_inbetweener"
version = "{version}"
name = "ML Motion Inbetweener"
tagline = "Neural 3D character motion in-betweening with Motion Feel controls, 3D handles, and Foot-Lock IK"
maintainer = "ml-Inbetweener"
type = "add-on"

blender_version_min = "4.2.0"
platforms = ["windows-x64"]
license = ["SPDX:GPL-3.0-or-later"]

[permissions]
files = "Load bundled ONNX model and optionally export BVH motion files"
"""


def _prune_site_packages(site_packages: Path) -> None:
    """Removes bytecode caches and bulky test suites from bundled site-packages to keep ZIP lean."""
    for pycache in list(site_packages.rglob("__pycache__")):
        if pycache.is_dir():
            shutil.rmtree(pycache, ignore_errors=True)
    for pyc in list(site_packages.rglob("*.pyc")):
        pyc.unlink(missing_ok=True)
    # Remove large test/benchmark folders inside numpy and sympy (never used at inference time).
    for pkg_name in ("numpy", "sympy"):
        pkg_dir = site_packages / pkg_name
        if not pkg_dir.exists():
            continue
        for sub in list(pkg_dir.rglob("tests")) + list(pkg_dir.rglob("testing")) + list(pkg_dir.rglob("benchmarks")):
            if sub.is_dir():
                shutil.rmtree(sub, ignore_errors=True)
    # Trim unused sympy sub-packages? Keep sympy intact (onnxruntime imports sympy utilities), only drop tests.


def _download_with_retry(url: str, dst: Path, retries: int = 5) -> None:
    """Downloads ``url`` to ``dst`` atomically with retries against transient WinError 10054 resets."""
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ml-Inbetweener-packager/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_dst.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            tmp_dst.replace(dst)
            return
        except Exception as exc:
            last_exc = exc
            tmp_dst.unlink(missing_ok=True)
            if attempt < retries:
                print(f"[Runtime] Download retry {attempt}/{retries} after {type(exc).__name__}: {exc}")
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_exc}") from last_exc


def _prepare_win64_runtime(cache_dir: Path, force_rebuild: bool = False) -> Path:
    """Downloads & populates a cached self-contained Windows Embeddable Python 3.10 + ONNX DirectML runtime."""
    runtime_dir = cache_dir / f"runtime_win64_py{EMBED_PY_SHORT}"
    marker = runtime_dir / ".runtime_ready.json"
    expected_spec = {
        "python_version": EMBED_PY_VERSION,
        "packages": ["numpy<2", "onnxruntime-directml"],
    }

    if not force_rebuild and marker.exists():
        try:
            if json.loads(marker.read_text(encoding="utf-8")) == expected_spec and (runtime_dir / "python.exe").exists():
                print(f"[Runtime] Reusing cached Windows Python {EMBED_PY_VERSION} runtime at {runtime_dir}")
                return runtime_dir
        except Exception:
            pass

    cache_dir.mkdir(parents=True, exist_ok=True)
    embed_zip = cache_dir / f"python-{EMBED_PY_VERSION}-embed-amd64.zip"
    if not embed_zip.exists():
        print(f"[Runtime] Downloading official Windows Embeddable Python {EMBED_PY_VERSION}...")
        _download_with_retry(EMBED_PY_URL, embed_zip)

    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Runtime] Extracting {embed_zip.name} -> {runtime_dir}")
    with zipfile.ZipFile(embed_zip, "r") as zf:
        zf.extractall(runtime_dir)

    # Configure python310._pth so bundled site-packages AND parent addon dir (inference/) are always importable.
    pth_file = runtime_dir / f"python{EMBED_PY_SHORT}._pth"
    pth_file.write_text(
        f"python{EMBED_PY_SHORT}.zip\n.\n..\nLib\\site-packages\nimport site\n",
        encoding="utf-8",
    )

    site_packages = runtime_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)

    print("[Runtime] Installing Windows x64 wheels (numpy, onnxruntime-directml) into bundled site-packages...")
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        "--platform",
        "win_amd64",
        "--python-version",
        "3.10",
        "--implementation",
        "cp",
        "--no-warn-script-location",
        "--target",
        str(site_packages),
        "numpy>=1.23.5,<2.0",
        "onnxruntime-directml",
    ]
    pip_env = dict(os.environ)
    # Override Microsoft Store Python's default --user pip config, which conflicts with --target.
    pip_env["PIP_USER"] = "0"
    pip_env["PIP_CONFIG_FILE"] = os.devnull
    subprocess.check_call(cmd, env=pip_env)

    _prune_site_packages(site_packages)
    marker.write_text(json.dumps(expected_spec, indent=2), encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in runtime_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[Runtime] Ready ({total_mb:.1f} MB unpacked): {runtime_dir}")
    return runtime_dir


def _ensure_reference_rig_bvh(model_dir: Path) -> Path:
    """Ensures model_dir/reference_rig.bvh exists (generates 1-frame neutral rest pose from model_meta.json)."""
    ref_bvh = model_dir / "reference_rig.bvh"
    if ref_bvh.exists():
        return ref_bvh
    meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    if "header_text" not in meta or "channels" not in meta:
        raise ValueError(f"{model_dir / 'model_meta.json'} is missing 'header_text' or 'channels'.")
    total_ch = sum(len(ch) for ch in meta["channels"])
    fps = float(meta.get("fps", 30.0))
    zero_row = " ".join("0.00000" for _ in range(total_ch))
    ref_bvh.write_text(
        meta["header_text"].rstrip() + f"\nMOTION\nFrames: 1\nFrame Time: {1.0 / fps:.7f}\n{zero_row}\n",
        encoding="utf-8",
    )
    return ref_bvh


def _zip_directory(src_dir: Path, zip_path: Path, root_folder_name: str) -> None:
    """Creates a compressed ZIP archive with all files under ``root_folder_name/``."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.name == ".runtime_ready.json":
                continue
            rel = file_path.relative_to(src_dir)
            zf.write(file_path, arcname=str(Path(root_folder_name) / rel))


def build_blender_zip(
    model_dir: Path,
    runtime_dir: Path,
    out_dir: Path,
    version: str,
) -> Path:
    """Assembles the dual-compatible Blender 3.6-4.x plug-and-play Windows ZIP."""
    t0 = time.perf_counter()
    if not (model_dir / "model.onnx").exists() or not (model_dir / "model_meta.json").exists():
        raise FileNotFoundError(f"Expected model.onnx and model_meta.json inside {model_dir}")
    ref_bvh = _ensure_reference_rig_bvh(model_dir)

    with tempfile.TemporaryDirectory(prefix="ml_inbetweener_stage_") as tmp:
        stage = Path(tmp) / "ml_inbetweener"
        stage.mkdir(parents=True, exist_ok=True)

        # 1. Blender Extension manifest + addon entrypoint (dual-compatible with 3.6-4.1 via bl_info).
        (stage / "blender_manifest.toml").write_text(_make_blender_manifest(version), encoding="utf-8")
        shutil.copy2(ROOT_DIR / "blender" / "blender_inbetweener_ui.py", stage / "__init__.py")
        shutil.copy2(ROOT_DIR / "blender" / "timing_strip_hud.py", stage / "timing_strip_hud.py")
        _stamp_blender_ui_version(stage / "__init__.py", version)

        # 2. License notices (GPL-3.0 code + CC BY 4.0 commercial-permissive weights note).
        if (ROOT_DIR / "LICENSE").exists():
            shutil.copy2(ROOT_DIR / "LICENSE", stage / "LICENSE")
        (stage / "MODEL_LICENSE.txt").write_text(MODEL_LICENSE_TEXT, encoding="utf-8")

        # 3. Unified pure-NumPy inference engine.
        inf_dst = stage / "inference"
        inf_dst.mkdir(parents=True, exist_ok=True)
        for fname in INFERENCE_RUNTIME_FILES:
            shutil.copy2(ROOT_DIR / "inference" / fname, inf_dst / fname)
        tmpl_src = ROOT_DIR / "mapping_templates"
        if tmpl_src.is_dir():
            tmpl_dst = stage / "mapping_templates"
            tmpl_dst.mkdir(parents=True, exist_ok=True)
            for jf in sorted(tmpl_src.glob("*.json")):
                shutil.copy2(jf, tmpl_dst / jf.name)
        icons_src = ROOT_DIR / "icons"
        if icons_src.is_dir():
            shutil.copytree(icons_src, stage / "icons")

        # 4. Self-contained ONNX model bundle + reference skeleton BVH.
        model_dst = stage / "model"
        model_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_dir / "model.onnx", model_dst / "model.onnx")
        shutil.copy2(model_dir / "model_meta.json", model_dst / "model_meta.json")
        shutil.copy2(ref_bvh, model_dst / "reference_rig.bvh")

        # 5. Embedded Python + numpy + onnxruntime-directml runtime.
        shutil.copytree(runtime_dir, stage / "runtime")

        zip_path = out_dir / f"ml-inbetweener-blender-win64-v{version}.zip"
        print(f"[Package] Zipping Blender release -> {zip_path}")
        _zip_directory(stage, zip_path, root_folder_name="ml_inbetweener")

    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Package] Built {zip_path} ({zip_mb:.2f} MB) in {time.perf_counter() - t0:.1f}s")
    return zip_path


def _verify_bundled_worker_isolated(addon_dir: Path, tmp_path: Path) -> None:
    """Runs isolated offline handshake + CPU inference using ONLY ``addon_dir/runtime/python.exe``."""
    bundled_py = addon_dir / "runtime" / "python.exe"
    worker_py = addon_dir / "inference" / "worker.py"
    model_dir = addon_dir / "model"

    # Completely isolate the child process from the host Python environment!
    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "PATH": os.environ.get("SYSTEMROOT", r"C:\Windows") + r"\System32",
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
    }
    proc = subprocess.Popen(
        [str(bundled_py), "-u", str(worker_py)],
        cwd=str(addon_dir),
        env=clean_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready_line = proc.stdout.readline()
        assert ready_line, f"Bundled worker exited early: {proc.stderr.read()}"
        ready = json.loads(ready_line)
        assert ready.get("status") == "ready", f"Unexpected ready payload: {ready}"
        assert ready.get("onnx_available") is True
        assert ready.get("torch_available") is False, "Host torch leaked into isolated bundled runtime!"
        print(f"  [OK] Isolated handshake: onnx=True, torch=False, dml_available={ready.get('dml_available')}")

        def _send(msg: dict) -> dict:
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, f"Worker closed unexpectedly: {proc.stderr.read()}"
            resp = json.loads(line)
            assert resp.get("status") == "ok", f"Worker error on {msg.get('cmd')}: {resp}"
            return resp

        styles_resp = _send({"cmd": "list_styles", "model_dir": str(model_dir)})
        preload_resp = _send({"cmd": "preload", "model_dir": str(model_dir), "device": "cpu"})
        print(
            f"  [OK] Preloaded {len(styles_resp['joint_names'])} joints, "
            f"{len(styles_resp['styles'])} styles on {preload_resp['provider']} ({preload_resp['elapsed_ms']:.0f}ms)"
        )

        joint_names = styles_resp["joint_names"]
        ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        pose_a = {"root_pos_m": [0.0, 0.92, 0.0], "local_rots": {j: ident for j in joint_names}}
        pose_b = {"root_pos_m": [0.0, 0.92, 1.5], "local_rots": {j: ident for j in joint_names}}
        infer_resp = _send(
            {
                "cmd": "infer",
                "request": {
                    "model_dir": str(model_dir),
                    "device": "cpu",
                    "frames": 36,
                    "steps": 6,
                    "seed": 42,
                    "write_bvh": True,
                    "out_bvh": str(tmp_path / "test_out.bvh"),
                    "return_motion_data": True,
                    "start_pose": pose_a,
                    "end_pose": pose_b,
                },
            }
        )
        assert (tmp_path / "test_out.bvh").exists()
        assert len(infer_resp["motion"]["root_pos_m"]) == 36
        print(
            f"  [OK] Isolated CPU inference: {infer_resp['frames']}f via {infer_resp['provider']} "
            f"in {infer_resp['elapsed_ms']:.0f}ms"
        )
        _send({"cmd": "shutdown"})
    finally:
        proc.wait(timeout=5)
        assert proc.returncode == 0


def build_maya_zip(
    model_dir: Path,
    runtime_dir: Path,
    out_dir: Path,
    version: str,
) -> Path:
    """Assembles the plug-and-play Windows Maya Module ZIP (Maya 2022-2026)."""
    t0 = time.perf_counter()
    if not (model_dir / "model.onnx").exists() or not (model_dir / "model_meta.json").exists():
        raise FileNotFoundError(f"Expected model.onnx and model_meta.json inside {model_dir}")
    ref_bvh = _ensure_reference_rig_bvh(model_dir)

    with tempfile.TemporaryDirectory(prefix="ml_inbetweener_maya_stage_") as tmp:
        stage = Path(tmp) / "ml_inbetweener_maya"
        stage.mkdir(parents=True, exist_ok=True)

        # 1. Drag-and-drop viewport installer, .mod descriptor, and install README.
        shutil.copy2(ROOT_DIR / "maya" / "drag_and_drop_install.py", stage / "drag_and_drop_install.py")
        (stage / "ml_inbetweener.mod").write_text(
            f"+ ml_inbetweener {version} .\nscripts: scripts\nicons: icons\n", encoding="utf-8"
        )
        (stage / "README_INSTALL.txt").write_text(MAYA_INSTALL_README, encoding="utf-8")

        # 2. License notices.
        if (ROOT_DIR / "LICENSE").exists():
            shutil.copy2(ROOT_DIR / "LICENSE", stage / "LICENSE")
        (stage / "MODEL_LICENSE.txt").write_text(MODEL_LICENSE_TEXT, encoding="utf-8")

        # 3. Maya Python scripts (PySide2/PySide6 compatible).
        shutil.copytree(
            ROOT_DIR / "maya" / "scripts",
            stage / "scripts",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        _stamp_maya_pkg_version(stage / "scripts" / "ml_inbetweener" / "__init__.py", version)

        # 4. Shared unified pure-NumPy inference engine.
        inf_dst = stage / "inference"
        inf_dst.mkdir(parents=True, exist_ok=True)
        for fname in INFERENCE_RUNTIME_FILES:
            shutil.copy2(ROOT_DIR / "inference" / fname, inf_dst / fname)
        tmpl_src = ROOT_DIR / "mapping_templates"
        if tmpl_src.is_dir():
            tmpl_dst = stage / "mapping_templates"
            tmpl_dst.mkdir(parents=True, exist_ok=True)
            for jf in sorted(tmpl_src.glob("*.json")):
                shutil.copy2(jf, tmpl_dst / jf.name)
        icons_src = ROOT_DIR / "icons"
        if icons_src.is_dir():
            shutil.copytree(icons_src, stage / "icons")

        # 5. Shared self-contained ONNX model bundle.
        model_dst = stage / "model"
        model_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_dir / "model.onnx", model_dst / "model.onnx")
        shutil.copy2(model_dir / "model_meta.json", model_dst / "model_meta.json")
        shutil.copy2(ref_bvh, model_dst / "reference_rig.bvh")

        # 6. Shared embedded Python + numpy + onnxruntime-directml runtime.
        shutil.copytree(runtime_dir, stage / "runtime")

        zip_path = out_dir / f"ml-inbetweener-maya-win64-v{version}.zip"
        print(f"[Package] Zipping Maya release -> {zip_path}")
        _zip_directory(stage, zip_path, root_folder_name="ml_inbetweener_maya")

    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Package] Built {zip_path} ({zip_mb:.2f} MB) in {time.perf_counter() - t0:.1f}s")
    return zip_path


def verify_blender_zip_isolated(zip_path: Path) -> None:
    """Unzips the Blender release into a clean temp dir and runs inference using ONLY its bundled Python (CPU)."""
    print(f"[Self-Test] Verifying isolated offline execution of {zip_path.name} (CPU)...")
    with tempfile.TemporaryDirectory(prefix="ml_inbetweener_test_") as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_path)

        addon_dir = tmp_path / "ml_inbetweener"
        for required in (
            addon_dir / "blender_manifest.toml",
            addon_dir / "__init__.py",
            addon_dir / "runtime" / "python.exe",
            addon_dir / "inference" / "worker.py",
            addon_dir / "model" / "model.onnx",
            addon_dir / "model" / "model_meta.json",
            addon_dir / "model" / "reference_rig.bvh",
        ):
            assert required.exists(), f"Missing expected Blender release file: {required}"

        _verify_bundled_worker_isolated(addon_dir, tmp_path)
    print("[Self-Test] PASS — Blender release ZIP is 100% self-contained and offline-ready!")


def verify_maya_zip_isolated(zip_path: Path) -> None:
    """Unzips the Maya release, checks script syntax & bundled detection, and runs isolated CPU inference."""
    import py_compile

    print(f"[Self-Test] Verifying isolated offline execution of {zip_path.name} (CPU)...")
    with tempfile.TemporaryDirectory(prefix="ml_inbetweener_maya_test_") as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_path)

        mod_dir = tmp_path / "ml_inbetweener_maya"
        for required in (
            mod_dir / "drag_and_drop_install.py",
            mod_dir / "ml_inbetweener.mod",
            mod_dir / "README_INSTALL.txt",
            mod_dir / "scripts" / "ml_inbetweener" / "__init__.py",
            mod_dir / "scripts" / "ml_inbetweener" / "qt_compat.py",
            mod_dir / "scripts" / "ml_inbetweener" / "worker_client.py",
            mod_dir / "scripts" / "ml_inbetweener" / "maya_bridge.py",
            mod_dir / "scripts" / "ml_inbetweener" / "ui.py",
            mod_dir / "runtime" / "python.exe",
            mod_dir / "inference" / "worker.py",
            mod_dir / "model" / "model.onnx",
            mod_dir / "model" / "model_meta.json",
        ):
            assert required.exists(), f"Missing expected Maya release file: {required}"

        # Syntax-check every Maya script in the extracted module.
        for py_file in (mod_dir / "scripts").rglob("*.py"):
            py_compile.compile(str(py_file), doraise=True)
        py_compile.compile(str(mod_dir / "drag_and_drop_install.py"), doraise=True)

        # Verify worker_client auto-detects IS_BUNDLED_RELEASE inside the unzipped module.
        probe = subprocess.check_output(
            [
                str(mod_dir / "runtime" / "python.exe"),
                "-c",
                "import sys; sys.path.insert(0, 'scripts'); "
                "from ml_inbetweener import worker_client as wc; "
                "assert wc.IS_BUNDLED_RELEASE, 'IS_BUNDLED_RELEASE was False!'; "
                "py_exe, wdir, payload, err = wc.resolve_runtime_config(); "
                "assert err is None and 'model_dir' in payload; "
                "print('MAYA_CLIENT_OK', wc.IS_BUNDLED_RELEASE)",
            ],
            cwd=str(mod_dir),
            text=True,
        )
        print(f"  [OK] {probe.strip()}")

        _verify_bundled_worker_isolated(mod_dir, tmp_path)
    print("[Self-Test] PASS — Maya release ZIP is 100% self-contained and offline-ready!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Windows plug-and-play release ZIP(s) for ml-Inbetweener.")
    parser.add_argument(
        "--model_dir",
        type=Path,
        default=None,
        help="Folder containing pre-exported model.onnx + model_meta.json (skips export step)",
    )
    parser.add_argument("--ckpt", type=Path, default=None, help="Trained .pt checkpoint (auto-exports ONNX if --model_dir not set)")
    parser.add_argument("--data_pt", type=Path, default=None, help="Dataset .pt for metadata extraction when using --ckpt")
    parser.add_argument("--meta_json", type=Path, default=None, help="Existing model_meta.json when using --ckpt")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16", help="ONNX export precision (default: fp16)")
    parser.add_argument(
        "--target",
        choices=("blender", "maya", "all"),
        default="all",
        help="Which DCC plug-and-play ZIP(s) to build (default: all)",
    )
    parser.add_argument("--version", type=str, default="1.0.0", help="Release version string (default: 1.0.0)")
    parser.add_argument("--out_dir", type=Path, default=Path("dist/releases"), help="Output folder for release ZIPs")
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=Path("build/packaging_cache"),
        help="Cache directory for Windows Embeddable Python & wheels (gitignored under build/)",
    )
    parser.add_argument("--rebuild_runtime", action="store_true", help="Force re-building cached embedded Python runtime")
    parser.add_argument("--no_test", action="store_true", help="Skip isolated clean-environment self-test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = args.cache_dir.resolve()
    out_dir = args.out_dir.resolve()

    model_dir: Optional[Path] = args.model_dir.resolve() if args.model_dir is not None else None
    if model_dir is None:
        if args.ckpt is None:
            raise ValueError("Provide either --model_dir <exported_onnx_dir> or --ckpt <best.pt>.")
        from packaging.export_onnx import export_checkpoint_to_onnx

        model_dir = cache_dir / f"exported_model_{args.precision}"
        export_checkpoint_to_onnx(
            ckpt_path=args.ckpt,
            out_dir=model_dir,
            data_pt=args.data_pt,
            meta_json=args.meta_json,
            precision=args.precision,
            verify=True,
        )

    runtime_dir = _prepare_win64_runtime(cache_dir, force_rebuild=args.rebuild_runtime)

    if args.target in ("blender", "all"):
        blender_zip = build_blender_zip(model_dir=model_dir, runtime_dir=runtime_dir, out_dir=out_dir, version=args.version)
        if not args.no_test:
            verify_blender_zip_isolated(blender_zip)

    if args.target in ("maya", "all"):
        maya_zip = build_maya_zip(model_dir=model_dir, runtime_dir=runtime_dir, out_dir=out_dir, version=args.version)
        if not args.no_test:
            verify_maya_zip_isolated(maya_zip)


if __name__ == "__main__":
    main()
