bl_info = {
    "name": "ML Motion Inbetweener",
    "author": "ml-Inbetweener",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > Inbetweener",
    "description": "Generate neural in-between character motion from Start, End, and weighted In-Between poses.",
    "category": "Animation",
}

import atexit
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import numpy as np
import blf
import bpy
import bpy.utils.previews
import gpu
from bpy_extras.io_utils import ExportHelper, ImportHelper
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Matrix, Quaternion, Vector, geometry

# Detect self-contained plug-and-play release layout (<addon>/runtime + <addon>/model + <addon>/inference).
_ADDON_DIR = Path(__file__).resolve().parent
_BUNDLED_PYTHON = _ADDON_DIR / "runtime" / "python.exe"
_BUNDLED_MODEL_DIR = _ADDON_DIR / "model"
_BUNDLED_WORKER = _ADDON_DIR / "inference" / "worker.py"
IS_BUNDLED_RELEASE = (
    _BUNDLED_PYTHON.exists()
    and (_BUNDLED_MODEL_DIR / "model.onnx").exists()
    and (_BUNDLED_MODEL_DIR / "model_meta.json").exists()
    and _BUNDLED_WORKER.exists()
)

# Default paths: bundled release paths when packaged, or auto-detected repo paths in dev mode.
_REPO_ROOT = _ADDON_DIR.parent if (_ADDON_DIR.parent / "inference" / "worker.py").exists() else _ADDON_DIR

try:
    from . import timing_strip_hud as _timing_strip_hud
except ImportError:
    if str(_ADDON_DIR) not in sys.path:
        sys.path.insert(0, str(_ADDON_DIR))
    import timing_strip_hud as _timing_strip_hud


def _default_blender_paths():
    if IS_BUNDLED_RELEASE:
        return (
            str(_BUNDLED_PYTHON),
            str(_ADDON_DIR),
            str(_BUNDLED_MODEL_DIR / "model.onnx"),
            str(_BUNDLED_MODEL_DIR / "model_meta.json"),
        )
    for mdir in (
        _REPO_ROOT / "dist" / "model",
        _REPO_ROOT / "build" / "packaging_cache" / "exported_model_fp16",
        _REPO_ROOT / "build" / "packaging_cache" / "exported_model_fp32",
    ):
        if (mdir / "model.onnx").is_file() and (mdir / "model_meta.json").is_file():
            return ("python", str(_REPO_ROOT), str(mdir / "model.onnx"), str(mdir / "model_meta.json"))
    return (
        "python",
        str(_REPO_ROOT),
        r"checkpoints\full_100style_lafan_v2\best.pt",
        r"data\full_100style_lafan_v2.pt",
    )


DEFAULT_PYTHON_EXE, DEFAULT_PROJECT_DIR, DEFAULT_CKPT_PT, DEFAULT_DATA_PT = _default_blender_paths()

# Exact basis change from Blender Z-up (import_anim.bvh axis_forward=-Z, axis_up=Y) to BVH Y-up.
M_BL_TO_BVH = Matrix((
    (1.0,  0.0, 0.0),
    (0.0,  0.0, 1.0),
    (0.0, -1.0, 0.0),
))
M_BVH_TO_BL = M_BL_TO_BVH.transposed()

BODY_WEIGHT_SLIDERS = (
    ("spine_weight", "Hips & Spine"),
    ("head_weight", "Neck & Head"),
    ("left_arm_weight", "Left Arm"),
    ("right_arm_weight", "Right Arm"),
    ("left_leg_weight", "Left Leg"),
    ("right_leg_weight", "Right Leg"),
)

EFFECTOR_ITEMS = [
    ("head", "Head", "Pin or guide Head 3D position"),
    ("left_hand", "Left Hand", "Pin or guide Left Hand / Wrist 3D position"),
    ("right_hand", "Right Hand", "Pin or guide Right Hand / Wrist 3D position"),
    ("left_foot", "Left Foot", "Pin or guide Left Foot / Ankle 3D position"),
    ("right_foot", "Right Foot", "Pin or guide Right Foot / Ankle 3D position"),
]
EFFECTOR_LABELS = {k: lbl for k, lbl, _ in EFFECTOR_ITEMS}
HANDLE_MODE_ITEMS = [
    ("HOLD", "Static", "Reach toward the Empty's static 3D position across Start..End"),
    ("TRAJECTORY", "Trajectory", "Follow the Empty's animated 3D path across Start..End"),
]
HANDLE_EASE_ITEMS = [
    ("SMOOTH", "Smooth (S-Curve)", "Cosine ease-in/out with zero slope at start and peak"),
    ("LINEAR", "Linear", "Constant-rate linear ramp in and out"),
    ("EASE_IN", "Ease In (Quad)", "Slow start with snappier arrival into the handle"),
    ("EASE_OUT", "Ease Out (Quad)", "Fast grab with soft settle near the peak"),
    ("CUBIC", "Cubic (Steep S)", "Extra-soft entry/exit with sharper mid transition"),
]

# Continuous motion style axes (matches core/motion_style.py STYLE_AXIS_NAMES).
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
ALL_SLIDER_AXES = PRIMARY_MOTION_AXES + ADVANCED_MOTION_AXES

# Curated generic Motion Feel presets backed by high-SNR clusters in the v2 12D style space.
# Only each preset's defining axes are pinned; all other axes stay on Auto.
CURATED_FEEL_PRESETS = (
    ("None", "Auto (None)", "Unpin all axes — let keyframes and speed drive locomotion", {}),
    ("HappySkip", "Happy / Skip", "Light, buoyant skipping feel", {"bounce": 2.4, "foot_lift": 2.4, "crouch": 1.3, "arm_energy": 1.5, "arm_spread": -0.6}),
    ("Marching", "Marching", "Crisp, bent-arm pumping upright march", {"arm_energy": 2.4, "arm_spread": -1.4, "body_energy": 1.3, "foot_lift": 1.6, "torso_lean": -1.0, "step_size": -0.2}),
    ("HighKnees", "High Knees", "Exaggerated playful knee lift with relaxed arms", {"foot_lift": 2.5, "body_energy": 2.1, "arm_energy": 0.1, "arm_spread": 0.2, "crouch": 0.9, "step_size": 0.5}),
    ("HopBouncy", "Hop / Bouncy", "Springy, high-bounce short hops", {"bounce": 2.5, "body_energy": 1.2, "stiffness": 0.8, "step_size": -0.9}),
    ("ProudStrut", "Proud / Strut", "Chest-up, fluid confident strut", {"torso_lean": -1.4, "stiffness": -0.7, "arm_energy": 0.8, "sway": 1.2, "arm_spread": -0.4}),
    ("SwaggerLoose", "Swagger / Loose", "Loose shoulder roll and relaxed flow", {"sway": 2.2, "stiffness": -0.8, "torso_lean": -0.8, "step_size": 0.5, "arm_spread": 0.6}),
    ("AngryDrive", "Angry / Heavy Drive", "Aggressive arm drive and heavy planted feet", {"arm_energy": 2.1, "arm_spread": -0.5, "body_energy": 0.3, "foot_lift": -0.6, "bounce": -0.3, "stiffness": 0.4}),
    ("Depressed", "Depressed / Slumped", "Low energy, flat heavy shuffle", {"body_energy": -0.7, "arm_energy": -0.8, "bounce": -0.4, "foot_lift": -0.5, "torso_lean": 0.6}),
    ("OldHunched", "Old / Hunched", "Forward hunch with short careful steps", {"torso_lean": 2.5, "step_size": -0.6, "arm_energy": -0.9, "arm_spread": -1.5, "stance_width": -0.7, "body_energy": -0.6}),
    ("SneakyCrouch", "Sneaky / Crouched", "Deep crouched hips and forward stealth lean", {"crouch": -2.2, "torso_lean": 2.0, "arm_energy": -0.8, "body_energy": -0.4, "sway": -0.5}),
    ("TiptoeLight", "Tiptoe / Light", "Tall on-toes balance with quiet arms", {"crouch": 1.6, "stiffness": 0.4, "arm_energy": -0.5, "step_size": -0.2}),
    ("RoboticStiff", "Robotic / Stiff", "Rigid, short clipped mechanical steps", {"stiffness": 0.8, "sway": -0.8, "step_size": -1.0, "body_energy": -0.7, "foot_lift": -0.6, "bounce": -0.4, "arm_spread": -1.8}),
    ("WideHeavy", "Wide / Heavy Stance", "Broad, grounded wide-legged gait", {"stance_width": 2.4, "stiffness": 0.7, "arm_energy": -0.4, "body_energy": -0.5, "arm_spread": 0.8}),
    ("BigStrides", "Big Strides", "Long, deep lunging strides", {"step_size": 1.1, "body_energy": 0.6, "crouch": -0.9, "bounce": 1.2}),
    ("LimpLeft", "Limp (Favor Left)", "Asymmetric gait favoring the left leg", {"asymmetry": -0.6, "stiffness": 0.7, "foot_lift": -0.5, "body_energy": -0.5}),
    ("LimpRight", "Limp (Favor Right)", "Asymmetric gait favoring the right leg", {"asymmetry": 0.6, "stiffness": 0.7, "foot_lift": -0.5, "body_energy": -0.5}),
)
FEEL_ENUM_ITEMS = [(key, label, desc) for key, label, desc, _ in CURATED_FEEL_PRESETS]
FEEL_PRESET_MAP = {key: coords for key, _, _, coords in CURATED_FEEL_PRESETS}
_UPDATING_PRESET = False

UI_TAB_ITEMS = [
    ("POSES", "Poses", "Start, End, and In-Between pose armatures"),
    ("GUIDES", "Guides", "3D Effector Handles and Floor Path Curve"),
    ("FEEL", "Feel", "Curated Motion Feel presets and continuous sliders"),
    ("MAPPING", "Mapping", "Custom rig control mapping (retargeting scaffold)"),
    ("SETTINGS", "Settings", "Timing, sampling, model paths, and worker control"),
    ("ABOUT", "About", "Tool info, GitHub, Wiki, and Author contact links"),
]

_CUSTOM_ICONS = None
_CUSTOM_ICON_FILES = (
    ("github", "github.png"),
    ("wiki", "document-24.png"),
    ("linkedin", "linkedin-24.png"),
    ("bluesky", "bluesky.png"),
    ("about", "info-24.png"),
    ("logo", "ml_inbetweener.png"),
)


def _load_custom_icons() -> None:
    global _CUSTOM_ICONS
    _unload_custom_icons()
    icon_dir = next((d for d in (_ADDON_DIR / "icons", _REPO_ROOT / "icons") if d.is_dir()), None)
    if icon_dir is None:
        return
    pcol = bpy.utils.previews.new()
    for key, fname in _CUSTOM_ICON_FILES:
        fpath = icon_dir / fname
        if fpath.is_file():
            try:
                pcol.load(key, str(fpath), "IMAGE")
            except Exception:
                pass
    _CUSTOM_ICONS = pcol


def _unload_custom_icons() -> None:
    global _CUSTOM_ICONS
    if _CUSTOM_ICONS is not None:
        try:
            bpy.utils.previews.remove(_CUSTOM_ICONS)
        except Exception:
            pass
        _CUSTOM_ICONS = None


def _custom_icon_id(key: str) -> int:
    if _CUSTOM_ICONS is not None and key in _CUSTOM_ICONS:
        return int(_CUSTOM_ICONS[key].icon_id)
    return 0


class _WarmWorkerClient:
    """Manages a persistent background Python inference worker over line-delimited JSON."""

    def __init__(self):
        self.proc = None
        self.config = None  # (python_exe, project_dir)
        self.loaded_model_key = None
        self.status = "Idle"
        self._lock = threading.RLock()

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def needs_start(self, python_exe: str, project_dir: str) -> bool:
        return not (self.is_alive() and self.config == (str(python_exe), str(project_dir)))

    @staticmethod
    def _model_cache_key(model_payload: dict, device: str):
        return (json.dumps(model_payload, sort_keys=True), str(device or "auto").lower())

    def is_model_loaded(self, model_payload: dict, device: str = "auto") -> bool:
        return self.is_alive() and self.loaded_model_key == self._model_cache_key(model_payload, device)

    def stop(self) -> None:
        with self._lock:
            if self.proc is not None:
                try:
                    if self.proc.poll() is None and self.proc.stdin is not None:
                        self.proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                        self.proc.stdin.flush()
                        self.proc.wait(timeout=2.0)
                except Exception:
                    pass
                try:
                    if self.proc.poll() is None:
                        self.proc.terminate()
                        self.proc.wait(timeout=2.0)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            self.proc = None
            self.config = None
            self.loaded_model_key = None
            self.status = "Idle"

    def ensure_started(self, python_exe: str, project_dir: str) -> None:
        with self._lock:
            cfg = (str(python_exe), str(project_dir))
            if self.is_alive() and self.config == cfg:
                return
            self.stop()

            worker_script = Path(project_dir) / "inference" / "worker.py"
            if not worker_script.exists():
                raise FileNotFoundError(f"Missing worker script: {worker_script}")

            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            worker_env = os.environ.copy()
            if Path(python_exe).resolve() == _BUNDLED_PYTHON.resolve() if _BUNDLED_PYTHON.exists() else False:
                # Isolate bundled embeddable Python from any host PYTHONPATH / user site-packages.
                worker_env["PYTHONNOUSERSITE"] = "1"
                worker_env.pop("PYTHONPATH", None)
            self.proc = subprocess.Popen(
                [python_exe, "-u", str(worker_script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,  # Stream diagnostic logs live to Blender's System Console (zero deadlock).
                text=True,
                bufsize=1,
                cwd=str(project_dir),
                env=worker_env,
                creationflags=creation_flags,
            )
            self.config = cfg

            ready_line = self.proc.stdout.readline() if self.proc.stdout else ""
            if not ready_line:
                rc = self.proc.poll()
                self.stop()
                raise RuntimeError(f"Warm worker failed to start (exit={rc}). Check Python path & System Console.")
            ready = json.loads(ready_line)
            if ready.get("status") != "ready":
                self.stop()
                raise RuntimeError(f"Unexpected worker handshake: {ready}")
            if ready.get("dml_available"):
                self.status = "Ready (GPU)"
            elif ready.get("cuda_available"):
                self.status = "Ready (CUDA)"
            else:
                self.status = "Ready (CPU)"

    def preload(self, python_exe: str, project_dir: str, model_payload: dict, device: str = "auto") -> dict:
        with self._lock:
            dev = str(device or "auto").lower()
            resp = self.request(
                python_exe,
                project_dir,
                {"cmd": "preload", **model_payload, "device": dev},
            )
            self.loaded_model_key = self._model_cache_key(model_payload, dev)
            return resp

    def request(self, python_exe: str, project_dir: str, payload: dict) -> dict:
        with self._lock:
            self.ensure_started(python_exe, project_dir)
            try:
                self.proc.stdin.write(json.dumps(payload) + "\n")
                self.proc.stdin.flush()
                resp_line = self.proc.stdout.readline()
            except Exception:
                self.stop()
                raise
            if not resp_line:
                rc = self.proc.poll()
                self.stop()
                raise RuntimeError(f"Warm worker disconnected (exit={rc}). See System Console.")
            resp = json.loads(resp_line)
            if resp.get("status") == "error":
                raise RuntimeError(resp.get("error", "Unknown worker error"))
            if resp.get("device"):
                self.status = f"Warm ({str(resp['device']).upper()})"
            return resp


_WORKER = _WarmWorkerClient()
atexit.register(_WORKER.stop)


def _resolve_runtime_config(s):
    """Returns ``(python_exe, worker_dir, model_payload, error_msg)`` for bundled ONNX or developer mode."""
    if IS_BUNDLED_RELEASE and not getattr(s, "use_custom_paths", False):
        return (
            str(_BUNDLED_PYTHON),
            str(_ADDON_DIR),
            {"model_dir": str(_BUNDLED_MODEL_DIR)},
            None,
        )

    ckpt_path = _resolve_path(s.project_dir, s.ckpt_pt)
    if ckpt_path.is_dir() and (ckpt_path / "model.onnx").exists() and (ckpt_path / "model_meta.json").exists():
        return (s.python_exe, s.project_dir, {"model_dir": str(ckpt_path)}, None)
    if ckpt_path.suffix.lower() == ".onnx" and ckpt_path.exists():
        meta_path = _resolve_path(s.project_dir, s.data_pt)
        if meta_path.suffix.lower() != ".json" or not meta_path.exists():
            meta_path = ckpt_path.parent / "model_meta.json"
        if not meta_path.exists():
            return (s.python_exe, s.project_dir, {}, f"Missing model_meta.json for {ckpt_path}")
        return (
            s.python_exe,
            s.project_dir,
            {"model_onnx": str(ckpt_path), "meta_json": str(meta_path)},
            None,
        )

    data_pt = _resolve_path(s.project_dir, s.data_pt)
    if not data_pt.exists() or not ckpt_path.exists():
        return (
            s.python_exe,
            s.project_dir,
            {},
            f"Missing dataset or checkpoint:\n{data_pt}\n{ckpt_path}",
        )
    return (
        s.python_exe,
        s.project_dir,
        {"data_pt": str(data_pt), "ckpt_pt": str(ckpt_path)},
        None,
    )


def _resolve_out_bvh_path(s) -> Path:
    """Returns a writable BVH output path (avoids writing inside Blender's extension directory)."""
    if IS_BUNDLED_RELEASE and not getattr(s, "use_custom_paths", False):
        if s.save_bvh and bpy.data.filepath:
            out_dir = Path(bpy.data.filepath).resolve().parent
        else:
            out_dir = Path(tempfile.gettempdir()) / "ml_inbetweener"
    else:
        out_dir = Path(s.project_dir) / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "pred_blender.bvh"


def _ensure_worker_warm(s) -> bool:
    """Starts the persistent worker (if idle) and preloads model metadata + weights once."""
    python_exe, worker_dir, model_payload, err = _resolve_runtime_config(s)
    if err:
        s.last_status = "Set valid Model / Paths in Settings"
        return False
    device = s.worker_device.lower()
    if _WORKER.is_model_loaded(model_payload, device):
        return True
    try:
        resp = _WORKER.preload(python_exe, worker_dir, model_payload, device=device)
        s.last_status = f"Worker warm on {str(resp.get('device', '')).upper()} ({resp.get('elapsed_ms', 0):.0f}ms)"
        return True
    except Exception as exc:
        s.last_status = f"Worker error: {str(exc)[:100]}"
        return False


def _on_ui_tab_update(self, context):
    """Tab-switch callback (kept non-blocking; worker warms with progress popup on first Generate)."""
    return None


def _tag_view3d_redraw(context=None):
    """Requests a viewport redraw across all 3D View areas so GPU guides update immediately."""
    wm = getattr(context, "window_manager", None) if context is not None else getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _on_active_inbetween_update(self, context):
    """Selects the chosen In-Between pose in Object Mode and refreshes its viewport highlight."""
    if 0 <= self.active_inbetween_idx < len(self.inbetweens):
        arm = self.inbetweens[self.active_inbetween_idx].armature
        if arm is not None and arm.name in bpy.data.objects and context.mode == "OBJECT":
            try:
                bpy.ops.object.select_all(action="DESELECT")
                arm.select_set(True)
                context.view_layer.objects.active = arm
            except Exception:
                pass
    _tag_view3d_redraw(context)


def _on_active_handle_update(self, context):
    """Selects the chosen 3D Handle Empty in Object Mode and refreshes its viewport highlight."""
    if 0 <= self.active_handle_idx < len(self.handles):
        tgt = self.handles[self.active_handle_idx].target
        if tgt is not None and tgt.name in bpy.data.objects and context.mode == "OBJECT":
            try:
                bpy.ops.object.select_all(action="DESELECT")
                tgt.select_set(True)
                context.view_layer.objects.active = tgt
            except Exception:
                pass
    _tag_view3d_redraw(context)


def _on_guides_toggle_update(self, context):
    _tag_view3d_redraw(context)


def _make_auto_pin_cb(pin_prop_name: str):
    """Automatically pins a motion axis whenever the animator drags its slider."""
    def _cb(self, context):
        if not _UPDATING_PRESET and not getattr(self, pin_prop_name):
            setattr(self, pin_prop_name, True)
    return _cb


def _apply_preset_to_settings(settings, preset_key: str) -> None:
    """Applies a curated Motion Feel preset, pinning only its defining axes and leaving others Auto."""
    global _UPDATING_PRESET
    _UPDATING_PRESET = True
    try:
        coords = FEEL_PRESET_MAP.get(preset_key, {})
        for axis_key, _, _ in ALL_SLIDER_AXES:
            if axis_key in coords:
                setattr(settings, axis_key, max(-2.5, min(2.5, float(coords[axis_key]))))
                setattr(settings, f"use_{axis_key}", True)
            else:
                setattr(settings, axis_key, 0.0)
                setattr(settings, f"use_{axis_key}", False)

        if "step_size" in coords:
            settings.step_size = max(-2.5, min(2.5, float(coords["step_size"])))
            settings.step_mode = "SIZE"
        else:
            settings.step_size = 0.0
            settings.step_mode = "AUTO"
    finally:
        _UPDATING_PRESET = False


def _on_style_preset_update(self, context):
    if not _UPDATING_PRESET:
        _apply_preset_to_settings(self, self.style)


def _is_armature(self, obj):
    return obj is not None and obj.type == "ARMATURE"


def _is_curve(self, obj):
    return obj is not None and obj.type == "CURVE"


def _find_scene_fcurve(scene, data_path: str):
    """Finds a Scene F-Curve by data_path across Blender 3.6-4.3 and 4.4+/5.0 Slotted Actions."""
    ad = scene.animation_data
    if ad is None or ad.action is None:
        return None
    action = ad.action
    if hasattr(action, "layers") and hasattr(action, "slots"):
        slot = getattr(ad, "action_slot", None) or next(
            (sl for sl in action.slots if sl.target_id_type == "SCENE"), None
        )
        if slot is not None and len(action.layers) > 0 and len(action.layers[0].strips) > 0:
            cbag = action.layers[0].strips[0].channelbag(slot)
            if cbag is not None:
                return cbag.fcurves.find(data_path)
        return None
    return action.fcurves.find(data_path)


def _estimate_path_clip_range(settings, curve_len_m: float = None):
    """Returns inclusive (clip_start, clip_end) matching Generate & the 3D Path Ribbon."""
    c_start = max(1, int(settings.clip_start))
    if not settings.auto_duration:
        c_end = max(c_start + 15, int(settings.clip_end))
        return c_start, c_end
    active_markers = [m for m in getattr(settings, "path_markers", ()) if bool(getattr(m, "enabled", True))]
    extra_hold = sum(max(0, int(getattr(m, "hold_frames", 0))) for m in active_markers)
    min_end_rel = (
        max(int(m.frame) + max(0, int(getattr(m, "hold_frames", 0))) for m in active_markers) - c_start + 12
        if active_markers
        else 0
    )
    if curve_len_m is not None and curve_len_m > 0.05:
        travel_f = max(24, int(round((float(curve_len_m) / 1.15) * 30.0 * float(settings.duration_scale))))
        est_frames = max(24, min(1200, max(travel_f + extra_hold, min_end_rel)))
        return c_start, c_start + est_frames - 1
    gen_obj = bpy.data.objects.get("Generated_Motion")
    if gen_obj is not None and _OVERLAY_CACHE["frame_end"] >= _OVERLAY_CACHE["frame_start"]:
        est_frames = max(16, int(_OVERLAY_CACHE["frame_end"] - _OVERLAY_CACHE["frame_start"] + 1))
        est_frames = min(1200, max(est_frames, min_end_rel))
        return c_start, c_start + est_frames - 1
    base_end = max(c_start + 15, int(settings.clip_end))
    if extra_hold > 0 or min_end_rel > 0:
        base_end = max(base_end, c_start + max((base_end - c_start + 1) + extra_hold, min_end_rel) - 1)
    return c_start, base_end


def _build_path_marker_knots(markers, clip_start: int, clip_end: int):
    """Builds sorted (frames, progress_u, seg_is_linear) knots with automatic Start=0% and End=100% anchors."""
    c0, c1 = int(clip_start), max(int(clip_start) + 1, int(clip_end))
    active = []
    for m in markers:
        if not bool(getattr(m, "enabled", True)):
            continue
        f0 = max(c0 + 1, min(c1 - 1, int(m.frame)))
        u = max(0.0, min(1.0, float(m.progress)))
        hold = max(0, int(getattr(m, "hold_frames", 0)))
        is_lin = str(getattr(m, "ease", "SMOOTH")) == "LINEAR"
        active.append((f0, u, hold, is_lin))
    active.sort(key=lambda item: (item[0], item[1]))

    xs = [float(c0)]
    ys = [0.0]
    seg_linear = []
    for f0, u, hold, is_lin in active:
        if f0 > xs[-1] + 0.5:
            xs.append(float(f0))
            ys.append(u)
            seg_linear.append(is_lin)
        else:
            ys[-1] = u
        f1 = min(c1 - 1, f0 + hold)
        if f1 > xs[-1] + 0.5:
            xs.append(float(f1))
            ys.append(u)
            seg_linear.append(True)  # Flat hold plateau

    if float(c1) > xs[-1] + 0.5:
        xs.append(float(c1))
        ys.append(1.0)
        seg_linear.append(False)
    else:
        ys[-1] = 1.0
    return xs, ys, seg_linear


def _pchip_slopes_1d(xs: list, ys: list) -> list:
    """Fritsch-Carlson monotone cubic slopes (exact zero slope at hold corners & extrema; zero overshoot)."""
    k = len(xs)
    if k < 2:
        return [0.0] * k
    hk = [xs[i + 1] - xs[i] for i in range(k - 1)]
    mk = [(ys[i + 1] - ys[i]) / max(hk[i], 1e-8) for i in range(k - 1)]
    if k == 2:
        return [mk[0], mk[0]]

    slopes = [0.0] * k
    for i in range(1, k - 1):
        m0, m1 = mk[i - 1], mk[i]
        if m0 * m1 > 0.0:
            w1 = 2.0 * hk[i] + hk[i - 1]
            w2 = hk[i] + 2.0 * hk[i - 1]
            slopes[i] = (w1 + w2) / (w1 / m0 + w2 / m1)

    def _edge_slope(h0: float, h1: float, m0: float, m1: float) -> float:
        d = ((2.0 * h0 + h1) * m0 - h0 * m1) / max(h0 + h1, 1e-8)
        if (d > 0.0) != (m0 > 0.0) or abs(m0) < 1e-12:
            return 0.0
        if ((m0 > 0.0) != (m1 > 0.0)) and abs(d) > abs(3.0 * m0):
            return 3.0 * m0
        return d

    slopes[0] = _edge_slope(hk[0], hk[1], mk[0], mk[1])
    slopes[-1] = _edge_slope(hk[-1], hk[-2], mk[-1], mk[-2])
    return slopes


def _eval_path_markers_at_frame(xs: list, ys: list, slopes: list, seg_linear: list, frame_val: float) -> float:
    """Evaluates monotone PCHIP / linear pacing curve at a single frame, clamped to [0, 1]."""
    if frame_val <= xs[0]:
        return max(0.0, min(1.0, ys[0]))
    if frame_val >= xs[-1]:
        return max(0.0, min(1.0, ys[-1]))
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= frame_val:
            lo = mid
        else:
            hi = mid
    h = max(xs[hi] - xs[lo], 1e-8)
    t = (frame_val - xs[lo]) / h
    if seg_linear[lo]:
        val = ys[lo] + t * (ys[hi] - ys[lo])
    else:
        t2 = t * t
        t3 = t2 * t
        val = (
            (2.0 * t3 - 3.0 * t2 + 1.0) * ys[lo]
            + (t3 - 2.0 * t2 + t) * h * slopes[lo]
            + (-2.0 * t3 + 3.0 * t2) * ys[hi]
            + (t3 - t2) * h * slopes[hi]
        )
    return max(0.0, min(1.0, float(val)))


def _has_active_path_markers(settings) -> bool:
    return any(bool(m.enabled) for m in getattr(settings, "path_markers", ()))


def _sample_progress_fcurve(
    scene,
    settings,
    frame_start=None,
    frame_end=None,
    full_range=None,
    curve_len_m=None,
):
    """Evaluates Path Timing Markers (monotone PCHIP) or legacy keyframed path_progress F-Curve."""
    if _has_active_path_markers(settings):
        if full_range is not None:
            c0, c1 = int(full_range[0]), int(full_range[1])
        else:
            c0, c1 = _estimate_path_clip_range(settings, curve_len_m=curve_len_m)
        xs, ys, seg_lin = _build_path_marker_knots(settings.path_markers, c0, c1)
        slopes = _pchip_slopes_1d(xs, ys)
        s0 = c0 if frame_start is None else int(frame_start)
        s1 = c1 if frame_end is None else int(frame_end)
        return [round(_eval_path_markers_at_frame(xs, ys, slopes, seg_lin, float(f)), 5) for f in range(s0, s1 + 1)]

    fc = _find_scene_fcurve(scene, "inbetweener_settings.path_progress")
    if fc is None or len(fc.keyframe_points) < 2:
        return None
    if frame_start is not None and frame_end is not None:
        return [round(float(fc.evaluate(f)), 5) for f in range(int(frame_start), int(frame_end) + 1)]
    if not settings.auto_duration:
        c0 = max(1, int(settings.clip_start))
        c1 = max(c0 + 15, int(settings.clip_end))
        return [round(float(fc.evaluate(f)), 5) for f in range(c0, c1 + 1)]
    t0, t1 = fc.range()
    if t1 <= t0:
        return None
    return [round(float(fc.evaluate(t0 + (t1 - t0) * i / 127.0)), 5) for i in range(128)]


def _sample_scene_fcurve(scene, prop_name: str, frame_start: int, frame_end: int):
    fc = _find_scene_fcurve(scene, f"inbetweener_settings.{prop_name}")
    if fc is None or len(fc.keyframe_points) < 2:
        return None
    return [round(float(fc.evaluate(f)), 4) for f in range(int(frame_start), int(frame_end) + 1)]


def _count_style_fcurves(scene) -> int:
    props = [k for k, _, _ in ALL_SLIDER_AXES] + ["step_size"]
    return sum(
        1
        for p in props
        if (fc := _find_scene_fcurve(scene, f"inbetweener_settings.{p}")) is not None
        and len(fc.keyframe_points) >= 2
    )


def _build_foot_ik_weights_payload(scene, settings, frame_start=None, frame_end=None):
    """Samples the keyable Foot-Lock IK weight F-Curve over [frame_start..frame_end] (or scalar weight)."""
    if frame_start is not None and frame_end is not None:
        f0, f1 = int(frame_start), int(frame_end)
    elif not settings.auto_duration:
        f0 = max(1, int(settings.clip_start))
        f1 = max(f0 + 15, int(settings.clip_end))
    else:
        f0 = max(1, int(settings.clip_start))
        fc_ik = _find_scene_fcurve(scene, "inbetweener_settings.foot_ik_weight")
        max_key = int(fc_ik.range()[1]) + 1 if (fc_ik is not None and len(fc_ik.keyframe_points) >= 2) else 0
        f1 = min(f0 + 1199, max(int(scene.frame_end), max_key, f0 + 300))

    fc = _find_scene_fcurve(scene, "inbetweener_settings.foot_ik_weight")
    if fc is not None and len(fc.keyframe_points) >= 1:
        return [round(max(0.0, min(1.0, float(fc.evaluate(f)))), 4) for f in range(f0, f1 + 1)]
    scalar_w = max(0.0, min(1.0, float(getattr(settings, "foot_ik_weight", 1.0))))
    if scalar_w < 0.9999:
        return [round(scalar_w, 4)]
    return None


def _build_style_controls_payload(scene, settings, frame_start=None, frame_end=None) -> dict:
    """Packs current Motion Feel sliders plus any keyframed per-frame F-Curves."""
    if frame_start is not None and frame_end is not None:
        f0, f1 = int(frame_start), int(frame_end)
    elif not settings.auto_duration:
        f0 = max(1, int(settings.clip_start))
        f1 = max(f0 + 15, int(settings.clip_end))
    else:
        f0 = max(1, int(settings.clip_start))
        max_key = 0
        for p in [k for k, _, _ in ALL_SLIDER_AXES] + [f"use_{k}" for k, _, _ in ALL_SLIDER_AXES] + ["step_size"]:
            fc = _find_scene_fcurve(scene, f"inbetweener_settings.{p}")
            if fc is not None and len(fc.keyframe_points) >= 2:
                max_key = max(max_key, int(fc.range()[1]) + 1)
        f1 = min(f0 + 1199, max(int(scene.frame_end), max_key, f0 + 300))

    controls = {}
    for axis_key, _, _ in ALL_SLIDER_AXES:
        entry = {
            "enabled": bool(getattr(settings, f"use_{axis_key}")),
            "value": float(getattr(settings, axis_key)),
        }
        val_curve = _sample_scene_fcurve(scene, axis_key, f0, f1)
        en_curve = _sample_scene_fcurve(scene, f"use_{axis_key}", f0, f1)
        if val_curve is not None:
            entry["values"] = val_curve
        if en_curve is not None:
            entry["enabled_values"] = [1 if v >= 0.5 else 0 for v in en_curve]
        controls[axis_key] = entry

    if settings.step_mode == "SIZE":
        step_curve = _sample_scene_fcurve(scene, "step_size", f0, f1)
        if step_curve is not None:
            controls["step_size"] = {
                "enabled": True,
                "value": float(settings.step_size),
                "values": step_curve,
            }
    return controls


def sample_blender_curve_bvh(context, curve_obj) -> dict:
    """Samples a Blender Curve's world XZ path (BVH Y-up meters), per-point radius, and Ctrl+T tilt (rad)."""
    if getattr(curve_obj, "mode", "OBJECT") == "EDIT":
        curve_obj.update_from_editmode()
    curve_eval = curve_obj.evaluated_get(context.evaluated_depsgraph_get())
    mat = curve_eval.matrix_world
    splines = curve_eval.data.splines
    if len(splines) == 0:
        return {"points_xz_m": [], "radii": [], "tilts_rad": []}

    spline = splines.active or splines[0]
    world_pts = []
    radii = []
    tilts = []

    if spline.type == "BEZIER" and len(spline.bezier_points) >= 2:
        bpts = spline.bezier_points
        res = max(2, int(spline.resolution_u), int(getattr(curve_eval.data, "resolution_u", 12)))
        pairs = [(bpts[i], bpts[i + 1]) for i in range(len(bpts) - 1)]
        if spline.use_cyclic_u:
            pairs.append((bpts[-1], bpts[0]))
        for seg_idx, (p0, p1) in enumerate(pairs):
            seg = geometry.interpolate_bezier(p0.co, p0.handle_right, p1.handle_left, p1.co, res + 1)
            r0, r1 = float(p0.radius), float(p1.radius)
            t0, t1 = float(p0.tilt), float(p1.tilt)
            start_k = 0 if seg_idx == 0 else 1
            for k in range(start_k, len(seg)):
                alpha = k / float(res)
                world_pts.append(mat @ seg[k])
                radii.append(r0 + alpha * (r1 - r0))
                tilts.append(t0 + alpha * (t1 - t0))
    else:
        mesh = curve_eval.to_mesh()
        try:
            world_pts = [mat @ v.co for v in mesh.vertices]
            radii = [1.0] * len(world_pts)
            tilts = [0.0] * len(world_pts)
        finally:
            curve_eval.to_mesh_clear()

    points_xz_m = []
    for wp in world_pts:
        bvh_p = M_BL_TO_BVH @ wp
        points_xz_m.append([round(float(bvh_p.x), 5), round(float(bvh_p.z), 5)])
    return {
        "points_xz_m": points_xz_m,
        "radii": [round(r, 4) for r in radii],
        "tilts_rad": [round(t, 5) for t in tilts],
    }


def _resolve_path(project_dir: str, rel_or_abs: str) -> Path:
    path = Path(rel_or_abs)
    return path if path.is_absolute() else (Path(project_dir) / path)


def _import_bvh(context, filepath: Path, name: str, stick: bool = False):
    """Imports a 100STYLE-scale BVH into Blender with consistent axis conversion."""
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.import_anim.bvh(
        filepath=str(filepath),
        global_scale=0.01,
        axis_forward="-Z",
        axis_up="Y",
        use_fps_scale=False,
        update_scene_fps=False,
        update_scene_duration=False,
    )
    obj = context.active_object
    obj.name = name
    obj.show_in_front = True
    if stick:
        obj.data.display_type = "STICK"
    return obj


def _group_weight_for_bone(owner, bone_name: str, prefix: str = "") -> float:
    """Maps a bone name to its corresponding body-group weight slider."""
    low = bone_name.lower()
    if "neck" in low or "head" in low:
        return float(getattr(owner, f"{prefix}head_weight"))
    is_left, is_right = "left" in low, "right" in low
    is_arm = any(k in low for k in ("collar", "shoulder", "arm", "elbow", "wrist", "hand"))
    is_leg = any(k in low for k in ("hip", "thigh", "upleg", "knee", "ankle", "foot", "toe")) and low != "hips"
    if is_arm and (is_left or is_right):
        return float(getattr(owner, f"{prefix}{'left' if is_left else 'right'}_arm_weight"))
    if is_leg and (is_left or is_right):
        return float(getattr(owner, f"{prefix}{'left' if is_left else 'right'}_leg_weight"))
    return float(getattr(owner, f"{prefix}spine_weight"))


def extract_armature_pose_bvh(context, arm_obj) -> dict:
    """Extracts world root position (BVH Y-up meters) and per-bone BVH local 3x3 rotation matrices."""
    arm_eval = arm_obj.evaluated_get(context.evaluated_depsgraph_get())
    arm_rot_bl = arm_eval.matrix_world.to_quaternion().to_matrix()

    root_pb = next((pb for pb in arm_eval.pose.bones if pb.parent is None), None)
    if root_pb is None:
        raise RuntimeError(f"Armature '{arm_obj.name}' has no root bone.")

    root_pos_bvh_m = M_BL_TO_BVH @ (arm_eval.matrix_world @ root_pb.head)
    max_y = max(abs(b.head_local.y) for b in arm_eval.data.bones)
    max_z = max(abs(b.head_local.z) for b in arm_eval.data.bones)
    arm_local_is_yup = max_y >= max_z

    world_rot_bvh = {}
    for pb in arm_eval.pose.bones:
        pose_rot = pb.matrix.to_3x3().to_quaternion().to_matrix()
        rest_rot = pb.bone.matrix_local.to_3x3().to_quaternion().to_matrix()
        delta_arm = pose_rot @ rest_rot.transposed()
        if arm_local_is_yup:
            world_rot_bvh[pb.name] = M_BL_TO_BVH @ arm_rot_bl @ delta_arm
        else:
            world_rot_bvh[pb.name] = M_BL_TO_BVH @ (arm_rot_bl @ delta_arm) @ M_BVH_TO_BL

    local_rots_json = {}
    for pb in arm_eval.pose.bones:
        local_m = world_rot_bvh[pb.name] if pb.parent is None else (world_rot_bvh[pb.parent.name].transposed() @ world_rot_bvh[pb.name])
        local_rots_json[pb.name] = [[float(v) for v in row] for row in local_m]

    return {
        "root_pos_m": [float(root_pos_bvh_m.x), float(root_pos_bvh_m.y), float(root_pos_bvh_m.z)],
        "local_rots": local_rots_json,
    }


def _get_action_fcurves(arm_obj, action_name: str, clear: bool = True):
    """Gets (and optionally clears) an Action's F-Curves across Blender 3.6-4.3 and 4.4+/5.0 Slotted Actions."""
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    action = (
        arm_obj.animation_data.action
        if (not clear and arm_obj.animation_data.action is not None)
        else bpy.data.actions.get(action_name)
    )
    if action is None:
        action = bpy.data.actions.new(action_name)
    arm_obj.animation_data.action = action

    # Blender 4.4+ / 5.0 Slotted Actions API.
    if hasattr(action, "layers") and hasattr(action, "slots"):
        slot = getattr(arm_obj.animation_data, "action_slot", None)
        if slot is None:
            slot = next((sl for sl in action.slots if sl.target_id_type == "OBJECT"), None)
            if slot is None:
                slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)
            arm_obj.animation_data.action_slot = slot
        layer = action.layers[0] if len(action.layers) > 0 else action.layers.new("Layer")
        strip = layer.strips[0] if len(layer.strips) > 0 else layer.strips.new(type="KEYFRAME")
        cbag = strip.channelbag(slot, ensure=True)
        if clear:
            cbag.fcurves.clear()
        return cbag.fcurves

    # Classic Blender 3.6 - 4.3 Actions API.
    if clear:
        for fc in list(action.fcurves):
            action.fcurves.remove(fc)
    return action.fcurves


def _can_reuse_armature(arm_obj, joint_names) -> bool:
    if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.pose is None:
        return False
    pose_bones = arm_obj.pose.bones
    return all(name in pose_bones for name in joint_names)


def _get_armature_frame_range(arm_obj, fallback_start: int, fallback_end: int):
    fcurves = _get_action_fcurves(arm_obj, f"{arm_obj.name}_Action", clear=False)
    fc = next((c for c in fcurves if len(c.keyframe_points) >= 2), None)
    if fc is not None:
        r0, r1 = fc.range()
        return int(round(r0)), int(round(r1))
    return int(fallback_start), int(fallback_end)


def _splice_fcurve_range(fc, keep_start: int, keep_end: int, new_values, negate_after: bool = False) -> None:
    """Replaces keys inside [keep_start, keep_end] while preserving outside keys cleanly."""
    n_old = len(fc.keyframe_points)
    kept_pairs = []
    if n_old > 0:
        old_co = [0.0] * (2 * n_old)
        fc.keyframe_points.foreach_get("co", old_co)
        for i in range(n_old):
            x, y = old_co[2 * i], old_co[2 * i + 1]
            if x < keep_start - 0.5:
                kept_pairs.append((x, y))
            elif x > keep_end + 0.5:
                kept_pairs.append((x, -y if negate_after else y))

    new_pairs = [(float(keep_start + idx), float(val)) for idx, val in enumerate(new_values)]
    merged = sorted(kept_pairs + new_pairs, key=lambda p: p[0])
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(merged))
    flat = [0.0] * (2 * len(merged))
    flat[0::2] = [p[0] for p in merged]
    flat[1::2] = [p[1] for p in merged]
    fc.keyframe_points.foreach_set("co", flat)
    fc.update()


def bake_motion_to_armature(
    context,
    arm_obj,
    motion_data: dict,
    span_start: int = 1,
    keep_start: int = None,
    keep_end: int = None,
) -> None:
    """Bakes or splices BVH-space root positions and local WXYZ quaternions into Blender F-Curves.

    When keep_start/keep_end are omitted, resets the Action and bakes frames 1..N.
    When keep_start/keep_end are provided, splices only [keep_start, keep_end] in-place while
    preserving quaternion hemisphere continuity at both seams.
    """
    joint_names = motion_data["joint_names"]
    root_pos_list = motion_data["root_pos_m"]
    local_quats_list = motion_data["local_quats_wxyz"]
    num_frames = len(root_pos_list)
    if num_frames == 0:
        return

    is_splice = keep_start is not None and keep_end is not None
    if not is_splice:
        keep_start = span_start
        keep_end = span_start + num_frames - 1
    slice_lo = max(0, int(keep_start) - int(span_start))
    slice_hi = min(num_frames, int(keep_end) - int(span_start) + 1)
    keep_len = slice_hi - slice_lo
    if keep_len <= 0:
        return

    fcurves = _get_action_fcurves(arm_obj, f"{arm_obj.name}_Action", clear=not is_splice)

    arm_mat_world = arm_obj.matrix_world.copy()
    arm_mat_inv = arm_mat_world.inverted()
    arm_rot_bl_T = arm_mat_world.to_quaternion().to_matrix().transposed()
    max_y = max(abs(b.head_local.y) for b in arm_obj.data.bones)
    max_z = max(abs(b.head_local.z) for b in arm_obj.data.bones)
    arm_local_is_yup = max_y >= max_z

    frames_1based = [float(keep_start + f) for f in range(keep_len)]
    coords_buf = [0.0] * (2 * keep_len)
    coords_buf[0::2] = frames_1based

    def _write_or_splice(data_path: str, idx: int, values, negate_after: bool = False) -> None:
        if is_splice:
            fc = fcurves.find(data_path, index=idx) or fcurves.new(data_path=data_path, index=idx)
            _splice_fcurve_range(fc, int(keep_start), int(keep_end), values, negate_after=negate_after)
        else:
            fc = fcurves.new(data_path=data_path, index=idx)
            fc.keyframe_points.add(keep_len)
            coords_buf[1::2] = values
            fc.keyframe_points.foreach_set("co", coords_buf)
            fc.update()

    # Precompute constant left/right conjugation quaternions per bone for exact, zero-matrix frame baking.
    for j_idx, bone_name in enumerate(joint_names):
        pb = arm_obj.pose.bones.get(bone_name)
        if pb is None:
            continue
        pb.rotation_mode = "QUATERNION"
        rest_rot = pb.bone.matrix_local.to_3x3().to_quaternion().to_matrix()
        rest_rot_T = rest_rot.transposed()

        if pb.parent is None:
            rest_head = pb.bone.head_local.copy()
            loc_x, loc_y, loc_z = [0.0] * keep_len, [0.0] * keep_len, [0.0] * keep_len
            for k, f in enumerate(range(slice_lo, slice_hi)):
                rp = root_pos_list[f]
                arm_pos = arm_mat_inv @ (M_BVH_TO_BL @ Vector((rp[0], rp[1], rp[2])))
                pb_loc = rest_rot_T @ (arm_pos - rest_head)
                loc_x[k], loc_y[k], loc_z[k] = pb_loc.x, pb_loc.y, pb_loc.z
            loc_path = f'pose.bones["{bone_name}"].location'
            _write_or_splice(loc_path, 0, loc_x)
            _write_or_splice(loc_path, 1, loc_y)
            _write_or_splice(loc_path, 2, loc_z)

            left_m = rest_rot_T @ arm_rot_bl_T @ M_BVH_TO_BL
            right_m = rest_rot if arm_local_is_yup else (M_BL_TO_BVH @ rest_rot)
        else:
            left_m = rest_rot_T if arm_local_is_yup else (rest_rot_T @ M_BVH_TO_BL)
            right_m = rest_rot if arm_local_is_yup else (M_BL_TO_BVH @ rest_rot)

        q_left = left_m.to_quaternion()
        q_right = right_m.to_quaternion()

        rot_path = f'pose.bones["{bone_name}"].rotation_quaternion'
        prev_q = None
        rot_fcs = [fcurves.find(rot_path, index=i) for i in range(4)] if is_splice else []
        if is_splice and all(fc is not None and len(fc.keyframe_points) > 0 for fc in rot_fcs):
            if keep_start > int(round(rot_fcs[0].range()[0])):
                prev_q = Quaternion([fc.evaluate(keep_start - 1) for fc in rot_fcs])

        qw, qx, qy, qz = [0.0] * keep_len, [0.0] * keep_len, [0.0] * keep_len, [0.0] * keep_len
        for k, f in enumerate(range(slice_lo, slice_hi)):
            q_bvh = Quaternion(local_quats_list[f][j_idx])
            q = q_left @ q_bvh @ q_right
            if prev_q is not None and q.dot(prev_q) < 0.0:
                q.negate()
            prev_q = q
            qw[k], qx[k], qy[k], qz[k] = q.w, q.x, q.y, q.z

        negate_after = False
        if is_splice and prev_q is not None and all(fc is not None and len(fc.keyframe_points) > 0 for fc in rot_fcs):
            if keep_end < int(round(rot_fcs[0].range()[1])):
                q_after = Quaternion([fc.evaluate(keep_end + 1) for fc in rot_fcs])
                negate_after = prev_q.dot(q_after) < 0.0

        _write_or_splice(rot_path, 0, qw, negate_after=negate_after)
        _write_or_splice(rot_path, 1, qx, negate_after=negate_after)
        _write_or_splice(rot_path, 2, qy, negate_after=negate_after)
        _write_or_splice(rot_path, 3, qz, negate_after=negate_after)

    arm_obj.update_tag()


# --- Target Rig Mapping & Retargeting Bridge ---

_MAPPING_GROUPS = (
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

_LIMB_UI_SPEC = (
    ("left_arm", "Left Arm", "Hand IK", "Elbow Pole", "map_left_arm_mode", "map_left_arm_ik", "map_left_arm_pole"),
    ("right_arm", "Right Arm", "Hand IK", "Elbow Pole", "map_right_arm_mode", "map_right_arm_ik", "map_right_arm_pole"),
    ("left_leg", "Left Leg", "Foot IK", "Knee Pole", "map_left_leg_mode", "map_left_leg_ik", "map_left_leg_pole"),
    ("right_leg", "Right Leg", "Foot IK", "Knee Pole", "map_right_leg_mode", "map_right_leg_ik", "map_right_leg_pole"),
)


def _get_retarget_module(s=None):
    """Imports shared pure-NumPy inference.retarget from bundled addon or dev project dir."""
    candidates = [_ADDON_DIR, _REPO_ROOT]
    if s is not None and getattr(s, "project_dir", ""):
        candidates.append(Path(s.project_dir))
    for root in candidates:
        if (root / "inference" / "retarget.py").exists():
            root_str = str(root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            break
    from inference import retarget as retarget_mod
    return retarget_mod


def _collect_rig_rest_transforms_bvh(arm_obj, use_current_pose: bool = False):
    """Collects world head positions & orthonormalized 3x3 rotations in BVH Y-up meters."""
    mat_w = arm_obj.matrix_world
    rot_w = mat_w.to_quaternion().to_matrix()
    rest_pos = {}
    rest_rot = {}
    if use_current_pose:
        arm_eval = arm_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mat_w = arm_eval.matrix_world
        rot_w = mat_w.to_quaternion().to_matrix()
        for pb in arm_eval.pose.bones:
            p_bvh = M_BL_TO_BVH @ (mat_w @ pb.head)
            r_bvh = M_BL_TO_BVH @ (rot_w @ pb.matrix.to_3x3().to_quaternion().to_matrix())
            rest_pos[pb.name] = [float(p_bvh.x), float(p_bvh.y), float(p_bvh.z)]
            rest_rot[pb.name] = [[float(r_bvh[r][c]) for c in range(3)] for r in range(3)]
    else:
        for b in arm_obj.data.bones:
            p_bvh = M_BL_TO_BVH @ (mat_w @ b.head_local)
            r_bvh = M_BL_TO_BVH @ (rot_w @ b.matrix_local.to_3x3().to_quaternion().to_matrix())
            rest_pos[b.name] = [float(p_bvh.x), float(p_bvh.y), float(p_bvh.z)]
            rest_rot[b.name] = [[float(r_bvh[r][c]) for c in range(3)] for r in range(3)]
    return rest_pos, rest_rot


def _collect_rig_ik_props(arm_obj) -> dict:
    """Reads numeric/bool custom properties on pose bones related to IK/FK switches."""
    out = {}
    for pb in arm_obj.pose.bones:
        props = {}
        for k in pb.keys():
            kl = str(k).lower()
            if any(w in kl for w in ("ik", "fk", "pole", "spine")):
                v = pb[k]
                if isinstance(v, (int, float, bool)):
                    props[str(k)] = float(v)
        if props:
            out[pb.name] = props
    return out


def _ensure_mapping_rows(s) -> None:
    """Ensures s.rig_mappings contains one row per canonical 23-joint entry."""
    rt = _get_retarget_module(s)
    existing = {item.canonical_bone for item in s.rig_mappings}
    for jname in rt.CANONICAL_JOINTS:
        if jname not in existing:
            item = s.rig_mappings.add()
            item.canonical_bone = jname


def _get_mapping_item(s, canonical_name: str):
    for item in s.rig_mappings:
        if item.canonical_bone == canonical_name:
            return item
    return None


def _apply_mapping_profile_to_settings(s, profile: dict) -> None:
    """Populates Blender UI mapping properties from a portable retarget profile dict."""
    _ensure_mapping_rows(s)
    s.mapping_template = str(profile.get("template", "Custom"))
    s.mapping_split_controls = bool(profile.get("split_deform_control", False))
    read_map = profile.get("read_map", {})
    write_map = profile.get("write_map", read_map)
    for item in s.rig_mappings:
        cname = item.canonical_bone
        item.read_bone = str(read_map.get(cname, ""))
        item.write_bone = str(write_map.get(cname, item.read_bone))

    limb_modes = profile.get("limb_modes", {})
    ik_controls = profile.get("ik_controls", {})
    for limb, _, _, _, mode_prop, ik_prop, pole_prop in _LIMB_UI_SPEC:
        setattr(s, mode_prop, "IK" if str(limb_modes.get(limb, "FK")).upper() == "IK" else "FK")
        ctl = ik_controls.get(limb, {})
        setattr(s, ik_prop, str(ctl.get("target", "")))
        setattr(s, pole_prop, str(ctl.get("pole", "")))

    s.mapping_rig_props_json = json.dumps(profile.get("rig_prop_overrides", []))


def _build_mapping_profile_from_settings(s) -> dict:
    """Builds a portable retarget profile dict from current Blender UI mapping properties."""
    read_map = {}
    write_map = {}
    for item in s.rig_mappings:
        if item.read_bone:
            read_map[item.canonical_bone] = item.read_bone
        wb = item.write_bone if s.mapping_split_controls else item.read_bone
        if wb:
            write_map[item.canonical_bone] = wb
    limb_modes = {}
    ik_controls = {}
    for limb, _, _, _, mode_prop, ik_prop, pole_prop in _LIMB_UI_SPEC:
        limb_modes[limb] = str(getattr(s, mode_prop, "FK")).upper()
        ik_controls[limb] = {
            "target": str(getattr(s, ik_prop, "")),
            "pole": str(getattr(s, pole_prop, "")),
        }
    try:
        overrides = json.loads(s.mapping_rig_props_json) if s.mapping_rig_props_json else []
    except Exception:
        overrides = []
    return {
        "template": s.mapping_template or "Custom",
        "split_deform_control": bool(s.mapping_split_controls),
        "read_map": read_map,
        "write_map": write_map,
        "limb_modes": limb_modes,
        "ik_controls": ik_controls,
        "rig_prop_overrides": overrides,
    }


def _calibrate_target_rig_from_settings(s):
    """Computes RigCalibration for s.target_rig and refreshes s.mapping_status badge."""
    arm = s.target_rig
    if arm is None or arm.type != "ARMATURE":
        s.mapping_status = "Assign a Target Rig"
        return None
    rt = _get_retarget_module(s)
    profile = _build_mapping_profile_from_settings(s)
    if s.mapping_use_custom_tpose and s.mapping_custom_tpose_json:
        snap = json.loads(s.mapping_custom_tpose_json)
        rest_pos, rest_rot = snap["rest_pos"], snap["rest_rot"]
        auto_tpose = False
    else:
        rest_pos, rest_rot = _collect_rig_rest_transforms_bvh(arm, use_current_pose=False)
        auto_tpose = bool(s.mapping_auto_tpose)
    calib = rt.calibrate_rig(
        profile=profile,
        rest_world_pos_m=rest_pos,
        rest_world_rot=rest_rot,
        auto_tpose=auto_tpose,
    )
    pose_tag = "Custom T-Pose" if s.mapping_use_custom_tpose else (
        f"A-Pose {calib['arm_drop_deg']:.0f}deg" if abs(calib["arm_drop_deg"]) > 5.0 else "T-Pose"
    )
    yaw_tag = f" · Yaw {calib['facing_yaw_deg']:.0f}deg" if abs(calib["facing_yaw_deg"]) > 5.0 else ""
    s.mapping_status = (
        f"{calib['template']} · {calib['mapped_count']}/23 · {calib['leg_scale']:.2f}x · {pose_tag}{yaw_tag}"
    )
    return calib


def _validate_target_rig_mapping(s) -> dict:
    """Validates Target Rig bone mappings into required ('errors') and non-critical ('optional') missing items."""
    out = {
        "core": {"errors": [], "optional": []},
        "arms": {"errors": [], "optional": []},
        "legs": {"errors": [], "optional": []},
        "errors": [],
        "optional": [],
    }
    arm = getattr(s, "target_rig", None)
    if arm is None or arm.type != "ARMATURE":
        out["errors"].append("Target Rig")
        return out

    bones = arm.data.bones
    split = bool(s.mapping_split_controls)
    slot_map = {it.canonical_bone: it for it in s.rig_mappings}

    def _slot_valid(cname: str, need_write: bool) -> bool:
        it = slot_map.get(cname)
        if it is None or not it.read_bone or it.read_bone not in bones:
            return False
        if split and need_write:
            if not it.write_bone or it.write_bone not in bones:
                return False
        return True

    # Core: Hips, at least one Spine/Chest bone, and Head are required; Neck & extra spine segments are optional.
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

    # Arms & Legs: Upper/Lower/End read bones are required; FK limbs also require write bones; IK limbs require IK target.
    limb_specs = (
        ("arms", "L ", "map_left_arm_mode", "map_left_arm_ik", "map_left_arm_pole", "Hand IK", "Elbow Pole",
         (("LeftShoulder", "Upper Arm"), ("LeftElbow", "Forearm"), ("LeftWrist", "Wrist")),
         (("LeftCollar", "Collar"),)),
        ("arms", "R ", "map_right_arm_mode", "map_right_arm_ik", "map_right_arm_pole", "Hand IK", "Elbow Pole",
         (("RightShoulder", "Upper Arm"), ("RightElbow", "Forearm"), ("RightWrist", "Wrist")),
         (("RightCollar", "Collar"),)),
        ("legs", "L ", "map_left_leg_mode", "map_left_leg_ik", "map_left_leg_pole", "Foot IK", "Knee Pole",
         (("LeftHip", "Thigh"), ("LeftKnee", "Shin"), ("LeftAnkle", "Ankle")),
         (("LeftToe", "Toe"),)),
        ("legs", "R ", "map_right_leg_mode", "map_right_leg_ik", "map_right_leg_pole", "Foot IK", "Knee Pole",
         (("RightHip", "Thigh"), ("RightKnee", "Shin"), ("RightAnkle", "Ankle")),
         (("RightToe", "Toe"),)),
    )
    for grp_key, pfx, mode_prop, ik_prop, pole_prop, ik_lbl, pole_lbl, req_slots, opt_slots in limb_specs:
        is_ik = str(getattr(s, mode_prop, "FK")).upper() == "IK"
        if is_ik:
            ik_b = str(getattr(s, ik_prop, ""))
            if not ik_b or ik_b not in bones:
                out[grp_key]["errors"].append(f"{pfx}{ik_lbl}")
            pole_b = str(getattr(s, pole_prop, ""))
            if not pole_b or pole_b not in bones:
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


def _get_mapping_template_dirs(s=None) -> list:
    """Returns candidate directories containing ``mapping_templates/*.json`` presets."""
    dirs = [_ADDON_DIR / "mapping_templates", _REPO_ROOT / "mapping_templates"]
    if s is not None and getattr(s, "project_dir", ""):
        dirs.append(Path(s.project_dir) / "mapping_templates")
    out = []
    seen = set()
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def _build_blender_rig_descriptor(arm_obj) -> dict:
    """Inspects Blender Armature hierarchy, rest transforms, mesh vertex groups, UI visibility, and constraints."""
    rest_pos, _ = _collect_rig_rest_transforms_bvh(arm_obj, use_current_pose=False)
    bone_names = [b.name for b in arm_obj.data.bones]
    bset = set(bone_names)
    parents = {b.name: (b.parent.name if b.parent is not None else "") for b in arm_obj.data.bones}
    deform_bones = [b.name for b in arm_obj.data.bones if b.use_deform]
    def_set = set(deform_bones)

    # Identify bones actively referenced by scene mesh vertex groups bound to this armature.
    vgroup_set = set()
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        bound = any(m.type == "ARMATURE" and m.object == arm_obj for m in obj.modifiers)
        if not bound:
            continue
        for vg in obj.vertex_groups:
            if vg.name in def_set:
                vgroup_set.add(vg.name)

    has_collections = hasattr(arm_obj.data, "collections")
    drive_types = {"COPY_TRANSFORMS", "COPY_ROTATION", "IK", "ARMATURE", "DAMPED_TRACK", "STRETCH_TO"}
    visible_free_controls = []
    control_info = {}
    constraints = {}

    for pb in arm_obj.pose.bones:
        b = pb.bone
        if has_collections:
            colls = getattr(b, "collections", ())
            vis_coll = any(c.is_visible for c in colls) if len(colls) > 0 else True
        else:
            vis_coll = any(b.layers[i] and arm_obj.data.layers[i] for i in range(32))
        is_visible = bool(vis_coll and (not b.hide))
        free_loc = (not all(pb.lock_location)) and (not b.use_connect)
        free_rot = not all(pb.lock_rotation)
        has_shape = pb.custom_shape is not None

        c_list = []
        is_driven = False
        for c in pb.constraints:
            if getattr(c, "target", None) != arm_obj:
                continue
            ctype = str(c.type).upper()
            infl = float(getattr(c, "influence", 1.0))
            muted = bool(getattr(c, "mute", False))
            sub = str(getattr(c, "subtarget", "") or "")
            pole = str(getattr(c, "pole_subtarget", "") or "")
            c_list.append({
                "type": ctype,
                "subtarget": sub if sub in bset else "",
                "pole_subtarget": pole if pole in bset else "",
                "influence": infl,
                "mute": muted,
            })
            if (not muted) and infl > 0.5 and ctype in drive_types:
                is_driven = True
        if c_list:
            constraints[pb.name] = c_list

        control_info[pb.name] = {
            "visible": is_visible,
            "free_loc": free_loc,
            "free_rot": free_rot,
            "has_shape": has_shape,
            "driven": is_driven,
        }
        if is_visible and (free_loc or free_rot) and (not is_driven):
            visible_free_controls.append(pb.name)

    return {
        "bone_names": bone_names,
        "parents": parents,
        "rest_pos_m": rest_pos,
        "deform_bones": deform_bones,
        "vertex_group_bones": [b for b in deform_bones if b in vgroup_set],
        "visible_free_controls": visible_free_controls,
        "control_info": control_info,
        "constraints": constraints,
        "ik_props": _collect_rig_ik_props(arm_obj),
    }


def _probe_control_rig_sensitivity(context, arm_obj, profile: dict, rig_desc: dict) -> dict:
    """Empirically verifies & refines live IK/FK/Core controls via fast non-destructive micro-nudges."""
    if not profile.get("split_deform_control"):
        return profile
    read_map = profile.get("read_map", {})
    write_map = dict(profile.get("write_map", {}))
    limb_modes = dict(profile.get("limb_modes", {}))
    ik_controls = {k: dict(v) for k, v in profile.get("ik_controls", {}).items()}
    free_ctrls_all = list(rig_desc.get("visible_free_controls", ()))
    ctrl_info = rig_desc.get("control_info", {})
    rest_pos = rig_desc.get("rest_pos_m", {})
    if not read_map or not free_ctrls_all:
        return profile

    rt = _get_retarget_module()
    # Focus probing on clickable body controls (prefer custom widget shapes when present, skip tweak/helper bones).
    shaped = [c for c in free_ctrls_all if ctrl_info.get(c, {}).get("has_shape")]
    base_ctrls = shaped if len(shaped) >= 8 else free_ctrls_all
    free_ctrls = []
    for c in base_ctrls:
        sc, fl = rt.score_bone_name_roles(c)
        if not rt._is_ignored_bone(c, sc, fl):
            free_ctrls.append(c)
    if len(free_ctrls) < 8:
        free_ctrls = list(base_ctrls)
    # Mute expensive mesh modifiers during probing so view_layer.update() stays fast even on 2k-bone rigs.
    muted_mods = []
    heavy_types = {"SUBSURF", "MULTIRES", "CLOTH", "SOFT_BODY", "SOLIDIFY", "BEVEL", "DISPLACE"}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if any(m.type == "ARMATURE" and m.object == arm_obj for m in obj.modifiers):
            for m in obj.modifiers:
                if m.type in heavy_types and m.show_viewport:
                    muted_mods.append((m, True))
                    m.show_viewport = False

    prev_action = arm_obj.animation_data.action if arm_obj.animation_data is not None else None
    saved_pose = {}
    for pb in arm_obj.pose.bones:
        saved_pose[pb.name] = (
            pb.location.copy(),
            pb.rotation_mode,
            pb.rotation_quaternion.copy(),
            pb.rotation_euler.copy(),
            tuple(pb.rotation_axis_angle),
            pb.scale.copy(),
        )

    tracked_deform = list({b for b in read_map.values() if b in arm_obj.pose.bones})

    def _snapshot_deform():
        pos_d = {}
        rot_d = {}
        mw = arm_obj.matrix_world
        for bn in tracked_deform:
            m = mw @ arm_obj.pose.bones[bn].matrix
            pos_d[bn] = m.translation.copy()
            rot_d[bn] = m.to_3x3().normalized()
        return pos_d, rot_d

    def _rot_deg(r1, r2) -> float:
        d = r1.transposed() @ r2
        tr = max(-1.0, min(3.0, float(d[0][0] + d[1][1] + d[2][2])))
        return math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))

    def _nudge_loc(ctrl_name: str, delta_m: float = 0.05):
        pb = arm_obj.pose.bones.get(ctrl_name)
        if pb is None:
            return {}, {}
        orig = pb.location.copy()
        pb.location = orig + Vector((delta_m, delta_m, delta_m))
        context.view_layer.update()
        p_after, r_after = _snapshot_deform()
        pb.location = orig
        return p_after, r_after

    def _nudge_rot(ctrl_name: str, delta_rad: float = 0.16):
        pb = arm_obj.pose.bones.get(ctrl_name)
        if pb is None:
            return {}, {}
        mode = pb.rotation_mode
        orig_q = pb.rotation_quaternion.copy()
        orig_e = pb.rotation_euler.copy()
        orig_aa = tuple(pb.rotation_axis_angle)
        dq = Quaternion((1.0, 0.0, 0.0), delta_rad) @ Quaternion((0.0, 0.0, 1.0), delta_rad * 0.7)
        if mode == "QUATERNION":
            pb.rotation_quaternion = (orig_q @ dq).normalized()
        elif mode == "AXIS_ANGLE":
            pb.rotation_axis_angle = (delta_rad, 1.0, 0.0, 0.0)
        else:
            pb.rotation_euler = (orig_e[0] + delta_rad, orig_e[1] + delta_rad * 0.5, orig_e[2] + delta_rad * 0.5)
        context.view_layer.update()
        p_after, r_after = _snapshot_deform()
        pb.rotation_quaternion = orig_q
        pb.rotation_euler = orig_e
        pb.rotation_axis_angle = orig_aa
        return p_after, r_after

    def _dist_m(b1: str, b2: str) -> float:
        if b1 in rest_pos and b2 in rest_pos:
            return float(np.linalg.norm(np.asarray(rest_pos[b1]) - np.asarray(rest_pos[b2])))
        return 999.0

    try:
        if arm_obj.animation_data is not None:
            arm_obj.animation_data.action = None
        for pb in arm_obj.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        context.view_layer.update()
        base_pos, base_rot = _snapshot_deform()

        # 1. Verify Hips write control moves Hips deform bone (prefer main COG/torso control over sub-tweaks)!
        hips_def = read_map.get("Hips", "")
        if hips_def in base_pos:
            cur_hw = write_map.get("Hips", "")
            cand_hips = [cur_hw] if (cur_hw and cur_hw in free_ctrls) else []
            extra_h = sorted(
                [c for c in free_ctrls if c != cur_hw and ctrl_info.get(c, {}).get("free_loc") and rt._side_of_name(c) is None],
                key=lambda c: _dist_m(c, hips_def),
            )[:4]
            for c in cand_hips + extra_h:
                pa, _ = _nudge_loc(c, 0.05)
                if hips_def in pa and (pa[hips_def] - base_pos[hips_def]).length > 0.02:
                    write_map["Hips"] = c
                    break

        # 2. Verify each limb's live IK vs FK mode + IK target + Pole vector!
        for limb, (root_j, mid_j, end_j, _) in rt.LIMB_CHAINS.items():
            side_lbl = "left" if limb.startswith("left") else "right"
            root_d, mid_d, end_d = read_map.get(root_j, ""), read_map.get(mid_j, ""), read_map.get(end_j, "")
            if not (root_d in base_pos and mid_d in base_pos and end_d in base_pos):
                continue

            # Candidate IK targets: current guess (if valid widget control) + closest 3 same-side free_loc controls near end_d.
            cur_ik = ik_controls.get(limb, {}).get("target", "")
            ik_cands = [cur_ik] if (cur_ik and cur_ik in free_ctrls) else []
            nearby_ik = sorted(
                [
                    c for c in free_ctrls
                    if c != cur_ik and ctrl_info.get(c, {}).get("free_loc")
                    and rt._side_of_name(c) == side_lbl
                    and _dist_m(c, end_d) < 0.35
                ],
                key=lambda c: _dist_m(c, end_d),
            )[:3]
            found_live_ik = ""
            for c in ik_cands + nearby_ik:
                pa, ra = _nudge_loc(c, 0.06)
                if end_d not in pa or mid_d not in ra:
                    continue
                d_end = (pa[end_d] - base_pos[end_d]).length
                d_mid_ang = _rot_deg(base_rot[mid_d], ra[mid_d])
                d_root_ang = _rot_deg(base_rot[root_d], ra[root_d])
                # An active IK target translates the end effector AND bends the limb (root/mid rotate!).
                if d_end > 0.015 and (d_mid_ang > 0.4 or d_root_ang > 0.4):
                    found_live_ik = c
                    break

            if found_live_ik:
                limb_modes[limb] = "IK"
                ik_controls[limb]["target"] = found_live_ik
                # If no pole vector was found yet, probe nearby floating controls to discover an active pole.
                cur_pole = ik_controls.get(limb, {}).get("pole", "")
                if not cur_pole:
                    nearby_poles = sorted(
                        [
                            c for c in free_ctrls
                            if c != found_live_ik
                            and ctrl_info.get(c, {}).get("free_loc")
                            and rt._side_of_name(c) == side_lbl
                            and _dist_m(c, mid_d) < 1.0
                        ],
                        key=lambda c: _dist_m(c, mid_d),
                    )[:4]
                    for pc in nearby_poles:
                        pa, ra = _nudge_loc(pc, 0.12)
                        if mid_d not in pa or end_d not in pa:
                            continue
                        d_mid_p = (pa[mid_d] - base_pos[mid_d]).length
                        d_end_p = (pa[end_d] - base_pos[end_d]).length
                        d_root_r = _rot_deg(base_rot[root_d], ra[root_d])
                        if (d_mid_p > 0.004 or d_root_r > 0.8) and d_end_p < 0.015:
                            ik_controls[limb]["pole"] = pc
                            break
            else:
                # Test if FK root control actually rotates the limb -> confirms live FK mode!
                cur_fk_r = write_map.get(root_j, "")
                fk_cands = [cur_fk_r] if cur_fk_r else []
                fk_cands += sorted(
                    [
                        c for c in free_ctrls
                        if c != cur_fk_r and ctrl_info.get(c, {}).get("free_rot")
                        and rt._side_of_name(c) == side_lbl
                        and _dist_m(c, root_d) < 0.25
                    ],
                    key=lambda c: _dist_m(c, root_d),
                )[:2]
                for fc in fk_cands:
                    _, ra = _nudge_rot(fc, 0.16)
                    if root_d in ra and _rot_deg(base_rot[root_d], ra[root_d]) > 2.5:
                        limb_modes[limb] = "FK"
                        write_map[root_j] = fc
                        break

        # 3. Verify Head & top Chest FK controls actually rotate their deform bones!
        for cslot in ("Head", "Chest4", "Chest"):
            def_b = read_map.get(cslot, "")
            if def_b not in base_rot:
                continue
            cur_w = write_map.get(cslot, "")
            cands = [cur_w] if (cur_w and cur_w in free_ctrls) else []
            cands += sorted(
                [
                    c for c in free_ctrls
                    if c != cur_w and c != write_map.get("Hips", "")
                    and ctrl_info.get(c, {}).get("free_rot")
                    and rt._side_of_name(c) is None
                    and _dist_m(c, def_b) < 0.30
                ],
                key=lambda c: _dist_m(c, def_b),
            )[:3]
            for cc in cands:
                _, ra = _nudge_rot(cc, 0.16)
                if def_b in ra and _rot_deg(base_rot[def_b], ra[def_b]) > 2.0:
                    write_map[cslot] = cc
                    break
    finally:
        for bn, (loc, rmode, rq, re, raa, sc) in saved_pose.items():
            pb = arm_obj.pose.bones.get(bn)
            if pb is not None:
                pb.location = loc
                pb.rotation_mode = rmode
                pb.rotation_quaternion = rq
                pb.rotation_euler = re
                pb.rotation_axis_angle = raa
                pb.scale = sc
        if arm_obj.animation_data is not None:
            arm_obj.animation_data.action = prev_action
        for m, prev in muted_mods:
            try:
                m.show_viewport = prev
            except Exception:
                pass
        context.view_layer.update()

    out = dict(profile)
    out["write_map"] = write_map
    out["limb_modes"] = limb_modes
    out["ik_controls"] = ik_controls
    return out


def _run_automatic_rig_mapping(context, arm_obj, s) -> dict:
    """Runs generic semantic + 3D geometry + UI-freedom auto-mapping + micro-nudge verification."""
    rt = _get_retarget_module(s)
    rig_desc = _build_blender_rig_descriptor(arm_obj)
    profile = rt.auto_map_rig(
        rig_desc["bone_names"],
        deform_bones=rig_desc["deform_bones"],
        ik_props=rig_desc["ik_props"],
        rig_descriptor=rig_desc,
    )
    if profile.get("split_deform_control"):
        profile = _probe_control_rig_sensitivity(context, arm_obj, profile, rig_desc)
    _apply_mapping_profile_to_settings(s, profile)
    return _calibrate_target_rig_from_settings(s)


def _snapshot_belongs_to_rig(snap_json: str, rig_name: str) -> bool:
    if not snap_json or not rig_name:
        return False
    try:
        data = json.loads(snap_json)
    except Exception:
        return False
    stored = data.get("rig_name")
    return bool(stored and stored == rig_name)


def _on_target_rig_update(self, context):
    """Checks for a saved template match (prompting the user) or runs automatic detection immediately."""
    arm = self.target_rig
    if arm is None or arm.type != "ARMATURE":
        self.mapping_status = "Assign a Target Rig"
        return
    self.mapping_use_custom_tpose = False
    self.mapping_custom_tpose_json = ""
    if self.target_start_snapshot_json and not _snapshot_belongs_to_rig(self.target_start_snapshot_json, arm.name):
        self.target_start_snapshot_json = ""
    if self.target_end_snapshot_json and not _snapshot_belongs_to_rig(self.target_end_snapshot_json, arm.name):
        self.target_end_snapshot_json = ""
    for item in self.inbetweens:
        if item.snapshot_json and not _snapshot_belongs_to_rig(item.snapshot_json, arm.name):
            item.snapshot_json = ""
            item.snapshot_label = ""
    self.map_show_core = False
    self.map_show_arms = False
    self.map_show_legs = False

    rt = _get_retarget_module(self)
    matches = rt.find_matching_templates(
        [b.name for b in arm.data.bones],
        _get_mapping_template_dirs(self),
        ik_props=_collect_rig_ik_props(arm),
    )
    if matches and (not getattr(bpy.app, "background", False)):
        # Blender disallows invoke_props_dialog directly inside an update callback; defer via a 0s one-shot timer.
        def _prompt_template_choice():
            try:
                bpy.ops.inbetweener.auto_map_rig("INVOKE_DEFAULT")
            except Exception:
                pass
            return None
        bpy.app.timers.register(_prompt_template_choice, first_interval=0.01)
        self.mapping_status = f"Template match: {matches[0]['name']} (choose in prompt)"
        return

    _run_automatic_rig_mapping(context, arm, self)


def _bvh_rt_to_bl_world_mat(rot_bvh, pos_bvh=None) -> Matrix:
    r_bvh = Matrix((
        (float(rot_bvh[0, 0]), float(rot_bvh[0, 1]), float(rot_bvh[0, 2])),
        (float(rot_bvh[1, 0]), float(rot_bvh[1, 1]), float(rot_bvh[1, 2])),
        (float(rot_bvh[2, 0]), float(rot_bvh[2, 1]), float(rot_bvh[2, 2])),
    ))
    m = (M_BVH_TO_BL @ r_bvh).to_4x4()
    if pos_bvh is not None:
        m.translation = M_BVH_TO_BL @ Vector((float(pos_bvh[0]), float(pos_bvh[1]), float(pos_bvh[2])))
    return m


def _has_active_bone_constraints(pb) -> bool:
    for c in pb.constraints:
        if not c.mute and getattr(c, "influence", 1.0) > 1e-4:
            return True
    return False


def _mute_driven_mesh_modifiers(arm_obj):
    saved = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        driven = (obj.parent == arm_obj) or any(
            m.type == "ARMATURE" and getattr(m, "object", None) == arm_obj for m in obj.modifiers
        )
        if not driven:
            continue
        for mod in obj.modifiers:
            if mod.show_viewport:
                saved.append((mod, True))
                mod.show_viewport = False
    return saved


def bake_retargeted_to_blender_rig(
    context,
    arm_obj,
    retarget_data: dict,
    start_frame: int = 1,
    boundary_ctrl_locks=None,
    boundary_ease_frames: int = 4,
    splice_existing: bool = False,
    pose_only: bool = False,
) -> None:
    """Fast top-down lazy-depsgraph baker onto arbitrary Blender FK/IK rigs preserving rotation modes.

    When ``boundary_ctrl_locks`` is provided (list of ``(frame_idx_0based, ctrl_transforms_dict)``),
    smoothly cosine-tapers any round-trip residual so artist-posed Start/End/In-Between frames match
    the original control transforms identically. When ``splice_existing`` is True, preserves existing
    keyframes outside ``[start_frame, start_frame + num_frames - 1]``.
    """
    rt = _get_retarget_module()
    num_frames = int(retarget_data["target_root_m"].shape[0])
    if num_frames == 0:
        return
    arm_inv = arm_obj.matrix_world.inverted()

    for ov in retarget_data.get("rig_prop_overrides", []):
        pb = arm_obj.pose.bones.get(ov["bone"])
        if pb is not None and ov["prop"] in pb:
            pb[ov["prop"]] = ov["value"]

    prev_action = arm_obj.animation_data.action if (arm_obj.animation_data is not None) else None
    if arm_obj.animation_data is not None:
        arm_obj.animation_data.action = None
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    context.view_layer.update()

    rest_mat = {b.name: b.matrix_local.copy() for b in arm_obj.data.bones}
    rest_inv = {name: m.inverted() for name, m in rest_mat.items()}

    # Handle connected/location-locked Hips (e.g. KayKit FBX root -> hips) via unconnected ancestor.
    hips_ctrl = retarget_data["hips_ctrl"]
    hips_loc_pb = None
    hips_loc_rest_offset_bl = Vector((0.0, 0.0, 0.0))
    if hips_ctrl is not None:
        hpb = arm_obj.pose.bones.get(hips_ctrl["bone"])
        if hpb is not None and (hpb.bone.use_connect or all(hpb.lock_location)) and hpb.parent is not None:
            anc = hpb.parent
            while anc is not None and (anc.bone.use_connect or all(anc.lock_location)):
                anc = anc.parent
            if anc is not None:
                hips_loc_pb = anc
                hips_loc_rest_offset_bl = (arm_obj.matrix_world @ hpb.bone.head_local) - (arm_obj.matrix_world @ anc.bone.head_local)

    curves = {}
    prev_rot = {}

    def _record_loc(pb, loc_vec):
        for i in range(3):
            if not pb.lock_location[i]:
                curves.setdefault((pb.name, "location", i), []).append(float(loc_vec[i]))

    def _record_rot(pb, rot_mat3: Matrix):
        mode = pb.rotation_mode
        if mode == "QUATERNION":
            q = rot_mat3.to_quaternion().normalized()
            if pb.name in prev_rot and prev_rot[pb.name].dot(q) < 0.0:
                q = -q
            prev_rot[pb.name] = q.copy()
            pb.rotation_quaternion = q
            for i in range(4):
                curves.setdefault((pb.name, "rotation_quaternion", i), []).append(float(q[i]))
        elif mode == "AXIS_ANGLE":
            axis, angle = rot_mat3.to_quaternion().to_axis_angle()
            vals = (angle, axis.x, axis.y, axis.z)
            pb.rotation_axis_angle = vals
            for i in range(4):
                curves.setdefault((pb.name, "rotation_axis_angle", i), []).append(float(vals[i]))
        else:
            prev_e = prev_rot.get(pb.name)
            e = rot_mat3.to_euler(mode, prev_e) if prev_e is not None else rot_mat3.to_euler(mode)
            prev_rot[pb.name] = e.copy()
            pb.rotation_euler = e
            for i in range(3):
                curves.setdefault((pb.name, "rotation_euler", i), []).append(float(e[i]))

    def _try_analytical_parent_pose(pb, known_pose: dict):
        if _has_active_bone_constraints(pb):
            return None
        if pb.parent is None:
            return Matrix.Identity(4)
        cur = pb.parent
        while cur is not None:
            if cur.name in known_pose:
                return known_pose[cur.name] @ rest_inv[cur.name] @ rest_mat[pb.parent.name]
            if _has_active_bone_constraints(cur) or not cur.bone.use_inherit_rotation:
                return None
            cur = cur.parent
        return rest_mat[pb.parent.name]

    fk_list = retarget_data["fk_rotations"]
    ik_targets = retarget_data["ik_targets"]
    ik_poles = retarget_data["ik_poles"]

    canon_depth = {}
    for j_idx, jname in enumerate(rt.CANONICAL_JOINTS):
        d = 0
        p = rt.CANONICAL_PARENTS[j_idx]
        while p >= 0:
            d += 1
            p = rt.CANONICAL_PARENTS[p]
        canon_depth[jname] = d

    fk_pre_ik = [item for item in fk_list if "toe" not in item["canonical"].lower()]
    fk_toes = [item for item in fk_list if "toe" in item["canonical"].lower()]
    fk_tiers = {}
    for item in fk_pre_ik:
        fk_tiers.setdefault(canon_depth.get(item["canonical"], 10), []).append(item)
    fk_tier_keys = sorted(fk_tiers.keys())

    muted_mods = _mute_driven_mesh_modifiers(arm_obj)
    vl = context.view_layer
    try:
        for f in range(num_frames):
            known_pose = {}
            dirty = False

            def _flush_if_needed(tier_bones):
                nonlocal dirty
                if not dirty:
                    return
                if any(pb is not None and _try_analytical_parent_pose(pb, known_pose) is None for pb in tier_bones):
                    vl.update()
                    dirty = False

            def _apply_bone(pb, m_world: Matrix, write_loc: bool, write_rot: bool):
                nonlocal dirty
                m_pose_in = arm_inv @ m_world
                r_pose = m_pose_in.to_quaternion().to_matrix().to_4x4()
                m_parent_pose = _try_analytical_parent_pose(pb, known_pose)
                if m_parent_pose is not None:
                    m_zero_pose = (m_parent_pose @ rest_inv[pb.parent.name] @ rest_mat[pb.name]) if pb.parent else rest_mat[pb.name]
                    r_pose.translation = m_pose_in.translation if write_loc else m_zero_pose.translation
                    m_local = m_zero_pose.inverted() @ r_pose
                else:
                    r_pose.translation = m_pose_in.translation if write_loc else pb.matrix.translation
                    m_local = arm_obj.convert_space(pose_bone=pb, matrix=r_pose, from_space="POSE", to_space="LOCAL")
                known_pose[pb.name] = r_pose.copy()
                if write_loc:
                    pb.location = m_local.translation
                    _record_loc(pb, m_local.translation)
                if write_rot:
                    _record_rot(pb, m_local.to_3x3())
                dirty = True

            if hips_ctrl is not None:
                pb = arm_obj.pose.bones.get(hips_ctrl["bone"])
                if pb is not None:
                    m_w = _bvh_rt_to_bl_world_mat(hips_ctrl["rot"][f], hips_ctrl["pos_m"][f])
                    if hips_loc_pb is not None:
                        root_pos_bl = m_w.translation - hips_loc_rest_offset_bl
                        m_root_w = Matrix.Translation(root_pos_bl) @ (
                            arm_obj.matrix_world.to_quaternion().to_matrix() @ rest_mat[hips_loc_pb.name].to_3x3()
                        ).to_4x4()
                        _apply_bone(hips_loc_pb, m_root_w, write_loc=True, write_rot=False)
                        _apply_bone(pb, m_w, write_loc=False, write_rot=True)
                    else:
                        _apply_bone(pb, m_w, write_loc=True, write_rot=True)

            for dk in fk_tier_keys:
                tier_items = fk_tiers[dk]
                _flush_if_needed([arm_obj.pose.bones.get(it["bone"]) for it in tier_items])
                for item in tier_items:
                    pb = arm_obj.pose.bones.get(item["bone"])
                    if pb is not None:
                        _apply_bone(pb, _bvh_rt_to_bl_world_mat(item["rot"][f], None), write_loc=False, write_rot=True)

            if ik_targets:
                _flush_if_needed([arm_obj.pose.bones.get(td["bone"]) for td in ik_targets.values()])
                for tdata in ik_targets.values():
                    pb = arm_obj.pose.bones.get(tdata["bone"])
                    if pb is not None:
                        _apply_bone(pb, _bvh_rt_to_bl_world_mat(tdata["rot"][f], tdata["pos_m"][f]), write_loc=True, write_rot=True)

            if ik_poles:
                _flush_if_needed([arm_obj.pose.bones.get(pd["bone"]) for pd in ik_poles.values()])
                for pdata in ik_poles.values():
                    pb = arm_obj.pose.bones.get(pdata["bone"])
                    if pb is None:
                        continue
                    p_bvh = pdata["pos_m"][f]
                    p_bl_w = M_BVH_TO_BL @ Vector((float(p_bvh[0]), float(p_bvh[1]), float(p_bvh[2])))
                    m_parent_pose = _try_analytical_parent_pose(pb, known_pose)
                    if m_parent_pose is not None:
                        m_zero_pose = (m_parent_pose @ rest_inv[pb.parent.name] @ rest_mat[pb.name]) if pb.parent else rest_mat[pb.name]
                        m_pose_tgt = m_zero_pose.copy()
                        m_pose_tgt.translation = arm_inv @ p_bl_w
                        m_local = m_zero_pose.inverted() @ m_pose_tgt
                    else:
                        m_pose_tgt = pb.matrix.copy()
                        m_pose_tgt.translation = arm_inv @ p_bl_w
                        m_local = arm_obj.convert_space(pose_bone=pb, matrix=m_pose_tgt, from_space="POSE", to_space="LOCAL")
                    pb.location = m_local.translation
                    _record_loc(pb, m_local.translation)
                    dirty = True

            if fk_toes:
                _flush_if_needed([arm_obj.pose.bones.get(it["bone"]) for it in fk_toes])
                for item in fk_toes:
                    pb = arm_obj.pose.bones.get(item["bone"])
                    if pb is not None:
                        _apply_bone(pb, _bvh_rt_to_bl_world_mat(item["rot"][f], None), write_loc=False, write_rot=True)
    finally:
        for mod, prev in muted_mods:
            try:
                mod.show_viewport = prev
            except Exception:
                pass

    if pose_only:
        context.view_layer.update()
        return

    # Smoothly taper any round-trip control residual onto hard-locked artist poses (0.000mm exact boundaries).
    if boundary_ctrl_locks and num_frames >= 2:
        _apply_boundary_ctrl_residual_easing(
            curves, num_frames, boundary_ctrl_locks, ease_frames=max(0, int(boundary_ease_frames))
        )

    keep_start = int(start_frame)
    keep_end = int(start_frame) + num_frames - 1
    do_splice = bool(splice_existing and prev_action is not None)
    if do_splice:
        if arm_obj.animation_data is None:
            arm_obj.animation_data_create()
        arm_obj.animation_data.action = prev_action
        fcurves = _get_action_fcurves(arm_obj, prev_action.name, clear=False)
    else:
        fcurves = _get_action_fcurves(arm_obj, f"{arm_obj.name}_Inbetweener_Action", clear=True)

    frames_1based = [float(start_frame + f) for f in range(num_frames)]
    coords = [0.0] * (2 * num_frames)
    coords[0::2] = frames_1based
    for (bname, prop, idx), vals in curves.items():
        if len(vals) != num_frames:
            continue
        dp = f'pose.bones["{bname}"].{prop}'
        if do_splice:
            fc = fcurves.find(dp, index=idx) or fcurves.new(data_path=dp, index=idx)
            _splice_fcurve_range(fc, keep_start, keep_end, vals, negate_after=False)
        else:
            fc = fcurves.new(data_path=dp, index=idx)
            fc.keyframe_points.add(num_frames)
            coords[1::2] = vals
            fc.keyframe_points.foreach_set("co", coords)
            fc.update()
    arm_obj.update_tag()


def _apply_boundary_ctrl_residual_easing(
    curves: dict,
    num_frames: int,
    boundary_ctrl_locks: list,
    ease_frames: int = 4,
) -> None:
    """Blends exact artist control transforms into baked F-Curve channels with a raised-cosine envelope."""
    valid_locks = sorted(
        [(int(f_idx), cmap) for f_idx, cmap in boundary_ctrl_locks if 0 <= int(f_idx) < num_frames and cmap],
        key=lambda item: item[0],
    )
    if not valid_locks:
        return
    lock_frames = [f for f, _ in valid_locks]

    def _spans(pos_in_list: int):
        lf = lock_frames[pos_in_list]
        prev_lf = lock_frames[pos_in_list - 1] if pos_in_list > 0 else -1
        next_lf = lock_frames[pos_in_list + 1] if pos_in_list + 1 < len(lock_frames) else num_frames
        l_span = min(ease_frames, (lf - prev_lf - 1) // 2) if prev_lf >= 0 else min(ease_frames, lf)
        r_span = min(ease_frames, (next_lf - lf - 1) // 2) if next_lf < num_frames else min(ease_frames, num_frames - 1 - lf)
        return l_span, r_span

    def _envelope(lf: int, l_span: int, r_span: int):
        pts = [(lf, 1.0)]
        for off in range(1, l_span + 1):
            pts.append((lf - off, 0.5 * (1.0 + math.cos(math.pi * off / (l_span + 1)))))
        for off in range(1, r_span + 1):
            pts.append((lf + off, 0.5 * (1.0 + math.cos(math.pi * off / (r_span + 1)))))
        return pts

    for pos_i, (lf, ctrl_map) in enumerate(valid_locks):
        l_span, r_span = _spans(pos_i)
        env = _envelope(lf, l_span, r_span)
        for bname, cdata in ctrl_map.items():
            # Location channels
            orig_loc = cdata.get("loc")
            if orig_loc is not None:
                for ch in range(3):
                    key = (bname, "location", ch)
                    arr = curves.get(key)
                    if arr is not None and len(arr) == num_frames:
                        res = float(orig_loc[ch]) - float(arr[lf])
                        if abs(res) > 1e-6:
                            for f_i, alpha in env:
                                arr[f_i] = float(arr[f_i]) + alpha * res

            mode = str(cdata.get("rot_mode", "QUATERNION"))
            orig_rot = cdata.get("rot")
            if orig_rot is None:
                continue

            if mode == "QUATERNION":
                q_keys = [(bname, "rotation_quaternion", ch) for ch in range(4)]
                if all(k in curves and len(curves[k]) == num_frames for k in q_keys):
                    q_baked = Quaternion([curves[k][lf] for k in q_keys]).normalized()
                    q_orig = Quaternion(orig_rot).normalized()
                    if q_orig.dot(q_baked) < 0.0:
                        q_orig = -q_orig
                    q_delta = (q_orig @ q_baked.inverted()).normalized()
                    ident = Quaternion((1.0, 0.0, 0.0, 0.0))
                    for f_i, alpha in env:
                        q_cur = Quaternion([curves[k][f_i] for k in q_keys]).normalized()
                        q_new = (ident.slerp(q_delta, alpha) @ q_cur).normalized()
                        if f_i > 0:
                            q_prev = Quaternion([curves[k][f_i - 1] for k in q_keys])
                            if q_prev.dot(q_new) < 0.0:
                                q_new = -q_new
                        for ch in range(4):
                            curves[q_keys[ch]][f_i] = float(q_new[ch])
            elif mode != "AXIS_ANGLE":
                e_keys = [(bname, "rotation_euler", ch) for ch in range(3)]
                if all(k in curves and len(curves[k]) == num_frames for k in e_keys):
                    e_baked = Euler([curves[k][lf] for k in e_keys], mode)
                    e_orig = Euler(orig_rot, mode)
                    e_orig.make_compatible(e_baked)
                    res_e = [float(e_orig[ch] - e_baked[ch]) for ch in range(3)]
                    if max(abs(r) for r in res_e) > 1e-6:
                        for f_i, alpha in env:
                            for ch in range(3):
                                curves[e_keys[ch]][f_i] = float(curves[e_keys[ch]][f_i]) + alpha * res_e[ch]


def _is_target_pose_mode(s) -> bool:
    return bool(s.use_rig_mapping and s.target_rig is not None and s.target_pose_source == "TARGET")


def _collect_mapped_control_bone_names(arm_obj, s) -> list:
    """Lists all mapped write/IK/pole control bones (plus root ancestor if Hips is connected)."""
    profile = _build_mapping_profile_from_settings(s)
    names = set(profile.get("write_map", {}).values())
    for ctl in profile.get("ik_controls", {}).values():
        if ctl.get("target"):
            names.add(ctl["target"])
        if ctl.get("pole"):
            names.add(ctl["pole"])
    hips_b = profile.get("write_map", {}).get("Hips", "")
    if hips_b and hips_b in arm_obj.pose.bones:
        hpb = arm_obj.pose.bones[hips_b]
        if (hpb.bone.use_connect or all(hpb.lock_location)) and hpb.parent is not None:
            anc = hpb.parent
            while anc is not None and (anc.bone.use_connect or all(anc.lock_location)):
                anc = anc.parent
            if anc is not None:
                names.add(anc.name)
    return sorted(n for n in names if n and n in arm_obj.pose.bones)


def _capture_target_rig_snapshot(context, arm_obj, s, frame: int = None) -> dict:
    """Captures evaluated deform world transforms + exact local control transforms from Target Rig."""
    scene = context.scene
    orig_frame = scene.frame_current
    target_f = int(frame) if frame is not None else int(orig_frame)
    try:
        if frame is not None and int(frame) != int(orig_frame):
            scene.frame_set(target_f)
        context.view_layer.update()
        profile = _build_mapping_profile_from_settings(s)
        read_bones = set(profile.get("read_map", {}).values())
        all_pos, all_rot = _collect_rig_rest_transforms_bvh(arm_obj, use_current_pose=True)
        deform_pos = {b: all_pos[b] for b in read_bones if b in all_pos}
        deform_rot = {b: all_rot[b] for b in read_bones if b in all_rot}

        hips_read = profile.get("read_map", {}).get("Hips", "")
        hips_p = deform_pos.get(hips_read, [0.0, 0.95, 0.0])
        hips_xz_m = [float(hips_p[0]), float(hips_p[2])]

        ctrl_transforms = {}
        for bname in _collect_mapped_control_bone_names(arm_obj, s):
            pb = arm_obj.pose.bones[bname]
            mode = pb.rotation_mode
            if mode == "QUATERNION":
                rot_val = [float(v) for v in pb.rotation_quaternion]
            elif mode == "AXIS_ANGLE":
                rot_val = [float(v) for v in pb.rotation_axis_angle]
            else:
                rot_val = [float(v) for v in pb.rotation_euler]
            ctrl_transforms[bname] = {
                "loc": [float(v) for v in pb.location],
                "rot_mode": mode,
                "rot": rot_val,
            }
        return {
            "rig_name": arm_obj.name,
            "frame": target_f,
            "hips_xz_m": hips_xz_m,
            "deform_pos": deform_pos,
            "deform_rot": deform_rot,
            "ctrl_transforms": ctrl_transforms,
        }
    finally:
        if frame is not None and int(frame) != int(orig_frame):
            scene.frame_set(orig_frame)


def _restore_target_rig_snapshot(context, arm_obj, snap: dict) -> None:
    """Restores a captured control snapshot back onto arm_obj in Pose Mode."""
    for bname, cdata in snap.get("ctrl_transforms", {}).items():
        pb = arm_obj.pose.bones.get(bname)
        if pb is None:
            continue
        loc = cdata.get("loc")
        if loc is not None:
            for i in range(3):
                if not pb.lock_location[i]:
                    pb.location[i] = float(loc[i])
        mode = str(cdata.get("rot_mode", pb.rotation_mode))
        rot = cdata.get("rot")
        if rot is not None:
            if mode == "QUATERNION" and pb.rotation_mode == "QUATERNION":
                pb.rotation_quaternion = rot
            elif mode == "AXIS_ANGLE" and pb.rotation_mode == "AXIS_ANGLE":
                pb.rotation_axis_angle = rot
            elif pb.rotation_mode not in ("QUATERNION", "AXIS_ANGLE") and len(rot) == 3:
                pb.rotation_euler = rot
    context.view_layer.update()


def _extract_canonical_motion_from_armature(context, gen_obj):
    """Samples canonical (root_pos_m, local_rots, start_frame) arrays from Generated_Motion."""
    rt = _get_retarget_module()
    scene = context.scene
    f0, f1 = _get_armature_frame_range(gen_obj, scene.frame_start, scene.frame_end)
    num_f = max(1, f1 - f0 + 1)
    num_j = len(rt.CANONICAL_JOINTS)
    roots = np.zeros((num_f, 3), dtype=np.float32)
    local_rots = np.repeat(np.eye(3, dtype=np.float32)[None, None, :, :], num_f, axis=0)
    local_rots = np.repeat(local_rots, num_j, axis=1)

    orig_frame = scene.frame_current
    try:
        for idx, f in enumerate(range(f0, f1 + 1)):
            scene.frame_set(f)
            pose = extract_armature_pose_bvh(context, gen_obj)
            roots[idx] = pose["root_pos_m"]
            for j_idx, jname in enumerate(rt.CANONICAL_JOINTS):
                if jname in pose["local_rots"]:
                    local_rots[idx, j_idx] = np.asarray(pose["local_rots"][jname], dtype=np.float32)
    finally:
        scene.frame_set(orig_frame)
    return roots, local_rots, f0


def _retarget_motion_dict_to_target(
    context,
    s,
    motion_data: dict,
    start_frame: int = 1,
    target_meta: dict = None,
) -> bool:
    """Retargets worker motion payload (root_pos_m + local_quats_wxyz) onto s.target_rig."""
    arm = s.target_rig
    if not s.use_rig_mapping or arm is None or arm.type != "ARMATURE":
        return False
    rt = _get_retarget_module(s)
    calib = _calibrate_target_rig_from_settings(s)
    if calib is None or calib["mapped_count"] == 0:
        return False

    joint_names = list(motion_data["joint_names"])
    root_pos_m = np.asarray(motion_data["root_pos_m"], dtype=np.float32)
    quats_wxyz = np.asarray(motion_data["local_quats_wxyz"], dtype=np.float32)
    num_f = quats_wxyz.shape[0]
    name_to_src = {n: i for i, n in enumerate(joint_names)}

    local_rots = np.repeat(np.eye(3, dtype=np.float32)[None, None, :, :], num_f, axis=0)
    local_rots = np.repeat(local_rots, len(rt.CANONICAL_JOINTS), axis=1)
    for j_idx, jname in enumerate(rt.CANONICAL_JOINTS):
        src_i = name_to_src.get(jname)
        if src_i is None:
            continue
        for f in range(num_f):
            q = Quaternion((
                float(quats_wxyz[f, src_i, 0]),
                float(quats_wxyz[f, src_i, 1]),
                float(quats_wxyz[f, src_i, 2]),
                float(quats_wxyz[f, src_i, 3]),
            )).normalized()
            m3 = q.to_matrix()
            local_rots[f, j_idx] = [[m3[r][c] for c in range(3)] for r in range(3)]

    tmeta = target_meta or {}
    locked_frames = []
    boundary_ctrl_locks = []
    if tmeta.get("start_ctrl"):
        locked_frames.append(0)
        boundary_ctrl_locks.append((0, tmeta["start_ctrl"]))
    if tmeta.get("end_ctrl") and tmeta.get("end_is_hard", True):
        locked_frames.append(num_f - 1)
        boundary_ctrl_locks.append((num_f - 1, tmeta["end_ctrl"]))
    for inb_f_idx, inb_ctrl in tmeta.get("inb_locks", []):
        if 0 < int(inb_f_idx) < num_f - 1:
            locked_frames.append(int(inb_f_idx))
            boundary_ctrl_locks.append((int(inb_f_idx), inb_ctrl))

    # In Target Rig Pose mode (target_meta present), input divided XZ by leg_scale so output MUST
    # multiply back by leg_scale to keep 1:1 scene meters. In output-only Canonical mode, honor toggle.
    use_scale_xz = True if target_meta is not None else bool(s.mapping_scale_root_xz)
    ik_weights = (
        _build_foot_ik_weights_payload(context.scene, s, frame_start=start_frame, frame_end=start_frame + num_f - 1)
        if s.mapping_apply_foot_ik
        else None
    )
    retarget_data = rt.retarget_motion_to_target(
        canon_root_m=root_pos_m,
        canon_local_rots=local_rots,
        calib=calib,
        pred_contacts=None,
        fps=float(motion_data.get("fps", 30.0)),
        apply_target_foot_ik=bool(s.mapping_apply_foot_ik),
        foot_ik_weights=ik_weights,
        scale_root_xz=use_scale_xz,
        anchor_start_xz_m=tmeta.get("anchor_start_xz_m"),
        locked_frames=locked_frames,
        target_handles=tmeta.get("raw_handles"),
    )
    bake_retargeted_to_blender_rig(
        context,
        arm,
        retarget_data,
        start_frame=start_frame,
        boundary_ctrl_locks=boundary_ctrl_locks if boundary_ctrl_locks else None,
        boundary_ease_frames=int(s.ease_frames) if s.boundary_ease else 0,
        splice_existing=bool(tmeta.get("splice_existing", False)),
    )
    return True


def _retarget_existing_generated_motion(context, s) -> bool:
    """Retargets the current Generated_Motion clip directly onto s.target_rig without re-running inference."""
    gen_obj = bpy.data.objects.get("Generated_Motion")
    arm = s.target_rig
    if gen_obj is None or arm is None or arm.type != "ARMATURE":
        return False
    rt = _get_retarget_module(s)
    calib = _calibrate_target_rig_from_settings(s)
    if calib is None or calib["mapped_count"] == 0:
        return False
    roots, local_rots, f0 = _extract_canonical_motion_from_armature(context, gen_obj)
    ik_weights = (
        _build_foot_ik_weights_payload(context.scene, s, frame_start=f0, frame_end=f0 + len(roots) - 1)
        if s.mapping_apply_foot_ik
        else None
    )
    retarget_data = rt.retarget_motion_to_target(
        canon_root_m=roots,
        canon_local_rots=local_rots,
        calib=calib,
        pred_contacts=None,
        fps=float(context.scene.render.fps or 30.0),
        apply_target_foot_ik=bool(s.mapping_apply_foot_ik),
        foot_ik_weights=ik_weights,
        scale_root_xz=bool(s.mapping_scale_root_xz),
    )
    bake_retargeted_to_blender_rig(context, arm, retarget_data, start_frame=f0)
    return True


def _draw_body_weights(layout, owner, prefix: str = "") -> None:
    layout.prop(owner, f"{prefix}root_weight", slider=True)
    col = layout.column(align=True)
    for prop_key, _ in BODY_WEIGHT_SLIDERS:
        col.prop(owner, f"{prefix}{prop_key}", slider=True)


def _draw_axis_sliders(layout, settings, axes) -> None:
    col = layout.column(align=True)
    for axis_key, _, _ in axes:
        pinned = bool(getattr(settings, f"use_{axis_key}"))
        row = col.row(align=True)
        row.prop(settings, f"use_{axis_key}", text="", icon="PINNED" if pinned else "UNPINNED")
        sub = row.row(align=True)
        sub.active = pinned
        sub.prop(settings, axis_key, slider=True)


# --- Property Groups ---

class INBTW_InbetweenPose(bpy.types.PropertyGroup):
    armature: bpy.props.PointerProperty(name="Skeleton", type=bpy.types.Object, poll=_is_armature)
    snapshot_json: bpy.props.StringProperty(name="Target Snapshot", default="", options={"HIDDEN"})
    snapshot_label: bpy.props.StringProperty(name="Snapshot Label", default="")
    auto_frame: bpy.props.BoolProperty(name="Auto Frame", default=True, description="Place evenly by arc length")
    frame: bpy.props.IntProperty(name="Frame", default=36, min=2, max=1199)
    root_weight: bpy.props.FloatProperty(name="Root Position", default=1.0, min=0.0, max=1.0, subtype="FACTOR")


for _w_key, _w_label in BODY_WEIGHT_SLIDERS:
    INBTW_InbetweenPose.__annotations__[_w_key] = bpy.props.FloatProperty(
        name=_w_label, default=1.0, min=0.0, max=1.0, subtype="FACTOR"
    )


def _on_handle_start_update(self, context):
    if self.frame_start > self.frame_end:
        self.frame_end = self.frame_start


def _on_handle_end_update(self, context):
    if self.frame_end < self.frame_start:
        self.frame_start = self.frame_end


class INBTW_EffectorHandle(bpy.types.PropertyGroup):
    enabled: bpy.props.BoolProperty(name="Active", default=True)
    effector: bpy.props.EnumProperty(name="Effector", items=EFFECTOR_ITEMS, default="right_hand")
    target: bpy.props.PointerProperty(name="Target", type=bpy.types.Object)
    mode: bpy.props.EnumProperty(name="Mode", items=HANDLE_MODE_ITEMS, default="HOLD")
    frame_start: bpy.props.IntProperty(name="Start", default=20, min=2, max=1199, update=_on_handle_start_update)
    frame_end: bpy.props.IntProperty(name="End", default=40, min=2, max=1199, update=_on_handle_end_update)
    ease_in: bpy.props.IntProperty(
        name="Ease In",
        default=8,
        min=0,
        max=200,
        description="Frames from Start to ramp handle influence from 0 to Weight",
    )
    ease_out: bpy.props.IntProperty(
        name="Ease Out",
        default=8,
        min=0,
        max=200,
        description="Frames before End to ramp handle influence from Weight back to 0",
    )
    ease_curve: bpy.props.EnumProperty(
        name="Ease Curve",
        items=HANDLE_EASE_ITEMS,
        default="SMOOTH",
        description="Ramp shape for Ease In and Ease Out",
    )
    weight: bpy.props.FloatProperty(name="Weight", default=1.0, min=0.0, max=1.0, subtype="FACTOR")


def _on_path_marker_update(self, context):
    _tag_view3d_redraw(context)


class INBTW_PathTimingMarker(bpy.types.PropertyGroup):
    """One timing waypoint along the Floor Path Curve (Frame + Path Position % + optional Hold)."""

    enabled: bpy.props.BoolProperty(name="Enabled", default=True, update=_on_path_marker_update)
    frame: bpy.props.IntProperty(
        name="Frame",
        default=30,
        min=2,
        max=1199,
        update=_on_path_marker_update,
        description="Frame when the character reaches this spot on the path",
    )
    progress: bpy.props.FloatProperty(
        name="Position",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_path_marker_update,
        description="Normalized arc-length position along the path curve (0 = Start, 1 = End)",
    )
    hold_frames: bpy.props.IntProperty(
        name="Hold",
        default=0,
        min=0,
        max=300,
        update=_on_path_marker_update,
        description="Optional number of frames to pause at this position before continuing",
    )
    ease: bpy.props.EnumProperty(
        name="Ease",
        items=[
            ("SMOOTH", "Smooth", "Overshoot-free smooth cubic transition (PCHIP)"),
            ("LINEAR", "Linear", "Constant-speed linear segment into this marker"),
        ],
        default="SMOOTH",
        update=_on_path_marker_update,
    )


class INBTW_RigMappingItem(bpy.types.PropertyGroup):
    """Maps one canonical 100STYLE bone to a deform (read) bone and optional control (write) bone."""

    canonical_bone: bpy.props.StringProperty(name="Model Bone", default="")
    read_bone: bpy.props.StringProperty(name="Deform Bone", default="")
    write_bone: bpy.props.StringProperty(name="Control Bone", default="")


def _on_clip_start_update(self, context):
    if self.clip_end <= self.clip_start:
        self.clip_end = min(1200, self.clip_start + 15)


def _on_clip_end_update(self, context):
    if self.clip_end <= self.clip_start:
        self.clip_start = max(1, self.clip_end - 15)


def _on_regen_start_update(self, context):
    if self.regen_start >= self.regen_end:
        self.regen_end = min(1200, self.regen_start + 1)
    _tag_view3d_redraw(context)


def _on_regen_end_update(self, context):
    if self.regen_end <= self.regen_start:
        self.regen_start = max(1, self.regen_end - 1)
    _tag_view3d_redraw(context)


def _on_use_regen_range_update(self, context):
    if self.use_regen_range and _OVERLAY_CACHE["frame_end"] < _OVERLAY_CACHE["frame_start"]:
        gen_obj = bpy.data.objects.get("Generated_Motion")
        if gen_obj is not None:
            _refresh_overlay_motion_cache(context, gen_obj)
    _tag_view3d_redraw(context)


class INBTW_Settings(bpy.types.PropertyGroup):
    ui_tab: bpy.props.EnumProperty(
        name="Tab",
        items=UI_TAB_ITEMS,
        default="POSES",
        update=_on_ui_tab_update,
    )
    use_custom_paths: bpy.props.BoolProperty(
        name="Custom / Developer Paths",
        default=not IS_BUNDLED_RELEASE,
        description="Override bundled ONNX engine with custom Python, ONNX folder, or PyTorch .pt paths",
    )
    python_exe: bpy.props.StringProperty(
        name="Python",
        default=DEFAULT_PYTHON_EXE,
        description="Python executable with ONNX Runtime or PyTorch installed",
    )
    project_dir: bpy.props.StringProperty(name="Project Dir", default=DEFAULT_PROJECT_DIR, subtype="DIR_PATH")
    data_pt: bpy.props.StringProperty(name="Dataset / Meta", default=DEFAULT_DATA_PT)
    ckpt_pt: bpy.props.StringProperty(name="Model (.onnx/.pt)", default=DEFAULT_CKPT_PT)
    worker_device: bpy.props.EnumProperty(
        name="Worker Device",
        items=[
            ("AUTO", "Auto (GPU)", "Use GPU acceleration if available (DirectML / CUDA)"),
            ("CPU", "CPU Only", "Run inference on CPU (leaves 100% of GPU VRAM free)"),
        ],
        default="AUTO",
    )
    save_bvh: bpy.props.BoolProperty(
        name="Also Export BVH",
        default=False,
        description="Write outputs/pred_blender.bvh on every generate in addition to direct F-Curve baking",
    )

    start_armature: bpy.props.PointerProperty(name="Start Pose", type=bpy.types.Object, poll=_is_armature)
    end_armature: bpy.props.PointerProperty(name="End Pose", type=bpy.types.Object, poll=_is_armature)
    use_end_weights: bpy.props.BoolProperty(name="End Pose Weights", default=False)
    end_root_weight: bpy.props.FloatProperty(name="Root Position", default=1.0, min=0.0, max=1.0, subtype="FACTOR")

    inbetweens: bpy.props.CollectionProperty(type=INBTW_InbetweenPose)
    active_inbetween_idx: bpy.props.IntProperty(
        name="Active In-Between", default=0, update=_on_active_inbetween_update
    )

    handles: bpy.props.CollectionProperty(type=INBTW_EffectorHandle)
    active_handle_idx: bpy.props.IntProperty(
        name="Active Handle", default=0, update=_on_active_handle_update
    )
    show_viewport_guides: bpy.props.BoolProperty(
        name="Show Viewport Guides",
        default=True,
        update=_on_guides_toggle_update,
        description="Display pose halos, 3D handle ease-in/out trails, and regen range overlays in the 3D Viewport",
    )

    path_curve: bpy.props.PointerProperty(name="Path Curve", type=bpy.types.Object, poll=_is_curve)
    path_strength: bpy.props.FloatProperty(
        name="Path Follow",
        default=0.75,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="How tightly the root follows the floor Bézier curve",
    )
    path_progress: bpy.props.FloatProperty(
        name="Progress",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="Legacy keyframeable curve progress (use Path Timing Markers instead)",
    )
    path_markers: bpy.props.CollectionProperty(type=INBTW_PathTimingMarker)
    active_path_marker_idx: bpy.props.IntProperty(
        name="Active Timing Marker", default=0, update=_on_path_marker_update
    )

    style: bpy.props.EnumProperty(name="Preset", items=FEEL_ENUM_ITEMS, default="None", update=_on_style_preset_update)
    step_mode: bpy.props.EnumProperty(
        name="Steps",
        items=[
            ("AUTO", "Auto", "Let keyframes & speed choose natural gait"),
            ("SIZE", "Step Size", "Bias relative stride length (- small/quick, + long/loping)"),
            ("COUNT", "Target Steps", "Aim for an approximate number of footsteps along the path"),
        ],
        default="AUTO",
    )
    step_size: bpy.props.FloatProperty(name="Step Size", default=0.0, min=-2.5, max=2.5)
    target_steps: bpy.props.IntProperty(name="Target Steps", default=4, min=1, max=40)
    show_advanced_motion: bpy.props.BoolProperty(name="Advanced Motion", default=False)

    # Target rig retargeting / control mapping state.
    use_rig_mapping: bpy.props.BoolProperty(
        name="Enable Target Rig Mapping",
        default=False,
        description="Retarget generated motion onto a custom FK/IK character rig",
    )
    target_rig: bpy.props.PointerProperty(
        name="Target Rig",
        type=bpy.types.Object,
        poll=_is_armature,
        update=_on_target_rig_update,
        description="Custom character armature to retarget generated motion onto",
    )
    rig_mappings: bpy.props.CollectionProperty(type=INBTW_RigMappingItem)
    active_mapping_idx: bpy.props.IntProperty(name="Active Mapping", default=0)
    mapping_template: bpy.props.StringProperty(name="Template", default="Custom")
    mapping_status: bpy.props.StringProperty(name="Mapping Status", default="Assign a Target Rig")
    mapping_split_controls: bpy.props.BoolProperty(
        name="Split Deform (Read) / Control (Write)",
        default=False,
        description="Use separate deform bones (e.g. DEF-*) and control bones (e.g. FK/IK controls) for complex rigs like Rigify or CloudRig",
    )
    mapping_auto_tpose: bpy.props.BoolProperty(
        name="Auto A-Pose -> T-Pose",
        default=True,
        description="Automatically align angled A-pose rest limbs (such as Rigify) to canonical T-pose",
    )
    mapping_apply_foot_ik: bpy.props.BoolProperty(
        name="Target Foot-Lock IK",
        default=True,
        description="Run scale-aware Foot-Lock IK in the target rig's own limb proportions to prevent foot skating",
    )
    mapping_scale_root_xz: bpy.props.BoolProperty(
        name="Scale Travel by Leg Length",
        default=True,
        description="Scale root travel distance proportionally to target leg length so strides stay physically natural",
    )
    mapping_use_custom_tpose: bpy.props.BoolProperty(name="Use Custom T-Pose", default=False)
    mapping_custom_tpose_json: bpy.props.StringProperty(name="Custom T-Pose Data", default="", options={"HIDDEN"})
    mapping_rig_props_json: bpy.props.StringProperty(name="Rig Prop Overrides", default="[]", options={"HIDDEN"})

    map_left_arm_mode: bpy.props.EnumProperty(
        name="L Arm", items=[("FK", "FK", "Drive arm via FK bone rotations"), ("IK", "IK", "Drive arm via IK hand target & elbow pole")], default="FK"
    )
    map_right_arm_mode: bpy.props.EnumProperty(
        name="R Arm", items=[("FK", "FK", "Drive arm via FK bone rotations"), ("IK", "IK", "Drive arm via IK hand target & elbow pole")], default="FK"
    )
    map_left_leg_mode: bpy.props.EnumProperty(
        name="L Leg", items=[("FK", "FK", "Drive leg via FK bone rotations"), ("IK", "IK", "Drive leg via IK foot target & knee pole")], default="FK"
    )
    map_right_leg_mode: bpy.props.EnumProperty(
        name="R Leg", items=[("FK", "FK", "Drive leg via FK bone rotations"), ("IK", "IK", "Drive leg via IK foot target & knee pole")], default="FK"
    )
    map_left_arm_ik: bpy.props.StringProperty(name="L Hand IK", default="")
    map_left_arm_pole: bpy.props.StringProperty(name="L Elbow Pole", default="")
    map_right_arm_ik: bpy.props.StringProperty(name="R Hand IK", default="")
    map_right_arm_pole: bpy.props.StringProperty(name="R Elbow Pole", default="")
    map_left_leg_ik: bpy.props.StringProperty(name="L Foot IK", default="")
    map_left_leg_pole: bpy.props.StringProperty(name="L Knee Pole", default="")
    map_right_leg_ik: bpy.props.StringProperty(name="R Foot IK", default="")
    map_right_leg_pole: bpy.props.StringProperty(name="R Knee Pole", default="")

    map_show_core: bpy.props.BoolProperty(name="Core", default=False)
    map_show_arms: bpy.props.BoolProperty(name="Arms", default=False)
    map_show_legs: bpy.props.BoolProperty(name="Legs", default=False)

    # Single-Rig Target Pose Capture & Direct Timeline posing state (Step 4).
    target_pose_source: bpy.props.EnumProperty(
        name="Pose Source",
        items=[
            ("TARGET", "Target Rig", "Pose your mapped Target Rig directly via Snapshots or Timeline keyframes"),
            ("CANONICAL", "Canonical Rigs", "Pose separate canonical 100STYLE Start/End/In-Between skeletons"),
        ],
        default="TARGET",
    )
    target_pose_from_timeline: bpy.props.BoolProperty(
        name="Read Directly From Timeline",
        default=False,
        description="Read Start (clip Start F) and End (clip End F) poses directly from your Target Rig's keyed timeline on every Generate (preserves outer keys)",
    )
    target_start_snapshot_json: bpy.props.StringProperty(name="Start Snapshot", default="", options={"HIDDEN"})
    target_start_frame: bpy.props.IntProperty(name="Start Captured Frame", default=1)
    target_end_snapshot_json: bpy.props.StringProperty(name="End Snapshot", default="", options={"HIDDEN"})
    target_end_frame: bpy.props.IntProperty(name="End Captured Frame", default=72)
    last_timing_ref_frames: bpy.props.IntProperty(name="Last Timing Ref Frames", default=0, options={"HIDDEN"})

    auto_duration: bpy.props.BoolProperty(name="Auto Duration", default=True, description="Estimate clip length automatically from travel distance and path hold frames")
    duration_scale: bpy.props.FloatProperty(name="Scale", default=1.0, min=0.5, max=1.5, description="Speed/timing multiplier for Auto Duration")
    clip_start: bpy.props.IntProperty(
        name="Start", default=1, min=1, max=1184, update=_on_clip_start_update,
        description="First Blender frame where the generated animation begins",
    )
    clip_end: bpy.props.IntProperty(
        name="End", default=72, min=17, max=1200, update=_on_clip_end_update,
        description="Last Blender frame of the generated animation (editable when Auto Duration is off)",
    )
    enable_chaining: bpy.props.BoolProperty(name="Sliding-Window Chaining (>120f)", default=True)
    chain_overlap: bpy.props.IntProperty(name="Handoff Frames", default=4, min=2, max=8)
    auto_turn_path: bpy.props.BoolProperty(name="Auto-Turn Along Curve", default=True)
    style_scale: bpy.props.FloatProperty(
        name="Feel Strength", default=1.75, min=1.0, max=4.0,
        description="Classifier-Free Guidance strength for Motion Feel sliders",
    )
    steps: bpy.props.IntProperty(name="Denoise Steps", default=20, min=4, max=60)
    seed: bpy.props.IntProperty(name="Seed", default=42, min=0, max=999999)
    boundary_ease: bpy.props.BoolProperty(name="Smooth Boundary Easing", default=True)
    ease_frames: bpy.props.IntProperty(name="Ease Frames", default=6, min=2, max=16)
    foot_ik: bpy.props.BoolProperty(name="Foot-Lock IK", default=True)
    foot_ik_weight: bpy.props.FloatProperty(
        name="Foot IK Weight",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="Keyable Foot-Lock IK strength (0.0 = free for jumps/flips, 1.0 = full floor lock). Press I or click Key to animate over time",
    )
    use_regen_range: bpy.props.BoolProperty(
        name="Range",
        default=False,
        update=_on_use_regen_range_update,
        description="Regenerate only the Start-End frame range on Generated_Motion instead of the full clip",
    )
    regen_start: bpy.props.IntProperty(
        name="Start", default=16, min=1, max=1199, update=_on_regen_start_update,
        description="First frame to locally regenerate on Generated_Motion",
    )
    regen_end: bpy.props.IntProperty(
        name="End", default=48, min=2, max=1200, update=_on_regen_end_update,
        description="Last frame to locally regenerate on Generated_Motion",
    )
    last_status: bpy.props.StringProperty(name="Status", default="Ready")


for _w_key, _w_label in BODY_WEIGHT_SLIDERS:
    INBTW_Settings.__annotations__[f"end_{_w_key}"] = bpy.props.FloatProperty(
        name=_w_label, default=1.0, min=0.0, max=1.0, subtype="FACTOR"
    )
for _axis_key, _axis_label, _axis_desc in ALL_SLIDER_AXES:
    INBTW_Settings.__annotations__[f"use_{_axis_key}"] = bpy.props.BoolProperty(name=f"Pin {_axis_label}", default=False)
    INBTW_Settings.__annotations__[_axis_key] = bpy.props.FloatProperty(
        name=_axis_label, default=0.0, min=-2.5, max=2.5,
        update=_make_auto_pin_cb(f"use_{_axis_key}"), description=_axis_desc,
    )


# --- UI List & Operators ---

class INBTW_UL_Inbetweens(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        s = getattr(context.scene, "inbetweener_settings", None)
        if item.snapshot_json:
            rig_name = item.snapshot_label or "Target Pose"
            ico = "CON_ARMATURE"
        else:
            rig_name = item.armature.name if item.armature else "<No Skeleton>"
            if s is not None and _is_target_pose_mode(s):
                rig_name = f"{rig_name} (not captured)"
            ico = "ARMATURE_DATA"
        frame_txt = "Auto" if item.auto_frame else f"F{item.frame}"
        layout.label(text=f"{index + 1}. {rig_name}  [{frame_txt}]", icon=ico)


class INBTW_UL_Handles(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        eff_lbl = EFFECTOR_LABELS.get(item.effector, item.effector)
        tgt_name = item.target.name if item.target else "<No Target>"
        span_txt = f"F{item.frame_start}" if item.frame_start == item.frame_end else f"F{item.frame_start}-{item.frame_end}"
        ease_txt = f" E{item.ease_in}/{item.ease_out}" if (item.ease_in > 0 or item.ease_out > 0) else ""
        row.label(text=f"{eff_lbl}: {tgt_name} [{span_txt}{ease_txt}, {item.weight:.2f}]", icon="EMPTY_DATA")


class INBTW_UL_PathMarkers(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        pct = int(round(float(item.progress) * 100.0))
        if int(item.hold_frames) > 0:
            f_end = int(item.frame) + int(item.hold_frames)
            lbl = f"F{int(item.frame)}-F{f_end} (Hold {int(item.hold_frames)}f)  •  {pct}%"
            ico = "PAUSE"
        else:
            lbl = f"F{int(item.frame)}  •  {pct}%  [{item.ease.title()}]"
            ico = "MARKER_HLT"
        row.label(text=lbl, icon=ico)


class INBTW_OT_StopWorker(bpy.types.Operator):
    bl_idname = "inbetweener.stop_worker"
    bl_label = "Stop Worker (Free VRAM)"
    bl_description = "Shut down the background inference worker and release RAM/VRAM (auto-restarts on next Generate)"

    def execute(self, context):
        _WORKER.stop()
        context.scene.inbetweener_settings.last_status = "Worker stopped (VRAM freed)"
        self.report({"INFO"}, "Stopped background inference worker.")
        return {"FINISHED"}


class INBTW_OT_SyncPreviewRange(bpy.types.Operator):
    bl_idname = "inbetweener.sync_preview_range"
    bl_label = "Sync Range"
    bl_description = "Copy Blender's timeline preview range (or scene range) into Start/End"

    def execute(self, context):
        scene = context.scene
        s = scene.inbetweener_settings
        if scene.use_preview_range:
            r0, r1 = int(scene.frame_preview_start), int(scene.frame_preview_end)
        else:
            r0, r1 = int(scene.frame_start), int(scene.frame_end)
        s.regen_start = max(1, min(1199, r0))
        s.regen_end = max(s.regen_start + 1, min(1200, r1))
        return {"FINISHED"}


class INBTW_OT_ResetAutoMotion(bpy.types.Operator):
    bl_idname = "inbetweener.reset_auto_motion"
    bl_label = "Auto All"
    bl_description = "Unpin all motion feel sliders and reset Steps to Auto"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        _apply_preset_to_settings(s, "None")
        s.style = "None"
        return {"FINISHED"}


class INBTW_OT_KeyframeStyle(bpy.types.Operator):
    bl_idname = "inbetweener.keyframe_style"
    bl_label = "Keyframe Style"
    bl_description = "Insert keyframes at the current frame for active Motion Feel sliders and pins"

    def execute(self, context):
        scene = context.scene
        s = scene.inbetweener_settings
        frame = int(scene.frame_current)
        keyed = 0

        for axis_key, _, _ in ALL_SLIDER_AXES:
            pinned = bool(getattr(s, f"use_{axis_key}"))
            has_fc = _find_scene_fcurve(scene, f"inbetweener_settings.{axis_key}") is not None
            if pinned or has_fc:
                scene.keyframe_insert(data_path=f"inbetweener_settings.{axis_key}", frame=frame)
                scene.keyframe_insert(data_path=f"inbetweener_settings.use_{axis_key}", frame=frame)
                keyed += 1

        if s.step_mode == "SIZE" or _find_scene_fcurve(scene, "inbetweener_settings.step_size") is not None:
            scene.keyframe_insert(data_path="inbetweener_settings.step_size", frame=frame)
            keyed += 1

        if keyed == 0:
            self.report({"WARNING"}, "Pin at least one Motion Feel slider (or select a Preset) first.")
            return {"CANCELLED"}

        self.report({"INFO"}, f"Keyframed {keyed} Motion Feel control(s) at frame {frame}.")
        return {"FINISHED"}


class INBTW_OT_KeyframeFootIK(bpy.types.Operator):
    bl_idname = "inbetweener.keyframe_foot_ik"
    bl_label = "Keyframe Foot-Lock IK"
    bl_description = "Insert a keyframe for Foot-Lock IK Weight at the current frame"

    def execute(self, context):
        scene = context.scene
        s = scene.inbetweener_settings
        frame = int(scene.frame_current)
        scene.keyframe_insert(data_path="inbetweener_settings.foot_ik_weight", frame=frame)
        self.report({"INFO"}, f"Keyframed Foot-Lock IK Weight = {float(s.foot_ik_weight):.2f} at frame {frame}.")
        return {"FINISHED"}


class INBTW_OT_SpawnPoseRig(bpy.types.Operator):
    bl_idname = "inbetweener.spawn_pose_rig"
    bl_label = "Spawn Reference Pose Rig"
    bl_description = "Import a clean 100STYLE stick skeleton you can duplicate and pose"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        candidates = [
            _BUNDLED_MODEL_DIR / "reference_rig.bvh",
            _resolve_path(s.project_dir, r"outputs\pose_a.bvh"),
            _resolve_path(s.project_dir, r"data\phase1_roundtrip_check.bvh"),
            _resolve_path(s.project_dir, r"100STYLE\Neutral\Neutral_FW.bvh"),
        ]
        ref_bvh = next((p for p in candidates if p.exists()), None)
        if ref_bvh is None:
            self.report({"ERROR"}, "No reference BVH found under Project Dir.")
            return {"CANCELLED"}

        obj = _import_bvh(context, ref_bvh, "Pose_Rig", stick=True)
        if obj.animation_data and obj.animation_data.action:
            obj.animation_data_clear()
        self.report({"INFO"}, f"Spawned '{obj.name}' from {ref_bvh.name}")
        return {"FINISHED"}


def _copy_evaluated_pose_to_armature(context, src_obj, dst_obj) -> None:
    """Copies src_obj's evaluated world transform and pose-bone transforms at the current frame onto dst_obj."""
    src_eval = src_obj.evaluated_get(context.evaluated_depsgraph_get())
    dst_obj.matrix_world = src_eval.matrix_world.copy()
    for dst_pb in dst_obj.pose.bones:
        src_pb = src_eval.pose.bones.get(dst_pb.name)
        if src_pb is None:
            continue
        dst_pb.location = src_pb.location.copy()
        dst_pb.scale = src_pb.scale.copy()
        dst_pb.rotation_mode = src_pb.rotation_mode
        if src_pb.rotation_mode == "QUATERNION":
            dst_pb.rotation_quaternion = src_pb.rotation_quaternion.copy()
        elif src_pb.rotation_mode == "AXIS_ANGLE":
            dst_pb.rotation_axis_angle = tuple(src_pb.rotation_axis_angle)
        else:
            dst_pb.rotation_euler = src_pb.rotation_euler.copy()


def _duplicate_pose_at_current_frame(context, src_obj, name_prefix: str):
    """Duplicates an armature, strips animation, and freezes its evaluated pose at the current frame."""
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    dup_obj = src_obj.copy()
    dup_obj.data = src_obj.data.copy()
    dup_obj.name = name_prefix
    if dup_obj.animation_data is not None:
        dup_obj.animation_data_clear()
    dup_obj.show_in_front = True
    dup_obj.data.display_type = "STICK"
    context.collection.objects.link(dup_obj)
    _copy_evaluated_pose_to_armature(context, src_obj, dup_obj)
    bpy.ops.object.select_all(action="DESELECT")
    dup_obj.select_set(True)
    context.view_layer.objects.active = dup_obj
    return dup_obj


class INBTW_OT_AddInbetween(bpy.types.Operator):
    bl_idname = "inbetweener.add_inbetween"
    bl_label = "Add In-Between"
    bl_description = "Duplicate the character skeleton at the current frame as a new editable In-Between pose"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        cur_f = max(2, int(context.scene.frame_current))
        src_obj = bpy.data.objects.get("Generated_Motion") or s.start_armature or s.end_armature

        item = s.inbetweens.add()
        if src_obj is not None and src_obj.type == "ARMATURE":
            dup_obj = _duplicate_pose_at_current_frame(context, src_obj, f"InBetween_F{cur_f}")
            item.armature = dup_obj
            item.auto_frame = False
            item.frame = cur_f
        elif context.active_object and context.active_object.type == "ARMATURE":
            if context.active_object not in (s.start_armature, s.end_armature):
                item.armature = context.active_object
                item.auto_frame = False
                item.frame = cur_f
        s.active_inbetween_idx = len(s.inbetweens) - 1
        _tag_view3d_redraw(context)
        return {"FINISHED"}


class INBTW_OT_SnapInbetween(bpy.types.Operator):
    bl_idname = "inbetweener.snap_inbetween"
    bl_label = "Snap to Current Frame"
    bl_description = "Copy Generated_Motion's pose at the current frame onto this In-Between skeleton and update its frame"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if not (0 <= s.active_inbetween_idx < len(s.inbetweens)):
            return {"CANCELLED"}
        item = s.inbetweens[s.active_inbetween_idx]
        src_obj = bpy.data.objects.get("Generated_Motion") or s.start_armature or s.end_armature
        if src_obj is None or src_obj.type != "ARMATURE":
            self.report({"ERROR"}, "No Generated_Motion or reference skeleton available to snap from.")
            return {"CANCELLED"}

        cur_f = max(2, int(context.scene.frame_current))
        if item.armature is None:
            item.armature = _duplicate_pose_at_current_frame(context, src_obj, f"InBetween_F{cur_f}")
        else:
            if item.armature.animation_data is not None:
                item.armature.animation_data_clear()
            _copy_evaluated_pose_to_armature(context, src_obj, item.armature)
        item.auto_frame = False
        item.frame = cur_f
        _tag_view3d_redraw(context)
        self.report({"INFO"}, f"Snapped '{item.armature.name}' to frame {cur_f}.")
        return {"FINISHED"}


class INBTW_OT_RemoveInbetween(bpy.types.Operator):
    bl_idname = "inbetweener.remove_inbetween"
    bl_label = "Remove In-Between"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if 0 <= s.active_inbetween_idx < len(s.inbetweens):
            s.inbetweens.remove(s.active_inbetween_idx)
            s.active_inbetween_idx = min(s.active_inbetween_idx, max(0, len(s.inbetweens) - 1))
        _tag_view3d_redraw(context)
        return {"FINISHED"}


def _find_effector_world_pos_bl(context, arm_obj, effector_key: str) -> Vector:
    """Finds an effector bone's current Blender world position for handle spawning/snapping."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return Vector((0.0, 0.0, 1.0))
    arm_eval = arm_obj.evaluated_get(context.evaluated_depsgraph_get())
    preds = {
        "head": lambda s: "head" in s,
        "left_hand": lambda s: "left" in s and ("wrist" in s or "hand" in s),
        "right_hand": lambda s: "right" in s and ("wrist" in s or "hand" in s),
        "left_foot": lambda s: "left" in s and ("ankle" in s or "foot" in s),
        "right_foot": lambda s: "right" in s and ("ankle" in s or "foot" in s),
    }
    pred = preds.get(effector_key)
    pb = next((b for b in arm_eval.pose.bones if pred and pred(b.name.lower())), None)
    if pb is not None:
        return (arm_eval.matrix_world @ pb.head).copy()
    return arm_eval.matrix_world.translation.copy()


def _spawn_handle_empty(context, effector_key: str, pos_bl: Vector):
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    eff_tag = EFFECTOR_LABELS.get(effector_key, effector_key).replace(" ", "")
    obj = bpy.data.objects.new(f"Handle_{eff_tag}", None)
    obj.empty_display_type = "SPHERE"
    obj.empty_display_size = 0.10
    obj.show_in_front = True
    obj.location = pos_bl
    context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj


class INBTW_OT_AddHandle(bpy.types.Operator):
    bl_idname = "inbetweener.add_handle"
    bl_label = "Add 3D Handle"
    bl_description = "Add an end-effector 3D handle and spawn a sphere Empty at the pose's effector"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        used = {h.effector for h in s.handles}
        default_eff = next((k for k in ("right_hand", "left_hand", "head", "right_foot", "left_foot") if k not in used), "right_hand")
        ref_arm = bpy.data.objects.get("Generated_Motion") or s.start_armature or s.end_armature
        pos_bl = _find_effector_world_pos_bl(context, ref_arm, default_eff)

        item = s.handles.add()
        item.effector = default_eff
        cur_f = max(2, int(context.scene.frame_current))
        item.frame_start = max(2, cur_f - 10)
        item.frame_end = min(1199, cur_f + 10)
        item.ease_in = 8
        item.ease_out = 8
        item.ease_curve = "SMOOTH"
        item.target = _spawn_handle_empty(context, default_eff, pos_bl)
        s.active_handle_idx = len(s.handles) - 1
        if _OVERLAY_CACHE["frame_end"] < _OVERLAY_CACHE["frame_start"]:
            gen_obj = bpy.data.objects.get("Generated_Motion")
            if gen_obj is not None:
                _refresh_overlay_motion_cache(context, gen_obj)
        _tag_view3d_redraw(context)
        return {"FINISHED"}


class INBTW_OT_RemoveHandle(bpy.types.Operator):
    bl_idname = "inbetweener.remove_handle"
    bl_label = "Remove 3D Handle"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if 0 <= s.active_handle_idx < len(s.handles):
            s.handles.remove(s.active_handle_idx)
            s.active_handle_idx = min(s.active_handle_idx, max(0, len(s.handles) - 1))
        return {"FINISHED"}


class INBTW_OT_SnapHandle(bpy.types.Operator):
    bl_idname = "inbetweener.snap_handle"
    bl_label = "Snap Handle to Bone"
    bl_description = "Spawn (if missing) or snap the handle Empty onto the character's effector at the current frame"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if not (0 <= s.active_handle_idx < len(s.handles)):
            return {"CANCELLED"}
        item = s.handles[s.active_handle_idx]
        ref_arm = bpy.data.objects.get("Generated_Motion") or s.start_armature or s.end_armature
        pos_bl = _find_effector_world_pos_bl(context, ref_arm, item.effector)
        if item.target is None:
            item.target = _spawn_handle_empty(context, item.effector, pos_bl)
        else:
            item.target.location = pos_bl
        return {"FINISHED"}


class INBTW_OT_ResetPathTilt(bpy.types.Operator):
    bl_idname = "inbetweener.reset_path_tilt"
    bl_label = "Reset Facing Tilt"
    bl_description = "Reset Ctrl+T facing yaw tilt back to 0° (forward along path) on all curve points"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        curve_obj = s.path_curve
        if curve_obj is None or curve_obj.type != "CURVE":
            return {"CANCELLED"}
        for sp in curve_obj.data.splines:
            if sp.type == "BEZIER":
                for bp in sp.bezier_points:
                    bp.tilt = 0.0
            else:
                for pt in sp.points:
                    pt.tilt = 0.0
        _tag_view3d_redraw(context)
        return {"FINISHED"}


def _curve_world_polyline_xy(context, curve_obj):
    """Returns (pts_3d_bl, cum_s, total_s) along a Blender Curve in world space."""
    if curve_obj is None or curve_obj.type != "CURVE":
        return [], [0.0], 0.0
    curve_eval = curve_obj.evaluated_get(context.evaluated_depsgraph_get())
    splines = curve_eval.data.splines
    if len(splines) == 0:
        return [], [0.0], 0.0
    spline = splines.active or splines[0]
    mat = curve_eval.matrix_world
    pts = []
    if spline.type == "BEZIER" and len(spline.bezier_points) >= 2:
        bpts = spline.bezier_points
        res = max(4, int(spline.resolution_u), int(getattr(curve_eval.data, "resolution_u", 12)))
        pairs = [(bpts[i], bpts[i + 1]) for i in range(len(bpts) - 1)]
        if spline.use_cyclic_u:
            pairs.append((bpts[-1], bpts[0]))
        for seg_idx, (p0, p1) in enumerate(pairs):
            seg = geometry.interpolate_bezier(p0.co, p0.handle_right, p1.handle_left, p1.co, res + 1)
            start_k = 0 if seg_idx == 0 else 1
            for k in range(start_k, len(seg)):
                wp = mat @ seg[k]
                pts.append((float(wp.x), float(wp.y), float(wp.z)))
    else:
        mesh = curve_eval.to_mesh()
        try:
            pts = [tuple(mat @ v.co) for v in mesh.vertices]
        finally:
            curve_eval.to_mesh_clear()
    if len(pts) < 2:
        return pts, [0.0] * len(pts), 0.0
    cum_s = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum_s.append(cum_s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return pts, cum_s, cum_s[-1]


class INBTW_OT_AddPathMarker(bpy.types.Operator):
    bl_idname = "inbetweener.add_path_marker"
    bl_label = "Add Timing Marker"
    bl_description = "Add a Path Timing marker at the current timeline frame"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        _, _, total_s = _curve_world_polyline_xy(context, s.path_curve)
        c0, c1 = _estimate_path_clip_range(s, curve_len_m=total_s if total_s > 0.05 else None)
        cur_f = int(context.scene.frame_current)
        if not (c0 < cur_f < c1):
            cur_f = (c0 + c1) // 2

        if _has_active_path_markers(s):
            xs, ys, seg_lin = _build_path_marker_knots(s.path_markers, c0, c1)
            slopes = _pchip_slopes_1d(xs, ys)
            u_init = _eval_path_markers_at_frame(xs, ys, slopes, seg_lin, float(cur_f))
        else:
            u_init = float(cur_f - c0) / float(max(c1 - c0, 1))

        item = s.path_markers.add()
        item.frame = max(2, min(1199, cur_f))
        item.progress = max(0.0, min(1.0, u_init))
        item.hold_frames = 0
        item.ease = "SMOOTH"
        s.active_path_marker_idx = len(s.path_markers) - 1
        _tag_view3d_redraw(context)
        return {"FINISHED"}


class INBTW_OT_RemovePathMarker(bpy.types.Operator):
    bl_idname = "inbetweener.remove_path_marker"
    bl_label = "Remove Timing Marker"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if 0 <= s.active_path_marker_idx < len(s.path_markers):
            s.path_markers.remove(s.active_path_marker_idx)
            s.active_path_marker_idx = min(s.active_path_marker_idx, max(0, len(s.path_markers) - 1))
        _tag_view3d_redraw(context)
        return {"FINISHED"}


class INBTW_OT_ClearPathMarkers(bpy.types.Operator):
    bl_idname = "inbetweener.clear_path_markers"
    bl_label = "Reset to Constant Speed"
    bl_description = "Remove all Path Timing markers and return to constant speed along the path"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        s.path_markers.clear()
        s.active_path_marker_idx = 0
        _tag_view3d_redraw(context)
        return {"FINISHED"}


class INBTW_OT_SnapPathMarkerCursor(bpy.types.Operator):
    bl_idname = "inbetweener.snap_path_marker_cursor"
    bl_label = "Snap to 3D Cursor"
    bl_description = "Set this marker's path position to the point on the curve closest to Blender's 3D Cursor"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if not (0 <= s.active_path_marker_idx < len(s.path_markers)) or s.path_curve is None:
            return {"CANCELLED"}
        pts, cum_s, total_s = _curve_world_polyline_xy(context, s.path_curve)
        if len(pts) < 2 or total_s < 1e-4:
            return {"CANCELLED"}

        cur = context.scene.cursor.location
        cx, cy = float(cur.x), float(cur.y)
        best_d2 = float("inf")
        best_s = 0.0
        for i in range(len(pts) - 1):
            ax, ay = pts[i][0], pts[i][1]
            bx, by = pts[i + 1][0], pts[i + 1][1]
            dx, dy = bx - ax, by - ay
            seg2 = dx * dx + dy * dy
            t = 0.0 if seg2 <= 1e-10 else max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / seg2))
            px, py = ax + t * dx, ay + t * dy
            d2 = (cx - px) ** 2 + (cy - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_s = cum_s[i] + t * (cum_s[i + 1] - cum_s[i])

        item = s.path_markers[s.active_path_marker_idx]
        item.progress = max(0.0, min(1.0, best_s / total_s))
        _tag_view3d_redraw(context)
        return {"FINISHED"}


class INBTW_OT_SpawnPathCurve(bpy.types.Operator):
    bl_idname = "inbetweener.spawn_path_curve"
    bl_label = "Spawn Path Curve"
    bl_description = "Create an editable 3D Bézier floor curve connecting Start, In-Betweens, and End"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        def _pelvis_xy(arm_obj):
            if arm_obj is None:
                return Vector((0.0, 0.0, 0.0))
            root_pb = next((pb for pb in arm_obj.pose.bones if pb.parent is None), None)
            return (arm_obj.matrix_world @ root_pb.head) if root_pb else arm_obj.matrix_world.translation.copy()

        if _is_target_pose_mode(s):
            floor_z = float(s.target_rig.matrix_world.translation.z)
            anchors = []
            if s.target_pose_from_timeline:
                c0 = max(1, int(s.clip_start))
                c1 = max(c0 + 1, int(s.clip_end))
                s0 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c0)
                s1 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c1)
                anchors.append(Vector((s0["hips_xz_m"][0], -s0["hips_xz_m"][1], floor_z)))
                for item in s.inbetweens:
                    if item.snapshot_json:
                        isnap = json.loads(item.snapshot_json)
                        anchors.append(Vector((isnap["hips_xz_m"][0], -isnap["hips_xz_m"][1], floor_z)))
                anchors.append(Vector((s1["hips_xz_m"][0], -s1["hips_xz_m"][1], floor_z)))
            elif s.target_start_snapshot_json and s.target_end_snapshot_json:
                s0 = json.loads(s.target_start_snapshot_json)
                s1 = json.loads(s.target_end_snapshot_json)
                anchors.append(Vector((s0["hips_xz_m"][0], -s0["hips_xz_m"][1], floor_z)))
                for item in s.inbetweens:
                    if item.snapshot_json:
                        isnap = json.loads(item.snapshot_json)
                        anchors.append(Vector((isnap["hips_xz_m"][0], -isnap["hips_xz_m"][1], floor_z)))
                anchors.append(Vector((s1["hips_xz_m"][0], -s1["hips_xz_m"][1], floor_z)))
            if len(anchors) == 2:
                anchors.insert(1, 0.5 * (anchors[0] + anchors[1]))
            elif len(anchors) < 2:
                anchors = [Vector((0.0, 0.0, floor_z)), Vector((0.0, -1.5, floor_z)), Vector((0.0, -3.0, floor_z))]
        elif s.start_armature and s.end_armature:
            floor_z = 0.5 * (
                s.start_armature.matrix_world.translation.z + s.end_armature.matrix_world.translation.z
            )
            anchors = [_pelvis_xy(s.start_armature)]
            anchors.extend(_pelvis_xy(item.armature) for item in s.inbetweens if item.armature is not None)
            anchors.append(_pelvis_xy(s.end_armature))
            if len(anchors) == 2:
                anchors.insert(1, 0.5 * (anchors[0] + anchors[1]))
        else:
            floor_z = 0.0
            anchors = [Vector((0.0, 0.0, 0.0)), Vector((0.0, -1.5, 0.0)), Vector((0.0, -3.0, 0.0))]

        curve_data = bpy.data.curves.new("Motion_Path", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.resolution_u = 16
        spline = curve_data.splines.new("BEZIER")
        spline.bezier_points.add(len(anchors) - 1)
        for idx, pt in enumerate(anchors):
            bp = spline.bezier_points[idx]
            bp.co = Vector((pt.x, pt.y, floor_z))
            bp.handle_left_type = "AUTO"
            bp.handle_right_type = "AUTO"

        curve_obj = bpy.data.objects.new("Motion_Path", curve_data)
        curve_obj.show_in_front = True
        context.collection.objects.link(curve_obj)
        s.path_curve = curve_obj
        bpy.ops.object.select_all(action="DESELECT")
        curve_obj.select_set(True)
        context.view_layer.objects.active = curve_obj
        self.report({"INFO"}, f"Spawned '{curve_obj.name}'. Press Tab to edit control points.")
        return {"FINISHED"}


def _shape_ease(u: float, curve: str) -> float:
    """Maps normalized ramp progress u in [0, 1] through the selected ease curve."""
    u = max(0.0, min(1.0, float(u)))
    if curve == "LINEAR":
        return u
    if curve == "EASE_IN":
        return u * u
    if curve == "EASE_OUT":
        inv = 1.0 - u
        return 1.0 - inv * inv
    if curve == "CUBIC":
        return u * u * u * (u * (6.0 * u - 15.0) + 10.0)
    # Default SMOOTH: raised-cosine S-curve with zero derivative at both endpoints.
    return 0.5 * (1.0 - math.cos(math.pi * u))


def _eval_handle_envelope(
    f0: int, f1: int, ease_in: int, ease_out: int, ease_curve: str, peak_weight: float
) -> list:
    """Computes per-frame influence weights across [f0, f1] using ease-in/out ramps and curve shape."""
    span = max(0, int(f1) - int(f0))
    if span == 0:
        return [round(float(peak_weight), 4)]

    eff_in = max(0.0, float(ease_in))
    eff_out = max(0.0, float(ease_out))
    # If ease_in + ease_out exceeds the span, scale proportionally so peak still hits peak_weight.
    if eff_in + eff_out > float(span):
        scale = float(span) / (eff_in + eff_out)
        eff_in *= scale
        eff_out *= scale

    weights = []
    for i in range(span + 1):
        if eff_in > 1e-5 and i < eff_in:
            env = _shape_ease(float(i) / eff_in, ease_curve)
        elif eff_out > 1e-5 and i > float(span) - eff_out:
            env = _shape_ease((float(span) - float(i)) / eff_out, ease_curve)
        else:
            env = 1.0
        weights.append(round(float(peak_weight) * env, 4))
    return weights


def _extract_handles_payload(context, s, handle_range=None) -> list:
    """Packs active 3D end-effector handles (Static or Trajectory) with per-frame ease-in/out weights."""
    active = [
        (idx, h)
        for idx, h in enumerate(s.handles)
        if h.enabled and h.target is not None and float(h.weight) > 1e-4
    ]
    if not active:
        return []

    scene = context.scene
    traj_samples = {}
    traj_items = [(idx, h) for idx, h in active if h.mode == "TRAJECTORY"]
    if traj_items:
        orig_frame = int(scene.frame_current)
        try:
            for idx, h in traj_items:
                orig_f0 = int(h.frame_start)
                orig_f1 = max(orig_f0, int(h.frame_end))
                f0, f1 = orig_f0, orig_f1
                if handle_range is not None:
                    p_s, p_e, _ = handle_range
                    f0 = max(f0, p_s)
                    f1 = min(f1, p_e)
                if f1 < f0:
                    continue
                pts = []
                for f in range(f0, f1 + 1):
                    scene.frame_set(f)
                    tgt_eval = h.target.evaluated_get(context.evaluated_depsgraph_get())
                    bvh_p = M_BL_TO_BVH @ tgt_eval.matrix_world.translation
                    pts.append([round(float(bvh_p.x), 5), round(float(bvh_p.y), 5), round(float(bvh_p.z), 5)])
                traj_samples[idx] = (orig_f0, orig_f1, f0, f1, pts)
        finally:
            scene.frame_set(orig_frame)

    payload = []
    for idx, h in active:
        w = float(h.weight)
        if h.mode == "TRAJECTORY":
            item = traj_samples.get(idx)
            if item is None:
                continue
            orig_f0, orig_f1, f0, f1, world_pos = item
        else:
            orig_f0 = int(h.frame_start)
            orig_f1 = max(orig_f0, int(h.frame_end))
            f0, f1 = orig_f0, orig_f1
            if handle_range is not None:
                p_s, p_e, _ = handle_range
                f0 = max(f0, p_s)
                f1 = min(f1, p_e)
                if f1 < f0:
                    continue
            tgt_eval = h.target.evaluated_get(context.evaluated_depsgraph_get())
            bvh_p = M_BL_TO_BVH @ tgt_eval.matrix_world.translation
            world_pos = [round(float(bvh_p.x), 5), round(float(bvh_p.y), 5), round(float(bvh_p.z), 5)]

        # Evaluate full ease-in/out envelope on [orig_f0, orig_f1] then slice to [f0, f1] for partial regen.
        full_weights = _eval_handle_envelope(
            orig_f0, orig_f1, int(h.ease_in), int(h.ease_out), str(h.ease_curve), w
        )
        sliced_weights = full_weights[f0 - orig_f0 : f1 - orig_f0 + 1]

        if handle_range is not None:
            _, _, span_start = handle_range
            f0 = f0 - span_start + 1
            f1 = f1 - span_start + 1

        payload.append({
            "effector": str(h.effector),
            "frame_start": int(f0),
            "frame_end": int(f1),
            "world_pos_m": world_pos,
            "weight": w,
            "weights": sliced_weights,
        })
    return payload


def _build_inference_request(
    context,
    s,
    model_payload: dict,
    out_bvh: Path,
    write_bvh: bool,
    start_pose: dict,
    end_pose: dict,
    end_root_weight: float,
    end_bone_weights,
    inbetween_payload: list,
    style_controls: dict,
    frames_override: int = None,
    curve_frame_range=None,
    handle_range=None,
    target_calib: dict = None,
) -> dict:
    request_data = {
        **model_payload,
        "out_bvh": str(out_bvh),
        "write_bvh": bool(write_bvh),
        "return_motion_data": True,
        "device": s.worker_device.lower(),
        "style": "None",
        "style_controls": style_controls,
        "step_mode": s.step_mode.lower(),
        "step_size": float(s.step_size),
        "target_steps": int(s.target_steps),
        "frames": int(frames_override)
        if frames_override is not None
        else (0 if s.auto_duration else max(16, int(s.clip_end) - max(1, int(s.clip_start)) + 1)),
        "duration_scale": float(s.duration_scale),
        "enable_chaining": bool(s.enable_chaining),
        "chain_overlap": int(s.chain_overlap),
        "auto_turn_path": bool(s.auto_turn_path),
        "cfg": float(s.style_scale),
        "steps": int(s.steps),
        "seed": int(s.seed),
        "boundary_ease": bool(s.boundary_ease),
        "ease_frames": int(s.ease_frames),
        "foot_ik": bool(s.foot_ik),
        "foot_ik_weight": float(s.foot_ik_weight),
        "start_pose": start_pose,
        "end_pose": end_pose,
        "end_root_weight": float(end_root_weight),
        "end_bone_weights": end_bone_weights,
        "inbetweens": inbetween_payload,
    }
    if s.foot_ik:
        ik_f0, ik_f1 = (
            (int(curve_frame_range[0]), int(curve_frame_range[1]))
            if curve_frame_range is not None
            else (None, None)
        )
        foot_ik_w = _build_foot_ik_weights_payload(context.scene, s, frame_start=ik_f0, frame_end=ik_f1)
        if foot_ik_w is not None:
            request_data["foot_ik_weights"] = foot_ik_w
    if s.path_curve is not None and s.path_strength > 0.0:
        curve_payload = sample_blender_curve_bvh(context, s.path_curve)
        if target_calib is not None and curve_payload.get("points_xz_m"):
            curve_payload = _get_retarget_module(s).scale_path_curve_to_canonical(curve_payload, target_calib)
        pts_xz = curve_payload["points_xz_m"]
        if len(pts_xz) >= 2:
            curve_payload["strength"] = float(s.path_strength)
            curve_len_m = sum(
                math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts_xz[:-1], pts_xz[1:])
            )
            if curve_frame_range is not None:
                span_s, span_e, act_s, act_e = curve_frame_range
                denom = max(act_e - act_s, 1)
                curve_payload["u_range"] = [(span_s - act_s) / denom, (span_e - act_s) / denom]
                prog = _sample_progress_fcurve(
                    context.scene,
                    s,
                    frame_start=span_s,
                    frame_end=span_e,
                    full_range=(act_s, act_e),
                    curve_len_m=curve_len_m,
                )
            else:
                prog = _sample_progress_fcurve(context.scene, s, curve_len_m=curve_len_m)
                active_m = [m for m in s.path_markers if bool(getattr(m, "enabled", True))]
                if active_m:
                    c0_m = max(1, int(s.clip_start))
                    curve_payload["extra_hold_frames"] = sum(max(0, int(getattr(m, "hold_frames", 0))) for m in active_m)
                    curve_payload["min_frames_for_markers"] = (
                        max(int(m.frame) + max(0, int(getattr(m, "hold_frames", 0))) for m in active_m) - c0_m + 12
                    )
            if prog is not None:
                curve_payload["progress"] = prog
            request_data["path_curve"] = curve_payload
    handles_payload = _extract_handles_payload(context, s, handle_range=handle_range)
    if handles_payload:
        request_data["handles"] = handles_payload
    return request_data


def _closest_point_on_polyline_2d(px: float, py: float, pts_xy: list):
    """Returns (dist, closest_x, closest_y) from 2D point (px, py) to a polyline."""
    best_d2 = float("inf")
    best_x, best_y = px, py
    for (ax, ay), (bx, by) in zip(pts_xy[:-1], pts_xy[1:]):
        dx, dy = bx - ax, by - ay
        seg_len2 = dx * dx + dy * dy
        if seg_len2 <= 1e-10:
            cx, cy = ax, ay
        else:
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len2))
            cx, cy = ax + t * dx, ay + t * dy
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_x, best_y = cx, cy
    return math.sqrt(best_d2), best_x, best_y


def _get_pelvis_world_bl(context, arm_obj) -> Vector:
    """Returns an armature's evaluated root/pelvis world position in Blender coordinates."""
    arm_eval = arm_obj.evaluated_get(context.evaluated_depsgraph_get())
    root_pb = next((pb for pb in arm_eval.pose.bones if pb.parent is None), None)
    return (arm_eval.matrix_world @ root_pb.head).copy() if root_pb is not None else arm_eval.matrix_world.translation.copy()


def _fit_curve_to_endpoints_xy(curve_obj, start_xy, end_xy) -> bool:
    """Uniformly scales/rotates/translates a Bezier curve in XY so its endpoints match start_xy -> end_xy."""
    if curve_obj is None or curve_obj.type != "CURVE" or not curve_obj.data.splines:
        return False
    spline = curve_obj.data.splines.active or curve_obj.data.splines[0]
    if spline.type != "BEZIER" or len(spline.bezier_points) < 2:
        return False
    mw = curve_obj.matrix_world.copy()
    mw_inv = mw.inverted()
    bpts = spline.bezier_points
    p0_w = mw @ bpts[0].co
    p1_w = mw @ bpts[-1].co
    v_old = Vector((p1_w.x - p0_w.x, p1_w.y - p0_w.y))
    v_new = Vector((float(end_xy[0]) - float(start_xy[0]), float(end_xy[1]) - float(start_xy[1])))
    len_old, len_new = v_old.length, v_new.length
    if len_old < 1e-4 or len_new < 1e-4:
        return False
    scale = len_new / len_old
    d_ang = math.atan2(v_new.y, v_new.x) - math.atan2(v_old.y, v_old.x)
    ca, sa = math.cos(d_ang) * scale, math.sin(d_ang) * scale

    def _xform_w(pt_w: Vector) -> Vector:
        dx = pt_w.x - p0_w.x
        dy = pt_w.y - p0_w.y
        return Vector((float(start_xy[0]) + ca * dx - sa * dy, float(start_xy[1]) + sa * dx + ca * dy, pt_w.z))

    for bp in bpts:
        bp.handle_left_type = "FREE"
        bp.handle_right_type = "FREE"
        bp.co = mw_inv @ _xform_w(mw @ bp.co)
        bp.handle_left = mw_inv @ _xform_w(mw @ bp.handle_left)
        bp.handle_right = mw_inv @ _xform_w(mw @ bp.handle_right)
    curve_obj.data.update_tag()
    return True


def _shift_target_snapshot_xy(context, arm_obj, s, snap: dict, dx_bl: float, dy_bl: float) -> dict:
    """Translates a Target Rig pose snapshot in Blender world XY (updates both deform_pos and control transforms)."""
    if abs(dx_bl) < 1e-5 and abs(dy_bl) < 1e-5:
        return snap
    out = json.loads(json.dumps(snap))
    dx_bvh, dz_bvh = float(dx_bl), -float(dy_bl)
    out["hips_xz_m"] = [float(out["hips_xz_m"][0]) + dx_bvh, float(out["hips_xz_m"][1]) + dz_bvh]
    for bn, pos in out.get("deform_pos", {}).items():
        pos[0] = float(pos[0]) + dx_bvh
        pos[2] = float(pos[2]) + dz_bvh

    # Identify top-level mover controls (Hips/root ancestor + IK targets + IK poles) and shift in Blender Pose space.
    profile = _build_mapping_profile_from_settings(s)
    movers = set()
    hips_b = profile.get("write_map", {}).get("Hips", "")
    if hips_b and hips_b in arm_obj.pose.bones:
        hpb = arm_obj.pose.bones[hips_b]
        if (hpb.bone.use_connect or all(hpb.lock_location)) and hpb.parent is not None:
            anc = hpb.parent
            while anc is not None and (anc.bone.use_connect or all(anc.lock_location)):
                anc = anc.parent
            if anc is not None:
                movers.add(anc.name)
        else:
            movers.add(hips_b)
    for limb, ctl in profile.get("ik_controls", {}).items():
        if profile.get("limb_modes", {}).get(limb) == "IK":
            if ctl.get("target"):
                movers.add(ctl["target"])
            if ctl.get("pole"):
                movers.add(ctl["pole"])

    # Temporarily restore snapshot onto arm_obj to compute exact convert_space local translations, then restore prior pose.
    prior = _capture_target_rig_snapshot(context, arm_obj, s)
    arm_inv = arm_obj.matrix_world.inverted()
    delta_pose = arm_inv.to_3x3() @ Vector((float(dx_bl), float(dy_bl), 0.0))
    try:
        _restore_target_rig_snapshot(context, arm_obj, out)
        # Apply Hips/root first, then IK targets & poles so space-switched children stay exact.
        ordered_movers = sorted(movers, key=lambda n: 0 if n == hips_b or n not in {c.get("pole") for c in profile.get("ik_controls", {}).values()} else 1)
        for bn in ordered_movers:
            pb = arm_obj.pose.bones.get(bn)
            if pb is None or bn not in out.get("ctrl_transforms", {}):
                continue
            m_pose = pb.matrix.copy()
            m_pose.translation = m_pose.translation + delta_pose
            m_local = arm_obj.convert_space(pose_bone=pb, matrix=m_pose, from_space="POSE", to_space="LOCAL")
            for i in range(3):
                if not pb.lock_location[i]:
                    pb.location[i] = m_local.translation[i]
            out["ctrl_transforms"][bn]["loc"] = [float(v) for v in pb.location]
            context.view_layer.update()
    finally:
        _restore_target_rig_snapshot(context, arm_obj, prior)
    return out


def _estimate_upcoming_clip_frames(
    context,
    s,
    use_path_override: bool = True,
    missing_pose_action: str = None,
) -> int:
    """Estimates the clip frame count for the upcoming Generate (mirrors inference/sampler.py)."""
    c0 = max(1, int(s.clip_start))
    if not s.auto_duration:
        return max(16, int(s.clip_end) - c0 + 1)

    target_mode = _is_target_pose_mode(s) and (missing_pose_action != "USE_CANONICAL")
    leg_scale = 1.0
    if target_mode:
        calib = _calibrate_target_rig_from_settings(s)
        if calib is not None:
            leg_scale = max(float(calib["leg_scale"]), 0.15)

    dist_m = 0.0
    if use_path_override and s.path_curve is not None and float(s.path_strength) > 1e-4:
        pts_xz = sample_blender_curve_bvh(context, s.path_curve).get("points_xz_m", [])
        if len(pts_xz) >= 2:
            raw_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts_xz[:-1], pts_xz[1:]))
            dist_m = raw_len / leg_scale if target_mode else raw_len

    if dist_m < 1e-3:
        p0 = p1 = None
        if target_mode:
            c1 = max(c0 + 15, int(s.clip_end))
            if s.target_pose_from_timeline:
                s0 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c0)
                s1 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c1)
                p0, p1 = s0["hips_xz_m"], s1["hips_xz_m"]
            else:
                if s.target_start_snapshot_json:
                    p0 = json.loads(s.target_start_snapshot_json)["hips_xz_m"]
                elif missing_pose_action == "CAPTURE_CANONICAL" and s.start_armature is not None:
                    v0 = _get_pelvis_world_bl(context, s.start_armature)
                    p0 = [float(v0.x), -float(v0.y)]
                elif missing_pose_action in ("CAPTURE_TIMELINE", "ENABLE_TIMELINE"):
                    p0 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c0)["hips_xz_m"]

                if s.target_end_snapshot_json:
                    p1 = json.loads(s.target_end_snapshot_json)["hips_xz_m"]
                elif missing_pose_action == "CAPTURE_CANONICAL" and s.end_armature is not None:
                    v1 = _get_pelvis_world_bl(context, s.end_armature)
                    p1 = [float(v1.x), -float(v1.y)]
                elif missing_pose_action in ("CAPTURE_TIMELINE", "ENABLE_TIMELINE"):
                    p1 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c1)["hips_xz_m"]

            if p0 is not None and p1 is not None:
                dist_m = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / leg_scale
        elif s.start_armature is not None and s.end_armature is not None:
            v0 = _get_pelvis_world_bl(context, s.start_armature)
            v1 = _get_pelvis_world_bl(context, s.end_armature)
            dist_m = math.hypot(v1.x - v0.x, v1.y - v0.y)

    max_f = 1200 if s.enable_chaining else 120
    return max(24, min(max_f, int(round((dist_m / 1.15) * 30.0 * float(s.duration_scale)))))


def _get_timing_reference_frames(context, s) -> int:
    """Returns the prior clip duration that existing In-Betweens & Handles were timed for."""
    if int(s.last_timing_ref_frames) >= 16:
        return int(s.last_timing_ref_frames)
    gen_obj = bpy.data.objects.get("Generated_Motion")
    if gen_obj is not None:
        r0, r1 = _get_armature_frame_range(gen_obj, int(s.clip_start), int(s.clip_end))
        if r1 > r0:
            return int(r1 - r0 + 1)
    c0 = max(1, int(s.clip_start))
    c1 = max(c0 + 15, int(s.clip_end))
    return int(c1 - c0 + 1)


def _estimate_frames_for_conflict_action(
    context,
    s,
    conflicts: list,
    action: str,
    base_est_override: int = None,
) -> int:
    """Estimates upcoming clip frames accounting for a pending FIT_PATH endpoint rescale without mutating the scene."""
    if action == "FIT_PATH" and s.auto_duration and s.path_curve is not None and float(s.path_strength) > 1e-4:
        ep = next((c for c in (conflicts or []) if c.get("kind") == "ENDPOINT"), None)
        if ep is not None:
            ps, pe = ep["path_start_xy"], ep["path_end_xy"]
            ss, se = ep["start_xy"], ep["end_xy"]
            len_old = math.hypot(pe[0] - ps[0], pe[1] - ps[1])
            len_new = math.hypot(se[0] - ss[0], se[1] - ss[1])
            if len_old > 1e-4 and len_new > 1e-4:
                pts_xz = sample_blender_curve_bvh(context, s.path_curve).get("points_xz_m", [])
                if len(pts_xz) >= 2:
                    raw_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts_xz[:-1], pts_xz[1:]))
                    fitted_len = raw_len * (len_new / len_old)
                    target_mode = _is_target_pose_mode(s)
                    leg_scale = 1.0
                    if target_mode:
                        calib = _calibrate_target_rig_from_settings(s)
                        if calib is not None:
                            leg_scale = max(float(calib["leg_scale"]), 0.15)
                    dist_m = fitted_len / leg_scale if target_mode else fitted_len
                    max_f = 1200 if s.enable_chaining else 120
                    return max(24, min(max_f, int(round((dist_m / 1.15) * 30.0 * float(s.duration_scale)))))
    if base_est_override is not None:
        return int(base_est_override)
    return _estimate_upcoming_clip_frames(context, s)


def _capture_target_pose_from_canonical(context, arm_obj, s, canon_arm_obj, frame: int = None) -> dict:
    """Retargets a canonical 100STYLE pose armature onto Target Rig (at the same scene XY) and returns a Target snapshot."""
    rt = _get_retarget_module(s)
    calib = _calibrate_target_rig_from_settings(s)
    if calib is None or calib["mapped_count"] == 0:
        raise ValueError("Target Rig has no mapped bones.")
    pose = extract_armature_pose_bvh(context, canon_arm_obj)
    canon_names = calib["canon_joint_names"]
    canon_root = np.array([pose["root_pos_m"]], dtype=np.float32)
    canon_rots = np.array(
        [[pose["local_rots"].get(jn, np.eye(3, dtype=np.float32)) for jn in canon_names]],
        dtype=np.float32,
    )
    retargeted = rt.retarget_motion_to_target(
        canon_root_m=canon_root,
        canon_local_rots=canon_rots,
        calib=calib,
        apply_target_foot_ik=False,
        scale_root_xz=True,
        anchor_start_xz_m=(float(pose["root_pos_m"][0]), float(pose["root_pos_m"][2])),
    )
    prev_action = arm_obj.animation_data.action if arm_obj.animation_data is not None else None
    saved_pose = {}
    for pb in arm_obj.pose.bones:
        saved_pose[pb.name] = (
            pb.location.copy(),
            pb.rotation_mode,
            pb.rotation_quaternion.copy(),
            pb.rotation_euler.copy(),
            tuple(pb.rotation_axis_angle),
            pb.scale.copy(),
        )
    try:
        bake_retargeted_to_blender_rig(context, arm_obj, retargeted, pose_only=True)
        snap = _capture_target_rig_snapshot(context, arm_obj, s)
        if frame is not None:
            snap["frame"] = int(frame)
    finally:
        for bn, (loc, rmode, rq, re, raa, sc) in saved_pose.items():
            pb = arm_obj.pose.bones.get(bn)
            if pb is not None:
                pb.location = loc
                pb.rotation_mode = rmode
                pb.rotation_quaternion = rq
                pb.rotation_euler = re
                pb.rotation_axis_angle = raa
                pb.scale = sc
        if arm_obj.animation_data is not None:
            arm_obj.animation_data.action = prev_action
        context.view_layer.update()
    return snap


def _capture_target_inbetween_from_canonical(context, arm_obj, s, canon_arm_obj) -> dict:
    """Backward-compatible wrapper around _capture_target_pose_from_canonical."""
    return _capture_target_pose_from_canonical(context, arm_obj, s, canon_arm_obj)


def _get_uncaptured_canonical_inbetweens(s) -> list:
    """Returns indices of canonical In-Between armatures lacking a Target Rig snapshot in Target Pose mode."""
    if s.use_regen_range or not _is_target_pose_mode(s):
        return []
    calib = _calibrate_target_rig_from_settings(s)
    if calib is None or calib["mapped_count"] == 0:
        return []
    return [
        idx
        for idx, item in enumerate(s.inbetweens)
        if (not item.snapshot_json) and item.armature is not None
    ]


def _find_timing_adjustments(
    context,
    s,
    est_frames: int,
    include_uncaptured_inbetweens: bool = False,
) -> dict:
    """Checks if existing fixed In-Betweens, Handles, or Path Markers need proportional rescaling."""
    if s.use_regen_range or not s.use_rig_mapping:
        return {}
    prev_frames = _get_timing_reference_frames(context, s)
    if prev_frames < 16 or est_frames < 16:
        return {}
    ratio = float(est_frames) / float(prev_frames)
    if abs(ratio - 1.0) <= 0.15:
        return {}

    c0 = max(1, int(s.clip_start))
    denom_old = max(prev_frames - 1, 1)
    denom_new = max(est_frames - 1, 1)

    def _remap(f_old: int) -> int:
        u = max(0.0, min(1.0, (int(f_old) - c0) / float(denom_old)))
        return max(c0 + 1, min(c0 + denom_new - 1, c0 + int(round(u * denom_new))))

    target_mode = _is_target_pose_mode(s)
    items = []
    for idx, item in enumerate(s.inbetweens):
        if item.auto_frame:
            continue
        if target_mode and not item.snapshot_json:
            if not (include_uncaptured_inbetweens and item.armature is not None):
                continue
        if (not target_mode) and item.armature is None:
            continue
        old_f = int(item.frame)
        new_f = _remap(old_f)
        pct = int(round(max(0.0, min(1.0, (old_f - c0) / float(denom_old))) * 100.0))
        lbl = item.snapshot_label or (item.armature.name if item.armature else f"InBetween {idx + 1}")
        items.append({
            "kind": "INBETWEEN", "idx": idx, "label": lbl,
            "old": f"F{old_f} ({pct}%)", "new": f"F{new_f}",
            "old_f": old_f, "new_f": new_f,
        })

    for idx, hdl in enumerate(s.handles):
        if not hdl.enabled or hdl.target is None:
            continue
        nf0 = _remap(hdl.frame_start)
        nf1 = max(nf0, _remap(hdl.frame_end))
        p0 = int(round(max(0.0, min(1.0, (int(hdl.frame_start) - c0) / float(denom_old))) * 100.0))
        p1 = int(round(max(0.0, min(1.0, (int(hdl.frame_end) - c0) / float(denom_old))) * 100.0))
        lbl = EFFECTOR_LABELS.get(hdl.effector, hdl.effector)
        items.append({
            "kind": "HANDLE", "idx": idx, "label": f"{lbl} Handle",
            "old": f"F{hdl.frame_start}-F{hdl.frame_end} ({p0}%-{p1}%)", "new": f"F{nf0}-F{nf1}",
            "new_f0": nf0, "new_f1": nf1,
            "new_ease_in": max(0, int(round(int(hdl.ease_in) * ratio))),
            "new_ease_out": max(0, int(round(int(hdl.ease_out) * ratio))),
        })

    for idx, mk in enumerate(s.path_markers):
        if not mk.enabled:
            continue
        nf = _remap(mk.frame)
        items.append({
            "kind": "MARKER", "idx": idx, "label": f"Path Marker {idx + 1}",
            "old": f"F{mk.frame}", "new": f"F{nf}",
            "new_f": nf, "new_hold": max(0, int(round(int(mk.hold_frames) * ratio))),
        })

    if not items:
        return {}
    return {"prev_frames": prev_frames, "est_frames": est_frames, "ratio": ratio, "items": items}


def _apply_timing_adjustments(
    s,
    timing_plan: dict,
    apply_inbetweens: bool = True,
    apply_handles: bool = True,
) -> None:
    """Applies proportional percentage-preserving frame timing updates to In-Betweens, Handles, & Markers."""
    if not timing_plan or not timing_plan.get("items"):
        return
    for it in timing_plan["items"]:
        kind, idx = it["kind"], int(it["idx"])
        if kind == "INBETWEEN" and apply_inbetweens and 0 <= idx < len(s.inbetweens):
            item = s.inbetweens[idx]
            old_f = int(it.get("old_f", item.frame))
            new_f = int(it["new_f"])
            item.frame = new_f
            old_suffix = f" F{old_f}"
            if item.snapshot_label.endswith(old_suffix):
                item.snapshot_label = item.snapshot_label[: -len(old_suffix)] + f" F{new_f}"
        elif kind == "HANDLE" and apply_handles and 0 <= idx < len(s.handles):
            h = s.handles[idx]
            h.frame_end = max(int(it["new_f1"]), int(h.frame_start))
            h.frame_start = int(it["new_f0"])
            h.frame_end = int(it["new_f1"])
            h.ease_in = min(30, int(it["new_ease_in"]))
            h.ease_out = min(30, int(it["new_ease_out"]))
        elif kind == "MARKER" and apply_handles and 0 <= idx < len(s.path_markers):
            mk = s.path_markers[idx]
            mk.frame = int(it["new_f"])
            mk.hold_frames = min(300, int(it["new_hold"]))
    s.last_timing_ref_frames = int(timing_plan["est_frames"])


def _get_missing_target_poses(s) -> list:
    """Returns missing Target Rig snapshot slots (['START', 'END']) when in Target Snapshot mode."""
    if s.use_regen_range or not _is_target_pose_mode(s) or s.target_pose_from_timeline:
        return []
    calib = _calibrate_target_rig_from_settings(s)
    if calib is None or calib["mapped_count"] == 0:
        return []
    missing = []
    if not s.target_start_snapshot_json:
        missing.append("START")
    if not s.target_end_snapshot_json:
        missing.append("END")
    return missing


def _can_capture_missing_from_canonical(s, missing: list) -> bool:
    """Returns True when every missing Target Start/End slot has a corresponding Canonical pose armature."""
    if not missing:
        return False
    for slot in missing:
        if slot == "START" and s.start_armature is None:
            return False
        if slot == "END" and s.end_armature is None:
            return False
    return True


def _find_path_pose_conflicts(
    context,
    s,
    threshold_m: float = 0.35,
    allow_timeline_fallback: bool = False,
    allow_canonical_fallback: bool = False,
    include_uncaptured_inbetweens: bool = False,
) -> list:
    """Finds Start/End endpoint mismatches and active In-Between poses off the active Path Curve."""
    if s.path_curve is None or float(s.path_strength) <= 1e-4:
        return []
    curve_data = sample_blender_curve_bvh(context, s.path_curve)
    pts_xz = curve_data.get("points_xz_m", [])
    if len(pts_xz) < 2:
        return []
    # Inverse of M_BL_TO_BVH: x_bl = x_bvh, y_bl = -z_bvh.
    pts_xy = [(float(px), -float(pz)) for px, pz in pts_xz]

    conflicts = []
    target_mode = _is_target_pose_mode(s)

    # Check Start / End boundary endpoints against Motion_Path start & end (catches scaled-rig path mismatch!).
    if not s.use_regen_range:
        start_xy = end_xy = None
        if target_mode:
            c0 = max(1, int(s.clip_start))
            c1 = max(c0 + 15, int(s.clip_end))
            if s.target_pose_from_timeline:
                s0 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c0)
                s1 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c1)
                start_xy = (float(s0["hips_xz_m"][0]), -float(s0["hips_xz_m"][1]))
                end_xy = (float(s1["hips_xz_m"][0]), -float(s1["hips_xz_m"][1]))
            else:
                if s.target_start_snapshot_json:
                    s0 = json.loads(s.target_start_snapshot_json)
                    start_xy = (float(s0["hips_xz_m"][0]), -float(s0["hips_xz_m"][1]))
                elif allow_canonical_fallback and s.start_armature is not None:
                    p0 = _get_pelvis_world_bl(context, s.start_armature)
                    start_xy = (float(p0.x), float(p0.y))
                elif allow_timeline_fallback:
                    s0 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c0)
                    start_xy = (float(s0["hips_xz_m"][0]), -float(s0["hips_xz_m"][1]))

                if s.target_end_snapshot_json:
                    s1 = json.loads(s.target_end_snapshot_json)
                    end_xy = (float(s1["hips_xz_m"][0]), -float(s1["hips_xz_m"][1]))
                elif allow_canonical_fallback and s.end_armature is not None:
                    p1 = _get_pelvis_world_bl(context, s.end_armature)
                    end_xy = (float(p1.x), float(p1.y))
                elif allow_timeline_fallback:
                    s1 = _capture_target_rig_snapshot(context, s.target_rig, s, frame=c1)
                    end_xy = (float(s1["hips_xz_m"][0]), -float(s1["hips_xz_m"][1]))
        elif s.start_armature is not None and s.end_armature is not None:
            p0 = _get_pelvis_world_bl(context, s.start_armature)
            p1 = _get_pelvis_world_bl(context, s.end_armature)
            start_xy = (float(p0.x), float(p0.y))
            end_xy = (float(p1.x), float(p1.y))

        if start_xy is not None and end_xy is not None:
            d_start = math.hypot(start_xy[0] - pts_xy[0][0], start_xy[1] - pts_xy[0][1])
            d_end = math.hypot(end_xy[0] - pts_xy[-1][0], end_xy[1] - pts_xy[-1][1])
            if d_start > 0.50 or d_end > 0.50:
                conflicts.append({
                    "kind": "ENDPOINT",
                    "idx": -1,
                    "name": f"Path endpoints vs Start/End (start {d_start:.2f}m, end {d_end:.2f}m off)",
                    "dist_m": max(d_start, d_end),
                    "start_xy": start_xy,
                    "end_xy": end_xy,
                    "path_start_xy": pts_xy[0],
                    "path_end_xy": pts_xy[-1],
                    "dx_start": pts_xy[0][0] - start_xy[0],
                    "dy_start": pts_xy[0][1] - start_xy[1],
                    "dx_end": pts_xy[-1][0] - end_xy[0],
                    "dy_end": pts_xy[-1][1] - end_xy[1],
                })

    for idx, item in enumerate(s.inbetweens):
        if float(item.root_weight) <= 0.1:
            continue
        if s.use_regen_range and (item.auto_frame or not (int(s.regen_start) <= int(item.frame) <= int(s.regen_end))):
            continue
        if target_mode:
            if item.snapshot_json:
                isnap = json.loads(item.snapshot_json)
                px, py = float(isnap["hips_xz_m"][0]), -float(isnap["hips_xz_m"][1])
                label = item.snapshot_label or f"Target InBetween {idx + 1}"
            elif include_uncaptured_inbetweens and item.armature is not None:
                pelvis_bl = _get_pelvis_world_bl(context, item.armature)
                px, py = float(pelvis_bl.x), float(pelvis_bl.y)
                label = item.armature.name
            else:
                continue
        else:
            if item.armature is None:
                continue
            pelvis_bl = _get_pelvis_world_bl(context, item.armature)
            px, py = float(pelvis_bl.x), float(pelvis_bl.y)
            label = item.armature.name
        dist_m, cx, cy = _closest_point_on_polyline_2d(px, py, pts_xy)
        if dist_m > threshold_m:
            conflicts.append({
                "kind": "INBETWEEN",
                "idx": idx,
                "name": label,
                "dist_m": dist_m,
                "dx": cx - px,
                "dy": cy - py,
            })
    return conflicts


_BUSY_POPUP_HANDLER_KEY = "_INBTW_BUSY_POPUP_HANDLER"
_BUSY_UI_STATE = {
    "active": False,
    "title": "ML Motion Inbetweener",
    "stage": "",
    "detail": "",
    "start_time": 0.0,
}


def _get_2d_gpu_shader():
    """Returns a 2D uniform-color GPU shader compatible across Blender 3.6 through 5.0."""
    try:
        return gpu.shader.from_builtin("UNIFORM_COLOR")
    except ValueError:
        return gpu.shader.from_builtin("2D_UNIFORM_COLOR")


def _draw_2d_rect(shader, x: float, y: float, w: float, h: float, color: tuple) -> None:
    verts = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    indices = ((0, 1, 2), (0, 2, 3))
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "TRIS", {"pos": verts}, indices=indices).draw(shader)


def _draw_2d_rect_outline(shader, x: float, y: float, w: float, h: float, color: tuple, width: float = 1.5) -> None:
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


def _draw_busy_popup_overlay() -> None:
    """POST_PIXEL modal progress popup centered in the 3D Viewport while worker init/inference runs."""
    if not _BUSY_UI_STATE["active"]:
        return
    region = getattr(bpy.context, "region", None)
    if region is None or region.width < 120 or region.height < 80:
        return

    try:
        ui_scale = 1.0
        prefs = getattr(bpy.context, "preferences", None)
        if prefs is not None and hasattr(prefs, "system"):
            ui_scale = max(0.75, min(2.25, float(getattr(prefs.system, "ui_scale", 1.0))))

        rw, rh = float(region.width), float(region.height)
        card_w = min(rw - 32.0, max(320.0, 440.0 * ui_scale))
        card_h = min(rh - 32.0, 140.0 * ui_scale)
        x0 = 0.5 * (rw - card_w)
        y0 = 0.5 * (rh - card_h)
        pad = 18.0 * ui_scale

        shader = _get_2d_gpu_shader()
        gpu.state.blend_set("ALPHA")

        # Soft modal scrim + drop shadow + dark panel card + accent outline.
        _draw_2d_rect(shader, 0.0, 0.0, rw, rh, (0.0, 0.0, 0.0, 0.24))
        _draw_2d_rect(shader, x0 + 4.0, y0 - 4.0, card_w, card_h, (0.0, 0.0, 0.0, 0.42))
        _draw_2d_rect(shader, x0, y0, card_w, card_h, (0.11, 0.12, 0.14, 0.96))
        _draw_2d_rect_outline(shader, x0, y0, card_w, card_h, (0.28, 0.65, 1.0, 0.92), width=1.6)

        # Animated indeterminate progress bar.
        bar_x = x0 + pad
        bar_y = y0 + 18.0 * ui_scale
        bar_w = max(40.0, card_w - 2.0 * pad)
        bar_h = 8.0 * ui_scale
        _draw_2d_rect(shader, bar_x, bar_y, bar_w, bar_h, (0.20, 0.22, 0.26, 1.0))

        elapsed = max(0.0, time.perf_counter() - float(_BUSY_UI_STATE["start_time"]))
        seg_w = bar_w * 0.30
        phase = 0.5 * (1.0 - math.cos(math.pi * (elapsed / 0.85)))
        seg_x = bar_x + phase * (bar_w - seg_w)
        _draw_2d_rect(shader, seg_x, bar_y, seg_w, bar_h, (0.26, 0.66, 1.0, 0.96))

        # Crisp text labels via Blender's built-in blf module (2-arg blf.size works in Blender 3.6-5.0).
        font_id = 0
        title = str(_BUSY_UI_STATE["title"] or "ML Motion Inbetweener")
        stage = str(_BUSY_UI_STATE["stage"] or "Working...")
        detail = str(_BUSY_UI_STATE["detail"] or "")
        elapsed_txt = f"{elapsed:.1f}s"

        blf.size(font_id, int(round(15 * ui_scale)))
        blf.color(font_id, 0.96, 0.97, 0.99, 1.0)
        blf.position(font_id, x0 + pad, y0 + card_h - 28.0 * ui_scale, 0)
        blf.draw(font_id, title)

        blf.size(font_id, int(round(12 * ui_scale)))
        blf.color(font_id, 0.66, 0.70, 0.76, 1.0)
        tw, _ = blf.dimensions(font_id, elapsed_txt)
        blf.position(font_id, x0 + card_w - pad - tw, y0 + card_h - 28.0 * ui_scale, 0)
        blf.draw(font_id, elapsed_txt)

        blf.size(font_id, int(round(13 * ui_scale)))
        blf.color(font_id, 0.48, 0.80, 1.0, 1.0)
        blf.position(font_id, x0 + pad, y0 + card_h - 54.0 * ui_scale, 0)
        blf.draw(font_id, stage)

        if detail:
            blf.size(font_id, int(round(11 * ui_scale)))
            blf.color(font_id, 0.78, 0.81, 0.86, 0.95)
            max_w = bar_w
            for line_idx, raw_line in enumerate(detail.splitlines()[:2]):
                shown_line = raw_line
                while len(shown_line) > 12 and blf.dimensions(font_id, shown_line)[0] > max_w:
                    shown_line = shown_line[:-4] + "..."
                blf.position(font_id, x0 + pad, y0 + card_h - (76.0 + 18.0 * line_idx) * ui_scale, 0)
                blf.draw(font_id, shown_line)
    except Exception:
        pass
    finally:
        gpu.state.blend_set("NONE")
        gpu.state.line_width_set(1.0)


def _install_busy_popup_handler() -> None:
    _remove_busy_popup_handler(clear_active=False)
    bpy.app.driver_namespace[_BUSY_POPUP_HANDLER_KEY] = bpy.types.SpaceView3D.draw_handler_add(
        _draw_busy_popup_overlay, (), "WINDOW", "POST_PIXEL"
    )


def _remove_busy_popup_handler(clear_active: bool = True) -> None:
    prev = bpy.app.driver_namespace.pop(_BUSY_POPUP_HANDLER_KEY, None)
    if prev is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(prev, "WINDOW")
        except Exception:
            pass
    if clear_active:
        _BUSY_UI_STATE["active"] = False


class INBTW_OT_CaptureTargetPose(bpy.types.Operator):
    bl_idname = "inbetweener.capture_target_pose"
    bl_label = "Capture Target Pose"
    bl_description = "Capture or restore a Start, End, Range, or In-Between pose directly from your mapped Target Rig"

    slot: bpy.props.EnumProperty(
        items=[
            ("START", "Start", "Start boundary pose"),
            ("END", "End", "End boundary pose"),
            ("RANGE", "Range", "Capture both Start (clip Start F) and End (clip End F) from timeline"),
            ("CANONICAL_BOTH", "From Canonical", "Retarget Canonical Start and End poses onto Target Rig at their exact scene positions"),
            ("INBETWEEN_ADD", "Add In-Between", "Add a new captured In-Between pose at the current frame"),
            ("INBETWEEN_ACTIVE", "Active In-Between", "Update or restore the selected In-Between pose"),
        ],
        default="START",
    )
    action: bpy.props.EnumProperty(
        items=[
            ("CAPTURE", "Capture", "Capture current Target Rig pose"),
            ("RESTORE", "Restore", "Restore captured pose onto Target Rig"),
            ("CLEAR", "Clear", "Clear captured snapshot"),
        ],
        default="CAPTURE",
    )

    def execute(self, context):
        s = context.scene.inbetweener_settings
        arm = s.target_rig
        if arm is None or arm.type != "ARMATURE":
            self.report({"ERROR"}, "Select and Auto-Map a Target Rig in the Mapping tab first.")
            return {"CANCELLED"}
        calib = _calibrate_target_rig_from_settings(s)
        if calib is None or calib["mapped_count"] == 0:
            self.report({"ERROR"}, "Target Rig has no mapped bones. Click Auto-Map in the Mapping tab.")
            return {"CANCELLED"}

        cur_f = int(context.scene.frame_current)
        if self.slot == "RANGE":
            f0 = max(1, int(s.clip_start))
            f1 = max(f0 + 1, int(s.clip_end))
            snap0 = _capture_target_rig_snapshot(context, arm, s, frame=f0)
            snap1 = _capture_target_rig_snapshot(context, arm, s, frame=f1)
            s.target_start_snapshot_json = json.dumps(snap0)
            s.target_start_frame = f0
            s.target_end_snapshot_json = json.dumps(snap1)
            s.target_end_frame = f1
            self.report({"INFO"}, f"Captured Start (F{f0}) and End (F{f1}) from {arm.name}.")
            return {"FINISHED"}

        if self.slot == "CANONICAL_BOTH":
            if s.start_armature is None or s.end_armature is None:
                self.report({"ERROR"}, "Assign Canonical Start and End skeletons first.")
                return {"CANCELLED"}
            f0 = max(1, int(s.clip_start))
            f1 = max(f0 + 1, int(s.clip_end))
            snap0 = _capture_target_pose_from_canonical(context, arm, s, s.start_armature, frame=f0)
            snap1 = _capture_target_pose_from_canonical(context, arm, s, s.end_armature, frame=f1)
            s.target_start_snapshot_json = json.dumps(snap0)
            s.target_start_frame = f0
            s.target_end_snapshot_json = json.dumps(snap1)
            s.target_end_frame = f1
            self.report({"INFO"}, f"Retargeted {s.start_armature.name} & {s.end_armature.name} onto {arm.name}.")
            return {"FINISHED"}

        if self.slot == "START":
            if self.action == "CLEAR":
                s.target_start_snapshot_json = ""
                return {"FINISHED"}
            if self.action == "RESTORE":
                if not s.target_start_snapshot_json:
                    self.report({"WARNING"}, "No Start pose captured yet.")
                    return {"CANCELLED"}
                _restore_target_rig_snapshot(context, arm, json.loads(s.target_start_snapshot_json))
                self.report({"INFO"}, f"Restored Start pose (F{s.target_start_frame}).")
                return {"FINISHED"}
            snap = _capture_target_rig_snapshot(context, arm, s)
            s.target_start_snapshot_json = json.dumps(snap)
            s.target_start_frame = cur_f
            self.report({"INFO"}, f"Captured Start pose from {arm.name} (F{cur_f}).")
            return {"FINISHED"}

        if self.slot == "END":
            if self.action == "CLEAR":
                s.target_end_snapshot_json = ""
                return {"FINISHED"}
            if self.action == "RESTORE":
                if not s.target_end_snapshot_json:
                    self.report({"WARNING"}, "No End pose captured yet.")
                    return {"CANCELLED"}
                _restore_target_rig_snapshot(context, arm, json.loads(s.target_end_snapshot_json))
                self.report({"INFO"}, f"Restored End pose (F{s.target_end_frame}).")
                return {"FINISHED"}
            snap = _capture_target_rig_snapshot(context, arm, s)
            s.target_end_snapshot_json = json.dumps(snap)
            s.target_end_frame = cur_f
            self.report({"INFO"}, f"Captured End pose from {arm.name} (F{cur_f}).")
            return {"FINISHED"}

        if self.slot == "INBETWEEN_ADD":
            snap = _capture_target_rig_snapshot(context, arm, s)
            item = s.inbetweens.add()
            item.armature = None
            item.snapshot_json = json.dumps(snap)
            item.snapshot_label = f"{arm.name} F{cur_f}"
            item.auto_frame = False
            item.frame = max(2, min(1199, cur_f))
            s.active_inbetween_idx = len(s.inbetweens) - 1
            self.report({"INFO"}, f"Captured In-Between pose at F{cur_f}.")
            return {"FINISHED"}

        if self.slot == "INBETWEEN_ACTIVE":
            if not (0 <= s.active_inbetween_idx < len(s.inbetweens)):
                return {"CANCELLED"}
            item = s.inbetweens[s.active_inbetween_idx]
            if self.action == "RESTORE":
                if not item.snapshot_json:
                    self.report({"WARNING"}, "Selected In-Between has no Target Rig snapshot.")
                    return {"CANCELLED"}
                _restore_target_rig_snapshot(context, arm, json.loads(item.snapshot_json))
                self.report({"INFO"}, f"Restored In-Between pose ({item.snapshot_label}).")
                return {"FINISHED"}
            snap = _capture_target_rig_snapshot(context, arm, s)
            item.snapshot_json = json.dumps(snap)
            item.snapshot_label = f"{arm.name} F{cur_f}"
            if not item.auto_frame:
                item.frame = max(2, min(1199, cur_f))
            self.report({"INFO"}, f"Updated In-Between pose from F{cur_f}.")
            return {"FINISHED"}

        return {"CANCELLED"}


class INBTW_OT_AutoMapRig(bpy.types.Operator):
    bl_idname = "inbetweener.auto_map_rig"
    bl_label = "Auto-Map Target Rig"
    bl_description = "Map Target Rig bones automatically (or load a matching saved template from mapping_templates/)"

    map_choice: bpy.props.EnumProperty(
        name="Mapping Method",
        items=[
            ("AUTO", "Detect Automatically", "Run generic semantic + 3D geometry + UI control detection & micro-nudge verification"),
            ("TEMPLATE", "Use Saved Template", "Load the matching JSON preset from mapping_templates/"),
        ],
        default="AUTO",
        options={"HIDDEN"},
    )
    force_auto: bpy.props.BoolProperty(default=False, options={"HIDDEN"})
    _pending_match: dict = {}

    def invoke(self, context, event):
        s = context.scene.inbetweener_settings
        arm = s.target_rig
        if arm is None or arm.type != "ARMATURE":
            self.report({"ERROR"}, "Please select a Target Rig armature first.")
            return {"CANCELLED"}
        self._pending_match = {}
        if not self.force_auto:
            rt = _get_retarget_module(s)
            matches = rt.find_matching_templates(
                [b.name for b in arm.data.bones],
                _get_mapping_template_dirs(s),
                ik_props=_collect_rig_ik_props(arm),
            )
            if matches:
                self._pending_match = matches[0]
                self.map_choice = "AUTO"
                return context.window_manager.invoke_props_dialog(self, width=420)
        self.map_choice = "AUTO"
        return self.execute(context)

    def draw(self, context):
        layout = self.layout
        m = self._pending_match
        if m:
            layout.label(
                text=f"Saved template found: '{m['name']}' ({m['match_pct']}% bone match)",
                icon="PRESET",
            )
            box = layout.box()
            box.label(text="Choose how to map this Target Rig:", icon="CON_ARMATURE")
            layout.prop(self, "map_choice", expand=True)

    def execute(self, context):
        s = context.scene.inbetweener_settings
        arm = s.target_rig
        if arm is None or arm.type != "ARMATURE":
            self.report({"ERROR"}, "Please select a Target Rig armature first.")
            return {"CANCELLED"}

        if self.map_choice == "TEMPLATE":
            match = self._pending_match
            if not match:
                rt = _get_retarget_module(s)
                matches = rt.find_matching_templates(
                    [b.name for b in arm.data.bones],
                    _get_mapping_template_dirs(s),
                    ik_props=_collect_rig_ik_props(arm),
                )
                match = matches[0] if matches else {}
            if match:
                _apply_mapping_profile_to_settings(s, match["profile"])
                calib = _calibrate_target_rig_from_settings(s)
                self._pending_match = {}
                self.report(
                    {"INFO"},
                    f"Loaded template '{calib['template']}' ({calib['mapped_count']}/23, {calib['leg_scale']:.2f}x)",
                )
                return {"FINISHED"}

        self._pending_match = {}
        calib = _run_automatic_rig_mapping(context, arm, s)
        self.report({"INFO"}, f"Auto-mapped {calib['template']} ({calib['mapped_count']}/23, {calib['leg_scale']:.2f}x)")
        return {"FINISHED"}


class INBTW_OT_PickActiveBone(bpy.types.Operator):
    bl_idname = "inbetweener.pick_active_bone"
    bl_label = "Use Active Bone"
    bl_description = "Assign the currently active bone in Pose Mode to this mapping slot"

    canonical_bone: bpy.props.StringProperty(default="")
    field_kind: bpy.props.StringProperty(default="read")  # 'read' | 'write' | settings prop name

    def execute(self, context):
        s = context.scene.inbetweener_settings
        pb = getattr(context, "active_pose_bone", None)
        if pb is None:
            self.report({"WARNING"}, "Select a bone in Pose Mode on your Target Rig first.")
            return {"CANCELLED"}
        if self.field_kind in ("read", "write"):
            _ensure_mapping_rows(s)
            item = _get_mapping_item(s, self.canonical_bone)
            if item is not None:
                if self.field_kind == "read":
                    item.read_bone = pb.name
                    if not s.mapping_split_controls:
                        item.write_bone = pb.name
                else:
                    item.write_bone = pb.name
        elif hasattr(s, self.field_kind):
            setattr(s, self.field_kind, pb.name)
        _calibrate_target_rig_from_settings(s)
        return {"FINISHED"}


class INBTW_OT_CaptureTPose(bpy.types.Operator):
    bl_idname = "inbetweener.capture_tpose"
    bl_label = "Capture T-Pose"
    bl_description = "Capture the Target Rig's current posed state as its T-Pose reference (or reset to Rest Pose)"

    reset: bpy.props.BoolProperty(default=False, options={"HIDDEN"})

    def execute(self, context):
        s = context.scene.inbetweener_settings
        arm = s.target_rig
        if arm is None or arm.type != "ARMATURE":
            self.report({"ERROR"}, "Select a Target Rig first.")
            return {"CANCELLED"}
        if self.reset:
            s.mapping_use_custom_tpose = False
            s.mapping_custom_tpose_json = ""
            _calibrate_target_rig_from_settings(s)
            self.report({"INFO"}, "Reset calibration to Rest Pose.")
            return {"FINISHED"}
        rest_pos, rest_rot = _collect_rig_rest_transforms_bvh(arm, use_current_pose=True)
        s.mapping_custom_tpose_json = json.dumps({"rest_pos": rest_pos, "rest_rot": rest_rot})
        s.mapping_use_custom_tpose = True
        _calibrate_target_rig_from_settings(s)
        self.report({"INFO"}, "Captured current pose as T-Pose reference.")
        return {"FINISHED"}


class INBTW_OT_SaveMappingPreset(bpy.types.Operator, ExportHelper):
    bl_idname = "inbetweener.save_mapping_preset"
    bl_label = "Save Mapping"
    bl_description = "Save current Target Rig mapping profile to a reusable JSON preset"
    filename_ext = ".json"
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        s = context.scene.inbetweener_settings
        profile = _build_mapping_profile_from_settings(s)
        Path(self.filepath).write_text(json.dumps(profile, indent=2), encoding="utf-8")
        self.report({"INFO"}, f"Saved mapping preset to {Path(self.filepath).name}")
        return {"FINISHED"}


class INBTW_OT_LoadMappingPreset(bpy.types.Operator, ImportHelper):
    bl_idname = "inbetweener.load_mapping_preset"
    bl_label = "Load Mapping"
    bl_description = "Load a saved Target Rig mapping JSON preset"
    filename_ext = ".json"
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        s = context.scene.inbetweener_settings
        profile = json.loads(Path(self.filepath).read_text(encoding="utf-8"))
        _apply_mapping_profile_to_settings(s, profile)
        _calibrate_target_rig_from_settings(s)
        self.report({"INFO"}, f"Loaded mapping preset '{profile.get('template', 'Custom')}'")
        return {"FINISHED"}


class INBTW_OT_RetargetGenerated(bpy.types.Operator):
    bl_idname = "inbetweener.retarget_generated"
    bl_label = "Retarget Generated_Motion"
    bl_description = "Retarget the current Generated_Motion clip onto Target Rig without re-running neural inference"

    def execute(self, context):
        s = context.scene.inbetweener_settings
        if bpy.data.objects.get("Generated_Motion") is None:
            self.report({"ERROR"}, "No Generated_Motion armature found. Generate motion first.")
            return {"CANCELLED"}
        if s.target_rig is None or s.target_rig.type != "ARMATURE":
            self.report({"ERROR"}, "Please select a Target Rig armature first.")
            return {"CANCELLED"}
        mval = _validate_target_rig_mapping(s)
        if mval["errors"]:
            shown = ", ".join(mval["errors"][:5])
            extra = f" (+{len(mval['errors']) - 5} more)" if len(mval["errors"]) > 5 else ""
            self.report({"ERROR"}, f"Missing required Target Rig mapping(s): {shown}{extra}")
            return {"CANCELLED"}
        t0 = time.perf_counter()
        ok = _retarget_existing_generated_motion(context, s)
        if not ok:
            self.report({"ERROR"}, "Mapping has no valid bones. Click Auto-Map first.")
            return {"CANCELLED"}
        elapsed_s = time.perf_counter() - t0
        s.last_status = f"Retargeted to {s.target_rig.name} in {elapsed_s:.2f}s"
        self.report({"INFO"}, s.last_status)
        return {"FINISHED"}


class INBTW_OT_Generate(bpy.types.Operator):
    bl_idname = "inbetweener.generate"
    bl_label = "Generate Motion"
    bl_description = "Generate full clip or locally regenerate the selected Start-End frame range (auto-warms worker)"

    increment_seed: bpy.props.BoolProperty(default=False, options={"HIDDEN"})
    missing_pose_action: bpy.props.EnumProperty(
        name="Missing Poses",
        items=[
            ("CAPTURE_CANONICAL", "Retarget Canonical Start/End onto Target Rig", "Retarget existing Canonical Start/End pose(s) onto your Target Rig at their exact scene positions"),
            ("CAPTURE_TIMELINE", "Capture Missing Pose(s) from Timeline", "Capture missing Start/End snapshots from Target Rig at Clip Start / Clip End"),
            ("ENABLE_TIMELINE", "Enable 'Read Directly From Timeline'", "Read Start & End directly from keyframed Target Rig timeline (preserves outer keys)"),
            ("USE_CANONICAL", "Switch to Canonical Rigs (Retarget Output)", "Generate from Canonical Start/End skeletons and retarget onto Target Rig"),
        ],
        default="CAPTURE_CANONICAL",
        options={"HIDDEN"},
    )
    conflict_action: bpy.props.EnumProperty(
        name="Resolution",
        items=[
            ("MOVE_TO_PATH", "Move Pose(s) to Path", "Shift conflicting Start/End and In-Between pose XY onto the Path Curve"),
            ("FIT_PATH", "Fit Path Curve to Start/End", "Scale/align Motion_Path endpoints to match your Start & End poses (keeps curve shape)"),
            ("SOFTEN_ROOT", "Ignore Pose Root (Follow Path)", "Unlock conflicting End / In-Between root weights so the Path drives root XY"),
            ("CONTINUE", "Continue Anyway", "Keep both as-is and generate"),
        ],
        default="MOVE_TO_PATH",
        options={"HIDDEN"},
    )
    capture_canonical_inbetweens: bpy.props.BoolProperty(
        name="Capture Canonical In-Between(s) onto Target Rig",
        default=True,
        description="Retarget existing canonical In-Between pose(s) onto your Target Rig at the same path position",
    )
    rescale_inbetween_timing: bpy.props.BoolProperty(
        name="Adjust In-Between Timing Proportionally",
        default=True,
        description="Keep fixed-frame In-Between poses at the same % of the new clip duration",
    )
    rescale_handle_timing: bpy.props.BoolProperty(
        name="Adjust Handle & Marker Timing Proportionally",
        default=True,
        description="Keep 3D Effector Handles and Path Timing Markers at the same % of the new clip duration",
    )
    _pending_missing_poses: list = []
    _can_capture_canonical_missing: bool = False
    _pending_uncap_inbetweens: list = []
    _pending_conflicts: list = []
    _pending_conflicts_canonical: list = []
    _pending_conflicts_timeline: list = []
    _pending_est_frames_map: dict = {}
    _pending_timing_plan: dict = {}
    _captured_end_from_canonical: bool = False
    _dialog_shown: bool = False

    @classmethod
    def description(cls, context, properties):
        if getattr(properties, "increment_seed", False):
            return "Next Seed: increment Seed (+1) and generate a new motion variation"
        return cls.bl_description

    def invoke(self, context, event):
        if _BUSY_UI_STATE["active"]:
            self.report({"WARNING"}, "Generation is already in progress.")
            return {"CANCELLED"}
        s = context.scene.inbetweener_settings
        if s.use_rig_mapping:
            if s.target_rig is None or s.target_rig.type != "ARMATURE":
                self.report({"ERROR"}, "Target Rig Mapping is enabled, but no Target Rig is selected in the Mapping tab.")
                return {"CANCELLED"}
            mval = _validate_target_rig_mapping(s)
            if mval["errors"]:
                shown = ", ".join(mval["errors"][:5])
                extra = f" (+{len(mval['errors']) - 5} more)" if len(mval["errors"]) > 5 else ""
                self.report({"ERROR"}, f"Missing required Target Rig mapping(s): {shown}{extra}")
                return {"CANCELLED"}
        missing = _get_missing_target_poses(s)
        can_cap_canon = _can_capture_missing_from_canonical(s, missing)
        uncap_inbs = _get_uncaptured_canonical_inbetweens(s)
        conflicts_tl = _find_path_pose_conflicts(
            context,
            s,
            allow_timeline_fallback=bool(missing),
            include_uncaptured_inbetweens=bool(uncap_inbs),
        )
        if can_cap_canon:
            conflicts_canon = _find_path_pose_conflicts(
                context,
                s,
                allow_canonical_fallback=True,
                include_uncaptured_inbetweens=bool(uncap_inbs),
            )
            default_missing_action = "CAPTURE_CANONICAL"
            conflicts = conflicts_canon
        else:
            conflicts_canon = conflicts_tl
            default_missing_action = "CAPTURE_TIMELINE"
            conflicts = conflicts_tl

        est_map = {}
        if missing:
            if can_cap_canon:
                est_map["CAPTURE_CANONICAL"] = _estimate_upcoming_clip_frames(
                    context, s, missing_pose_action="CAPTURE_CANONICAL"
                )
            est_tl = _estimate_upcoming_clip_frames(context, s, missing_pose_action="CAPTURE_TIMELINE")
            est_map["CAPTURE_TIMELINE"] = est_tl
            est_map["ENABLE_TIMELINE"] = est_tl
            est_f = est_map[default_missing_action]
        else:
            est_f = _estimate_upcoming_clip_frames(context, s)
            est_map["DEFAULT"] = est_f

        timing_plan = _find_timing_adjustments(context, s, est_f, include_uncaptured_inbetweens=bool(uncap_inbs))
        if missing or uncap_inbs or conflicts or timing_plan:
            self._pending_missing_poses = missing
            self._can_capture_canonical_missing = can_cap_canon
            self._pending_uncap_inbetweens = uncap_inbs
            self._pending_conflicts = conflicts
            self._pending_conflicts_canonical = conflicts_canon
            self._pending_conflicts_timeline = conflicts_tl
            self._pending_est_frames_map = est_map
            self._pending_timing_plan = timing_plan
            self._captured_end_from_canonical = False
            self._dialog_shown = True
            self.missing_pose_action = default_missing_action
            self.capture_canonical_inbetweens = True
            self.conflict_action = "MOVE_TO_PATH"
            self.rescale_inbetween_timing = True
            self.rescale_handle_timing = True
            return context.window_manager.invoke_props_dialog(self, width=460)
        self._pending_missing_poses = []
        self._can_capture_canonical_missing = False
        self._pending_uncap_inbetweens = []
        self._pending_conflicts = []
        self._pending_conflicts_canonical = []
        self._pending_conflicts_timeline = []
        self._pending_est_frames_map = {}
        self._pending_timing_plan = {}
        self._captured_end_from_canonical = False
        self._dialog_shown = False
        return self.execute(context)

    def draw(self, context):
        layout = self.layout
        s = context.scene.inbetweener_settings
        shown_any = False

        if self._pending_missing_poses:
            shown_any = True
            c0 = max(1, int(s.clip_start))
            c1 = max(c0 + 15, int(s.clip_end))
            tgt_name = s.target_rig.name if s.target_rig else "Target Rig"
            layout.label(text="Target Rig Start/End pose(s) not captured:", icon="ERROR")
            mbox = layout.box()
            use_canon_preview = self._can_capture_canonical_missing and self.missing_pose_action == "CAPTURE_CANONICAL"
            if "START" in self._pending_missing_poses:
                if use_canon_preview and s.start_armature is not None:
                    mbox.label(text=f"• Start: {s.start_armature.name} -> {tgt_name} (same pose & position)", icon="CON_ARMATURE")
                else:
                    mbox.label(text=f"• Missing Start Pose (Timeline F{c0})", icon="KEYFRAME")
            if "END" in self._pending_missing_poses:
                if use_canon_preview and s.end_armature is not None:
                    mbox.label(text=f"• End: {s.end_armature.name} -> {tgt_name} (same pose & position)", icon="CON_ARMATURE")
                else:
                    mbox.label(text=f"• Missing End Pose (Timeline F{c1})", icon="KEYFRAME")
            mcol = layout.column(align=True)
            if self._can_capture_canonical_missing:
                mcol.prop_enum(self, "missing_pose_action", "CAPTURE_CANONICAL")
            mcol.prop_enum(self, "missing_pose_action", "CAPTURE_TIMELINE")
            mcol.prop_enum(self, "missing_pose_action", "ENABLE_TIMELINE")
            mcol.prop_enum(self, "missing_pose_action", "USE_CANONICAL")

        switching_to_canonical = bool(self._pending_missing_poses) and self.missing_pose_action == "USE_CANONICAL"
        if switching_to_canonical:
            return

        if self._pending_uncap_inbetweens:
            if shown_any:
                layout.separator()
            shown_any = True
            layout.label(text="Canonical In-Between(s) not captured on Target Rig:", icon="KEYFRAME_HLT")
            layout.prop(self, "capture_canonical_inbetweens")
            if self.capture_canonical_inbetweens:
                ubox = layout.box()
                tgt_name = s.target_rig.name if s.target_rig else "Target Rig"
                for idx in self._pending_uncap_inbetweens[:6]:
                    if 0 <= idx < len(s.inbetweens):
                        it = s.inbetweens[idx]
                        aname = it.armature.name if it.armature else f"InBetween {idx + 1}"
                        ubox.label(text=f"• {aname} -> {tgt_name} (same pose & path spot)", icon="CON_ARMATURE")

        inc_uncap = bool(self._pending_uncap_inbetweens and self.capture_canonical_inbetweens)
        raw_conflicts = (
            self._pending_conflicts_canonical
            if (self._pending_missing_poses and self._can_capture_canonical_missing and self.missing_pose_action == "CAPTURE_CANONICAL")
            else self._pending_conflicts_timeline
        )
        active_conflicts = [
            c for c in raw_conflicts
            if c.get("kind") != "INBETWEEN"
            or int(c.get("idx", -1)) not in self._pending_uncap_inbetweens
            or inc_uncap
        ]
        if active_conflicts:
            if shown_any:
                layout.separator()
            shown_any = True
            layout.label(text="Pose(s) conflict with Path Curve:", icon="ERROR")
            box = layout.box()
            for c in active_conflicts:
                if c.get("kind") == "ENDPOINT":
                    box.label(text=f"• {c['name']}", icon="CURVE_BEZCURVE")
                else:
                    box.label(text=f"• {c['name']} is {c['dist_m']:.2f}m off the path", icon="ARMATURE_DATA")
            layout.prop(self, "conflict_action", expand=True)

        if self._pending_missing_poses:
            base_est = self._pending_est_frames_map.get(
                self.missing_pose_action,
                self._pending_est_frames_map.get("CAPTURE_TIMELINE", _estimate_upcoming_clip_frames(context, s)),
            )
        else:
            base_est = self._pending_est_frames_map.get("DEFAULT", _estimate_upcoming_clip_frames(context, s))
        live_est = _estimate_frames_for_conflict_action(
            context, s, active_conflicts, self.conflict_action, base_est_override=base_est
        )
        tp_live = _find_timing_adjustments(context, s, live_est, include_uncaptured_inbetweens=inc_uncap)
        tp_base = _find_timing_adjustments(context, s, base_est, include_uncaptured_inbetweens=inc_uncap)
        tp_show = tp_live or tp_base
        if tp_show:
            if shown_any:
                layout.separator()
            is_active = bool(tp_live)
            if is_active:
                layout.label(
                    text=f"Clip length changed ({tp_live['prev_frames']}f -> ~{tp_live['est_frames']}f):",
                    icon="TIME",
                )
            else:
                layout.label(
                    text=f"Timing stays ~{live_est}f for Fit Path (rescales to ~{tp_show['est_frames']}f if path isn't scaled):",
                    icon="TIME",
                )
            tcol = layout.column()
            tcol.enabled = is_active
            inb_items = [it for it in tp_show["items"] if it["kind"] == "INBETWEEN"]
            hdl_items = [it for it in tp_show["items"] if it["kind"] != "INBETWEEN"]
            if inb_items:
                tcol.prop(self, "rescale_inbetween_timing")
                if self.rescale_inbetween_timing:
                    ibox = tcol.box()
                    for it in inb_items[:6]:
                        ibox.label(text=f"• {it['label']}: {it['old']} -> {it['new']}", icon="KEYFRAME")
            if hdl_items:
                tcol.prop(self, "rescale_handle_timing")
                if self.rescale_handle_timing:
                    hbox = tcol.box()
                    for it in hdl_items[:6]:
                        hbox.label(text=f"• {it['label']}: {it['old']} -> {it['new']}", icon="EMPTY_DATA")

    def _apply_conflict_resolution(self, context, s) -> None:
        switched_to_canonical = False
        self._captured_end_from_canonical = False
        active_conflicts = self._pending_conflicts
        if self._pending_missing_poses:
            c0 = max(1, int(s.clip_start))
            c1 = max(c0 + 15, int(s.clip_end))
            arm = s.target_rig
            if self.missing_pose_action == "CAPTURE_CANONICAL" and self._can_capture_canonical_missing:
                active_conflicts = self._pending_conflicts_canonical
                if "START" in self._pending_missing_poses and arm is not None and s.start_armature is not None:
                    snap0 = _capture_target_pose_from_canonical(context, arm, s, s.start_armature, frame=c0)
                    s.target_start_snapshot_json = json.dumps(snap0)
                    s.target_start_frame = c0
                if "END" in self._pending_missing_poses and arm is not None and s.end_armature is not None:
                    snap1 = _capture_target_pose_from_canonical(context, arm, s, s.end_armature, frame=c1)
                    s.target_end_snapshot_json = json.dumps(snap1)
                    s.target_end_frame = c1
                    self._captured_end_from_canonical = True
            elif self.missing_pose_action == "CAPTURE_TIMELINE":
                active_conflicts = self._pending_conflicts_timeline
                if "START" in self._pending_missing_poses and arm is not None:
                    s.target_start_snapshot_json = json.dumps(_capture_target_rig_snapshot(context, arm, s, frame=c0))
                    s.target_start_frame = c0
                if "END" in self._pending_missing_poses and arm is not None:
                    s.target_end_snapshot_json = json.dumps(_capture_target_rig_snapshot(context, arm, s, frame=c1))
                    s.target_end_frame = c1
            elif self.missing_pose_action == "ENABLE_TIMELINE":
                active_conflicts = self._pending_conflicts_timeline
                s.target_pose_from_timeline = True
            elif self.missing_pose_action == "USE_CANONICAL":
                s.target_pose_source = "CANONICAL"
                switched_to_canonical = True

        captured_inb_indices = set()
        if (not switched_to_canonical) and self._pending_uncap_inbetweens and self.capture_canonical_inbetweens and s.target_rig is not None:
            arm = s.target_rig
            for idx in self._pending_uncap_inbetweens:
                if 0 <= idx < len(s.inbetweens):
                    it = s.inbetweens[idx]
                    if it.armature is not None and not it.snapshot_json:
                        snap = _capture_target_pose_from_canonical(context, arm, s, it.armature, frame=int(it.frame))
                        it.snapshot_json = json.dumps(snap)
                        it.snapshot_label = f"{it.armature.name} ({arm.name}) F{it.frame}"
                        captured_inb_indices.add(idx)

        target_mode = _is_target_pose_mode(s)
        if (not switched_to_canonical) and active_conflicts and self.conflict_action != "CONTINUE":
            for c in active_conflicts:
                if c.get("kind") == "ENDPOINT":
                    if self.conflict_action == "FIT_PATH" and s.path_curve is not None:
                        if _fit_curve_to_endpoints_xy(s.path_curve, c["start_xy"], c["end_xy"]) and captured_inb_indices:
                            # Scale freshly captured canonical In-Betweens along with the fitted path curve.
                            ps, pe = c["path_start_xy"], c["path_end_xy"]
                            ss, se = c["start_xy"], c["end_xy"]
                            len_old = math.hypot(pe[0] - ps[0], pe[1] - ps[1])
                            len_new = math.hypot(se[0] - ss[0], se[1] - ss[1])
                            if len_old > 1e-4 and len_new > 1e-4:
                                sc = len_new / len_old
                                d_ang = math.atan2(se[1] - ss[1], se[0] - ss[0]) - math.atan2(pe[1] - ps[1], pe[0] - ps[0])
                                ca, sa = math.cos(d_ang) * sc, math.sin(d_ang) * sc
                                for i_idx in captured_inb_indices:
                                    it = s.inbetweens[i_idx]
                                    if it.snapshot_json:
                                        isnap = json.loads(it.snapshot_json)
                                        ox, oy = float(isnap["hips_xz_m"][0]), -float(isnap["hips_xz_m"][1])
                                        dx0, dy0 = ox - ps[0], oy - ps[1]
                                        nx = ss[0] + ca * dx0 - sa * dy0
                                        ny = ss[1] + sa * dx0 + ca * dy0
                                        it.snapshot_json = json.dumps(
                                            _shift_target_snapshot_xy(context, s.target_rig, s, isnap, nx - ox, ny - oy)
                                        )
                    elif self.conflict_action == "MOVE_TO_PATH":
                        dx_s, dy_s = float(c["dx_start"]), float(c["dy_start"])
                        dx_e, dy_e = float(c["dx_end"]), float(c["dy_end"])
                        if target_mode:
                            arm = s.target_rig
                            if s.target_pose_from_timeline:
                                # Shift timeline Start/End poses and save updated snapshots onto timeline keys.
                                c0 = max(1, int(s.clip_start))
                                c1 = max(c0 + 15, int(s.clip_end))
                                for frame_k, dxk, dyk in ((c0, dx_s, dy_s), (c1, dx_e, dy_e)):
                                    if abs(dxk) < 1e-4 and abs(dyk) < 1e-4:
                                        continue
                                    snap_k = _capture_target_rig_snapshot(context, arm, s, frame=frame_k)
                                    shifted_k = _shift_target_snapshot_xy(context, arm, s, snap_k, dxk, dyk)
                                    orig_f = context.scene.frame_current
                                    context.scene.frame_set(frame_k)
                                    _restore_target_rig_snapshot(context, arm, shifted_k)
                                    for bn in shifted_k.get("ctrl_transforms", {}):
                                        pb = arm.pose.bones.get(bn)
                                        if pb is not None:
                                            pb.keyframe_insert("location", frame=frame_k)
                                    context.scene.frame_set(orig_f)
                            else:
                                if s.target_start_snapshot_json and (abs(dx_s) > 1e-4 or abs(dy_s) > 1e-4):
                                    s0 = json.loads(s.target_start_snapshot_json)
                                    s.target_start_snapshot_json = json.dumps(_shift_target_snapshot_xy(context, arm, s, s0, dx_s, dy_s))
                                if s.target_end_snapshot_json and (abs(dx_e) > 1e-4 or abs(dy_e) > 1e-4):
                                    s1 = json.loads(s.target_end_snapshot_json)
                                    s.target_end_snapshot_json = json.dumps(_shift_target_snapshot_xy(context, arm, s, s1, dx_e, dy_e))
                        else:
                            if s.start_armature is not None and (abs(dx_s) > 1e-4 or abs(dy_s) > 1e-4):
                                s.start_armature.matrix_world.translation += Vector((dx_s, dy_s, 0.0))
                            if s.end_armature is not None and (abs(dx_e) > 1e-4 or abs(dy_e) > 1e-4):
                                s.end_armature.matrix_world.translation += Vector((dx_e, dy_e, 0.0))
                    elif self.conflict_action == "SOFTEN_ROOT":
                        s.use_end_weights = True
                        s.end_root_weight = 0.0
                    continue

                idx = int(c["idx"])
                if not (0 <= idx < len(s.inbetweens)):
                    continue
                item = s.inbetweens[idx]
                if self.conflict_action == "MOVE_TO_PATH":
                    if target_mode and item.snapshot_json:
                        isnap = json.loads(item.snapshot_json)
                        item.snapshot_json = json.dumps(
                            _shift_target_snapshot_xy(context, s.target_rig, s, isnap, float(c["dx"]), float(c["dy"]))
                        )
                    elif (not target_mode) and item.armature is not None:
                        item.armature.matrix_world.translation += Vector((float(c["dx"]), float(c["dy"]), 0.0))
                elif self.conflict_action == "SOFTEN_ROOT":
                    item.root_weight = 0.0

        # Re-evaluate proportional timing AFTER path/pose conflict resolution so FIT_PATH doesn't over-scale!
        if self._dialog_shown and not switched_to_canonical:
            post_est = _estimate_upcoming_clip_frames(context, s)
            final_plan = _find_timing_adjustments(context, s, post_est)
            if final_plan:
                if self.rescale_inbetween_timing or self.rescale_handle_timing:
                    _apply_timing_adjustments(
                        s,
                        final_plan,
                        apply_inbetweens=bool(self.rescale_inbetween_timing),
                        apply_handles=bool(self.rescale_handle_timing),
                    )
                else:
                    # User explicitly declined rescaling — remember current ref so we don't nag on every Next Seed.
                    s.last_timing_ref_frames = post_est
            elif self._pending_timing_plan:
                s.last_timing_ref_frames = post_est

        self._pending_missing_poses = []
        self._can_capture_canonical_missing = False
        self._pending_uncap_inbetweens = []
        self._pending_conflicts = []
        self._pending_conflicts_canonical = []
        self._pending_conflicts_timeline = []
        self._pending_est_frames_map = {}
        self._pending_timing_plan = {}
        self._dialog_shown = False
        _tag_view3d_redraw(context)

    def _prepare_range_job(self, context, s, python_exe: str, worker_dir: str, model_payload: dict, out_bvh: Path):
        scene = context.scene
        gen_obj = bpy.data.objects.get("Generated_Motion")
        if gen_obj is None or gen_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Generate a full clip first before using Range mode.")
            return None

        act_start, act_end = _get_armature_frame_range(gen_obj, scene.frame_start, scene.frame_end)
        if act_end <= act_start:
            self.report({"ERROR"}, f"Generated_Motion has invalid frame range F{act_start}-F{act_end}.")
            return None
        p_start = max(act_start, min(act_end - 1, int(s.regen_start)))
        p_end = max(p_start + 1, min(act_end, int(s.regen_end)))

        overlap_pad = max(4, int(s.chain_overlap))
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

        orig_frame = int(scene.frame_current)
        inbetween_payload = []
        try:
            scene.frame_set(span_start)
            start_pose = extract_armature_pose_bvh(context, gen_obj)
            scene.frame_set(span_end)
            end_pose = extract_armature_pose_bvh(context, gen_obj)

            lock_frames = list(range(span_start + 1, p_start)) + list(range(p_end + 1, span_end))
            for lf_global in lock_frames:
                scene.frame_set(lf_global)
                inbetween_payload.append({
                    "pose": extract_armature_pose_bvh(context, gen_obj),
                    "auto_frame": False,
                    "frame": lf_global - span_start + 1,
                    "root_weight": 1.0,
                    "bone_weights": None,
                })
        finally:
            scene.frame_set(orig_frame)

        for item in s.inbetweens:
            if item.armature is not None and (not item.auto_frame) and (p_start <= int(item.frame) <= p_end):
                pose_data = extract_armature_pose_bvh(context, item.armature)
                inbetween_payload.append({
                    "pose": pose_data,
                    "auto_frame": False,
                    "frame": int(item.frame) - span_start + 1,
                    "root_weight": float(item.root_weight),
                    "bone_weights": {bn: _group_weight_for_bone(item, bn) for bn in pose_data["local_rots"]},
                })

        style_controls = _build_style_controls_payload(scene, s, frame_start=span_start, frame_end=span_end)
        request_data = _build_inference_request(
            context=context,
            s=s,
            model_payload=model_payload,
            out_bvh=out_bvh,
            write_bvh=False,
            start_pose=start_pose,
            end_pose=end_pose,
            end_root_weight=1.0,
            end_bone_weights=None,
            inbetween_payload=inbetween_payload,
            style_controls=style_controls,
            frames_override=span_len,
            curve_frame_range=(span_start, span_end, act_start, act_end),
            handle_range=(p_start, p_end, span_start),
        )
        return {
            "mode": "range",
            "python_exe": python_exe,
            "worker_dir": worker_dir,
            "model_payload": model_payload,
            "device": s.worker_device.lower(),
            "request_data": request_data,
            "span_start": span_start,
            "p_start": p_start,
            "p_end": p_end,
            "span_len": span_len,
            "orig_frame": orig_frame,
        }

    def _finish_range_job(self, context, s, job: dict, resp: dict):
        gen_obj = bpy.data.objects.get("Generated_Motion")
        if gen_obj is None or gen_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Generated_Motion armature is no longer present.")
            return {"CANCELLED"}
        motion_data = resp.get("motion")
        if motion_data is None:
            self.report({"ERROR"}, "Worker did not return motion payload.")
            return {"CANCELLED"}

        span_start = job["span_start"]
        p_start = job["p_start"]
        p_end = job["p_end"]
        span_len = job["span_len"]
        bake_motion_to_armature(
            context, gen_obj, motion_data, span_start=span_start, keep_start=p_start, keep_end=p_end
        )
        if s.use_rig_mapping and s.target_rig is not None:
            _retarget_existing_generated_motion(context, s)
        _refresh_overlay_motion_cache(context, gen_obj)
        context.scene.frame_set(job["orig_frame"])
        _tag_view3d_redraw(context)

        elapsed_s = float(resp.get("elapsed_ms", 0.0)) / 1000.0
        s.last_status = f"Spliced F{p_start}-F{p_end} ({span_len}f ctx) in {elapsed_s:.2f}s"
        self.report({"INFO"}, s.last_status)
        return {"FINISHED"}

    def _prepare_full_job(self, context, s, python_exe: str, worker_dir: str, model_payload: dict, out_bvh: Path):
        clip_start = max(1, int(s.clip_start))
        target_mode = _is_target_pose_mode(s)
        target_mode_meta = None
        calib = None

        if target_mode:
            rt = _get_retarget_module(s)
            arm = s.target_rig
            calib = _calibrate_target_rig_from_settings(s)
            if calib is None or calib["mapped_count"] == 0:
                self.report({"ERROR"}, "Target Rig has no mapped bones. Click Auto-Map in the Mapping tab.")
                return None

            if s.target_pose_from_timeline:
                f_end = max(clip_start + 15, int(s.clip_end))
                start_snap = _capture_target_rig_snapshot(context, arm, s, frame=clip_start)
                end_snap = _capture_target_rig_snapshot(context, arm, s, frame=f_end)
            else:
                if not s.target_start_snapshot_json or not s.target_end_snapshot_json:
                    self.report({"ERROR"}, "Capture Start and End poses in the Poses tab (or enable Read Directly From Timeline).")
                    return None
                start_snap = json.loads(s.target_start_snapshot_json)
                end_snap = json.loads(s.target_end_snapshot_json)

            start_pose = rt.target_pose_to_canonical(start_snap["deform_pos"], start_snap["deform_rot"], calib)
            end_pose = rt.target_pose_to_canonical(end_snap["deform_pos"], end_snap["deform_rot"], calib)

            inbetween_payload = []
            inb_locks = []
            for item in s.inbetweens:
                if not item.snapshot_json:
                    continue
                isnap = json.loads(item.snapshot_json)
                pose_data = rt.target_pose_to_canonical(isnap["deform_pos"], isnap["deform_rot"], calib)
                b_weights = {bn: _group_weight_for_bone(item, bn) for bn in pose_data["local_rots"]}
                rel_f = int(item.frame) - clip_start + 1
                inbetween_payload.append({
                    "pose": pose_data,
                    "auto_frame": bool(item.auto_frame),
                    "frame": rel_f,
                    "root_weight": float(item.root_weight),
                    "bone_weights": b_weights,
                })
                if (not item.auto_frame) and float(item.root_weight) >= 0.999 and all(w >= 0.999 for w in b_weights.values()):
                    inb_locks.append((rel_f - 1, isnap["ctrl_transforms"]))

            target_mode_meta = {
                "anchor_start_xz_m": tuple(start_snap["hips_xz_m"]),
                "start_ctrl": start_snap["ctrl_transforms"],
                "end_ctrl": end_snap["ctrl_transforms"],
                "end_is_hard": not bool(s.use_end_weights),
                "inb_locks": inb_locks,
                "splice_existing": bool(s.target_pose_from_timeline),
            }
        else:
            if s.start_armature is None or s.end_armature is None:
                self.report({"ERROR"}, "Please assign both Start Pose and End Pose skeletons in the Poses tab.")
                return None

            start_pose = extract_armature_pose_bvh(context, s.start_armature)
            end_pose = extract_armature_pose_bvh(context, s.end_armature)
            inbetween_payload = [
                {
                    "pose": (pose_data := extract_armature_pose_bvh(context, item.armature)),
                    "auto_frame": bool(item.auto_frame),
                    "frame": int(item.frame) - clip_start + 1,
                    "root_weight": float(item.root_weight),
                    "bone_weights": {bn: _group_weight_for_bone(item, bn) for bn in pose_data["local_rots"]},
                }
                for item in s.inbetweens
                if item.armature is not None
            ]

        end_bone_weights = (
            {bn: _group_weight_for_bone(s, bn, prefix="end_") for bn in end_pose["local_rots"]}
            if s.use_end_weights
            else None
        )
        style_controls = _build_style_controls_payload(context.scene, s)

        existing_obj = bpy.data.objects.get("Generated_Motion")
        reuse_existing = _can_reuse_armature(existing_obj, start_pose["local_rots"].keys())

        # Shift 3D handles from global Blender frames into clip-local 1-based frames when clip_start > 1.
        full_handle_range = (
            (clip_start, 100000 if s.auto_duration else int(s.clip_end), clip_start)
            if clip_start > 1
            else None
        )

        request_data = _build_inference_request(
            context=context,
            s=s,
            model_payload=model_payload,
            out_bvh=out_bvh,
            write_bvh=bool(s.save_bvh or not reuse_existing),
            start_pose=start_pose,
            end_pose=end_pose,
            end_root_weight=float(s.end_root_weight) if s.use_end_weights else 1.0,
            end_bone_weights=end_bone_weights,
            inbetween_payload=inbetween_payload,
            style_controls=style_controls,
            handle_range=full_handle_range,
            target_calib=calib if target_mode else None,
        )

        # In Target Rig mode, scale scene 3D Handles into canonical 100STYLE meters (path already scaled above).
        if target_mode and calib is not None:
            rt = _get_retarget_module(s)
            if "handles" in request_data:
                target_mode_meta["raw_handles"] = list(request_data["handles"])
                request_data["handles"] = rt.scale_handles_to_canonical(request_data["handles"], calib)

        return {
            "mode": "full",
            "python_exe": python_exe,
            "worker_dir": worker_dir,
            "model_payload": model_payload,
            "device": s.worker_device.lower(),
            "request_data": request_data,
            "clip_start": clip_start,
            "out_bvh": out_bvh,
            "reuse_existing": reuse_existing,
            "target_mode_meta": target_mode_meta,
            "update_end_frame_label": bool(self._captured_end_from_canonical),
        }

    def _finish_full_job(self, context, s, job: dict, resp: dict):
        clip_start = job["clip_start"]
        out_bvh = job["out_bvh"]
        reuse_existing = job["reuse_existing"]
        gen_frames = int(resp["frames"])
        gen_windows = int(resp.get("num_windows", 1))
        motion_data = resp.get("motion")

        existing_obj = bpy.data.objects.get("Generated_Motion")
        if reuse_existing and existing_obj is not None and motion_data is not None:
            gen_obj = existing_obj
            if gen_obj.name not in context.scene.objects:
                context.scene.collection.objects.link(gen_obj)
            bake_motion_to_armature(context, gen_obj, motion_data, span_start=clip_start)
        else:
            if existing_obj is not None:
                bpy.data.objects.remove(existing_obj, do_unlink=True)
            gen_obj = _import_bvh(context, out_bvh, "Generated_Motion")
            if motion_data is not None:
                bake_motion_to_armature(context, gen_obj, motion_data, span_start=clip_start)

        if s.use_rig_mapping and s.target_rig is not None:
            if motion_data is not None:
                _retarget_motion_dict_to_target(
                    context, s, motion_data, start_frame=clip_start, target_meta=job.get("target_mode_meta")
                )
            else:
                _retarget_existing_generated_motion(context, s)

        clip_end = clip_start + gen_frames - 1
        context.scene.render.fps = 30
        if clip_start == 1:
            context.scene.frame_start = 1
            context.scene.frame_end = clip_end
        else:
            context.scene.frame_start = min(int(context.scene.frame_start), clip_start)
            context.scene.frame_end = max(int(context.scene.frame_end), clip_end)
        s.clip_end = min(1200, max(clip_start + 1, clip_end))
        if job.get("update_end_frame_label"):
            s.target_end_frame = int(s.clip_end)
        s.last_timing_ref_frames = int(gen_frames)
        if gen_frames >= 2:
            s.regen_end = min(max(clip_start + 1, int(s.regen_end)), clip_end)
            s.regen_start = min(max(clip_start, int(s.regen_start)), s.regen_end - 1)
        _refresh_overlay_motion_cache(context, gen_obj)
        clamped_f = min(max(clip_start, context.scene.frame_current), clip_end)
        context.scene.frame_set(clamped_f)
        _tag_view3d_redraw(context)

        elapsed_s = float(resp.get("elapsed_ms", 0.0)) / 1000.0
        win_suffix = f", {gen_windows}w" if gen_windows > 1 else ""
        range_tag = f"F{clip_start}-F{clip_end}" if clip_start > 1 else f"{gen_frames}f"
        s.last_status = f"{range_tag} in {elapsed_s:.2f}s{win_suffix}"
        self.report({"INFO"}, s.last_status)
        return {"FINISHED"}

    @staticmethod
    def _run_worker_job(job: dict, state: dict, state_lock: threading.Lock) -> None:
        """Runs worker startup, first-run model preload, and inference off Blender's UI thread."""
        def _set_stage(stage: str, detail: str = "") -> None:
            with state_lock:
                state["stage"] = stage
                state["detail"] = detail

        python_exe = job["python_exe"]
        worker_dir = job["worker_dir"]
        model_payload = job["model_payload"]
        device = job["device"]
        try:
            if _WORKER.needs_start(python_exe, worker_dir):
                _set_stage(
                    "Starting inference worker...",
                    "Initializing the background engine.\nOne-time setup — subsequent runs will be much faster.",
                )
                _WORKER.ensure_started(python_exe, worker_dir)
            if not _WORKER.is_model_loaded(model_payload, device):
                _set_stage(
                    "Loading neural motion model...",
                    "Loading model weights onto your GPU/CPU.\nOne-time setup — subsequent runs will be much faster.",
                )
                _WORKER.preload(python_exe, worker_dir, model_payload, device=device)
            _set_stage(
                "Generating motion...",
                "Running flow-matching solver & Foot-Lock IK...",
            )
            state["resp"] = _WORKER.request(
                python_exe,
                worker_dir,
                {"cmd": "infer", "request": job["request_data"]},
            )
        except Exception as exc:
            state["error"] = exc
        finally:
            state["done"] = True

    def _cleanup_modal(self, context) -> None:
        wm = getattr(context, "window_manager", None)
        timer = getattr(self, "_timer", None)
        if wm is not None and timer is not None:
            try:
                wm.event_timer_remove(timer)
            except Exception:
                pass
        self._timer = None

        win = getattr(context, "window", None)
        if win is not None:
            try:
                win.cursor_modal_restore()
            except Exception:
                pass
        ws = getattr(context, "workspace", None)
        if ws is not None:
            try:
                ws.status_text_set(None)
            except Exception:
                pass

        _remove_busy_popup_handler()
        _tag_view3d_redraw(context)

    def _finalize_job(self, context):
        s = context.scene.inbetweener_settings
        job = self._job
        state = self._thread_state
        if state["error"] is not None:
            err = state["error"]
            s.last_status = "Error (see System Console)"
            prefix = "Range re-gen failed" if job["mode"] == "range" else "Inference failed"
            self.report({"ERROR"}, f"{prefix}: {str(err)[:220]}")
            return {"CANCELLED"}
        resp = state["resp"]
        if job["mode"] == "range":
            return self._finish_range_job(context, s, job, resp)
        return self._finish_full_job(context, s, job, resp)

    def modal(self, context, event):
        if event.type != "TIMER":
            # Consume input events while modal progress popup is active so scene stays consistent.
            return {"RUNNING_MODAL"}

        s = context.scene.inbetweener_settings
        with self._state_lock:
            stage = self._thread_state["stage"]
            detail = self._thread_state["detail"]
            done = self._thread_state["done"]

        _BUSY_UI_STATE["stage"] = stage
        _BUSY_UI_STATE["detail"] = detail
        s.last_status = stage
        if getattr(context, "workspace", None) is not None:
            context.workspace.status_text_set(f"ML Inbetweener: {stage}")
        _tag_view3d_redraw(context)

        if not done:
            return {"RUNNING_MODAL"}

        worker_thread = getattr(self, "_worker_thread", None)
        if worker_thread is not None:
            worker_thread.join(timeout=1.0)

        try:
            if self._thread_state["error"] is None:
                _BUSY_UI_STATE["stage"] = "Baking keyframes..."
                _BUSY_UI_STATE["detail"] = "Writing generated motion onto armature."
                s.last_status = "Baking keyframes..."
                _tag_view3d_redraw(context)
            return self._finalize_job(context)
        finally:
            self._cleanup_modal(context)

    def execute(self, context):
        if _BUSY_UI_STATE["active"]:
            self.report({"WARNING"}, "Generation is already in progress.")
            return {"CANCELLED"}

        s = context.scene.inbetweener_settings
        if s.use_rig_mapping:
            if s.target_rig is None or s.target_rig.type != "ARMATURE":
                self.report({"ERROR"}, "Target Rig Mapping is enabled, but no Target Rig is selected in the Mapping tab.")
                return {"CANCELLED"}
            mval = _validate_target_rig_mapping(s)
            if mval["errors"]:
                shown = ", ".join(mval["errors"][:5])
                extra = f" (+{len(mval['errors']) - 5} more)" if len(mval["errors"]) > 5 else ""
                self.report({"ERROR"}, f"Missing required Target Rig mapping(s): {shown}{extra}")
                return {"CANCELLED"}
        python_exe, worker_dir, model_payload, err = _resolve_runtime_config(s)
        if err:
            self.report({"ERROR"}, err)
            return {"CANCELLED"}
        out_bvh = _resolve_out_bvh_path(s)

        if self.increment_seed:
            s.seed = (int(s.seed) + 1) % 1000000

        self._apply_conflict_resolution(context, s)

        gen_obj = context.scene.objects.get("Generated_Motion")
        if s.use_regen_range and gen_obj is not None and gen_obj.type == "ARMATURE":
            job = self._prepare_range_job(context, s, python_exe, worker_dir, model_payload, out_bvh)
        else:
            job = self._prepare_full_job(context, s, python_exe, worker_dir, model_payload, out_bvh)
        if job is None:
            return {"CANCELLED"}

        needs_start = _WORKER.needs_start(python_exe, worker_dir)
        needs_load = needs_start or not _WORKER.is_model_loaded(model_payload, job["device"])
        if needs_start:
            init_stage = "Starting inference worker..."
            init_detail = "Initializing the background engine.\nOne-time setup — subsequent runs will be much faster."
        elif needs_load:
            init_stage = "Loading neural motion model..."
            init_detail = "Loading model weights onto your GPU/CPU.\nOne-time setup — subsequent runs will be much faster."
        else:
            init_stage = "Generating motion..."
            init_detail = "Running flow-matching solver & Foot-Lock IK..."

        self._job = job
        self._state_lock = threading.Lock()
        self._thread_state = {
            "stage": init_stage,
            "detail": init_detail,
            "resp": None,
            "error": None,
            "done": False,
        }
        self._timer = None
        self._worker_thread = None

        # Headless / CLI background mode fallback: run synchronously without modal UI.
        if getattr(bpy.app, "background", False) or getattr(context, "window", None) is None:
            self._run_worker_job(self._job, self._thread_state, self._state_lock)
            return self._finalize_job(context)

        _BUSY_UI_STATE["active"] = True
        _BUSY_UI_STATE["title"] = "ML Motion Inbetweener"
        _BUSY_UI_STATE["stage"] = init_stage
        _BUSY_UI_STATE["detail"] = init_detail
        _BUSY_UI_STATE["start_time"] = time.perf_counter()
        s.last_status = init_stage

        try:
            # Show the modal viewport progress card only on first-time init/model load; always show wait cursor.
            if needs_load:
                _install_busy_popup_handler()
            context.window.cursor_modal_set("WAIT")
            if getattr(context, "workspace", None) is not None:
                context.workspace.status_text_set(f"ML Inbetweener: {init_stage}")
            self._timer = context.window_manager.event_timer_add(0.05, window=context.window)
            context.window_manager.modal_handler_add(self)
            self._worker_thread = threading.Thread(
                target=self._run_worker_job,
                args=(self._job, self._thread_state, self._state_lock),
                daemon=True,
            )
            self._worker_thread.start()
            _tag_view3d_redraw(context)
            return {"RUNNING_MODAL"}
        except Exception as exc:
            self._cleanup_modal(context)
            s.last_status = "Error (see System Console)"
            self.report({"ERROR"}, f"Failed to start generation: {exc}")
            return {"CANCELLED"}


# --- Lightweight GPU Viewport Guides Overlay ---

_OVERLAY_CACHE = {
    "obj_name": "",
    "frame_start": 1,
    "frame_end": 0,
    "floor_z": 0.0,
    "root_pts": [],
    "eff_pts": {},
}

_EFFECTOR_BONE_PREDS = {
    "head": lambda s: "head" in s,
    "left_hand": lambda s: "left" in s and ("wrist" in s or "hand" in s),
    "right_hand": lambda s: "right" in s and ("wrist" in s or "hand" in s),
    "left_foot": lambda s: "left" in s and ("ankle" in s or "foot" in s),
    "right_foot": lambda s: "right" in s and ("ankle" in s or "foot" in s),
}


def _get_gpu_shader(name: str):
    """Returns a built-in GPU shader compatible across Blender 3.6 through 5.0."""
    try:
        return gpu.shader.from_builtin(name)
    except ValueError:
        return gpu.shader.from_builtin(f"3D_{name}")


def _refresh_overlay_motion_cache(context, gen_obj) -> None:
    """Samples Generated_Motion's root and 5 effector trails once after bake for zero-lag GPU drawing."""
    if gen_obj is None or gen_obj.type != "ARMATURE":
        return
    scene = context.scene
    f_start, f_end = _get_armature_frame_range(gen_obj, scene.frame_start, scene.frame_end)
    if f_end < f_start:
        return

    bone_names = {}
    root_name = None
    for pb in gen_obj.pose.bones:
        if pb.parent is None and root_name is None:
            root_name = pb.name
        low = pb.name.lower()
        for eff_key, pred in _EFFECTOR_BONE_PREDS.items():
            if eff_key not in bone_names and pred(low):
                bone_names[eff_key] = pb.name

    orig_frame = int(scene.frame_current)
    root_pts = []
    eff_pts = {k: [] for k in bone_names}
    try:
        for f in range(f_start, f_end + 1):
            scene.frame_set(f)
            arm_eval = gen_obj.evaluated_get(context.evaluated_depsgraph_get())
            mw = arm_eval.matrix_world
            rpb = arm_eval.pose.bones.get(root_name) if root_name else None
            rp = (mw @ rpb.head) if rpb is not None else mw.translation
            root_pts.append((float(rp.x), float(rp.y), float(rp.z)))
            for eff_key, bname in bone_names.items():
                epb = arm_eval.pose.bones.get(bname)
                ep = (mw @ epb.head) if epb is not None else rp
                eff_pts[eff_key].append((float(ep.x), float(ep.y), float(ep.z)))
    finally:
        scene.frame_set(orig_frame)

    _OVERLAY_CACHE["obj_name"] = gen_obj.name
    _OVERLAY_CACHE["frame_start"] = int(f_start)
    _OVERLAY_CACHE["frame_end"] = int(f_end)
    _OVERLAY_CACHE["floor_z"] = float(gen_obj.matrix_world.translation.z) + 0.015
    _OVERLAY_CACHE["root_pts"] = root_pts
    _OVERLAY_CACHE["eff_pts"] = eff_pts


def _circle_line_verts(center: tuple, radius: float, plane: str = "XY", segments: int = 28) -> list:
    cx, cy, cz = center
    pts = []
    for i in range(segments):
        a0 = 2.0 * math.pi * i / segments
        a1 = 2.0 * math.pi * (i + 1) / segments
        c0, s0 = math.cos(a0) * radius, math.sin(a0) * radius
        c1, s1 = math.cos(a1) * radius, math.sin(a1) * radius
        if plane == "XY":
            pts.append((cx + c0, cy + s0, cz))
            pts.append((cx + c1, cy + s1, cz))
        elif plane == "XZ":
            pts.append((cx + c0, cy, cz + s0))
            pts.append((cx + c1, cy, cz + s1))
        else:
            pts.append((cx, cy + c0, cz + s0))
            pts.append((cx, cy + c1, cz + s1))
    return pts


def _draw_uniform_lines(shader, coords: list, color: tuple, width: float = 2.0) -> None:
    if not coords:
        return
    gpu.state.line_width_set(width)
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "LINES", {"pos": coords}).draw(shader)


def _lerp_weight_color(w: float) -> tuple:
    """Maps handle weight w in [0, 1] from cool cyan (ease edge) to warm gold-orange (full lock)."""
    w = max(0.0, min(1.0, float(w)))
    return (
        0.18 + 0.82 * w,
        0.82 - 0.22 * w,
        1.00 - 0.90 * w,
        0.28 + 0.67 * w,
    )


def _speed_to_color(speed_mps: float) -> tuple:
    """Maps walking/running speed (m/s) to a readable blue (slow/pause) -> green (walk) -> orange (run) gradient."""
    v = max(0.0, min(2.6, float(speed_mps)))
    if v <= 1.2:
        t = v / 1.2
        return (0.20, 0.45 + 0.47 * t, 1.00 - 0.45 * t, 0.90)
    t = (v - 1.2) / 1.4
    return (0.20 + 0.80 * t, 0.92 - 0.50 * t, 0.55 - 0.43 * t, 0.95)


def _tilt_to_arrow_color(tilt_rad: float) -> tuple:
    """Colors facing chevrons by relative yaw: cyan=forward, amber=strafe/turn, magenta=backward."""
    ang = abs(math.atan2(math.sin(tilt_rad), math.cos(tilt_rad)))
    if ang < math.radians(30.0):
        return (0.25, 0.92, 1.00, 0.92)
    if ang < math.radians(135.0):
        return (1.00, 0.72, 0.12, 0.95)
    return (1.00, 0.28, 0.78, 0.95)


def _interp_1d_list(s_val: float, cum_s: list, vals: list) -> float:
    """Lightweight binary-search 1D linear interpolation along cumulative arc length."""
    if not vals:
        return 0.0
    if s_val <= cum_s[0]:
        return vals[0]
    if s_val >= cum_s[-1]:
        return vals[-1]
    lo, hi = 0, len(cum_s) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cum_s[mid] <= s_val:
            lo = mid
        else:
            hi = mid
    denom = max(cum_s[hi] - cum_s[lo], 1e-8)
    alpha = (s_val - cum_s[lo]) / denom
    return vals[lo] + alpha * (vals[hi] - vals[lo])


def _draw_path_motion_ribbon(ctx, scene, s, shader_u, shader_s) -> None:
    """Draws corridor width rails (Alt+S), speed-colored path + frame beads, and Ctrl+T facing chevrons."""
    curve_obj = s.path_curve
    if curve_obj is None or curve_obj.name not in bpy.data.objects or float(s.path_strength) <= 1e-4:
        return

    curve_eval = curve_obj.evaluated_get(ctx.evaluated_depsgraph_get())
    splines = curve_eval.data.splines
    if len(splines) == 0:
        return
    spline = splines.active or splines[0]
    mat = curve_eval.matrix_world

    pts = []
    radii = []
    tilts = []
    if spline.type == "BEZIER" and len(spline.bezier_points) >= 2:
        bpts = spline.bezier_points
        res = max(4, int(spline.resolution_u), int(getattr(curve_eval.data, "resolution_u", 12)))
        pairs = [(bpts[i], bpts[i + 1]) for i in range(len(bpts) - 1)]
        if spline.use_cyclic_u:
            pairs.append((bpts[-1], bpts[0]))
        for seg_idx, (p0, p1) in enumerate(pairs):
            seg = geometry.interpolate_bezier(p0.co, p0.handle_right, p1.handle_left, p1.co, res + 1)
            r0, r1 = float(p0.radius), float(p1.radius)
            t0, t1 = float(p0.tilt), float(p1.tilt)
            start_k = 0 if seg_idx == 0 else 1
            for k in range(start_k, len(seg)):
                alpha = k / float(res)
                wp = mat @ seg[k]
                pts.append((float(wp.x), float(wp.y), float(wp.z)))
                radii.append(r0 + alpha * (r1 - r0))
                tilts.append(t0 + alpha * (t1 - t0))
    if len(pts) < 2:
        return

    # Build cumulative XY arc length.
    cum_s = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum_s.append(cum_s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total_s = cum_s[-1]
    if total_s < 1e-4:
        return

    # 1. Corridor width rails (matching sampler corridor_r = 0.06 * radius / max(path_strength, 0.25)).
    path_str = max(float(s.path_strength), 0.25)
    left_pts = []
    right_pts = []
    for i, p in enumerate(pts):
        p_prev = pts[max(0, i - 1)]
        p_next = pts[min(len(pts) - 1, i + 1)]
        tx, ty = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        tn = math.hypot(tx, ty)
        if tn > 1e-6:
            nx, ny = -ty / tn, tx / tn
        else:
            nx, ny = 0.0, 1.0
        corridor_r = max(0.03, min(0.60, 0.06 * max(0.1, radii[i]) / path_str))
        z = p[2] + 0.02
        left_pts.append((p[0] + nx * corridor_r, p[1] + ny * corridor_r, z))
        right_pts.append((p[0] - nx * corridor_r, p[1] - ny * corridor_r, z))

    rail_segs = []
    for i in range(len(pts) - 1):
        rail_segs.extend((left_pts[i], left_pts[i + 1], right_pts[i], right_pts[i + 1]))
        if i % 6 == 0:
            rail_segs.extend((left_pts[i], right_pts[i]))
    _draw_uniform_lines(shader_u, rail_segs, (0.35, 0.85, 1.0, 0.28), width=1.4)

    # 2. Speed-colored path, timing marker pins, live playhead ghost, and frame beads (every 5 frames).
    c_start, c_end = _estimate_path_clip_range(s, curve_len_m=total_s)
    est_frames = max(16, c_end - c_start + 1)
    _PATH_LABEL_CACHE["total_s"] = float(total_s)
    _PATH_LABEL_CACHE["clip_range"] = (int(c_start), int(c_end))

    use_markers = _has_active_path_markers(s)
    if use_markers:
        m_xs, m_ys, m_lin = _build_path_marker_knots(s.path_markers, c_start, c_end)
        m_slopes = _pchip_slopes_1d(m_xs, m_ys)
    else:
        fc_prog = _find_scene_fcurve(scene, "inbetweener_settings.path_progress")
        has_fc = fc_prog is not None and len(fc_prog.keyframe_points) >= 2

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]

    def _sample_u_at_frame(frame_f: float) -> float:
        if use_markers:
            return _eval_path_markers_at_frame(m_xs, m_ys, m_slopes, m_lin, frame_f)
        if has_fc:
            return max(0.0, min(1.0, float(fc_prog.evaluate(frame_f))))
        return max(0.0, min(1.0, (frame_f - float(c_start)) / float(max(est_frames - 1, 1))))

    def _point_at_u(u_val: float, z_off: float = 0.025) -> tuple:
        sq = max(0.0, min(1.0, float(u_val))) * total_s
        return (
            _interp_1d_list(sq, cum_s, xs),
            _interp_1d_list(sq, cum_s, ys),
            _interp_1d_list(sq, cum_s, zs) + z_off,
        )

    frame_pts = []
    frame_tilts = []
    for f_i in range(est_frames):
        u = _sample_u_at_frame(float(c_start + f_i))
        sq = u * total_s
        frame_pts.append((
            _interp_1d_list(sq, cum_s, xs),
            _interp_1d_list(sq, cum_s, ys),
            _interp_1d_list(sq, cum_s, zs) + 0.025,
        ))
        frame_tilts.append(_interp_1d_list(sq, cum_s, tilts))

    spd_seg_pos = []
    spd_seg_col = []
    bead_pos = []
    bead_col = []
    for i in range(est_frames - 1):
        a, b = frame_pts[i], frame_pts[i + 1]
        v_mps = math.hypot(b[0] - a[0], b[1] - a[1]) * 30.0
        col = _speed_to_color(v_mps)
        spd_seg_pos.extend((a, b))
        spd_seg_col.extend((col, col))
        if i % 5 == 0 or i == est_frames - 2:
            bead_pos.append(a)
            bead_col.append(col)

    if spd_seg_pos:
        gpu.state.line_width_set(3.0)
        shader_s.bind()
        batch_for_shader(shader_s, "LINES", {"pos": spd_seg_pos, "color": spd_seg_col}).draw(shader_s)
    if bead_pos:
        gpu.state.point_size_set(6.0)
        shader_s.bind()
        batch_for_shader(shader_s, "POINTS", {"pos": bead_pos, "color": bead_col}).draw(shader_s)

    # 2b. Path Timing Marker 3D pins + floating 2D label coordinates.
    labels = []
    for idx, m in enumerate(s.path_markers):
        if not bool(m.enabled):
            continue
        is_sel = idx == int(s.active_path_marker_idx)
        u_m = max(0.0, min(1.0, float(m.progress)))
        p_base = _point_at_u(u_m, z_off=0.03)
        pin_h = 0.44 if is_sel else 0.34
        p_top = (p_base[0], p_base[1], p_base[2] + pin_h)
        hold_n = max(0, int(m.hold_frames))

        if is_sel:
            pin_col = (1.0, 0.80, 0.16, 0.98)
            ring = _circle_line_verts(p_base, 0.18, "XY", 24) + _circle_line_verts(p_base, 0.24, "XY", 24)
            _draw_uniform_lines(shader_u, ring, pin_col, width=2.8)
            _draw_uniform_lines(shader_u, [p_base, p_top], pin_col, width=3.0)
        elif hold_n > 0:
            pin_col = (1.0, 0.56, 0.18, 0.92)
            _draw_uniform_lines(shader_u, _circle_line_verts(p_base, 0.18, "XY", 24), pin_col, width=2.2)
            _draw_uniform_lines(shader_u, [p_base, p_top], pin_col, width=2.2)
        else:
            pin_col = (0.30, 0.88, 1.0, 0.90)
            _draw_uniform_lines(shader_u, _circle_line_verts(p_base, 0.15, "XY", 20), pin_col, width=2.0)
            _draw_uniform_lines(shader_u, [p_base, p_top], pin_col, width=2.0)

        pct = int(round(u_m * 100.0))
        if hold_n > 0:
            lbl = f"F{int(m.frame)}-{int(m.frame) + hold_n} HOLD ({pct}%)"
        else:
            lbl = f"F{int(m.frame)} ({pct}%)"
        labels.append({
            "pos3d": (p_top[0], p_top[1], p_top[2] + 0.06),
            "text": lbl,
            "color": pin_col,
            "highlight": is_sel,
        })

    # 2c. Live Playhead Ghost Ring on curve (scrub/play timeline to preview expected position & speed).
    cur_f = int(scene.frame_current)
    if c_start <= cur_f <= c_end:
        u_now = _sample_u_at_frame(float(cur_f))
        p_now = _point_at_u(u_now, z_off=0.035)
        p_now_top = (p_now[0], p_now[1], p_now[2] + 0.56)
        now_col = (0.28, 1.0, 0.58, 0.95)
        ghost_ring = _circle_line_verts(p_now, 0.22, "XY", 28)
        cross = [
            (p_now[0] - 0.14, p_now[1], p_now[2]), (p_now[0] + 0.14, p_now[1], p_now[2]),
            (p_now[0], p_now[1] - 0.14, p_now[2]), (p_now[0], p_now[1] + 0.14, p_now[2]),
            p_now, p_now_top,
        ]
        _draw_uniform_lines(shader_u, ghost_ring + cross, now_col, width=2.5)
        labels.append({
            "pos3d": (p_now_top[0], p_now_top[1], p_now_top[2] + 0.06),
            "text": f"F{cur_f}",
            "color": now_col,
            "highlight": False,
        })

    _PATH_LABEL_CACHE["items"] = labels

    # 3. Facing-rotation chevron arrows along the curve (tangent + Ctrl+T tilt).
    num_arrows = max(5, min(24, int(round(total_s / 0.45)) + 1))
    arrow_pos = []
    arrow_col = []
    shaft_len = 0.26
    head_len = 0.10
    head_spread = math.radians(145.0)
    last_tan = 0.0

    for a_i in range(num_arrows):
        sq = (a_i / float(max(num_arrows - 1, 1))) * total_s
        sq_prev = max(0.0, sq - 0.05)
        sq_next = min(total_s, sq + 0.05)
        px = _interp_1d_list(sq, cum_s, xs)
        py = _interp_1d_list(sq, cum_s, ys)
        pz = _interp_1d_list(sq, cum_s, zs) + 0.045
        tx = _interp_1d_list(sq_next, cum_s, xs) - _interp_1d_list(sq_prev, cum_s, xs)
        ty = _interp_1d_list(sq_next, cum_s, ys) - _interp_1d_list(sq_prev, cum_s, ys)
        if math.hypot(tx, ty) > 1e-5:
            last_tan = math.atan2(ty, tx)
        tilt_val = _interp_1d_list(sq, cum_s, tilts)
        face_ang = last_tan + tilt_val
        col = _tilt_to_arrow_color(tilt_val)

        tip = (px + math.cos(face_ang) * shaft_len, py + math.sin(face_ang) * shaft_len, pz)
        wing_l = (
            tip[0] + math.cos(face_ang + head_spread) * head_len,
            tip[1] + math.sin(face_ang + head_spread) * head_len,
            pz,
        )
        wing_r = (
            tip[0] + math.cos(face_ang - head_spread) * head_len,
            tip[1] + math.sin(face_ang - head_spread) * head_len,
            pz,
        )
        base = (px, py, pz)
        arrow_pos.extend((base, tip, tip, wing_l, tip, wing_r))
        arrow_col.extend((col, col, col, col, col, col))

    if arrow_pos:
        gpu.state.line_width_set(2.4)
        shader_s.bind()
        batch_for_shader(shader_s, "LINES", {"pos": arrow_pos, "color": arrow_col}).draw(shader_s)


_PATH_LABEL_CACHE = {
    "items": [],
    "total_s": 0.0,
    "clip_range": (1, 72),
}


def _draw_viewport_labels() -> None:
    """POST_PIXEL draw handler rendering crisp 2D frame pills above Path Timing pins & Playhead Ghost."""
    ctx = bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is None:
        return
    s = getattr(scene, "inbetweener_settings", None)
    if s is None or not s.show_viewport_guides or _BUSY_UI_STATE["active"]:
        return
    items = _PATH_LABEL_CACHE.get("items")
    if not items:
        return
    region = getattr(ctx, "region", None)
    rv3d = getattr(ctx, "region_data", None)
    if region is None or rv3d is None:
        return

    try:
        ui_scale = 1.0
        prefs = getattr(ctx, "preferences", None)
        if prefs is not None and hasattr(prefs, "system"):
            ui_scale = max(0.75, min(2.25, float(getattr(prefs.system, "ui_scale", 1.0))))
        shader = _get_2d_gpu_shader()
        gpu.state.blend_set("ALPHA")
        font_id = 0
        font_px = int(round(11.5 * ui_scale))
        pad_x = 6.0 * ui_scale
        pad_y = 3.5 * ui_scale
        rw, rh = float(region.width), float(region.height)

        for item in items:
            co_2d = location_3d_to_region_2d(region, rv3d, Vector(item["pos3d"]))
            if co_2d is None:
                continue
            sx, sy = float(co_2d.x), float(co_2d.y)
            if sx < -80 or sx > rw + 80 or sy < -30 or sy > rh + 30:
                continue
            txt = str(item["text"])
            blf.size(font_id, font_px)
            tw, th = blf.dimensions(font_id, txt)
            box_w = tw + 2.0 * pad_x
            box_h = th + 2.0 * pad_y
            bx = sx - 0.5 * box_w
            by = sy
            col = item["color"]
            bg_col = (0.12, 0.11, 0.08, 0.92) if item["highlight"] else (0.09, 0.10, 0.12, 0.86)
            _draw_2d_rect(shader, bx, by, box_w, box_h, bg_col)
            _draw_2d_rect_outline(shader, bx, by, box_w, box_h, col, width=1.6 if item["highlight"] else 1.2)
            blf.color(font_id, col[0], col[1], col[2], 1.0)
            blf.position(font_id, bx + pad_x, by + pad_y + 1.0, 0)
            blf.draw(font_id, txt)
    except Exception:
        pass
    finally:
        gpu.state.blend_set("NONE")
        gpu.state.line_width_set(1.0)


def _draw_viewport_guides() -> None:
    """POST_VIEW GPU draw handler rendering pose halos, 3D handle ease trails, and regen range."""
    _PATH_LABEL_CACHE["items"] = []
    ctx = bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is None:
        return
    s = getattr(scene, "inbetweener_settings", None)
    if s is None or not s.show_viewport_guides:
        return

    try:
        shader_u = _get_gpu_shader("UNIFORM_COLOR")
        shader_s = _get_gpu_shader("SMOOTH_COLOR")
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("LESS_EQUAL")

        # 0. Path Motion Ribbon (corridor rails, speed beads, Ctrl+T facing chevrons).
        _draw_path_motion_ribbon(ctx, scene, s, shader_u, shader_s)

        # 1. In-Between Pose Ground Halos (bright gold double ring on selected pose).
        for idx, item in enumerate(s.inbetweens):
            arm = item.armature
            if arm is None or arm.name not in bpy.data.objects:
                continue
            mw = arm.matrix_world
            root_pb = next((pb for pb in arm.pose.bones if pb.parent is None), None)
            pelvis = (mw @ root_pb.head) if root_pb is not None else mw.translation
            floor_z = float(mw.translation.z) + 0.015
            center = (float(pelvis.x), float(pelvis.y), floor_z)
            is_active = idx == int(s.active_inbetween_idx)
            if is_active:
                ring_a = _circle_line_verts(center, 0.34, "XY")
                ring_b = _circle_line_verts(center, 0.41, "XY")
                tick = [center, (float(pelvis.x), float(pelvis.y), float(pelvis.z))]
                _draw_uniform_lines(shader_u, ring_a + ring_b, (1.0, 0.78, 0.15, 0.92), width=2.8)
                _draw_uniform_lines(shader_u, tick, (1.0, 0.78, 0.15, 0.55), width=1.8)
            else:
                ring = _circle_line_verts(center, 0.28, "XY")
                _draw_uniform_lines(shader_u, ring, (0.35, 0.72, 1.0, 0.40), width=1.6)

        # 2. 3D Effector Handle Area of Effect (ease-in/out 3D trail + playhead tether & pulse).
        cur_f = int(scene.frame_current)
        cache_ok = (
            _OVERLAY_CACHE["frame_end"] >= _OVERLAY_CACHE["frame_start"]
            and bpy.data.objects.get(_OVERLAY_CACHE["obj_name"]) is not None
        )
        c_f0 = _OVERLAY_CACHE["frame_start"]
        c_f1 = _OVERLAY_CACHE["frame_end"]

        for idx, hdl in enumerate(s.handles):
            if not hdl.enabled or hdl.target is None or hdl.target.name not in bpy.data.objects:
                continue
            peak_w = float(hdl.weight)
            if peak_w <= 1e-4:
                continue
            f0 = int(hdl.frame_start)
            f1 = max(f0, int(hdl.frame_end))
            env = _eval_handle_envelope(f0, f1, int(hdl.ease_in), int(hdl.ease_out), str(hdl.ease_curve), peak_w)
            is_sel = idx == int(s.active_handle_idx)
            tgt_p = hdl.target.matrix_world.translation
            tgt_xyz = (float(tgt_p.x), float(tgt_p.y), float(tgt_p.z))

            # Draw color-coded 3D effector trail over [f0, f1] from cached Generated_Motion.
            eff_pts = _OVERLAY_CACHE["eff_pts"].get(str(hdl.effector)) if cache_ok else None
            if eff_pts:
                seg_pos = []
                seg_col = []
                dot_pos = []
                dot_col = []
                prev_pt = None
                prev_col = None
                for i, gf in enumerate(range(f0, f1 + 1)):
                    if not (c_f0 <= gf <= c_f1):
                        prev_pt = None
                        continue
                    pt = eff_pts[gf - c_f0]
                    col = _lerp_weight_color(env[i])
                    if prev_pt is not None:
                        seg_pos.extend((prev_pt, pt))
                        seg_col.extend((prev_col, col))
                    if i % 2 == 0 or gf in (f0, f1):
                        dot_pos.append(pt)
                        dot_col.append(col)
                    prev_pt, prev_col = pt, col

                if seg_pos:
                    gpu.state.line_width_set(3.4 if is_sel else 2.2)
                    shader_s.bind()
                    batch_for_shader(shader_s, "LINES", {"pos": seg_pos, "color": seg_col}).draw(shader_s)
                if dot_pos:
                    gpu.state.point_size_set(6.5 if is_sel else 4.5)
                    shader_s.bind()
                    batch_for_shader(shader_s, "POINTS", {"pos": dot_pos, "color": dot_col}).draw(shader_s)

            # Live playhead weight pulse on Handle Empty + tether line to current effector bone.
            if f0 <= cur_f <= f1:
                w_now = float(env[cur_f - f0])
                col_now = _lerp_weight_color(w_now)
                rad = 0.11 + 0.10 * w_now
                halo = (
                    _circle_line_verts(tgt_xyz, rad, "XY", 24)
                    + _circle_line_verts(tgt_xyz, rad, "XZ", 24)
                    + _circle_line_verts(tgt_xyz, rad, "YZ", 24)
                )
                _draw_uniform_lines(shader_u, halo, col_now, width=2.4 if is_sel else 1.6)
                if eff_pts and (c_f0 <= cur_f <= c_f1):
                    _draw_uniform_lines(shader_u, [eff_pts[cur_f - c_f0], tgt_xyz], col_now, width=2.0)
            elif is_sel:
                sel_ring = _circle_line_verts(tgt_xyz, 0.15, "XY", 24)
                _draw_uniform_lines(shader_u, sel_ring, (0.25, 0.85, 1.0, 0.75), width=2.0)

        # 3. Local Regen Range Floor Highlight (green active splice span + coral seam-lock context).
        if s.use_regen_range and cache_ok and _OVERLAY_CACHE["root_pts"]:
            r_pts = _OVERLAY_CACHE["root_pts"]
            fz = _OVERLAY_CACHE["floor_z"]
            p0 = max(c_f0, min(c_f1, int(s.regen_start)))
            p1 = max(p0, min(c_f1, int(s.regen_end)))
            ov = max(4, int(s.chain_overlap))
            s0 = max(c_f0, p0 - ov)
            s1 = min(c_f1, p1 + ov)

            def _floor_segs(fa: int, fb: int) -> list:
                verts = []
                for gf in range(fa, fb):
                    a = r_pts[gf - c_f0]
                    b = r_pts[gf + 1 - c_f0]
                    verts.append((a[0], a[1], fz))
                    verts.append((b[0], b[1], fz))
                return verts

            _draw_uniform_lines(shader_u, _floor_segs(p0, p1), (0.20, 1.0, 0.45, 0.92), width=4.0)
            seam_verts = _floor_segs(s0, p0) + _floor_segs(p1, s1)
            _draw_uniform_lines(shader_u, seam_verts, (1.0, 0.35, 0.25, 0.85), width=3.0)
            posts = []
            for pf in (p0, p1):
                rp = r_pts[pf - c_f0]
                posts.extend([(rp[0], rp[1], fz), (rp[0], rp[1], fz + 0.35)])
            _draw_uniform_lines(shader_u, posts, (0.20, 1.0, 0.45, 0.95), width=2.6)
    except Exception:
        pass
    finally:
        gpu.state.blend_set("NONE")
        gpu.state.line_width_set(1.0)
        gpu.state.point_size_set(1.0)


# --- Main Sidebar Panel (Tabbed Layout) ---

def _draw_tab_poses(layout, s):
    """Tab 1: Boundary poses (Canonical Rigs or Single-Rig Target Capture/Timeline) & In-Betweens."""
    has_mapped_target = bool(s.use_rig_mapping and s.target_rig is not None)
    if has_mapped_target:
        srow = layout.row(align=True)
        srow.prop(s, "target_pose_source", expand=True)

    if _is_target_pose_mode(s):
        arm = s.target_rig
        box = layout.box()
        box.label(text=f"Target Rig Poses ({arm.name})", icon="CON_ARMATURE")
        box.prop(s, "target_pose_from_timeline")

        if s.target_pose_from_timeline:
            info = box.box()
            info.label(text=f"Reads F{int(s.clip_start)} (Start) -> F{int(s.clip_end)} (End) live from timeline.", icon="TIME")
            info.label(text="Keys outside this range are preserved; Start/End stay exact.", icon="KEYFRAME_HLT")
        else:
            # Start Pose row
            r0 = box.row(align=True)
            has_s = bool(s.target_start_snapshot_json)
            op_cs = r0.operator(
                "inbetweener.capture_target_pose",
                text=f"Start Pose (F{s.target_start_frame})" if has_s else "Capture Start Pose",
                icon="CHECKMARK" if has_s else "KEYFRAME_HLT",
            )
            op_cs.slot = "START"
            op_cs.action = "CAPTURE"
            if has_s:
                op_rs = r0.operator("inbetweener.capture_target_pose", text="", icon="LOOP_BACK")
                op_rs.slot = "START"
                op_rs.action = "RESTORE"

            # End Pose row
            r1 = box.row(align=True)
            has_e = bool(s.target_end_snapshot_json)
            op_ce = r1.operator(
                "inbetweener.capture_target_pose",
                text=f"End Pose (F{s.target_end_frame})" if has_e else "Capture End Pose",
                icon="CHECKMARK" if has_e else "KEYFRAME_HLT",
            )
            op_ce.slot = "END"
            op_ce.action = "CAPTURE"
            if has_e:
                op_re = r1.operator("inbetweener.capture_target_pose", text="", icon="LOOP_BACK")
                op_re.slot = "END"
                op_re.action = "RESTORE"

            # 1-click capture both from existing timeline range
            op_rng = box.operator(
                "inbetweener.capture_target_pose",
                text=f"Capture Both From Timeline (F{int(s.clip_start)} & F{int(s.clip_end)})",
                icon="PREVIEW_RANGE",
            )
            op_rng.slot = "RANGE"
            op_rng.action = "CAPTURE"

            if s.start_armature is not None and s.end_armature is not None:
                op_can = box.operator(
                    "inbetweener.capture_target_pose",
                    text="Retarget Both From Canonical Rigs",
                    icon="CON_ARMATURE",
                )
                op_can.slot = "CANONICAL_BOTH"
                op_can.action = "CAPTURE"

        box.prop(s, "use_end_weights")
        if s.use_end_weights:
            _draw_body_weights(box.box(), s, prefix="end_")

        ibox = layout.box()
        ibox.label(text="In-Between Poses (Target Rig)", icon="KEYFRAME")
        row = ibox.row()
        row.template_list("INBTW_UL_Inbetweens", "", s, "inbetweens", s, "active_inbetween_idx", rows=3)
        col = row.column(align=True)
        op_add = col.operator("inbetweener.capture_target_pose", icon="ADD", text="")
        op_add.slot = "INBETWEEN_ADD"
        op_add.action = "CAPTURE"
        col.operator("inbetweener.remove_inbetween", icon="REMOVE", text="")
        if 0 <= s.active_inbetween_idx < len(s.inbetweens):
            item = s.inbetweens[s.active_inbetween_idx]
            sub = ibox.box()
            arow = sub.row(align=True)
            op_upd = arow.operator("inbetweener.capture_target_pose", text="Re-Capture", icon="KEYFRAME_HLT")
            op_upd.slot = "INBETWEEN_ACTIVE"
            op_upd.action = "CAPTURE"
            op_rst = arow.operator("inbetweener.capture_target_pose", text="Restore", icon="LOOP_BACK")
            op_rst.slot = "INBETWEEN_ACTIVE"
            op_rst.action = "RESTORE"
            frow = sub.row(align=True)
            frow.prop(item, "auto_frame")
            if not item.auto_frame:
                frow.prop(item, "frame")
            sub.label(text="Constraint Weights (0 = free, 0.5 = soft, 1 = lock):", icon="MOD_ARMATURE")
            _draw_body_weights(sub, item)
        return

    box = layout.box()
    hdr = box.row(align=True)
    hdr.label(text="Boundary Poses", icon="KEYFRAME_HLT")
    hdr.operator("inbetweener.spawn_pose_rig", text="Spawn Rig", icon="OUTLINER_OB_ARMATURE")
    box.prop(s, "start_armature")
    box.prop(s, "end_armature")
    box.prop(s, "use_end_weights")
    if s.use_end_weights:
        _draw_body_weights(box.box(), s, prefix="end_")

    box = layout.box()
    box.label(text="In-Between Poses", icon="KEYFRAME")
    row = box.row()
    row.template_list("INBTW_UL_Inbetweens", "", s, "inbetweens", s, "active_inbetween_idx", rows=3)
    col = row.column(align=True)
    col.operator("inbetweener.add_inbetween", icon="ADD", text="")
    col.operator("inbetweener.remove_inbetween", icon="REMOVE", text="")
    if 0 <= s.active_inbetween_idx < len(s.inbetweens):
        item = s.inbetweens[s.active_inbetween_idx]
        sub = box.box()
        arow = sub.row(align=True)
        arow.prop(item, "armature", text="")
        arow.operator("inbetweener.snap_inbetween", text="Snap", icon="SNAP_ON")
        frow = sub.row(align=True)
        frow.prop(item, "auto_frame")
        if not item.auto_frame:
            frow.prop(item, "frame")
        sub.label(text="Constraint Weights (0 = free, 0.5 = soft, 1 = lock):", icon="MOD_ARMATURE")
        _draw_body_weights(sub, item)


def _draw_tab_guides(layout, context, s):
    """Tab 2: 3D Effector Handles (with Start/End + Ease In/Out curves) and Floor Path Curve."""
    box = layout.box()
    box.label(text="3D Effector Handles", icon="OUTLINER_OB_EMPTY")
    row = box.row()
    row.template_list("INBTW_UL_Handles", "", s, "handles", s, "active_handle_idx", rows=3)
    col = row.column(align=True)
    col.operator("inbetweener.add_handle", icon="ADD", text="")
    col.operator("inbetweener.remove_handle", icon="REMOVE", text="")
    if 0 <= s.active_handle_idx < len(s.handles):
        hdl = s.handles[s.active_handle_idx]
        sub = box.box()
        erow = sub.row(align=True)
        erow.prop(hdl, "effector", text="")
        erow.prop(hdl, "mode", text="")
        trow = sub.row(align=True)
        trow.prop(hdl, "target", text="")
        trow.operator("inbetweener.snap_handle", text="Snap", icon="SNAP_ON")
        frow = sub.row(align=True)
        frow.prop(hdl, "frame_start", text="Start")
        frow.prop(hdl, "frame_end", text="End")
        ezrow = sub.row(align=True)
        ezrow.prop(hdl, "ease_in", text="Ease In")
        ezrow.prop(hdl, "ease_out", text="Ease Out")
        crow = sub.row(align=True)
        crow.prop(hdl, "ease_curve", text="")
        crow.prop(hdl, "weight", slider=True)

    box = layout.box()
    hdr = box.row(align=True)
    hdr.label(text="Floor Path Curve", icon="CURVE_BEZCURVE")
    hdr.operator("inbetweener.spawn_path_curve", text="Spawn", icon="ADD")
    if s.path_curve is not None:
        hdr.operator("inbetweener.reset_path_tilt", text="", icon="LOOP_BACK")
    box.prop(s, "path_curve")
    if s.path_curve is not None:
        box.prop(s, "path_strength", slider=True)
        box.prop(s, "auto_turn_path")

        tbox = box.box()
        thdr = tbox.row(align=True)
        n_active = sum(1 for m in s.path_markers if m.enabled)
        thdr.label(
            text=f"Path Timing ({n_active} Marker{'s' if n_active != 1 else ''})" if n_active else "Path Timing (Constant Speed)",
            icon="TIME",
        )
        if len(s.path_markers) > 0:
            thdr.operator("inbetweener.clear_path_markers", text="", icon="LOOP_BACK")

        trow = tbox.row()
        trow.template_list("INBTW_UL_PathMarkers", "", s, "path_markers", s, "active_path_marker_idx", rows=2)
        tcol = trow.column(align=True)
        tcol.operator("inbetweener.add_path_marker", icon="ADD", text="")
        tcol.operator("inbetweener.remove_path_marker", icon="REMOVE", text="")

        if 0 <= s.active_path_marker_idx < len(s.path_markers):
            m = s.path_markers[s.active_path_marker_idx]
            msub = tbox.box()
            r1 = msub.row(align=True)
            r1.prop(m, "frame", text="Frame")
            r1.prop(m, "hold_frames", text="Hold")
            r2 = msub.row(align=True)
            r2.prop(m, "progress", text="Pos", slider=True)
            r2.operator("inbetweener.snap_path_marker_cursor", text="", icon="PIVOT_CURSOR")
            r2.prop(m, "ease", text="")

            # Live speed feedback around this marker using cached curve length.
            total_s = float(_PATH_LABEL_CACHE.get("total_s", 0.0))
            if total_s > 0.05 and m.enabled:
                c0, c1 = _estimate_path_clip_range(s, curve_len_m=total_s)
                xs, ys, _ = _build_path_marker_knots(s.path_markers, c0, c1)
                mf0 = max(c0 + 1, min(c1 - 1, int(m.frame)))
                mf1 = min(c1 - 1, mf0 + max(0, int(m.hold_frames)))
                # Find incoming and outgoing segment speeds in m/s.
                v_in, v_out = None, None
                for k in range(len(xs) - 1):
                    dt = max(xs[k + 1] - xs[k], 1.0) / 30.0
                    spd = abs(ys[k + 1] - ys[k]) * total_s / dt
                    if abs(xs[k + 1] - mf0) < 0.6:
                        v_in = spd
                    if abs(xs[k] - mf1) < 0.6:
                        v_out = spd

                def _spd_tag(v):
                    if v < 0.15:
                        return f"{v:.1f}m/s Pause"
                    if v < 1.9:
                        return f"{v:.1f}m/s Walk"
                    if v < 3.6:
                        return f"{v:.1f}m/s Run"
                    return f"{v:.1f}m/s Fast!"

                parts = []
                if v_in is not None:
                    parts.append(f"In: {_spd_tag(v_in)}")
                if v_out is not None:
                    parts.append(f"Out: {_spd_tag(v_out)}")
                if parts:
                    fast_warn = (v_in or 0.0) > 4.2 or (v_out or 0.0) > 4.2
                    msub.label(text="  |  ".join(parts), icon="ERROR" if fast_warn else "IPO_BEZIER")

        if n_active > 0 and s.auto_duration:
            c0, c1 = _estimate_path_clip_range(s, curve_len_m=float(_PATH_LABEL_CACHE.get("total_s", 0.0)) or None)
            tbox.label(text=f"Auto Dur (~F{c0}-F{c1}) — disable Auto Dur for exact frames", icon="INFO")

        tip = box.column(align=True)
        tip.label(text="Edit Mode: G move | Alt+S width | Ctrl+T facing yaw", icon="INFO")
        tip.label(text="Timeline scrub previews live position on the path", icon="PLAY")


def _draw_tab_feel(layout, context, s):
    """Tab 3: Curated Motion Feel presets, Feel Strength, continuous sliders, and step cadence."""
    box = layout.box()
    hdr = box.row(align=True)
    hdr.label(text="Motion Feel", icon="FORCE_HARMONIC")
    hdr.operator("inbetweener.keyframe_style", text="Key", icon="KEY_HLT")
    hdr.operator("inbetweener.reset_auto_motion", text="Auto All", icon="LOOP_BACK")

    curve_count = _count_style_fcurves(context.scene)
    if curve_count > 0:
        box.label(text=f"Time-Varying: {curve_count} axis curve(s) active", icon="IPO_BEZIER")

    box.prop(s, "style", text="Feel")
    box.prop(s, "style_scale", slider=True)
    _draw_axis_sliders(box, s, PRIMARY_MOTION_AXES)

    box.row(align=True).prop(s, "step_mode")
    if s.step_mode == "SIZE":
        box.prop(s, "step_size", slider=True)
    elif s.step_mode == "COUNT":
        box.prop(s, "target_steps")

    box.row().prop(
        s,
        "show_advanced_motion",
        icon="TRIA_DOWN" if s.show_advanced_motion else "TRIA_RIGHT",
        emboss=False,
    )
    if s.show_advanced_motion:
        _draw_axis_sliders(box, s, ADVANCED_MOTION_AXES)


def _draw_bone_slot_row(col, arm, s, canonical_name: str, label: str, required: bool = False, need_write: bool = True):
    item = _get_mapping_item(s, canonical_name)
    if item is None:
        return
    bones = arm.data.bones
    r_ok = bool(item.read_bone and item.read_bone in bones)
    w_ok = (not s.mapping_split_controls) or (not need_write) or bool(item.write_bone and item.write_bone in bones)
    missing = not (r_ok and w_ok)

    row = col.row(align=True)
    if missing and required:
        row.alert = True
    split = row.split(factor=0.36, align=True)
    ico = "ERROR" if (missing and required) else ("INFO" if missing else "NONE")
    split.label(text=label, icon=ico)
    if s.mapping_split_controls:
        sub = split.row(align=True)
        sub.prop_search(item, "read_bone", arm.data, "bones", text="")
        op_r = sub.operator("inbetweener.pick_active_bone", text="", icon="EYEDROPPER")
        op_r.canonical_bone = canonical_name
        op_r.field_kind = "read"
        sub.prop_search(item, "write_bone", arm.data, "bones", text="")
        op_w = sub.operator("inbetweener.pick_active_bone", text="", icon="EYEDROPPER")
        op_w.canonical_bone = canonical_name
        op_w.field_kind = "write"
    else:
        sub = split.row(align=True)
        sub.prop_search(item, "read_bone", arm.data, "bones", text="")
        op_r = sub.operator("inbetweener.pick_active_bone", text="", icon="EYEDROPPER")
        op_r.canonical_bone = canonical_name
        op_r.field_kind = "read"


def _draw_prop_bone_row(col, arm, s, prop_name: str, label: str, required: bool = False):
    bname = str(getattr(s, prop_name, ""))
    missing = not (bname and bname in arm.data.bones)
    row = col.row(align=True)
    if missing and required:
        row.alert = True
    split = row.split(factor=0.36, align=True)
    ico = "ERROR" if (missing and required) else ("INFO" if missing else "NONE")
    split.label(text=label, icon=ico)
    sub = split.row(align=True)
    sub.prop_search(s, prop_name, arm.data, "bones", text="")
    op = sub.operator("inbetweener.pick_active_bone", text="", icon="EYEDROPPER")
    op.canonical_bone = ""
    op.field_kind = prop_name


def _draw_mapping_group_badge(row, grp_val: dict):
    """Draws a compact non-invasive status icon (checkmark / subtle info / red error) on a collapsed group header."""
    if grp_val["errors"]:
        sub = row.row(align=True)
        sub.alignment = "RIGHT"
        sub.alert = True
        sub.label(text="", icon="ERROR")
    elif grp_val["optional"]:
        sub = row.row(align=True)
        sub.alignment = "RIGHT"
        sub.enabled = False
        sub.label(text="", icon="INFO")
    else:
        sub = row.row(align=True)
        sub.alignment = "RIGHT"
        sub.label(text="", icon="CHECKMARK")


def _draw_tab_mapping(layout, s):
    """Tab 4: Custom target rig mapping & FK/IK retargeting."""
    box = layout.box()
    box.label(text="Target Rig Mapping", icon="CON_ARMATURE")
    box.prop(s, "use_rig_mapping")
    box.prop(s, "target_rig")

    arm = s.target_rig
    if arm is None or arm.type != "ARMATURE":
        box.label(text="Pick any character armature, then Auto-Map.", icon="INFO")
        return

    # Quick action bar: Auto-Map | Save | Load
    arow = box.row(align=True)
    arow.operator("inbetweener.auto_map_rig", text="Auto-Map", icon="SHADERFX")
    arow.operator("inbetweener.save_mapping_preset", text="Save", icon="EXPORT")
    arow.operator("inbetweener.load_mapping_preset", text="Load", icon="IMPORT")

    mval = _validate_target_rig_mapping(s)

    # Calibration health badge
    if mval["errors"]:
        erow = box.row(align=True)
        erow.alert = True
        shown = ", ".join(mval["errors"][:3])
        extra = f" (+{len(mval['errors']) - 3})" if len(mval["errors"]) > 3 else ""
        erow.label(text=f"Missing required: {shown}{extra}", icon="ERROR")
    elif s.mapping_status:
        box.label(text=s.mapping_status, icon="CHECKMARK")

    # Retargeting options + T-Pose override + instant re-bake
    opt = layout.box()
    opt.prop(s, "mapping_split_controls")
    r_opt = opt.row(align=True)
    r_opt.prop(s, "mapping_apply_foot_ik", text="Foot-Lock IK")
    r_opt.prop(s, "mapping_scale_root_xz", text="Scale Travel")
    r_tp = opt.row(align=True)
    r_tp.prop(s, "mapping_auto_tpose", text="Auto A-Pose")
    op_cap = r_tp.operator("inbetweener.capture_tpose", text="Capture T-Pose", icon="ARMATURE_DATA")
    op_cap.reset = False
    if s.mapping_use_custom_tpose:
        op_rst = r_tp.operator("inbetweener.capture_tpose", text="", icon="LOOP_BACK")
        op_rst.reset = True

    has_gen = bpy.data.objects.get("Generated_Motion") is not None
    r_bake = opt.row(align=True)
    r_bake.enabled = has_gen
    r_bake.scale_y = 1.2
    r_bake.operator("inbetweener.retarget_generated", text="Retarget Generated_Motion Now", icon="MOD_ARMATURE")

    if len(s.rig_mappings) == 0:
        layout.label(text="Click Auto-Map to populate bone slots.", icon="INFO")
        return

    # Column header hint when Split Deform/Control is enabled and at least one group is expanded
    if s.mapping_split_controls and (s.map_show_core or s.map_show_arms or s.map_show_legs):
        hdr = layout.row(align=True)
        hsp = hdr.split(factor=0.36, align=True)
        hsp.label(text="Slot")
        hsub = hsp.row(align=True)
        hsub.label(text="Read (Deform)")
        hsub.label(text="Write (Control)")

    no_spine = "Spine / Chest" in mval["core"]["errors"]
    core_req = {"Hips", "Head"} | ({"Chest", "Chest2", "Chest3", "Chest4"} if no_spine else set())

    # Group 1: Core
    cbox = layout.box()
    crow = cbox.row(align=True)
    crow.prop(s, "map_show_core", text="Core (Hips, Spine, Head)", icon="TRIA_DOWN" if s.map_show_core else "TRIA_RIGHT", emboss=False)
    _draw_mapping_group_badge(crow, mval["core"])
    if s.map_show_core:
        col = cbox.column(align=True)
        for cname, lbl in _MAPPING_GROUPS[0][1]:
            _draw_bone_slot_row(col, arm, s, cname, lbl, required=(cname in core_req), need_write=True)

    # Group 2: Arms (Left + Right with per-limb FK/IK toggle)
    arm_req = {"LeftShoulder", "LeftElbow", "LeftWrist", "RightShoulder", "RightElbow", "RightWrist"}
    abox = layout.box()
    ar = abox.row(align=True)
    ar.prop(s, "map_show_arms", text="Arms (FK / IK)", icon="TRIA_DOWN" if s.map_show_arms else "TRIA_RIGHT", emboss=False)
    _draw_mapping_group_badge(ar, mval["arms"])
    if s.map_show_arms:
        for grp_idx, spec_idx in ((1, 0), (2, 1)):
            _, limb_lbl, ik_lbl, pole_lbl, mode_prop, ik_prop, pole_prop = _LIMB_UI_SPEC[spec_idx]
            is_ik = getattr(s, mode_prop) == "IK"
            sub = abox.box()
            hrow = sub.row(align=True)
            hrow.label(text=limb_lbl)
            hrow.prop(s, mode_prop, expand=True)
            col = sub.column(align=True)
            if is_ik:
                _draw_prop_bone_row(col, arm, s, ik_prop, ik_lbl, required=True)
                _draw_prop_bone_row(col, arm, s, pole_prop, pole_lbl, required=False)
                col.separator(factor=0.4)
            for cname, lbl in _MAPPING_GROUPS[grp_idx][1]:
                is_req = cname in arm_req
                _draw_bone_slot_row(col, arm, s, cname, lbl, required=is_req, need_write=(not is_ik) or (not is_req))

    # Group 3: Legs (Left + Right with per-limb FK/IK toggle)
    leg_req = {"LeftHip", "LeftKnee", "LeftAnkle", "RightHip", "RightKnee", "RightAnkle"}
    lbox = layout.box()
    lr = lbox.row(align=True)
    lr.prop(s, "map_show_legs", text="Legs (FK / IK)", icon="TRIA_DOWN" if s.map_show_legs else "TRIA_RIGHT", emboss=False)
    _draw_mapping_group_badge(lr, mval["legs"])
    if s.map_show_legs:
        for grp_idx, spec_idx in ((3, 2), (4, 3)):
            _, limb_lbl, ik_lbl, pole_lbl, mode_prop, ik_prop, pole_prop = _LIMB_UI_SPEC[spec_idx]
            is_ik = getattr(s, mode_prop) == "IK"
            sub = lbox.box()
            hrow = sub.row(align=True)
            hrow.label(text=limb_lbl)
            hrow.prop(s, mode_prop, expand=True)
            col = sub.column(align=True)
            if is_ik:
                _draw_prop_bone_row(col, arm, s, ik_prop, ik_lbl, required=True)
                _draw_prop_bone_row(col, arm, s, pole_prop, pole_lbl, required=False)
                col.separator(factor=0.4)
            for cname, lbl in _MAPPING_GROUPS[grp_idx][1]:
                is_req = cname in leg_req
                _draw_bone_slot_row(col, arm, s, cname, lbl, required=is_req, need_write=(not is_ik) or (not is_req))


def _draw_tab_settings(layout, s):
    """Tab 5: Solver/post-process parameters, model paths, and worker management."""
    box = layout.box()
    box.label(text="Solver & Post-Process", icon="PREFERENCES")
    box.prop(s, "steps")
    frow = box.row(align=True)
    frow.prop(s, "foot_ik", text="Foot-Lock IK")
    sub_ik = frow.row(align=True)
    sub_ik.active = bool(s.foot_ik)
    sub_ik.prop(s, "foot_ik_weight", text="Weight", slider=True)
    sub_ik.operator("inbetweener.keyframe_foot_ik", text="", icon="KEY_HLT")

    erow = box.row(align=True)
    erow.prop(s, "boundary_ease")
    if s.boundary_ease:
        erow.prop(s, "ease_frames")

    crow = box.row(align=True)
    crow.prop(s, "enable_chaining")
    if s.enable_chaining:
        crow.prop(s, "chain_overlap")

    pbox = layout.box()
    pbox.label(text="Engine & Model", icon="FILE_FOLDER")
    pbox.prop(s, "worker_device")
    if IS_BUNDLED_RELEASE:
        if not s.use_custom_paths:
            pbox.label(text="Bundled ONNX Engine (Ready)", icon="CHECKMARK")
        pbox.prop(s, "use_custom_paths")
    if not IS_BUNDLED_RELEASE or s.use_custom_paths:
        for prop in ("python_exe", "project_dir", "data_pt", "ckpt_pt"):
            pbox.prop(s, prop)
    pbox.prop(s, "save_bvh")
    if _WORKER.is_alive():
        pbox.operator("inbetweener.stop_worker", icon="CANCEL")


def _draw_footer_generate(layout, s):
    """Sticky action bar visible from every tab: Timing/Range, Seed, unified Generate, and status."""
    has_gen = bpy.data.objects.get("Generated_Motion") is not None
    in_range = bool(s.use_regen_range and has_gen)
    box = layout.box()

    # Row 1: Mode toggle (Range vs Full Auto Duration) + Seed.
    row1 = box.row(align=True)
    row1.prop(s, "use_regen_range")
    if not in_range:
        row1.prop(s, "auto_duration")
        if s.auto_duration:
            row1.prop(s, "duration_scale", text="Scale")
    row1.prop(s, "seed", text="Seed")

    # Row 2: Start / End frames (clip frames in Full mode; splice frames + Sync in Range mode).
    row2 = box.row(align=True)
    if in_range:
        row2.prop(s, "regen_start", text="Start")
        row2.prop(s, "regen_end", text="End")
        row2.operator("inbetweener.sync_preview_range", text="", icon="PREVIEW_RANGE")
    else:
        row2.prop(s, "clip_start", text="Start")
        end_sub = row2.row(align=True)
        end_sub.enabled = not s.auto_duration
        end_sub.prop(s, "clip_end", text="End")

    # Row 3: Unified Generate + Next Seed.
    if in_range:
        btn_label = f"Generate Range (F{s.regen_start}-F{s.regen_end})"
    elif s.auto_duration:
        btn_label = f"Generate Motion (F{s.clip_start}+)" if s.clip_start > 1 else "Generate Motion"
    else:
        btn_label = f"Generate Motion (F{s.clip_start}-F{s.clip_end})"

    grow = box.row(align=True)
    grow.scale_y = 1.45
    grow.enabled = not _BUSY_UI_STATE["active"]
    active_btn_label = _BUSY_UI_STATE["stage"] if _BUSY_UI_STATE["active"] else btn_label
    logo_id = _custom_icon_id("logo")
    if _BUSY_UI_STATE["active"] or not logo_id:
        op_gen = grow.operator("inbetweener.generate", text=active_btn_label, icon="TIME" if _BUSY_UI_STATE["active"] else "PLAY")
    else:
        op_gen = grow.operator("inbetweener.generate", text=active_btn_label, icon_value=logo_id)
    op_gen.increment_seed = False
    op_next = grow.operator("inbetweener.generate", text="", icon="FILE_REFRESH")
    op_next.increment_seed = True

    tstrip_row = box.row(align=True)
    tstrip_row.scale_y = 1.15
    tstrip_open = _timing_strip_hud.is_timing_strip_active()
    tstrip_row.operator(
        "inbetweener.timing_strip_hud",
        text="Close Timing Strip" if tstrip_open else "Open Timing Strip",
        icon="TIME",
        depress=tstrip_open,
    )

    srow = box.row(align=True)
    srow.label(text=_BUSY_UI_STATE["stage"] if _BUSY_UI_STATE["active"] else s.last_status, icon="INFO")
    srow.prop(
        s,
        "show_viewport_guides",
        text="",
        icon="HIDE_OFF" if s.show_viewport_guides else "HIDE_ON",
    )
    srow.label(text=_WORKER.status, icon="RADIOBUT_ON" if _WORKER.is_alive() else "RADIOBUT_OFF")


def _resolve_blender_release_version() -> str:
    manifest = _ADDON_DIR / "blender_manifest.toml"
    if manifest.is_file():
        try:
            for line in manifest.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("version") and "=" in s:
                    return s.split("=", 1)[1].strip().strip('"').strip("'")
        except Exception:
            pass
    return ".".join(str(v) for v in bl_info.get("version", (1, 0, 0)))


def _draw_tab_about(layout):
    """Tab 6: Tool overview, release version, license, author, GitHub, Wiki, and contact links."""
    ver = _resolve_blender_release_version()
    box = layout.box()
    trow = box.row(align=True)
    trow.scale_y = 1.35
    logo_id = _custom_icon_id("logo")
    if logo_id:
        trow.label(text="ML Motion Inbetweener", icon_value=logo_id)
    else:
        trow.label(text="ML Motion Inbetweener", icon="INFO")

    mcol = box.column(align=True)
    mcol.scale_y = 1.05
    mcol.label(text=f"Release: v{ver}  ·  Author: Mauro Lopez", icon="USER")
    mcol.label(text="License: GNU GPL v3.0 (Code) · CC BY 4.0 (Weights)", icon="LOCKED")

    desc = box.column(align=True)
    desc.scale_y = 1.05
    desc.label(text="Neural character motion in-betweening with")
    desc.label(text="Motion Feel controls, Floor Path Curves,")
    desc.label(text="3D Effector Handles, Foot-Lock IK, and")
    desc.label(text="automatic custom character rig retargeting.")

    def _url_btn(parent, text: str, url: str, icon_key: str, fallback_icon: str = "URL"):
        iid = _custom_icon_id(icon_key)
        if iid:
            op = parent.operator("wm.url_open", text=text, icon_value=iid)
        else:
            op = parent.operator("wm.url_open", text=text, icon=fallback_icon)
        op.url = url

    pbox = layout.box()
    pbox.label(text="Project & Documentation", icon="FILE_TEXT")
    col = pbox.column(align=True)
    col.scale_y = 1.25
    _url_btn(col, "GitHub Repository", "https://github.com/lopezmauro/ml-Inbetweener", "github")
    _url_btn(col, "Documentation / Wiki", "https://github.com/lopezmauro/ml-Inbetweener/wiki", "wiki", "HELP")

    cbox = layout.box()
    cbox.label(text="Contact", icon="COMMUNITY")
    crow = cbox.row(align=True)
    crow.scale_y = 1.25
    _url_btn(crow, "LinkedIn", "https://www.linkedin.com/in/mauro-lopez-gimenez/", "linkedin")
    _url_btn(crow, "Bluesky", "https://bsky.app/profile/vincentzaraek.bsky.social", "bluesky")


class INBTW_PT_MainPanel(bpy.types.Panel):
    bl_label = "ML Motion Inbetweener"
    bl_idname = "INBTW_PT_MainPanel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Inbetweener"

    def draw(self, context):
        layout = self.layout
        s = context.scene.inbetweener_settings

        # Horizontal chronological tabs: Poses -> Guides -> Feel -> Mapping -> Settings -> About.
        trow = layout.row(align=True)
        trow.prop(s, "ui_tab", expand=True)

        if s.ui_tab == "POSES":
            _draw_tab_poses(layout, s)
        elif s.ui_tab == "GUIDES":
            _draw_tab_guides(layout, context, s)
        elif s.ui_tab == "FEEL":
            _draw_tab_feel(layout, context, s)
        elif s.ui_tab == "MAPPING":
            _draw_tab_mapping(layout, s)
        elif s.ui_tab == "ABOUT":
            _draw_tab_about(layout)
        else:
            _draw_tab_settings(layout, s)

        _draw_footer_generate(layout, s)


CLASSES = (
    INBTW_InbetweenPose,
    INBTW_EffectorHandle,
    INBTW_PathTimingMarker,
    INBTW_RigMappingItem,
    INBTW_Settings,
    INBTW_UL_Inbetweens,
    INBTW_UL_Handles,
    INBTW_UL_PathMarkers,
    INBTW_OT_StopWorker,
    INBTW_OT_SyncPreviewRange,
    INBTW_OT_ResetAutoMotion,
    INBTW_OT_KeyframeStyle,
    INBTW_OT_KeyframeFootIK,
    INBTW_OT_SpawnPoseRig,
    INBTW_OT_AddInbetween,
    INBTW_OT_SnapInbetween,
    INBTW_OT_RemoveInbetween,
    INBTW_OT_AddHandle,
    INBTW_OT_RemoveHandle,
    INBTW_OT_SnapHandle,
    INBTW_OT_ResetPathTilt,
    INBTW_OT_AddPathMarker,
    INBTW_OT_RemovePathMarker,
    INBTW_OT_ClearPathMarkers,
    INBTW_OT_SnapPathMarkerCursor,
    INBTW_OT_SpawnPathCurve,
    INBTW_OT_CaptureTargetPose,
    INBTW_OT_AutoMapRig,
    INBTW_OT_PickActiveBone,
    INBTW_OT_CaptureTPose,
    INBTW_OT_SaveMappingPreset,
    INBTW_OT_LoadMappingPreset,
    INBTW_OT_RetargetGenerated,
    INBTW_OT_Generate,
    _timing_strip_hud.INBTW_OT_TimingStripDeleteConfirm,
    _timing_strip_hud.INBTW_OT_TimingStripHUD,
    INBTW_PT_MainPanel,
)


_DRAW_HANDLER_KEY = "_INBTW_VIEW3D_DRAW_HANDLER"
_LABEL_HANDLER_KEY = "_INBTW_VIEW3D_LABEL_HANDLER"


def _remove_draw_handler() -> None:
    for key in (_DRAW_HANDLER_KEY, _LABEL_HANDLER_KEY):
        prev = bpy.app.driver_namespace.pop(key, None)
        if prev is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(prev, "WINDOW")
            except Exception:
                pass
    _PATH_LABEL_CACHE["items"] = []


def register():
    _load_custom_icons()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.inbetweener_settings = bpy.props.PointerProperty(type=INBTW_Settings)
    _remove_draw_handler()
    bpy.app.driver_namespace[_DRAW_HANDLER_KEY] = bpy.types.SpaceView3D.draw_handler_add(
        _draw_viewport_guides, (), "WINDOW", "POST_VIEW"
    )
    bpy.app.driver_namespace[_LABEL_HANDLER_KEY] = bpy.types.SpaceView3D.draw_handler_add(
        _draw_viewport_labels, (), "WINDOW", "POST_PIXEL"
    )


def unregister():
    _WORKER.stop()
    _remove_busy_popup_handler()
    _timing_strip_hud.remove_timing_strip_handler()
    _remove_draw_handler()
    _unload_custom_icons()
    if hasattr(bpy.types.Scene, "inbetweener_settings"):
        del bpy.types.Scene.inbetweener_settings
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass


if __name__ == "__main__":
    try:
        unregister()
    except Exception:
        pass
    register()
