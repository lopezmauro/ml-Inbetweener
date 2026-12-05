bl_info = {
    "name": "ML Motion Inbetweener",
    "author": "ml-Inbetweener",
    "version": (0, 2, 0),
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
import tempfile
import threading
import time
from pathlib import Path
import blf
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector, geometry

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

# Default developer workspace paths (auto-detected from repo root when run from source).
_REPO_ROOT = _ADDON_DIR.parent if (_ADDON_DIR.parent / "inference" / "worker.py").exists() else _ADDON_DIR
DEFAULT_PROJECT_DIR = str(_REPO_ROOT)
DEFAULT_DATA_PT = r"data\full_100style_lafan_v2.pt"
DEFAULT_CKPT_PT = r"checkpoints\full_100style_lafan_v2\best.pt"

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
]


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
    if curve_len_m is not None and curve_len_m > 0.05:
        est_frames = max(24, min(600, int(round((float(curve_len_m) / 1.15) * 30.0 * float(settings.duration_scale)))))
        return c_start, c_start + est_frames - 1
    gen_obj = bpy.data.objects.get("Generated_Motion")
    if gen_obj is not None and _OVERLAY_CACHE["frame_end"] >= _OVERLAY_CACHE["frame_start"]:
        est_frames = max(16, int(_OVERLAY_CACHE["frame_end"] - _OVERLAY_CACHE["frame_start"] + 1))
        return c_start, c_start + est_frames - 1
    return c_start, max(c_start + 15, int(settings.clip_end))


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
    """Maps one canonical model bone or effector to a bone/control on an arbitrary target rig."""

    canonical_bone: bpy.props.StringProperty(name="Model Bone", default="")
    target_bone: bpy.props.StringProperty(name="Target Control", default="")
    drive_mode: bpy.props.EnumProperty(
        name="Drive",
        items=[
            ("FK", "FK Rotation", "Retarget local bone rotation onto the target rig bone"),
            ("IK", "IK Target", "Drive a world-space IK controller with the effector position"),
        ],
        default="FK",
    )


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
        default=r"C:\Users\vince\AppData\Local\Microsoft\WindowsApps\python.exe",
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

    # Future rig retargeting / control mapping state.
    use_rig_mapping: bpy.props.BoolProperty(
        name="Enable Target Rig Mapping",
        default=False,
        description="Retarget generated motion onto a custom rig instead of the canonical skeleton",
    )
    target_rig: bpy.props.PointerProperty(
        name="Target Rig",
        type=bpy.types.Object,
        poll=_is_armature,
        description="Custom character armature to map model joints/effectors onto",
    )
    rig_mappings: bpy.props.CollectionProperty(type=INBTW_RigMappingItem)
    active_mapping_idx: bpy.props.IntProperty(name="Active Mapping", default=0)

    auto_duration: bpy.props.BoolProperty(name="Auto Dur", default=True, description="Estimate clip length automatically from travel distance")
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
        rig_name = item.armature.name if item.armature else "<No Skeleton>"
        frame_txt = "Auto" if item.auto_frame else f"F{item.frame}"
        layout.label(text=f"{index + 1}. {rig_name}  [{frame_txt}]", icon="ARMATURE_DATA")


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

        if s.start_armature and s.end_armature:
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
        "start_pose": start_pose,
        "end_pose": end_pose,
        "end_root_weight": float(end_root_weight),
        "end_bone_weights": end_bone_weights,
        "inbetweens": inbetween_payload,
    }
    if s.path_curve is not None and s.path_strength > 0.0:
        curve_payload = sample_blender_curve_bvh(context, s.path_curve)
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


def _find_path_pose_conflicts(context, s, threshold_m: float = 0.35) -> list:
    """Finds active In-Between poses whose pelvis XY sits significantly off the active Path Curve."""
    if s.path_curve is None or float(s.path_strength) <= 1e-4:
        return []
    curve_data = sample_blender_curve_bvh(context, s.path_curve)
    pts_xz = curve_data.get("points_xz_m", [])
    if len(pts_xz) < 2:
        return []
    # Inverse of M_BL_TO_BVH: x_bl = x_bvh, y_bl = -z_bvh.
    pts_xy = [(float(px), -float(pz)) for px, pz in pts_xz]

    conflicts = []
    for idx, item in enumerate(s.inbetweens):
        if item.armature is None or float(item.root_weight) <= 0.1:
            continue
        if s.use_regen_range and (item.auto_frame or not (int(s.regen_start) <= int(item.frame) <= int(s.regen_end))):
            continue
        pelvis_bl = _get_pelvis_world_bl(context, item.armature)
        dist_m, cx, cy = _closest_point_on_polyline_2d(float(pelvis_bl.x), float(pelvis_bl.y), pts_xy)
        if dist_m > threshold_m:
            conflicts.append({
                "idx": idx,
                "name": item.armature.name,
                "dist_m": dist_m,
                "dx": cx - float(pelvis_bl.x),
                "dy": cy - float(pelvis_bl.y),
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


class INBTW_OT_Generate(bpy.types.Operator):
    bl_idname = "inbetweener.generate"
    bl_label = "Generate Motion"
    bl_description = "Generate full clip or locally regenerate the selected Start-End frame range (auto-warms worker)"

    increment_seed: bpy.props.BoolProperty(default=False, options={"HIDDEN"})
    conflict_action: bpy.props.EnumProperty(
        name="Resolution",
        items=[
            ("MOVE_TO_PATH", "Move Pose(s) to Path", "Shift conflicting pose XY onto the nearest curve point (keeps Z & rotations)"),
            ("SOFTEN_ROOT", "Ignore Pose Root (Follow Path)", "Set conflicting pose root weight to 0 so the Path drives root XY"),
            ("CONTINUE", "Continue Anyway", "Keep both as-is and generate"),
        ],
        default="MOVE_TO_PATH",
        options={"HIDDEN"},
    )
    _pending_conflicts: list = []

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
        conflicts = _find_path_pose_conflicts(context, s)
        if conflicts:
            self._pending_conflicts = conflicts
            self.conflict_action = "MOVE_TO_PATH"
            return context.window_manager.invoke_props_dialog(self, width=380)
        self._pending_conflicts = []
        return self.execute(context)

    def draw(self, context):
        layout = self.layout
        layout.label(text="In-Between Pose(s) conflict with Path Curve:", icon="ERROR")
        box = layout.box()
        for c in self._pending_conflicts:
            box.label(text=f"• {c['name']} is {c['dist_m']:.2f}m off the path", icon="ARMATURE_DATA")
        layout.separator()
        layout.prop(self, "conflict_action", expand=True)

    def _apply_conflict_resolution(self, context, s) -> None:
        if not self._pending_conflicts or self.conflict_action == "CONTINUE":
            return
        for c in self._pending_conflicts:
            idx = int(c["idx"])
            if not (0 <= idx < len(s.inbetweens)):
                continue
            item = s.inbetweens[idx]
            if self.conflict_action == "MOVE_TO_PATH" and item.armature is not None:
                item.armature.matrix_world.translation = item.armature.matrix_world.translation + Vector(
                    (float(c["dx"]), float(c["dy"]), 0.0)
                )
            elif self.conflict_action == "SOFTEN_ROOT":
                item.root_weight = 0.0
        self._pending_conflicts = []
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
        _refresh_overlay_motion_cache(context, gen_obj)
        context.scene.frame_set(job["orig_frame"])
        _tag_view3d_redraw(context)

        elapsed_s = float(resp.get("elapsed_ms", 0.0)) / 1000.0
        s.last_status = f"Spliced F{p_start}-F{p_end} ({span_len}f ctx) in {elapsed_s:.2f}s"
        self.report({"INFO"}, s.last_status)
        return {"FINISHED"}

    def _prepare_full_job(self, context, s, python_exe: str, worker_dir: str, model_payload: dict, out_bvh: Path):
        if s.start_armature is None or s.end_armature is None:
            self.report({"ERROR"}, "Please assign both Start Pose and End Pose skeletons in the Poses tab.")
            return None

        clip_start = max(1, int(s.clip_start))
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
        )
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
            bake_motion_to_armature(context, gen_obj, motion_data, span_start=clip_start)
        else:
            if existing_obj is not None:
                bpy.data.objects.remove(existing_obj, do_unlink=True)
            gen_obj = _import_bvh(context, out_bvh, "Generated_Motion")
            if motion_data is not None:
                bake_motion_to_armature(context, gen_obj, motion_data, span_start=clip_start)

        clip_end = clip_start + gen_frames - 1
        context.scene.render.fps = 30
        if clip_start == 1:
            context.scene.frame_start = 1
            context.scene.frame_end = clip_end
        else:
            context.scene.frame_start = min(int(context.scene.frame_start), clip_start)
            context.scene.frame_end = max(int(context.scene.frame_end), clip_end)
        s.clip_end = min(1200, max(clip_start + 1, clip_end))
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
        python_exe, worker_dir, model_payload, err = _resolve_runtime_config(s)
        if err:
            self.report({"ERROR"}, err)
            return {"CANCELLED"}
        out_bvh = _resolve_out_bvh_path(s)

        if self.increment_seed:
            s.seed = (int(s.seed) + 1) % 1000000

        self._apply_conflict_resolution(context, s)

        if s.use_regen_range:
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
    """Tab 1: Boundary poses, pose rig spawner, and weighted In-Between poses."""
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


def _draw_tab_mapping(layout, s):
    """Tab 4: Custom rig control mapping (retargeting scaffold for arbitrary rigs)."""
    box = layout.box()
    box.label(text="Target Rig Mapping", icon="CON_ARMATURE")
    box.prop(s, "use_rig_mapping")
    sub = box.column()
    sub.enabled = s.use_rig_mapping
    sub.prop(s, "target_rig")
    if not s.use_rig_mapping:
        box.label(text="Baking directly to canonical Generated_Motion rig.", icon="INFO")
    else:
        info = box.box()
        info.label(text="Custom rig retargeting (FK bones / IK controls)", icon="MOD_ARMATURE")
        info.label(text="is scaffolded here and ready for the mapping solver.")


def _draw_tab_settings(layout, s):
    """Tab 5: Solver/post-process parameters, model paths, and worker management."""
    box = layout.box()
    box.label(text="Solver & Post-Process", icon="PREFERENCES")
    box.prop(s, "steps")
    box.prop(s, "foot_ik")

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
    rsub = row1.row(align=True)
    rsub.enabled = has_gen
    rsub.prop(s, "use_regen_range")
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
    op_gen = grow.operator("inbetweener.generate", text=active_btn_label, icon="TIME" if _BUSY_UI_STATE["active"] else "PLAY")
    op_gen.increment_seed = False
    op_next = grow.operator("inbetweener.generate", text="", icon="FILE_REFRESH")
    op_next.increment_seed = True

    srow = box.row(align=True)
    srow.label(text=_BUSY_UI_STATE["stage"] if _BUSY_UI_STATE["active"] else s.last_status, icon="INFO")
    srow.prop(
        s,
        "show_viewport_guides",
        text="",
        icon="HIDE_OFF" if s.show_viewport_guides else "HIDE_ON",
    )
    srow.label(text=_WORKER.status, icon="RADIOBUT_ON" if _WORKER.is_alive() else "RADIOBUT_OFF")


class INBTW_PT_MainPanel(bpy.types.Panel):
    bl_label = "ML Motion Inbetweener"
    bl_idname = "INBTW_PT_MainPanel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Inbetweener"

    def draw(self, context):
        layout = self.layout
        s = context.scene.inbetweener_settings

        # Horizontal chronological tabs: Poses -> Guides -> Feel -> Mapping -> Settings.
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
    INBTW_OT_Generate,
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
    _remove_draw_handler()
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
