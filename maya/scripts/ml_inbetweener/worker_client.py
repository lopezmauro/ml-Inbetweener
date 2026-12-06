"""Persistent warm JSON inference worker client for Maya (auto-detects bundled ONNX runtime).

Mirrors the worker handshake of ``blender/blender_inbetweener_ui.py`` and talks directly to
``inference/worker.py`` over line-delimited JSON on stdin/stdout.
"""

import atexit
from collections import deque
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

# Module root is <module_root>/scripts/ml_inbetweener/worker_client.py -> parents[2].
MODULE_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_PYTHON = MODULE_ROOT / "runtime" / "python.exe"
BUNDLED_MODEL_DIR = MODULE_ROOT / "model"
BUNDLED_WORKER = MODULE_ROOT / "inference" / "worker.py"

IS_BUNDLED_RELEASE = (
    BUNDLED_PYTHON.exists()
    and (BUNDLED_MODEL_DIR / "model.onnx").exists()
    and (BUNDLED_MODEL_DIR / "model_meta.json").exists()
    and BUNDLED_WORKER.exists()
)

# When running directly from the source repo (<repo>/maya/scripts/ml_inbetweener/...), auto-detect repo root.
REPO_ROOT = MODULE_ROOT.parent if (MODULE_ROOT.parent / "inference" / "worker.py").exists() else MODULE_ROOT


def default_ui_paths() -> Tuple[str, str, str, str]:
    """Returns ``(python_exe, project_dir, model_path, meta_path)`` auto-detected for this install.

    Model and metadata paths are returned relative to ``project_dir`` when inside it so the
    Settings fields stay concise, readable, and portable across folder moves.
    """
    if IS_BUNDLED_RELEASE:
        return (
            str(BUNDLED_PYTHON),
            str(MODULE_ROOT),
            "model/model.onnx",
            "model/model_meta.json",
        )

    proj = REPO_ROOT
    py_exe = "python"
    for cand_py in (
        proj / "build" / "packaging_cache" / "win64_py310_runtime" / "python.exe",
        *sorted((proj / "dist" / "releases").glob("*/ml_inbetweener_maya/runtime/python.exe"), reverse=True),
    ):
        if cand_py.is_file():
            py_exe = str(cand_py)
            break

    def _rel_or_abs(p: Path) -> str:
        try:
            return p.resolve().relative_to(proj.resolve()).as_posix()
        except Exception:
            return str(p)

    onnx_dirs = [
        proj / "dist" / "model",
        proj / "build" / "packaging_cache" / "exported_model_fp16",
        proj / "build" / "packaging_cache" / "exported_model_fp32",
        *sorted((proj / "dist" / "releases").glob("*/ml_inbetweener_maya/model"), reverse=True),
    ]
    for mdir in onnx_dirs:
        onnx_f = mdir / "model.onnx"
        meta_f = mdir / "model_meta.json"
        if onnx_f.is_file() and meta_f.is_file():
            return (py_exe, str(proj), _rel_or_abs(onnx_f), _rel_or_abs(meta_f))

    ckpt_f = proj / "checkpoints" / "full_100style_lafan_v2" / "best.pt"
    data_f = proj / "data" / "full_100style_lafan_v2.pt"
    return (
        py_exe,
        str(proj),
        _rel_or_abs(ckpt_f) if ckpt_f.is_file() else "dist/model",
        _rel_or_abs(data_f),
    )


class WarmWorkerClient:
    """Manages one persistent background inference worker across Maya generation requests."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.config: Optional[Tuple[str, str]] = None
        self.loaded_model_key: Optional[Tuple[str, str]] = None
        self.status: str = "Idle"
        self._lock = threading.RLock()
        self._stderr_lines: Deque[str] = deque(maxlen=40)
        self._stderr_thread: Optional[threading.Thread] = None

    def _start_stderr_drain(self, stream) -> None:
        self._stderr_lines.clear()
        if stream is None:
            self._stderr_thread = None
            return

        def _drain() -> None:
            try:
                for line in stream:
                    text = line.rstrip()
                    if text:
                        self._stderr_lines.append(text)
            except Exception:
                pass

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        self._stderr_thread = t

    def _recent_stderr(self, max_lines: int = 12) -> str:
        t = self._stderr_thread
        if t is not None and t.is_alive():
            t.join(timeout=0.25)
        if not self._stderr_lines:
            return ""
        return "\n".join(list(self._stderr_lines)[-max_lines:])

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def needs_start(self, python_exe: str, worker_dir: str) -> bool:
        return not (self.is_alive() and self.config == (str(python_exe), str(worker_dir)))

    @staticmethod
    def _model_cache_key(model_payload: dict, device: str) -> Tuple[str, str]:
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
                for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                    try:
                        if pipe is not None:
                            pipe.close()
                    except Exception:
                        pass
            self.proc = None
            self.config = None
            self.loaded_model_key = None
            self._stderr_thread = None
            self.status = "Idle"

    def ensure_started(self, python_exe: str, worker_dir: str) -> None:
        with self._lock:
            cfg = (str(python_exe), str(worker_dir))
            if self.is_alive() and self.config == cfg:
                return
            self.stop()

            worker_script = Path(worker_dir) / "inference" / "worker.py"
            if not worker_script.exists():
                raise FileNotFoundError(f"Missing worker script: {worker_script}")

            worker_env = os.environ.copy()
            # Always strip Maya's embedded Python vars so an external worker Python never loads Maya's stdlib/site-packages.
            worker_env.pop("PYTHONPATH", None)
            worker_env.pop("PYTHONHOME", None)
            worker_env.pop("PYTHONSTARTUP", None)
            is_bundled_py = BUNDLED_PYTHON.exists() and Path(python_exe).resolve() == BUNDLED_PYTHON.resolve()
            if is_bundled_py:
                worker_env["PYTHONNOUSERSITE"] = "1"

            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.proc = subprocess.Popen(
                [str(python_exe), "-u", str(worker_script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=str(worker_dir),
                env=worker_env,
                creationflags=creation_flags,
            )
            self.config = cfg
            self._start_stderr_drain(self.proc.stderr)

            ready_line = self.proc.stdout.readline() if self.proc.stdout else ""
            if not ready_line:
                rc = self.proc.poll()
                tail = self._recent_stderr()
                self.stop()
                detail = f"\n\nWorker stderr:\n{tail}" if tail else " Check Output Window / Python path."
                raise RuntimeError(f"Warm worker failed to start (exit={rc}).{detail}")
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

    def preload(self, python_exe: str, worker_dir: str, model_payload: dict, device: str = "auto") -> dict:
        with self._lock:
            dev = str(device or "auto").lower()
            resp = self.request(python_exe, worker_dir, {"cmd": "preload", **model_payload, "device": dev})
            self.loaded_model_key = self._model_cache_key(model_payload, dev)
            return resp

    def request(self, python_exe: str, worker_dir: str, payload: dict) -> dict:
        with self._lock:
            self.ensure_started(python_exe, worker_dir)
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(json.dumps(payload) + "\n")
                self.proc.stdin.flush()
                resp_line = self.proc.stdout.readline()
            except Exception:
                self.stop()
                raise
            if not resp_line:
                rc = self.proc.poll()
                tail = self._recent_stderr()
                self.stop()
                detail = f"\n\nWorker stderr:\n{tail}" if tail else ""
                raise RuntimeError(f"Warm worker disconnected (exit={rc}).{detail}")
            resp = json.loads(resp_line)
            if resp.get("status") == "error":
                raise RuntimeError(resp.get("error", "Unknown worker error"))
            if resp.get("device"):
                self.status = f"Warm ({str(resp['device']).upper()})"
            return resp


def resolve_runtime_config(
    use_custom_paths: bool = False,
    custom_python: str = "",
    custom_project_dir: str = "",
    custom_model_path: str = "",
    custom_meta_path: str = "",
) -> Tuple[str, str, Dict[str, str], Optional[str]]:
    """Returns ``(python_exe, worker_dir, model_payload, error_msg)`` for bundled or developer mode."""
    if IS_BUNDLED_RELEASE and not use_custom_paths:
        return (
            str(BUNDLED_PYTHON),
            str(MODULE_ROOT),
            {"model_dir": str(BUNDLED_MODEL_DIR)},
            None,
        )

    proj = Path(custom_project_dir) if custom_project_dir else REPO_ROOT
    py_exe = custom_python.strip() or (str(BUNDLED_PYTHON) if BUNDLED_PYTHON.exists() else "python")
    model_p = Path(custom_model_path) if custom_model_path else (proj / "dist" / "model")
    if not model_p.is_absolute():
        model_p = proj / model_p

    if model_p.is_dir() and (model_p / "model.onnx").exists() and (model_p / "model_meta.json").exists():
        return (py_exe, str(proj), {"model_dir": str(model_p)}, None)

    if model_p.suffix.lower() == ".onnx" and model_p.exists():
        meta_p = Path(custom_meta_path) if custom_meta_path else (model_p.parent / "model_meta.json")
        if not meta_p.is_absolute():
            meta_p = proj / meta_p
        if not meta_p.exists():
            return (py_exe, str(proj), {}, f"Missing model_meta.json: {meta_p}")
        return (py_exe, str(proj), {"model_onnx": str(model_p), "meta_json": str(meta_p)}, None)

    meta_p = Path(custom_meta_path) if custom_meta_path else (proj / "data" / "full_100style_lafan_v2.pt")
    if not meta_p.is_absolute():
        meta_p = proj / meta_p
    if not model_p.exists() or not meta_p.exists():
        return (py_exe, str(proj), {}, f"Missing model or dataset/metadata:\n{model_p}\n{meta_p}")
    return (py_exe, str(proj), {"ckpt_pt": str(model_p), "data_pt": str(meta_p)}, None)


def load_local_skeleton_meta(model_payload: Dict[str, str]) -> Optional[dict]:
    """Reads compact ``model_meta.json`` directly if present (fast, no worker roundtrip needed)."""
    meta_file: Optional[Path] = None
    if model_payload.get("meta_json"):
        meta_file = Path(model_payload["meta_json"])
    elif model_payload.get("model_dir"):
        meta_file = Path(model_payload["model_dir"]) / "model_meta.json"
    if meta_file is not None and meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))
    return None


WORKER = WarmWorkerClient()
atexit.register(WORKER.stop)
