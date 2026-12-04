"""Unified persistent warm inference worker for DCC integration (Blender, Maya, etc.).

Supports both:
  - Standalone ONNX bundles (``model_dir`` containing ``model.onnx`` + ``model_meta.json``)
    with zero ``torch`` or ``scipy`` imports.
  - Developer PyTorch checkpoints (``ckpt_pt`` + ``data_pt``) via lazy ``torch`` loading.

Reads line-delimited JSON commands from stdin and writes one JSON response per line to stdout,
keeping metadata and model weights hot in RAM/VRAM across requests and auto-reloading on mtime change.
"""

import contextlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.pipeline import (
    InferenceCache,
    list_dataset_metadata,
    resolve_model_sources,
    run_inference_request,
)


def _probe_available_backends() -> dict:
    """Checks installed inference backends without eagerly importing PyTorch (~2s cold import)."""
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    providers = []
    dml_available = False
    if has_ort:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        dml_available = "DmlExecutionProvider" in providers
    return {
        "onnx_available": has_ort,
        "torch_available": has_torch,
        "dml_available": dml_available,
        "cuda_available": False,  # Reported accurately once PyTorch is loaded via preload/ping.
        "providers": providers,
    }


def _handle_command(msg: dict, cache: InferenceCache) -> dict:
    cmd = str(msg.get("cmd", "")).lower()

    if cmd == "ping":
        backend_hint = str(msg.get("backend", "onnx")).lower()
        dev = cache.resolve_device_label(msg.get("device"), backend_hint=backend_hint)
        info = _probe_available_backends()
        if backend_hint == "torch" and info["torch_available"]:
            import torch

            info["cuda_available"] = bool(torch.cuda.is_available())
        return {"status": "ok", "device": dev, **info}

    if cmd == "list_styles":
        _, meta_path = resolve_model_sources(msg)
        if meta_path is None:
            return {"status": "error", "error": "Provide 'model_dir', 'meta_json', or 'data_pt' for list_styles."}
        meta = list_dataset_metadata(meta_path, cache=cache)
        return {"status": "ok", **meta}

    if cmd == "preload":
        t0 = time.perf_counter()
        model_path, meta_path = resolve_model_sources(msg)
        meta = None
        joint_names = []
        arch = ""
        if meta_path is not None and meta_path.exists():
            meta = cache.get_metadata(meta_path)
            joint_names = list(meta.get("joint_names", []))
            arch = str(meta.get("arch", ""))

        backend_name = ""
        provider = ""
        device = "cpu"
        if model_path is not None and model_path.exists():
            backend, ckpt_meta = cache.get_backend(model_path, meta=meta, device_override=msg.get("device"))
            backend_name = backend.backend_name
            provider = backend.provider
            device = backend.device_label
            arch = str(ckpt_meta.get("arch", arch))
        return {
            "status": "ok",
            "backend": backend_name,
            "device": device,
            "provider": provider,
            "arch": arch,
            "joint_names": joint_names,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    if cmd == "infer":
        req = msg["request"]
        return run_inference_request(req, cache=cache)

    if cmd == "shutdown":
        return {"status": "ok", "shutdown": True}

    return {"status": "error", "error": f"Unknown worker command: '{cmd}'"}


def main() -> None:
    cache = InferenceCache(device_pref="auto")
    proto_out = sys.stdout
    info = _probe_available_backends()
    proto_out.write(json.dumps({"status": "ready", **info}) + "\n")
    proto_out.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            # Route all diagnostic print() calls to stderr so stdout stays pure JSON protocol.
            with contextlib.redirect_stdout(sys.stderr):
                resp = _handle_command(msg, cache)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            resp = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        proto_out.write(json.dumps(resp) + "\n")
        proto_out.flush()
        if resp.get("shutdown"):
            break


if __name__ == "__main__":
    main()
