"""Persistent warm inference worker for low-latency DCC integration (Blender, Maya, etc.).

Reads line-delimited JSON commands from stdin and writes one JSON response per line to stdout,
keeping dataset metadata (~1 MB) and model weights hot in RAM/VRAM across requests.
Automatically hot-reloads dataset/checkpoint files whenever their modification time changes.
"""

import contextlib
import json
import sys
import time
import traceback
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.pipeline import InferenceCache, list_dataset_metadata, run_inference_request


def _handle_command(msg: dict, cache: InferenceCache) -> dict:
    cmd = str(msg.get("cmd", "")).lower()

    if cmd == "ping":
        dev = cache.resolve_device(msg.get("device"))
        return {
            "status": "ok",
            "device": dev.type,
            "cuda_available": bool(torch.cuda.is_available()),
        }

    if cmd == "list_styles":
        data_pt = Path(msg["data_pt"])
        meta = list_dataset_metadata(data_pt, cache=cache)
        return {"status": "ok", **meta}

    if cmd == "preload":
        t0 = time.perf_counter()
        dev = cache.resolve_device(msg.get("device"))
        joint_names = []
        if msg.get("data_pt"):
            meta = cache.get_dataset(Path(msg["data_pt"]))
            joint_names = list(meta.get("joint_names", []))
        arch = ""
        if msg.get("ckpt_pt"):
            _, ckpt_meta = cache.get_model(Path(msg["ckpt_pt"]), dev)
            arch = str(ckpt_meta.get("arch", ""))
        return {
            "status": "ok",
            "device": dev.type,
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
    # Announce readiness so the DCC client knows Python + PyTorch finished importing.
    proto_out.write(json.dumps({"status": "ready", "cuda_available": bool(torch.cuda.is_available())}) + "\n")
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
