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
import uuid
from pathlib import Path
from typing import Dict

import numpy as np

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


def _quat_wxyz_to_rotmat_np(quats_wxyz: np.ndarray) -> np.ndarray:
    """Converts ``(..., 4)`` WXYZ unit quaternions to ``(..., 3, 3)`` rotation matrices."""
    q = np.asarray(quats_wxyz, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    out[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[..., 0, 1] = 2.0 * (x * y - w * z)
    out[..., 0, 2] = 2.0 * (x * z + w * y)
    out[..., 1, 0] = 2.0 * (x * y + w * z)
    out[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[..., 1, 2] = 2.0 * (y * z - w * x)
    out[..., 2, 0] = 2.0 * (x * z - w * y)
    out[..., 2, 1] = 2.0 * (y * z + w * x)
    out[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def _handle_command(msg: dict, cache: InferenceCache, calib_store: Dict[str, dict]) -> dict:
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

    if cmd == "find_templates":
        from inference import retarget as rt

        tdirs = [Path(p) for p in msg.get("template_dirs", []) if p]
        if not tdirs:
            default_dir = ROOT_DIR / "mapping_templates"
            if default_dir.is_dir():
                tdirs = [default_dir]
        matches = rt.find_matching_templates(
            bone_names=msg.get("bone_names", []),
            template_dirs=tdirs,
            ik_props=msg.get("ik_props"),
            min_overlap=float(msg.get("min_overlap", 0.85)),
        )
        return {"status": "ok", "matches": matches}

    if cmd == "auto_map_rig":
        from inference import retarget as rt

        desc = msg.get("rig_descriptor") or {}
        profile = rt.auto_map_rig(
            bone_names=msg.get("bone_names") or desc.get("bone_names", []),
            deform_bones=msg.get("deform_bones") or desc.get("deform_bones"),
            ik_props=msg.get("ik_props") or desc.get("ik_props"),
            rig_descriptor=desc if desc else None,
        )
        return {"status": "ok", "profile": profile}

    if cmd == "calibrate_rig":
        from inference import retarget as rt

        profile = msg["profile"]
        rest_pos_m = {k: np.asarray(v, dtype=np.float32) for k, v in msg["rest_world_pos_m"].items()}
        rest_rot = {k: np.asarray(v, dtype=np.float32) for k, v in msg["rest_world_rot"].items()}
        canon_names = msg.get("canon_joint_names") or rt.CANONICAL_JOINTS
        canon_parents = msg.get("canon_parents") or rt.CANONICAL_PARENTS
        canon_offsets = (
            np.asarray(msg["canon_offsets_m"], dtype=np.float32)
            if msg.get("canon_offsets_m") is not None
            else None
        )
        calib = rt.calibrate_rig(
            profile=profile,
            rest_world_pos_m=rest_pos_m,
            rest_world_rot=rest_rot,
            canon_joint_names=canon_names,
            canon_parents=canon_parents,
            canon_offsets_m=canon_offsets,
            auto_tpose=bool(msg.get("auto_tpose", True)),
        )
        calib_id = str(msg.get("calib_id") or uuid.uuid4().hex[:12])
        calib_store[calib_id] = calib
        return {
            "status": "ok",
            "calib_id": calib_id,
            "template": str(calib.get("template", profile.get("template", "Custom"))),
            "leg_scale": float(calib["leg_scale"]),
            "arm_scale": float(calib.get("arm_scale", calib["leg_scale"])),
            "arm_drop_deg": float(calib.get("arm_drop_deg", 0.0)),
            "facing_yaw_deg": float(calib.get("facing_yaw_deg", 0.0)),
            "floor_ref_y_m": float(calib["floor_ref_y_m"]),
            "floor_ref_kind": str(calib.get("floor_ref_kind", "")),
            "mapped_count": len(calib.get("read_map", {})),
        }

    if cmd == "target_pose_to_canonical":
        from inference import retarget as rt

        calib_id = str(msg.get("calib_id", ""))
        if calib_id not in calib_store:
            return {"status": "error", "error": f"Unknown calib_id '{calib_id}'. Call calibrate_rig first."}
        calib = calib_store[calib_id]
        posed_pos = {k: np.asarray(v, dtype=np.float32) for k, v in msg["posed_world_pos_m"].items()}
        posed_rot = {k: np.asarray(v, dtype=np.float32) for k, v in msg["posed_world_rot"].items()}
        canon_offsets = (
            np.asarray(msg["canon_offsets_m"], dtype=np.float32)
            if msg.get("canon_offsets_m") is not None
            else None
        )
        pose = rt.target_pose_to_canonical(posed_pos, posed_rot, calib, canon_offsets_m=canon_offsets)
        resp = {"status": "ok", "pose": pose}
        if msg.get("path_curve") is not None:
            resp["scaled_path_curve"] = rt.scale_path_curve_to_canonical(msg["path_curve"], calib)
        if msg.get("handles") is not None:
            resp["scaled_handles"] = rt.scale_handles_to_canonical(msg["handles"], calib)
        return resp

    if cmd == "retarget_motion_to_target":
        from inference import retarget as rt

        calib_id = str(msg.get("calib_id", ""))
        if calib_id not in calib_store:
            return {"status": "error", "error": f"Unknown calib_id '{calib_id}'. Call calibrate_rig first."}
        calib = calib_store[calib_id]
        canon_root = np.asarray(msg["canon_root_m"], dtype=np.float32)
        if msg.get("canon_local_rots") is not None:
            canon_rots = np.asarray(msg["canon_local_rots"], dtype=np.float32)
        elif msg.get("canon_local_quats_wxyz") is not None:
            canon_rots = _quat_wxyz_to_rotmat_np(np.asarray(msg["canon_local_quats_wxyz"], dtype=np.float32))
        else:
            return {"status": "error", "error": "Provide 'canon_local_rots' or 'canon_local_quats_wxyz'."}

        pred_contacts = (
            np.asarray(msg["pred_contacts"], dtype=np.float32)
            if msg.get("pred_contacts") is not None
            else None
        )
        anchor_xz = msg.get("anchor_start_xz_m")
        ret = rt.retarget_motion_to_target(
            canon_root_m=canon_root,
            canon_local_rots=canon_rots,
            calib=calib,
            pred_contacts=pred_contacts,
            fps=float(msg.get("fps", 30.0)),
            apply_target_foot_ik=bool(msg.get("apply_target_foot_ik", True)),
            foot_ik_weights=msg.get("foot_ik_weights"),
            scale_root_xz=bool(msg.get("scale_root_xz", True)),
            anchor_start_xz_m=(float(anchor_xz[0]), float(anchor_xz[1])) if anchor_xz is not None else None,
            locked_frames=tuple(int(x) for x in msg.get("locked_frames", ())),
            target_handles=msg.get("target_handles"),
        )

        hips_out = None
        if ret["hips_ctrl"] is not None:
            hips_out = {
                "bone": ret["hips_ctrl"]["bone"],
                "pos_m": np.round(ret["hips_ctrl"]["pos_m"], 5).tolist(),
                "rot": np.round(ret["hips_ctrl"]["rot"], 5).tolist(),
            }
        fk_out = []
        for item in ret["fk_rotations"]:
            entry = {
                "canonical": item["canonical"],
                "bone": item["bone"],
                "rot": np.round(item["rot"], 5).tolist(),
            }
            if "pos_m" in item:
                entry["pos_m"] = np.round(item["pos_m"], 5).tolist()
            fk_out.append(entry)
        ik_t_out = {
            limb: {
                "bone": item["bone"],
                "pos_m": np.round(item["pos_m"], 5).tolist(),
                "rot": np.round(item["rot"], 5).tolist(),
            }
            for limb, item in ret["ik_targets"].items()
        }
        ik_p_out = {
            limb: {
                "bone": item["bone"],
                "pos_m": np.round(item["pos_m"], 5).tolist(),
            }
            for limb, item in ret["ik_poles"].items()
        }
        return {
            "status": "ok",
            "retarget_data": {
                "split_deform_control": bool(ret.get("split_deform_control", False)),
                "hips_ctrl": hips_out,
                "fk_rotations": fk_out,
                "ik_targets": ik_t_out,
                "ik_poles": ik_p_out,
                "rig_prop_overrides": ret["rig_prop_overrides"],
                "target_root_m": np.round(ret["target_root_m"], 5).tolist(),
                "leg_scale": float(ret["leg_scale"]),
            },
        }

    if cmd == "shutdown":
        return {"status": "ok", "shutdown": True}

    return {"status": "error", "error": f"Unknown worker command: '{cmd}'"}


class _SafeLogStream:
    """Wraps stderr so missing/invalid OS handles (e.g. Windows GUI apps like Maya) never crash the worker."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, data: str) -> int:
        if self._stream is None:
            return len(data)
        try:
            return self._stream.write(data)
        except Exception:
            self._stream = None
            return len(data)

    def flush(self) -> None:
        if self._stream is None:
            return
        try:
            self._stream.flush()
        except Exception:
            self._stream = None


def main() -> None:
    cache = InferenceCache(device_pref="auto")
    calib_store: Dict[str, dict] = {}
    proto_out = sys.stdout
    log_stream = _SafeLogStream(sys.stderr)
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
            with contextlib.redirect_stdout(log_stream):
                resp = _handle_command(msg, cache, calib_store)
        except Exception as exc:
            traceback.print_exc(file=log_stream)
            resp = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        proto_out.write(json.dumps(resp) + "\n")
        proto_out.flush()
        if resp.get("shutdown"):
            break


if __name__ == "__main__":
    main()
