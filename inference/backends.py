"""Pluggable model execution backends for unified inference (ONNX Runtime or lazy-loaded PyTorch).

- ``OnnxBackend``  : Default standalone backend using ``onnxruntime`` (DirectML GPU on Windows
                     or CPU fallback). Never imports ``torch`` or ``scipy``.
- ``TorchBackend`` : Developer backend for running raw ``.pt`` checkpoints directly during
                     training/experimentation. Lazy-imports ``torch`` and ``core.model`` only
                     when instantiated.
"""

from pathlib import Path
from typing import Optional
import numpy as np


def load_inbetweener_from_checkpoint(checkpoint: dict, device):
    """Instantiates and loads a Flat Temporal Fourier KeyframeInbetweener PyTorch checkpoint."""
    from core.model import KeyframeInbetweener

    arch = checkpoint.get("arch", "")
    if arch != "flat_temporal_v3_fourier":
        raise RuntimeError(
            f"Incompatible checkpoint arch='{arch}'. Expected 'flat_temporal_v3_fourier'."
        )
    model = KeyframeInbetweener(
        feat_dim=int(checkpoint["feat_dim"]),
        style_dim=int(checkpoint["style_dim"]),
        d_model=int(checkpoint.get("d_model", 384)),
        n_layers=int(checkpoint.get("n_layers", 6)),
        n_heads=int(checkpoint.get("n_heads", 6)),
        mlp_ratio=float(checkpoint.get("mlp_ratio", 4.0)),
        max_time_dist=int(checkpoint.get("max_time_dist", 16)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


class OnnxBackend:
    """Standalone ONNX Runtime backend (DirectML GPU on Windows or CPU fallback)."""

    backend_name = "onnx"

    def __init__(self, onnx_path: Path, style_dim: int, device_pref: str = "auto"):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.style_dim = int(style_dim)

        available = ort.get_available_providers()
        pref = (device_pref or "auto").lower()
        use_dml = pref != "cpu" and "DmlExecutionProvider" in available

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if use_dml:
            # DirectML best practice for dynamic sequence lengths (frames N):
            # disable memory pattern and use sequential execution to avoid GPU allocator churn.
            sess_opts.enable_mem_pattern = False
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=sess_opts, providers=providers)
        active = self.session.get_providers()
        self.provider = active[0] if active else "CPUExecutionProvider"
        self.device_label = "dml" if self.provider == "DmlExecutionProvider" else "cpu"

    def predict(
        self,
        noisy_clip: np.ndarray,
        target_poses: np.ndarray,
        weight_mask: np.ndarray,
        denoise_progress: np.ndarray,
        style_vec: np.ndarray,
        style_mask: np.ndarray,
    ) -> np.ndarray:
        batch_size, num_frames, _ = noisy_clip.shape
        if style_vec.ndim == 2:
            style_vec = np.broadcast_to(style_vec[:, None, :], (batch_size, num_frames, self.style_dim))
        if style_mask.ndim == 2:
            style_mask = np.broadcast_to(style_mask[:, None, :], (batch_size, num_frames, self.style_dim))

        outputs = self.session.run(
            ["pred_clip"],
            {
                "noisy_clip": np.ascontiguousarray(noisy_clip, dtype=np.float32),
                "target_poses": np.ascontiguousarray(target_poses, dtype=np.float32),
                "weight_mask": np.ascontiguousarray(weight_mask, dtype=np.float32),
                "denoise_progress": np.ascontiguousarray(denoise_progress, dtype=np.float32),
                "style_vec": np.ascontiguousarray(style_vec, dtype=np.float32),
                "style_mask": np.ascontiguousarray(style_mask, dtype=np.float32),
            },
        )
        return outputs[0].astype(np.float32, copy=False)


class TorchBackend:
    """Lazy-loaded PyTorch backend for running raw ``.pt`` checkpoints directly."""

    backend_name = "torch"

    def __init__(self, model, device, ckpt_meta: Optional[dict] = None):
        self.model = model
        self.device = device
        self.ckpt_meta = ckpt_meta or {}
        self.style_dim = int(model.style_dim)
        self.device_label = str(device.type)
        self.provider = f"PyTorch({device.type})"

    @classmethod
    def from_checkpoint_path(cls, ckpt_pt: Path, device_pref: str = "auto") -> "TorchBackend":
        import torch

        pref = (device_pref or "auto").lower()
        device = torch.device("cpu") if pref == "cpu" else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw_ckpt = torch.load(ckpt_pt, map_location=device, weights_only=False)
        model = load_inbetweener_from_checkpoint(raw_ckpt, device)
        ckpt_meta = {k: v for k, v in raw_ckpt.items() if k != "model"}
        del raw_ckpt
        return cls(model=model, device=device, ckpt_meta=ckpt_meta)

    def predict(
        self,
        noisy_clip: np.ndarray,
        target_poses: np.ndarray,
        weight_mask: np.ndarray,
        denoise_progress: np.ndarray,
        style_vec: np.ndarray,
        style_mask: np.ndarray,
    ) -> np.ndarray:
        import torch

        with torch.no_grad():
            out = self.model(
                noisy_clip=torch.from_numpy(np.ascontiguousarray(noisy_clip, dtype=np.float32)).to(self.device),
                target_poses=torch.from_numpy(np.ascontiguousarray(target_poses, dtype=np.float32)).to(self.device),
                weight_mask=torch.from_numpy(np.ascontiguousarray(weight_mask, dtype=np.float32)).to(self.device),
                denoise_progress=torch.from_numpy(np.ascontiguousarray(denoise_progress, dtype=np.float32)).to(self.device),
                style_vec=torch.from_numpy(np.ascontiguousarray(style_vec, dtype=np.float32)).to(self.device),
                style_mask=torch.from_numpy(np.ascontiguousarray(style_mask, dtype=np.float32)).to(self.device),
            )
        return out.detach().cpu().numpy().astype(np.float32, copy=False)
