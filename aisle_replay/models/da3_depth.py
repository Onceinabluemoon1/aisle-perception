"""DA3METRIC-LARGE单目深度（Apache 2.0）。换算：metric = focal*net/300，focal按模型处理分辨率算。"""

from __future__ import annotations

import numpy as np
from PIL import Image

from aisle_replay.camera import Camera

CANONICAL_FOCAL = 300.0


def canonical_to_metric(net: np.ndarray, camera: Camera) -> np.ndarray:
    """net 是模型分辨率下的输出，返回原图尺寸的米制 z 深度。"""
    net = np.asarray(net, dtype=np.float32)
    hp, wp = net.shape
    focal = 0.5 * (camera.fx * wp / camera.width + camera.fy * hp / camera.height)
    metric = focal * net / CANONICAL_FOCAL
    if (hp, wp) != (camera.height, camera.width):
        metric = np.asarray(
            Image.fromarray(metric, mode="F").resize((camera.width, camera.height), Image.BILINEAR),
            dtype=np.float32,
        )
    return metric


class Da3MetricDepth:
    name = "da3-metric"

    def __init__(
        self,
        model_id: str = "depth-anything/DA3METRIC-LARGE",
        device: str | None = None,
        canonical: bool = True,
    ):
        """canonical=False 用于已经输出米的模型（如 NESTED 系列）。"""
        import torch
        from depth_anything_3.api import DepthAnything3

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.model = DepthAnything3.from_pretrained(model_id).to(device=device)
        self.model_id = model_id
        self.canonical = canonical

    def predict_m(self, rgb: np.ndarray, camera: Camera) -> np.ndarray:
        prediction = self.model.inference([rgb])
        net = np.asarray(prediction.depth)[0]
        if self.canonical:
            return canonical_to_metric(net, camera)
        if net.shape != (camera.height, camera.width):
            net = np.asarray(
                Image.fromarray(net.astype(np.float32), mode="F").resize(
                    (camera.width, camera.height), Image.BILINEAR
                ),
                dtype=np.float32,
            )
        return net
