"""感知接口：分割器+深度源->实例距离。模型只能让车更保守，深度模型永远不会把已有距离变远。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from aisle_replay.backproject import range_from_mask
from aisle_replay.camera import Camera
from aisle_replay.detect import RawDetection
from aisle_replay.safety_gate import InstanceRange

FUSE_MODES = ("sensor", "min")


class Segmenter(Protocol):
    name: str

    def detect(self, rgb: np.ndarray, label: np.ndarray | None = None) -> list[RawDetection]:
        ...


class DepthModel(Protocol):
    name: str

    def predict_m(self, rgb: np.ndarray, camera: Camera) -> np.ndarray:
        """返回和 rgb 同尺寸的相机 z 深度（米，float32）。无效像素为 0 或 nan。"""
        ...


@dataclass(frozen=True)
class DepthCheck:
    """传感器深度和模型深度的一致性检查。阈值要在真实数据上标定。"""

    max_median_rel_err: float = 0.15
    min_overlap_frac: float = 0.25
    near_m: float = 4.0


@dataclass
class PerceptionResult:
    detections: list[RawDetection]
    instances: list[InstanceRange]
    depth_mm: np.ndarray
    faults: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _to_mm(depth_m: np.ndarray) -> np.ndarray:
    d = np.nan_to_num(np.asarray(depth_m, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    d = np.where(d > 0, d, 0.0)
    return np.clip(np.rint(d * 1000.0), 0, 65535).astype(np.uint16)


def fuse_depth_mm(sensor_mm: np.ndarray, model_mm: np.ndarray) -> np.ndarray:
    """逐像素取更近的有效值。传感器缺失的像素用模型补。结果不会比传感器远。"""
    s = sensor_mm.astype(np.int64)
    m = model_mm.astype(np.int64)
    both = (s > 0) & (m > 0)
    out = np.where(both, np.minimum(s, m), np.maximum(s, m))
    return out.astype(np.uint16)


def check_depth(sensor_mm: np.ndarray, model_mm: np.ndarray, cfg: DepthCheck) -> tuple[list[str], dict]:
    s = sensor_mm.astype(np.float64) / 1000.0
    m = model_mm.astype(np.float64) / 1000.0
    near = ((s > 0) & (s <= cfg.near_m)) | ((m > 0) & (m <= cfg.near_m))
    both = near & (s > 0) & (m > 0)
    stats = {
        "near_px": int(near.sum()),
        "overlap_frac": float(both.sum()) / max(int(near.sum()), 1),
    }
    faults = []
    if both.sum() == 0:
        stats["median_rel_err"] = None
        if near.sum() > 0:
            faults.append("DEPTH_NO_OVERLAP")
        return faults, stats
    rel = np.abs(m[both] - s[both]) / s[both]
    stats["median_rel_err"] = float(np.median(rel))
    if stats["median_rel_err"] > cfg.max_median_rel_err:
        faults.append("DEPTH_DISAGREE")
    if stats["overlap_frac"] < cfg.min_overlap_frac:
        faults.append("DEPTH_NO_OVERLAP")
    return faults, stats


class PerceptionStack:
    def __init__(
        self,
        segmenter: Segmenter,
        camera: Camera,
        depth_model: DepthModel | None = None,
        fuse: str = "sensor",
        check: DepthCheck | None = None,
    ):
        if fuse not in FUSE_MODES:
            raise ValueError(f"fuse 只能是 {FUSE_MODES}，收到 {fuse}")
        if fuse == "min" and depth_model is None:
            raise ValueError("fuse='min' 需要深度模型")
        self.segmenter = segmenter
        self.camera = camera
        self.depth_model = depth_model
        self.fuse = fuse
        self.check = check or DepthCheck()

    @property
    def name(self) -> str:
        depth = self.depth_model.name if self.depth_model else "sensor"
        return f"{self.segmenter.name}+{depth}/{self.fuse}"

    def perceive(
        self,
        rgb: np.ndarray,
        sensor_mm: np.ndarray,
        label: np.ndarray | None = None,
    ) -> PerceptionResult:
        detections = self.segmenter.detect(rgb, label)
        depth_mm = sensor_mm
        faults: list[str] = []
        stats: dict = {}
        if self.depth_model is not None:
            model_m = self.depth_model.predict_m(rgb, self.camera)
            if model_m.shape != sensor_mm.shape:
                raise ValueError(f"深度模型输出 {model_m.shape}，传感器 {sensor_mm.shape}")
            model_mm = _to_mm(model_m)
            faults, stats = check_depth(sensor_mm, model_mm, self.check)
            if self.fuse == "min":
                depth_mm = fuse_depth_mm(sensor_mm, model_mm)
        instances = []
        for det in detections:
            range_m, lateral_m = range_from_mask(depth_mm, det.mask, self.camera)
            instances.append(InstanceRange(det.class_name, det.score, range_m, lateral_m))
        return PerceptionResult(detections, instances, depth_mm, faults, stats)
