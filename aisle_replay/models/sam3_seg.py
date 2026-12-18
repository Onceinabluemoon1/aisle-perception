"""SAM 3文字提示分割。848M、要CUDA和HF检查点权限，用于离线标注和找漏检，不当实时回路里唯一的分割器。"""

from __future__ import annotations

import numpy as np
from PIL import Image

from aisle_replay.detect import RawDetection

#每个类可以给几个提示词，取并集。改提示词等于改模型，要重新测。
DEFAULT_PROMPTS: dict[str, tuple[str, ...]] = {
    "PERSON": ("person",),
    "TOTE": ("plastic tote", "storage bin"),
    "PALLET": ("pallet",),
}


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def masks_to_bool(masks, height: int, width: int) -> list[np.ndarray]:
    """接受 [N,H,W] 或 [N,1,H,W]，概率或布尔。尺寸不同时最近邻缩放。"""
    arr = _to_numpy(masks)
    if arr.size == 0:
        return []
    if arr.ndim == 4:
        arr = arr[:, 0]
    if arr.ndim == 2:
        arr = arr[None]
    out = []
    for m in arr:
        m = m > 0.5 if m.dtype != bool else m
        if m.shape != (height, width):
            img = Image.fromarray(m.astype(np.uint8) * 255)
            m = np.asarray(img.resize((width, height), Image.NEAREST)) > 127
        out.append(m)
    return out


class Sam3Segmenter:
    name = "sam3"

    def __init__(
        self,
        prompts: dict[str, tuple[str, ...]] | None = None,
        min_score: float = 0.5,
        min_pixels: int = 8,
        device: str | None = None,
    ):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        model = build_sam3_image_model()
        if device is not None and hasattr(model, "to"):
            model = model.to(device)
        self.processor = Sam3Processor(model)
        self.prompts = prompts or DEFAULT_PROMPTS
        self.min_score = min_score
        self.min_pixels = min_pixels

    def detect(self, rgb: np.ndarray, label: np.ndarray | None = None) -> list[RawDetection]:
        del label
        height, width = rgb.shape[:2]
        state = self.processor.set_image(Image.fromarray(rgb))
        found: list[RawDetection] = []
        for class_name, phrases in self.prompts.items():
            for phrase in phrases:
                if hasattr(self.processor, "reset_all_prompts"):
                    self.processor.reset_all_prompts(state)
                out = self.processor.set_text_prompt(state=state, prompt=phrase)
                masks = masks_to_bool(out["masks"], height, width)
                scores = _to_numpy(out["scores"]).reshape(-1)
                for mask, score in zip(masks, scores):
                    if float(score) < self.min_score or int(mask.sum()) < self.min_pixels:
                        continue
                    found.append(RawDetection(class_name, float(score), mask))
        return found
