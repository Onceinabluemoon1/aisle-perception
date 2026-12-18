"""感知接口测试。不下载任何权重：SAM 3 和 DA3 用模仿其 API 的假模块。"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from aisle_replay.camera import default_camera
from aisle_replay.clips import all_behavior_clips
from aisle_replay.detect import FixtureDetector
from aisle_replay.faults import CASES, run_all
from aisle_replay.perception import PerceptionStack, fuse_depth_mm
from aisle_replay.replay import replay_clip
from aisle_replay.synth import LABEL_PERSON, LABEL_TOTE, person_box, render, tote_box

CAM = default_camera()


class OracleDepth:
    """假的深度模型：返回渲染真值，乘一个比例。测试里用 before_perceive 喂真值。"""

    name = "oracle"

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.truth_mm: np.ndarray | None = None

    def feed(self, rendered) -> None:
        self.truth_mm = rendered.depth_mm

    def predict_m(self, rgb, camera):
        assert self.truth_mm is not None
        return self.truth_mm.astype(np.float32) / 1000.0 * self.scale


def _stack(depth=None, fuse="sensor"):
    return PerceptionStack(FixtureDetector(), CAM, depth_model=depth, fuse=fuse)


def _by_case(rows):
    return {r["case"]: r for r in rows}


def test_sensor_only_matches_all_clips():
    for clip in all_behavior_clips():
        assert [e.reason for e in replay_clip(clip, FixtureDetector())] == clip.expected_reasons


def test_perfect_depth_model_changes_nothing_on_clips():
    from aisle_replay.safety_gate import SafetyGate

    for clip in all_behavior_clips():
        oracle = OracleDepth()
        stack = _stack(oracle, "min")
        reasons = []
        for frame in clip.frames:
            oracle.truth_mm = frame.depth_mm
            result = stack.perceive(frame.rgb, frame.depth_mm, frame.label)
            assert result.faults == []
            reasons.append(SafetyGate().evaluate(result.instances).reason)
        assert reasons == clip.expected_reasons


def test_fault_table_sensor_only_documents_known_holes():
    rows = _by_case(run_all(_stack()))
    #这些是现有安全门的已知洞，接口本身不修它们。
    assert not rows["深度传感器全黑"]["stopped"]
    assert not rows["人身上深度缺失"]["stopped"]
    assert not rows["传感器读远 50%：0.85 m 的箱子"]["stopped"]
    assert rows["对照：1.5 m 处的人"]["stopped"]
    assert not rows["对照：空通道"]["stopped"]


def test_fault_table_with_depth_model_closes_depth_holes():
    oracle = OracleDepth()
    rows = _by_case(run_all(_stack(oracle, "min"), before_perceive=oracle.feed))
    for name in ("深度传感器全黑", "人身上深度缺失", "传感器读远 50%：0.85 m 的箱子"):
        assert rows[name]["stopped"], rows[name]
    #对照项不误停
    assert not rows["对照：空通道"]["stopped"]
    assert not rows["对照：1.8 m 处的周转箱"]["stopped"]
    #分割器的错深度模型管不了，留给几何兜底层
    assert not rows["分割器漏掉人"]["stopped"]
    assert not rows["人被认成周转箱"]["stopped"]


def test_biased_depth_model_triggers_stop_sensor_not_go():
    oracle = OracleDepth(scale=1.4)  #模型读远 40%
    stack = _stack(oracle, "sensor")
    r = render([tote_box(1.8)], CAM)
    oracle.feed(r)
    result = stack.perceive(r.rgb, r.depth_mm, r.label)
    assert "DEPTH_DISAGREE" in result.faults


def test_model_reading_far_cannot_push_range_out():
    oracle = OracleDepth(scale=3.0)
    stack = _stack(oracle, "min")
    r = render([person_box(1.5)], CAM)
    oracle.feed(r)
    result = stack.perceive(r.rgb, r.depth_mm, r.label)
    person = [i for i in result.instances if i.class_name == "PERSON"][0]
    assert person.range_m == pytest.approx(1.5, abs=0.02)


def test_fuse_never_farther_than_sensor_property():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = rng.integers(0, 8000, size=(16, 16)).astype(np.uint16)
        s[rng.random((16, 16)) < 0.2] = 0
        m = rng.integers(0, 8000, size=(16, 16)).astype(np.uint16)
        m[rng.random((16, 16)) < 0.2] = 0
        f = fuse_depth_mm(s, m)
        valid = s > 0
        assert np.all(f[valid] <= s[valid])
        assert np.all(f[~valid] == m[~valid])


def test_fault_cases_have_names_unique():
    names = [c.name for c in CASES]
    assert len(names) == len(set(names))


#---- SAM 3 适配器，用假的 sam3 包 ----


def _install_fake_sam3(monkeypatch, masks_by_prompt):
    calls = []

    class FakeProcessor:
        def __init__(self, model):
            self.model = model

        def set_image(self, image):
            return {"size": image.size}

        def reset_all_prompts(self, state):
            calls.append("reset")

        def set_text_prompt(self, state, prompt):
            calls.append(prompt)
            masks, scores = masks_by_prompt.get(prompt, (np.zeros((0, 1, 4, 4)), np.zeros(0)))
            return {"masks": masks, "boxes": None, "scores": scores}

    pkg = types.ModuleType("sam3")
    model_pkg = types.ModuleType("sam3.model")
    proc_mod = types.ModuleType("sam3.model.sam3_image_processor")
    proc_mod.Sam3Processor = FakeProcessor
    builder = types.ModuleType("sam3.model_builder")
    builder.build_sam3_image_model = lambda: object()
    for name, mod in {
        "sam3": pkg,
        "sam3.model": model_pkg,
        "sam3.model.sam3_image_processor": proc_mod,
        "sam3.model_builder": builder,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_sam3_adapter_maps_prompts_resizes_and_thresholds(monkeypatch):
    r = render([person_box(1.5), tote_box(0.8, 0.5)], CAM)
    h, w = r.label.shape
    #假模型在半分辨率输出 [N,1,H,W] 概率
    person_half = (r.label[::2, ::2] == LABEL_PERSON).astype(np.float32)[None, None]
    tote_half = (r.label[::2, ::2] == LABEL_TOTE).astype(np.float32)[None, None]
    calls = _install_fake_sam3(
        monkeypatch,
        {
            "person": (person_half, np.array([0.9])),
            "plastic tote": (tote_half, np.array([0.8])),
            "storage bin": (tote_half, np.array([0.2])),  #低分，应丢掉
        },
    )
    from aisle_replay.models.sam3_seg import Sam3Segmenter

    seg = Sam3Segmenter(min_score=0.5)
    dets = seg.detect(r.rgb)
    assert sorted(d.class_name for d in dets) == ["PERSON", "TOTE"]
    assert all(d.mask.shape == (h, w) and d.mask.dtype == bool for d in dets)
    assert "reset" in calls
    #接进安全门：人在 1.5 m，应停
    result = PerceptionStack(seg, CAM).perceive(r.rgb, r.depth_mm)
    from aisle_replay.safety_gate import SafetyGate

    assert SafetyGate().evaluate(result.instances).reason == "STOP_PERSON"


#---- DA3 适配器，用假的 depth_anything_3 包 ----


def test_da3_canonical_conversion_recovers_metric_depth(monkeypatch):
    r = render([person_box(1.5)], CAM)
    truth_m = r.depth_mm.astype(np.float32) / 1000.0
    hp, wp = 168, 224  #模型处理分辨率，和原图不同
    from PIL import Image

    truth_small = np.asarray(Image.fromarray(truth_m, mode="F").resize((wp, hp), Image.BILINEAR))
    focal_proc = 0.5 * (CAM.fx * wp / CAM.width + CAM.fy * hp / CAM.height)
    net = truth_small * 300.0 / focal_proc

    class FakePred:
        depth = net[None]

    class FakeDA3:
        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def to(self, device):
            return self

        def inference(self, images):
            assert len(images) == 1
            return FakePred()

    api = types.ModuleType("depth_anything_3.api")
    api.DepthAnything3 = FakeDA3
    monkeypatch.setitem(sys.modules, "depth_anything_3", types.ModuleType("depth_anything_3"))
    monkeypatch.setitem(sys.modules, "depth_anything_3.api", api)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    from aisle_replay.models.da3_depth import Da3MetricDepth

    model = Da3MetricDepth()
    pred = model.predict_m(r.rgb, CAM)
    assert pred.shape == truth_m.shape
    person = r.label == LABEL_PERSON
    rel = np.abs(pred[person] - truth_m[person]) / truth_m[person]
    assert np.median(rel) < 0.02
    #端到端：接进组合，人身上传感器深度缺失时仍然停
    hole = np.where(person, 0, r.depth_mm).astype(np.uint16)
    stack = PerceptionStack(FixtureDetector(), CAM, depth_model=model, fuse="min")
    res = stack.perceive(r.rgb, hole, r.label)
    from aisle_replay.replay import gate_with_faults
    from aisle_replay.safety_gate import SafetyGate

    assert gate_with_faults(SafetyGate(), res.instances, res.faults).reason in ("STOP_PERSON", "STOP_SENSOR")
