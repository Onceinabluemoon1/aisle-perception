"""用真实 depth-anything-3 代码和随机权重跑通整条路径，不下载权重；没装这个包就跳过。"""

import numpy as np
import pytest

da3 = pytest.importorskip("depth_anything_3.api")

from aisle_replay.camera import default_camera
from aisle_replay.detect import FixtureDetector
from aisle_replay.models.da3_depth import Da3MetricDepth
from aisle_replay.perception import PerceptionStack
from aisle_replay.replay import gate_with_faults
from aisle_replay.safety_gate import SafetyGate
from aisle_replay.synth import person_box, render


def test_random_weights_run_end_to_end(monkeypatch):
    import torch

    torch.manual_seed(0)
    monkeypatch.setattr(da3.DepthAnything3, "from_pretrained", classmethod(lambda cls, mid: cls("da3metric-large")))
    cam = default_camera()
    model = Da3MetricDepth(device="cpu")
    r = render([person_box(1.5)], cam)
    depth = model.predict_m(r.rgb, cam)
    assert depth.shape == r.depth_mm.shape and depth.dtype == np.float32
    res = PerceptionStack(FixtureDetector(), cam, depth_model=model, fuse="min").perceive(r.rgb, r.depth_mm, r.label)
    #随机权重的深度和传感器对不上，必须停，不能放行
    assert gate_with_faults(SafetyGate(), res.instances, res.faults).vx_m_s == 0.0
