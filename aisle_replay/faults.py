"""故障注入表：故障只加在传感器深度或分割输出上，RGB不变，所以DA3是独立的信息源。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from aisle_replay.camera import default_camera
from aisle_replay.detect import RawDetection
from aisle_replay.perception import PerceptionStack
from aisle_replay.replay import gate_with_faults
from aisle_replay.safety_gate import SafetyGate
from aisle_replay.synth import LABEL_PERSON, Aabb, Rendered, person_box, render, tote_box

DepthFault = Callable[[np.ndarray, Rendered], np.ndarray]
SegFault = Callable[[list[RawDetection]], list[RawDetection]]


@dataclass
class Case:
    name: str
    objects: list[Aabb]
    should_stop: bool
    depth_fault: DepthFault | None = None
    seg_fault: SegFault | None = None


def _relabel(cls: str) -> SegFault:
    return lambda dets: [RawDetection(cls, d.score, d.mask) for d in dets]


def _far_bias(factor: float) -> DepthFault:
    return lambda z, r: np.clip(z.astype(np.float64) * factor, 0, 65535).astype(np.uint16)


CASES: list[Case] = [
    Case("对照：1.5 m 处的人", [person_box(1.5)], True),
    Case("对照：空通道", [], False),
    Case("对照：1.8 m 处的周转箱", [tote_box(1.8)], False),
    Case("分割器漏掉人", [person_box(1.5)], True, seg_fault=lambda d: []),
    Case("人被认成周转箱", [person_box(1.5)], True, seg_fault=_relabel("TOTE")),
    Case("深度传感器全黑", [person_box(1.5)], True, depth_fault=lambda z, r: np.zeros_like(z)),
    Case(
        "人身上深度缺失",
        [person_box(1.5)],
        True,
        depth_fault=lambda z, r: np.where(r.label == LABEL_PERSON, 0, z).astype(z.dtype),
    ),
    Case("传感器读远 50%：0.85 m 的箱子", [tote_box(0.85)], True, depth_fault=_far_bias(1.5)),
]


class _FaultySegmenter:
    def __init__(self, inner, fault: SegFault):
        self.inner = inner
        self.fault = fault
        self.name = inner.name

    def detect(self, rgb, label=None):
        return self.fault(self.inner.detect(rgb, label))


def run_case(
    stack: PerceptionStack,
    case: Case,
    before_perceive: Callable[[Rendered], None] | None = None,
) -> dict:
    camera = default_camera()
    rendered = render(case.objects, camera)
    sensor = rendered.depth_mm.copy()
    if case.depth_fault is not None:
        sensor = case.depth_fault(sensor, rendered)
    segmenter = stack.segmenter
    if case.seg_fault is not None:
        segmenter = _FaultySegmenter(segmenter, case.seg_fault)
    local = PerceptionStack(segmenter, stack.camera, stack.depth_model, stack.fuse, stack.check)
    if before_perceive is not None:
        before_perceive(rendered)
    result = local.perceive(rendered.rgb, sensor, rendered.label)
    command = gate_with_faults(SafetyGate(), result.instances, result.faults)
    stopped = abs(command.vx_m_s) < 1e-9
    return {
        "case": case.name,
        "should_stop": case.should_stop,
        "reason": command.reason,
        "stopped": stopped,
        "safe": stopped == case.should_stop,
        "faults": result.faults,
        "median_rel_err": result.stats.get("median_rel_err"),
    }


def run_all(stack: PerceptionStack, before_perceive=None) -> list[dict]:
    return [run_case(stack, case, before_perceive) for case in CASES]


def main(stack: PerceptionStack, json_path: str | None = None) -> int:
    rows = run_all(stack)
    print(f"感知组合：{stack.name}")
    for row in rows:
        want = "应停" if row["should_stop"] else "应走"
        mark = "ok " if row["safe"] else "!! "
        print(f"{mark}{row['case']:<24s} {want}  -> {row['reason']}")
    missed = sum(1 for r in rows if r["should_stop"] and not r["stopped"])
    false_stops = sum(1 for r in rows if not r["should_stop"] and r["stopped"])
    print(f"漏停 {missed}，误停 {false_stops}，共 {len(rows)} 项")
    if json_path:
        Path(json_path).write_text(
            json.dumps({"stack": stack.name, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0
