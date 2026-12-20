"""告警判定：缺陷零件（BoltDefect/ScrewDefect/WasherDefect）直接告警；
缺件通过实测数量与期望数量比对判定。"""
from dataclasses import dataclass, field
from typing import Dict, List

from .detector import Detection

ALARM_DEFECT = "缺陷零件"
ALARM_MISSING = "缺件"

# 真实数据集中的三类缺陷目标
DEFECT_CLASSES = {"BoltDefect", "ScrewDefect", "WasherDefect"}
# 完好零件类别
GOOD_CLASSES = {"BoltGood", "ScrewGood", "WasherGood"}


@dataclass
class AlarmState:
    triggered: bool = False
    messages: List[str] = field(default_factory=list)

    def add(self, msg: str) -> None:
        self.messages.append(msg)
        self.triggered = True


class AlarmRule:
    """根据检测结果与期望数量判定告警。"""

    def __init__(self, expected: Dict[str, int], min_conf: float = 0.5,
                 defect_classes=None):
        self.expected = {k: int(v) for k, v in expected.items()}
        self.defect_classes = set(defect_classes) if defect_classes else set(DEFECT_CLASSES)
        self.min_conf = min_conf

    def evaluate(self, dets: List[Detection]) -> AlarmState:
        state = AlarmState()
        counts: Dict[str, int] = {}
        for d in dets:
            if d.confidence < self.min_conf:
                continue
            counts[d.class_name] = counts.get(d.class_name, 0) + 1

        # 缺陷告警
        for name, num in counts.items():
            if name in self.defect_classes and num > 0:
                state.add(f"检测到缺陷零件 {name} × {num}，请检查零件质量")

        # 缺件告警
        for name, want in self.expected.items():
            got = counts.get(name, 0)
            if got < want:
                state.add(f"{name} 缺件：期望 {want}，实测 {got}")
        return state

    def set_expected(self, expected: Dict[str, int]) -> None:
        self.expected = {k: int(v) for k, v in expected.items()}
