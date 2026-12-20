"""工业零件小目标检测系统核心模块。"""
from .blocks import register_custom_modules
from .detector import Detector
from .alarm import AlarmRule, AlarmState
from .database import DetectionDB

__all__ = [
    "register_custom_modules",
    "Detector",
    "AlarmRule",
    "AlarmState",
    "DetectionDB",
]
