"""检测器封装：加载 YOLO 权重，对图像/视频帧执行推理并返回结构化结果。"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from .blocks import register_custom_modules

PALETTE = [
    (255, 99, 72), (60, 220, 120), (70, 150, 255),
    (255, 190, 60), (230, 80, 220),
]


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2] 像素坐标

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": [round(v, 1) for v in self.bbox],
        }


class Detector:
    """封装 Ultralytics YOLO 推理接口。"""

    def __init__(self, weights: str, conf: float = 0.4, iou: float = 0.5,
                 device: Optional[str] = None):
        register_custom_modules()
        self.weights = str(weights)
        if not Path(self.weights).exists():
            raise FileNotFoundError(f"权重文件不存在：{self.weights}")
        self.model = YOLO(self.weights)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.names = self.model.names

    def detect(self, frame: np.ndarray, draw: bool = True) -> tuple:
        """检测单帧图像。

        Args:
            frame: BGR 图像 (numpy ndarray)
            draw: 是否在图像上绘制检测框
        Returns:
            (可视化图像, Detection 列表)
        """
        results = self.model(
            frame, conf=self.conf, iou=self.iou, device=self.device, verbose=False
        )[0]
        dets: List[Detection] = []
        vis = frame.copy() if draw else frame

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            cls_ids = results.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cid in zip(boxes, confs, cls_ids):
                dets.append(Detection(int(cid), self.names.get(int(cid), str(cid)),
                                      float(conf), box.tolist()))
                if draw:
                    x1, y1, x2, y2 = map(int, box)
                    color = PALETTE[cid % len(PALETTE)]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                    label = f"{dets[-1].class_name} {conf:.2f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(vis, label, (x1 + 2, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return vis, dets

    def set_params(self, conf: Optional[float] = None, iou: Optional[float] = None) -> None:
        if conf is not None:
            self.conf = float(conf)
        if iou is not None:
            self.iou = float(iou)
