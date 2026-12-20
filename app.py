"""PyQt5 人机交互界面：图像/摄像头实时检测、告警、结果记录与可视化。

运行：
    py app.py --weights runs/ips/exp/weights/best.pt
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QSpinBox, QDoubleSpinBox, QTableWidget,
    QTableWidgetItem, QGroupBox, QFormLayout, QMessageBox, QStatusBar,
)

from core.blocks import register_custom_modules
from core.detector import Detector
from core.alarm import AlarmRule
from core.database import DetectionDB


class DetectThread(QThread):
    """检测线程：摄像头或单张图像逐帧推理，通过信号回传结果。"""
    frame_ready = pyqtSignal(np.ndarray, list, list)
    error = pyqtSignal(str)

    def __init__(self, detector: Detector, alarm: AlarmRule, source):
        super().__init__()
        self.detector = detector
        self.alarm = alarm
        self.running = False
        self.cap = None
        self.image = None
        self.source = source
        self.source_name = ""
        self._prepare()

    def _prepare(self):
        src = str(self.source)
        if src.isdigit():
            self.cap = cv2.VideoCapture(int(src))
            if not self.cap.isOpened():
                raise RuntimeError(f"无法打开摄像头 {src}")
            self.source_name = f"摄像头 {src}"
        else:
            self.image = cv2.imread(src)
            if self.image is None:
                raise ValueError(f"无法读取图像：{src}")
            self.source_name = src

    def run(self):
        self.running = True
        while self.running:
            if self.cap is not None:
                ok, frame = self.cap.read()
                if not ok:
                    break
            elif self.image is not None:
                frame = self.image.copy()
                self.msleep(60)
            else:
                break
            try:
                vis, dets = self.detector.detect(frame, draw=True)
                state = self.alarm.evaluate(dets)
                self.frame_ready.emit(vis, dets, state.messages)
            except Exception as exc:
                self.error.emit(str(exc))
                break
        if self.cap is not None:
            self.cap.release()

    def stop(self):
        self.running = False


class MainWindow(QWidget):
    def __init__(self, weights: str):
        super().__init__()
        self.setWindowTitle("工业零件小目标检测系统  ·  YOLOv8-IPS")
        self.resize(1180, 760)
        register_custom_modules()
        self.detector = Detector(weights)
        self.db = DetectionDB()
        self.expected = {}
        self.alarm = AlarmRule(self.expected)
        self.thread = None
        self._build_ui()

    def _build_ui(self):
        root = QHBoxLayout(self)

        left = QVBoxLayout()
        self.view = QLabel("等待加载图像或打开摄像头")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(760, 560)
        self.view.setStyleSheet("background:#1e1e1e; color:#888; border:1px solid #555;")
        left.addWidget(self.view)

        ctrl = QHBoxLayout()
        self.btn_cam = QPushButton("打开摄像头")
        self.btn_img = QPushButton("加载图像")
        self.btn_start = QPushButton("开始检测")
        self.btn_stop = QPushButton("停止检测")
        self.btn_cam.clicked.connect(self.open_camera)
        self.btn_img.clicked.connect(self.open_image)
        self.btn_start.clicked.connect(self.start_detect)
        self.btn_stop.clicked.connect(self.stop_detect)
        for b in (self.btn_cam, self.btn_img, self.btn_start, self.btn_stop):
            ctrl.addWidget(b)
        left.addLayout(ctrl)
        self.status = QStatusBar()
        left.addWidget(self.status)

        rightQV = QVBoxLayout()
        gb_param = QGroupBox("检测参数")
        form = QFormLayout(gb_param)
        self.sp_conf = QDoubleSpinBox()
        self.sp_conf.setRange(0.05, 0.95); self.sp_conf.setSingleStep(0.05); self.sp_conf.setValue(0.4)
        self.sp_iou = QDoubleSpinBox()
        self.sp_iou.setRange(0.1, 0.9); self.sp_iou.setSingleStep(0.05); self.sp_iou.setValue(0.5)
        form.addRow("置信度阈值", self.sp_conf)
        form.addRow("IoU 阈值", self.sp_iou)
        self.sp_expect = {}
        for name in ("BoltGood", "ScrewGood", "WasherGood"):
            sp = QSpinBox()
            sp.setRange(0, 99)
            self.sp_expect[name] = sp
            form.addRow(f"{name} 期望数", sp)
        btn_apply = QPushButton("应用参数")
        btn_apply.clicked.connect(self.apply_params)
        form.addRow(btn_apply)
        rightQV.addWidget(gb_param)

        gb_alarm = QGroupBox("告警信息")
        self.alarm_label = QLabel("无告警")
        self.alarm_label.setStyleSheet("color:#2e7d32; font-weight:bold;")
        self.alarm_label.setWordWrap(True)
        la = QVBoxLayout(gb_alarm); la.addWidget(self.alarm_label)
        rightQV.addWidget(gb_alarm)

        gb_stat = QGroupBox("检测统计")
        self.stat_label = QLabel("累计目标：0")
        ls = QVBoxLayout(gb_stat); ls.addWidget(self.stat_label)
        rightQV.addWidget(gb_stat)

        gb_hist = QGroupBox("历史记录（最近 100 条）")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["时间", "类别", "置信度", "x1", "y1", "x2"])
        self.table.horizontalHeader().setStretchLastSection(True)
        lh = QVBoxLayout(gb_hist); lh.addWidget(self.table)
        rightQV.addWidget(gb_hist)

        right = QWidget()
        right.setLayout(rightQV)
        root.addLayout(left, 3)
        root.addWidget(right, 1)

    def _new_thread(self, source):
        if self.thread and self.thread.isRunning():
            self.stop_detect()
        self.thread = DetectThread(self.detector, self.alarm, source)
        self.thread.frame_ready.connect(self.on_frame)
        self.thread.error.connect(lambda msg: QMessageBox.warning(self, "检测错误", msg))
        return self.thread

    def open_camera(self):
        try:
            self._new_thread(0)
            self.status.showMessage("摄像头已就绪，点击“开始检测”启动")
        except Exception as e:
            QMessageBox.warning(self, "错误", str(e))

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "图像 (*.jpg *.png *.bmp)")
        if not path:
            return
        try:
            self._new_thread(path)
            self.status.showMessage(f"已加载：{path}")
        except Exception as e:
            QMessageBox.warning(self, "错误", str(e))

    def start_detect(self):
        if self.thread and not self.thread.isRunning():
            self.thread.start()
            self.status.showMessage("检测已启动")

    def stop_detect(self):
        if self.thread and self.thread.isRunning():
            self.thread.stop()
            self.thread.wait(1500)
            self.status.showMessage("检测已停止")

    def apply_params(self):
        self.detector.set_params(self.sp_conf.value(), self.sp_iou.value())
        self.expected = {k: sp.value() for k, sp in self.sp_expect.items()}
        self.alarm.set_expected(self.expected)
        self.status.showMessage("参数已应用")

    def on_frame(self, vis, dets, alarms):
        h, w = vis.shape[:2]
        qimg = QImage(vis.data, w, h, 3 * w, QImage.Format_BGR888)
        self.view.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.view.width(), self.view.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        if alarms:
            self.alarm_label.setText("⚠ " + "\n".join(alarms))
            self.alarm_label.setStyleSheet("color:#c62828; font-weight:bold;")
        else:
            self.alarm_label.setText("无告警")
            self.alarm_label.setStyleSheet("color:#2e7d32; font-weight:bold;")

        self.db.add_frame(dets, source="realtime", alarms=alarms)
        stats = self.db.stats()
        self.stat_label.setText(f"累计目标：{sum(stats.values())}  " +
                                "  ".join(f"{k}:{v}" for k, v in stats.items()))
        if dets:
            d = dets[-1]
            self.table.insertRow(0)
            vals = [time.strftime("%H:%M:%S"), d.class_name, f"{d.confidence:.2f}"] + \
                   [str(int(x)) for x in d.bbox]
            for i, v in enumerate(vals):
                self.table.setItem(0, i, QTableWidgetItem(v))
            while self.table.rowCount() > 100:
                self.table.removeRow(self.table.rowCount() - 1)

    def closeEvent(self, event):
        self.stop_detect()
        event.accept()


def main():
    ap = argparse.ArgumentParser(description="工业零件检测系统界面")
    ap.add_argument("--weights", default="runs/ips/exp/weights/best.pt")
    a = ap.parse_args()
    if not Path(a.weights).exists():
        raise SystemExit(f"权重不存在：{a.weights}\n请先运行 train.py 训练模型。")
    app = QApplication(sys.argv)
    win = MainWindow(a.weights)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
