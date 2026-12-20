"""单张图像 / 文件夹 / 视频 / 摄像头检测。

用法：
    py detect.py --weights runs/ips/exp/weights/best.pt --source data/test.jpg
    py detect.py --weights runs/ips/exp/weights/best.pt --source 0
"""
import argparse
import time
from pathlib import Path

import cv2

from core.blocks import register_custom_modules
from core.detector import Detector
from core.alarm import AlarmRule

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="工业零件目标检测推理")
    p.add_argument("--weights", required=True, help="模型权重路径")
    p.add_argument("--source", default="0", help="图像路径、文件夹、视频路径或摄像头索引")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--out", default="outputs", help="结果输出目录")
    p.add_argument("--expected", default="", help="期望数量，如 bolt:2,nut:2")
    return p.parse_args()


def build_alarm(expected_str: str):
    expected = {}
    for item in filter(None, expected_str.split(",")):
        if ":" in item:
            k, v = item.split(":", 1)
            expected[k.strip()] = int(v)
    return AlarmRule(expected)


def iter_frames(source: str):
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield "camera", frame
        cap.release()
    else:
        p = Path(source)
        if p.is_dir():
            files = [f for f in sorted(p.rglob("*")) if f.suffix.lower() in IMAGE_EXTS]
            for f in files:
                yield str(f), cv2.imread(str(f))
        else:
            cap = cv2.VideoCapture(str(p))
            is_video = cap.isOpened()
            if is_video:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    yield str(p), frame
                cap.release()
            else:
                yield str(p), cv2.imread(str(p))


def main():
    args = parse_args()
    register_custom_modules()
    detector = Detector(args.weights, conf=args.conf, iou=args.iou)
    alarm = build_alarm(args.expected)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    total, fps_t0, fps_n = 0.0, time.time(), 0
    for name, frame in iter_frames(args.source):
        if frame is None:
            continue
        vis, dets = detector.detect(frame, draw=True)
        state = alarm.evaluate(dets)
        for msg in state.messages:
            cv2.putText(vis, msg, (20, 30 + 24 * state.messages.index(msg)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        stem = Path(name).stem
        cv2.imwrite(str(out_dir / f"{stem}_det.jpg"), vis)
        total += len(dets)
        fps_n += 1
        print(f"{name}: 检测到 {len(dets)} 个目标" + (" | 告警: " + "; ".join(state.messages) if state.messages else ""))

    elapsed = max(time.time() - fps_t0, 1e-6)
    print(f"完成：{fps_n} 帧，目标总数 {int(total)}，平均 {fps_n / elapsed:.1f} FPS，结果保存至 {out_dir}")


if __name__ == "__main__":
    main()
