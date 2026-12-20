"""训练改进 YOLOv8-IPS 模型。

用法：
    py train.py --data configs/parts.yaml --cfg configs/yolov8_ips.yaml --epochs 300
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

from core.blocks import register_custom_modules
from core.losses import patch_wise_iou


def parse_args():
    p = argparse.ArgumentParser(description="训练工业零件小目标检测模型")
    p.add_argument("--data", default="configs/parts.yaml", help="数据集配置")
    p.add_argument("--cfg", default="configs/yolov8_ips.yaml", help="模型结构配置")
    p.add_argument("--weights", default="", help="预训练权重，默认使用 yolov8s.pt")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="auto", help="auto 自动选择 GPU/CPU，或指定 0/cpu")
    p.add_argument("--project", default="runs/ips")
    p.add_argument("--name", default="exp")
    p.add_argument("--no-wise-iou", action="store_true", help="禁用 Wise-IoU")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.device == "auto":
        import torch
        args.device = "0" if torch.cuda.is_available() else "cpu"
    # 新版 ultralytics 对相对 project 会额外加 runs/<task>/ 前缀，
    # 转绝对路径以确保权重落在预期的 runs/ips/exp/ 下
    args.project = str(Path(args.project).resolve())
    register_custom_modules()
    if not args.no_wise_iou:
        patch_wise_iou(theta=4.0)

    pretrained = args.weights if args.weights else "yolov8s.pt"
    if Path(args.cfg).exists() and not args.resume:
        model = YOLO(args.cfg).load(pretrained)
    elif args.resume:
        model = YOLO(pretrained)
    else:
        model = YOLO(pretrained)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
        mosaic=1.0,
        close_mosaic=10,
        copy_paste=0.3,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        optimizer="SGD",
        lr0=0.01,
        cos_lr=True,
        patience=50,
        verbose=True,
    )
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device)
    print(f"mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
