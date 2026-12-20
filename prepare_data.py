"""数据集准备：按 8:1:1 划分图像与标签，可选 Copy-Paste 小目标增强。

目录结构：
    datasets/parts_raw/images/*.jpg
    datasets/parts_raw/labels/*.txt   (YOLO 格式: cls cx cy w h, 已归一化)

运行后生成：
    datasets/parts/images/{train,val,test}/
    datasets/parts/labels/{train,val,test}/
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser(description="工业零件数据集划分与增强")
    p.add_argument("--raw", default="datasets/parts_raw", help="原始数据目录")
    p.add_argument("--out", default="datasets/parts", help="输出数据集目录")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--copy-paste", type=int, default=0, help="每个样本粘贴的小目标数量")
    return p.parse_args()


def read_label(path: Path):
    items = []
    if not path.exists():
        return items
    for line in path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            items.append([int(parts[0])] + [float(v) for v in parts[1:5]])
    return items


def write_label(path: Path, items):
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(f"{it[0]} " + " ".join(f"{v:.6f}" for v in it[1:]) + "\n")


def split(args):
    raw, out = Path(args.raw), Path(args.out)
    images = sorted(p for p in (raw / "images").glob("*") if p.suffix.lower() in IMAGE_EXTS)
    assert images, f"未找到图像：{raw / 'images'}"
    random.seed(args.seed)
    random.shuffle(images)
    n = len(images)
    splits = {
        "train": images[: int(n * 0.8)],
        "val": images[int(n * 0.8): int(n * 0.9)],
        "test": images[int(n * 0.9):],
    }
    for subset, files in splits.items():
        (out / "images" / subset).mkdir(parents=True, exist_ok=True)
        (out / "labels" / subset).mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy2(img, out / "images" / subset / img.name)
            src_lbl = raw / "labels" / (img.stem + ".txt")
            dst_lbl = out / "labels" / subset / (img.stem + ".txt")
            shutil.copy2(src_lbl, dst_lbl) if src_lbl.exists() else write_label(dst_lbl, [])
    print("划分完成：" + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return out


def copy_paste_aug(out: Path, num: int):
    """从训练集随机抽取小目标框，粘贴到其他训练图像上（仅演示，可按需扩展）。"""
    if num <= 0:
        return
    rng = np.random.default_rng(42)
    img_dir, lbl_dir = out / "images" / "train", out / "labels" / "train"
    files = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS)
    for img_path in files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        labels = read_label(lbl_dir / (img.stem + ".txt"))
        added = 0
        for _ in range(num):
            src = rng.choice(files)
            src_img = cv2.imread(str(src))
            src_lbl = read_label(lbl_dir / (src.stem + ".txt"))
            if src_img is None or not src_lbl:
                continue
            item = src_lbl[rng.integers(len(src_lbl))]
            cls, cx, cy, bw, bh = item
            if bw * w * bh * h > 0.05 * w * h:
                continue
            x1 = int((cx - bw / 2) * src_img.shape[1])
            y1 = int((cy - bh / 2) * src_img.shape[0])
            x2 = int((cx + bw / 2) * src_img.shape[1])
            y2 = int((cy + bh / 2) * src_img.shape[0])
            patch = src_img[max(0, y1):y2, max(0, x1):x2]
            if patch.size == 0:
                continue
            px, py = rng.integers(0, max(w - patch.shape[1], 1)), rng.integers(0, max(h - patch.shape[0], 1))
            img[py:py + patch.shape[0], px:px + patch.shape[1]] = patch
            labels.append([cls, (px + patch.shape[1] / 2) / w, (py + patch.shape[0] / 2) / h,
                           patch.shape[1] / w, patch.shape[0] / h])
            added += 1
        if added:
            cv2.imwrite(str(img_path), img)
            write_label(lbl_dir / (img.stem + ".txt"), labels)
    print(f"Copy-Paste 增强完成，共为 {len(files)} 张图像增加小目标")


if __name__ == "__main__":
    a = parse_args()
    dataset = split(a)
    copy_paste_aug(dataset, a.copy_paste)
