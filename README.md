# -# 基于改进 YOLOv8 的工业零件小目标检测系统

配套毕业设计《基于改进 YOLOv8 的工业零件小目标检测系统设计》的可运行代码。

## 一、环境安装

```bash
cd part_detection
pip install -r requirements.txt
```

Python 3.10 及以上；训练建议使用 NVIDIA GPU。

## 二、目录结构

```
part_detection/
├── configs/
│   ├── parts.yaml              # 数据集配置（指向 ../yolov8，6 类真实工业零件）
│   └── yolov8_ips.yaml         # 改进模型结构（P2 层 + C2f_DCN + C2f_EMA）
├── core/
│   ├── blocks.py               # 可变形卷积、EMA、parse_model 兼容层
│   ├── losses.py               # Wise-IoU 损失函数
│   ├── detector.py             # 推理封装
│   ├── alarm.py                # 缺陷/缺件告警规则
│   └── database.py             # SQLite 结果记录
├── prepare_data.py             # 数据集划分 8:1:1 + Copy-Paste 增强
├── train.py                    # 模型训练
├── detect.py                   # 图像/视频/摄像头推理
└── app.py                      # PyQt5 人机交互界面
```

## 三、数据集说明

默认使用 `datasets/parts/` 的真实工业零件数据集（Roboflow, CC BY 4.0），
已从 `yolov8/` 复制并按 train/valid/test 划分好，共 1291 张图片：

| 类别 | 说明 |
|---|---|
| BoltDefect / BoltGood | 缺陷 / 完好螺栓 |
| ScrewDefect / ScrewGood | 缺陷 / 完好螺钉 |
| WasherDefect / WasherGood | 缺陷 / 完好垫片 |

`configs/parts.yaml` 已指向该数据集，无需再运行 `prepare_data.py`。

若改用自己采集的数据：将图像与 YOLO 标签放入 `datasets/parts_raw/`，
再运行 `py prepare_data.py --raw datasets/parts_raw --out datasets/parts --copy-paste 1`
并按实际类别修改 `configs/parts.yaml`。

## 四、训练

```bash
py train.py --data configs/parts.yaml --cfg configs/yolov8_ips.yaml --epochs 300 --batch 16
```

> 没有 GPU 时 `--device` 默认自动选择 CPU；也可用 `--device cpu` 或 `--device 0` 手动指定。

### 快速验证（无真实数据时，约 1 分钟跑通全链路）

```bash
py make_dummy_data.py
py train.py --data configs/dummy.yaml --epochs 2 --batch 4 --imgsz 320 --name smoke --project runs/smoke
py detect.py --weights runs/smoke/smoke/weights/best.pt --source datasets/parts_dummy/images/test/000.jpg --conf 0.1
```

合成数据仅用于验证代码流程，mAP 为 0 属正常现象。

- 默认启用 **Wise-IoU** 损失（加 `--no-wise-iou` 关闭，用于消融实验）。
- 训练末期自动关闭 Mosaic（`close_mosaic=10`），并使用 Copy-Paste 增强。
- 训练完成后权重保存在 `runs/ips/exp/weights/best.pt`。

消融实验可修改 `configs/yolov8_ips.yaml`：把 `C2f_DCN` 改回 `C2f` 即关闭可变形卷积，
把 `C2f_EMA` 改回 `C2f` 即关闭 EMA 注意力；删除 P2 分支层（`10~18` 层）并把检测头
改为 `[[15,18,21], 1, Detect, [nc]]` 即回到三尺度 P3/P4/P5。

## 五、推理

```bash
# 单张图像
py detect.py --weights runs/ips/exp/weights/best.pt --source data/test.jpg

# 摄像头（索引 0）
py detect.py --weights runs/ips/exp/weights/best.pt --source 0 --expected bolt:2,nut:2
```

结果保存在 `outputs/`。

## 六、系统界面

```bash
py app.py --weights runs/ips/exp/weights/best.pt
```

功能：加载图像/打开摄像头、实时框选检测、置信度与 IoU 阈值调节、各零件期望数量设置、
缺陷与缺件告警、检测结果统计与历史记录（SQLite 持久化至 `data/detections.db`）。

## 七、改进点说明

| 改进点 | 实现位置 | 作用 |
|---|---|---|
| P2 小目标检测层 | `configs/yolov8_ips.yaml` 第 16~18、25 层 | 160×160 高分辨率特征，提升密集小零件召回 |
| 可变形卷积 | `core/blocks.py` 的 `DeformConv2d`/`C2f_DCN` | 自适应采样，适配不规则摆放零件 |
| EMA 注意力 | `core/blocks.py` 的 `EMA`/`C2f_EMA` | 抑制复杂背景，保留小目标有效特征 |
| Wise-IoU | `core/losses.py` | 动态权重，降低低质量样本干扰，改善回归 |

> 说明：`DeformConv2d` 为基于 `grid_sample` 的轻量实现，无需编译 DCN 算子，便于直接运行；
> 如需严格 DCNv2 行为，可将其替换为 `mmcv.ops.ModulatedDeformConv2d`。
