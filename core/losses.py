"""Wise-IoU 损失函数：以动态权重缓解低质量样本对小目标回归的干扰。

通过替换 ultralytics 训练流程中的 bbox_iou，使边界框回归损失切换为 Wise-IoU v3，
分类损失、DFL 等其余部分保持不变。兼容以全局函数或 BboxLoss 属性两种方式调用
IoU 计算的 ultralytics 版本。
"""
import torch

_WI_THETA = 4.0
_PATCHED = False


def wise_iou(box1: torch.Tensor, box2: torch.Tensor, xywh: bool = True,
             GIoU: bool = False, DIoU: bool = False, CIoU: bool = False,
             eps: float = 1e-7, theta: float = 4.0) -> torch.Tensor:
    """Wise-IoU v3，接口与 ultralytics.utils.metrics.bbox_iou 一致。

    Args:
        box1: 预测框 [N, 4]；box2: 真实框 [N, 4]
        xywh: 输入是否为 cx,cy,w,h 格式
        theta: 离群度敏感度超参
    Returns:
        [N]  IoU 值（可微）
    """
    if xywh:
        x1, y1, w1, h1 = box1.unbind(-1)
        x2, y2, w2, h2 = box2.unbind(-1)
        b1_x1, b1_x2 = x1 - w1 / 2, x1 + w1 / 2
        b1_y1, b1_y2 = y1 - h1 / 2, y1 + h1 / 2
        b2_x1, b2_x2 = x2 - w2 / 2, x2 + w2 / 2
        b2_y1, b2_y2 = y2 - h2 / 2, y2 + h2 / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.unbind(-1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.unbind(-1)

    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cx1, cy1 = (b1_x1 + b1_x2) / 2, (b1_y1 + b1_y2) / 2
    cx2, cy2 = (b2_x1 + b2_x2) / 2, (b2_y1 + b2_y2) / 2
    distance = (cx1 - cx2).pow(2) + (cy1 - cy2).pow(2)
    scale = (w2.detach().pow(2) + h2.detach().pow(2)).clamp(min=eps)
    beta = distance / scale
    return iou * torch.exp(-beta / theta)


def _make_bbox_iou(theta):
    def _bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
        return wise_iou(box1, box2, xywh, GIoU, DIoU, CIoU, eps, theta)
    return _bbox_iou


def patch_wise_iou(theta: float = 4.0) -> None:
    """将 YOLO 训练中的 IoU 计算替换为 Wise-IoU。需在创建 Trainer/YOLO 之前调用。"""
    global _PATCHED
    if _PATCHED:
        return
    import ultralytics.utils.loss as loss_module

    fn = _make_bbox_iou(theta)
    loss_module.bbox_iou = fn
    try:
        import ultralytics.utils.metrics as metrics_module
        metrics_module.bbox_iou = fn
    except ImportError:
        pass

    # 兼容较新版本：BboxLoss 通过 self.bbox_iou 调用
    try:
        BboxLoss = getattr(loss_module, "BboxLoss", None)
        if BboxLoss is not None and hasattr(BboxLoss, "__init__"):
            _orig_init = BboxLoss.__init__

            def _init_with_wise(self, *args, **kwargs):
                _orig_init(self, *args, **kwargs)
                self.bbox_iou = fn

            BboxLoss.__init__ = _init_with_wise
    except Exception:
        pass
    _PATCHED = True
