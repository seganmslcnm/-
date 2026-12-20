"""YOLOv8 自定义改进模块：可变形卷积 C2f_DCN、EMA 注意力 C2f_EMA。

由于 Ultralytics 的 parse_model 只对内置模块自动处理 c1/c2/n 参数，
本模块通过重载 parse_model 的方式实现自定义模块的无缝集成，无需修改
已安装的 ultralytics 源码。

使用方法（必须在创建模型之前调用）：
    from core.blocks import register_custom_modules
    register_custom_modules()
"""
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules import Conv, Bottleneck
from ultralytics.nn.modules.block import C2f as _C2f


# ---------------------------------------------------------------- EMA
class EMA(nn.Module):
    """Efficient Multi-scale Attention：通道分组 + 空间重校准。"""

    def __init__(self, channels: int, factor: int = 8):
        super().__init__()
        assert channels // factor > 0, "EMA 的 factor 不能大于通道数"
        self.groups = factor
        self.softmax = nn.Softmax(dim=-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        c_g = channels // factor
        self.gn = nn.GroupNorm(c_g, c_g)
        self.conv1x1 = nn.Conv2d(c_g, c_g, kernel_size=1, bias=True)
        self.conv3x3 = nn.Conv2d(c_g, c_g, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        g = x.reshape(b * self.groups, c // self.groups, h, w)
        x_h = self.pool_h(g)
        x_w = self.pool_w(g).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        x1 = self.gn(g * x_h.sigmoid() * x_w.sigmoid())
        x2 = self.conv3x3(g)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(
            b * self.groups, 1, h, w
        )
        return (g * weights.sigmoid()).reshape(b, c, h, w)


# ------------------------------------------------------- 可变形卷积
class DeformConv2d(nn.Module):
    """基于 grid_sample 的轻量可变形卷积，不依赖 mmcv/DCN 编译算子。

    offset 网络预测空间偏移场，对特征图做可微分采样后再卷积，使采样位置
    能够随零件形状自适应调整，缓解规则卷积感受野固定带来的细节丢失。
    若需严格 DCNv2 行为，可将本类替换为 mmcv.ops.ModulatedDeformConv2d。
    """

    def __init__(self, inc: int, outc: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1):
        super().__init__()
        self.offset_net = nn.Conv2d(inc, 2, kernel_size=3, padding=1, bias=True)
        self.conv = Conv(inc, outc, kernel_size, stride, padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        off = self.offset_net(x).permute(0, 2, 3, 1)
        yy, xx = torch.meshgrid(
            torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"
        )
        grid = torch.stack([xx, yy], dim=-1).float().unsqueeze(0) + off
        grid[..., 0] = 2.0 * grid[..., 0] / max(w - 1, 1) - 1.0
        grid[..., 1] = 2.0 * grid[..., 1] / max(h - 1, 1) - 1.0
        warped = F.grid_sample(x, grid, mode="bilinear", align_corners=True, padding_mode="border")
        return self.conv(warped)


class BottleneckDCN(nn.Module):
    """C2f 内部使用的可变形卷积瓶颈块，结构与 ultralytics Bottleneck 对齐。"""

    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 1.0):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 3, 1, 1)
        self.cv2 = DeformConv2d(c_, c2, 3, 1, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C2f_DCN(_C2f):
    """在 C2f 的瓶颈分支中使用可变形卷积替换普通 3x3 卷积。"""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True,
                 g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        c = int(c2 * e)
        self.m = nn.ModuleList(BottleneckDCN(c, c, shortcut, 1.0) for _ in range(n))


def _conv_channels(m):
    """兼容不同版本的 Conv：从卷积权重形状推断 (in, out) 通道数。"""
    conv = getattr(m, "conv", m)
    if hasattr(conv, "weight") and conv.weight.ndim == 4:
        return conv.weight.shape[1], conv.weight.shape[0]
    return None, None


class C2f_EMA(_C2f):
    """在 C2f 输出后接入 EMA 高效多尺度注意力。"""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False,
                 g: int = 1, e: float = 0.5, factor: int = 8):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.att = EMA(c2, factor=factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.att(self.cv2(torch.cat(y, 1)))


# -------------------------------------------------- parse_model 兼容层
_CUSTOM = {"C2f_DCN": C2f_DCN, "C2f_EMA": C2f_EMA}
_patched = False


def _module_name(m) -> str:
    if isinstance(m, str):
        return m
    return getattr(m, "__name__", "")


def _convert(mod: nn.Module, target: type) -> None:
    """将 parse_model 构建的普通 C2f 原地转换为自定义模块，并尽量保留权重。"""
    _, c2 = _conv_channels(mod.cv2)
    if c2 is None:
        c2 = mod.cv2.conv.weight.shape[0]
    old_m = list(mod.m)
    n = len(old_m)
    shortcut = getattr(old_m[0], "add", False) if n else False
    c_ = getattr(mod, "c", None)
    if c_ is None and n:
        c_ = _conv_channels(old_m[0].cv1)[1]
    if c_ is None:
        c_ = max(c2 // 2, 8)

    mod.__class__ = target
    if target is C2f_DCN:
        new_m = nn.ModuleList(BottleneckDCN(c_, c_, shortcut, 1.0) for _ in range(n))
        for new_b, old_b in zip(new_m, old_m):
            with contextlib.suppress(Exception):
                new_b.cv1.load_state_dict(old_b.cv1.state_dict())
                new_b.cv2.conv.load_state_dict(old_b.cv2.state_dict())
        mod.m = new_m
    elif target is C2f_EMA:
        mod.att = EMA(c2)


def register_custom_modules() -> None:
    """注册自定义模块到 ultralytics 命名空间，并重载 parse_model。

    必须在构建 YOLO 模型（YOLO(...) 或 DetectionModel(...)）之前调用。
    """
    global _patched
    if _patched:
        return
    import ultralytics.nn.tasks as tasks
    import ultralytics.nn.modules as modules

    for name, obj in list(_CUSTOM.items()) + [("EMA", EMA), ("DeformConv2d", DeformConv2d)]:
        setattr(tasks, name, obj)
        setattr(modules, name, obj)

    original_parse = tasks.parse_model

    def parse_model_with_custom(d, ch, *args, **kwargs):
        targets = {}
        for section in ("backbone", "head"):
            for i, layer in enumerate(d[section]):
                name = _module_name(layer[2])
                if name in _CUSTOM:
                    targets[(section, i)] = _CUSTOM[name]
                    layer[2] = "C2f"
        parsed, save = original_parse(d, ch, *args, **kwargs)
        # ultralytics >= 8.4 直接返回 nn.Sequential；旧版本返回带 .model 的对象
        layers = getattr(parsed, "model", parsed)

        idx = 0
        for section in ("backbone", "head"):
            for i in range(len(d[section])):
                key = (section, i)
                if key in targets:
                    m = layers[idx]
                    if isinstance(m, nn.Sequential):
                        for sub in m:
                            _convert(sub, targets[key])
                    else:
                        _convert(m, targets[key])
                idx += 1
        return parsed, save

    tasks.parse_model = parse_model_with_custom
    _patched = True
