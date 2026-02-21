"""YOLOv26 model definitions."""

import torch
import torch.nn as nn
from .backbone import Backbone
from .neck import Neck
from .heads import Detect, Segment, Pose, OBB, Classify
from .common import Conv, fuse_conv_bn


MODEL_CONFIGS = {
    'n': {'width_mult': 0.25, 'depth_mult': 0.33},
    's': {'width_mult': 0.50, 'depth_mult': 0.33},
    'm': {'width_mult': 1.00, 'depth_mult': 0.33},
    'l': {'width_mult': 1.00, 'depth_mult': 0.67},
    'x': {'width_mult': 1.50, 'depth_mult': 0.67},
}


class YOLO(nn.Module):
    def __init__(self, width_mult=0.25, depth_mult=0.33, nc=80, task='detect'):
        super().__init__()
        self.task = task
        self.nc = nc

        self.backbone = Backbone(width_mult, depth_mult, task)
        self.neck = Neck(self.backbone.out_channels, width_mult, depth_mult)
        
        head_ch = self.neck.out_channels
        if task == 'detect':
            self.head = Detect(nc=nc, ch=head_ch)
        elif task == 'segment':
            self.head = Segment(nc=nc, ch=head_ch)
        elif task == 'pose':
            self.head = Pose(nc=nc, ch=head_ch)
        elif task == 'obb':
            self.head = OBB(nc=nc, ch=head_ch)
        else:
            raise ValueError(f"Unknown task: {task}")

        self._init_head()

    def _init_head(self):
        s = 256
        with torch.no_grad():
            features = self.neck(self.backbone(torch.zeros(1, 3, s, s)))
        self.head.stride = torch.tensor([s / f.shape[-2] for f in features])
        self.stride = self.head.stride
        self.head.bias_init()

    def forward(self, x):
        return self.head(self.neck(self.backbone(x)))

    def fuse(self):
        for m in self.modules():
            if isinstance(m, Conv) and hasattr(m, 'bn'):
                m.conv = fuse_conv_bn(m.conv, m.bn)
                delattr(m, 'bn')
                m.forward = m.forward_fuse
        return self


class YOLOClassify(nn.Module):
    def __init__(self, width_mult=0.25, depth_mult=0.33, nc=1000):
        super().__init__()
        self.nc = nc
        self.backbone = Backbone(width_mult, depth_mult, task='classify')
        self.head = Classify(c1=self.backbone.out_channels[-1], c2=nc)

    def forward(self, x):
        _, _, p5 = self.backbone(x)
        return self.head(p5)

    def fuse(self):
        for m in self.modules():
            if isinstance(m, Conv) and hasattr(m, 'bn'):
                m.conv = fuse_conv_bn(m.conv, m.bn)
                delattr(m, 'bn')
                m.forward = m.forward_fuse
        return self


def yolo_v26_n(nc=80, task='detect'):
    cfg = MODEL_CONFIGS['n']
    return YOLOClassify(nc=nc, **cfg) if task == 'classify' else YOLO(nc=nc, task=task, **cfg)


def yolo_v26_s(nc=80, task='detect'):
    cfg = MODEL_CONFIGS['s']
    return YOLOClassify(nc=nc, **cfg) if task == 'classify' else YOLO(nc=nc, task=task, **cfg)


def yolo_v26_m(nc=80, task='detect'):
    cfg = MODEL_CONFIGS['m']
    return YOLOClassify(nc=nc, **cfg) if task == 'classify' else YOLO(nc=nc, task=task, **cfg)


def yolo_v26_l(nc=80, task='detect'):
    cfg = MODEL_CONFIGS['l']
    return YOLOClassify(nc=nc, **cfg) if task == 'classify' else YOLO(nc=nc, task=task, **cfg)


def yolo_v26_x(nc=80, task='detect'):
    cfg = MODEL_CONFIGS['x']
    return YOLOClassify(nc=nc, **cfg) if task == 'classify' else YOLO(nc=nc, task=task, **cfg)
