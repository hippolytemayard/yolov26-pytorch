"""YOLOv26 oriented bounding box head."""

import math
import torch
import torch.nn as nn
from ..common import Conv
from .detect import Detect


class OBB(Detect):
    def __init__(self, nc=15, ne=1, ch=()):
        super().__init__(nc, ch)
        self.ne = ne
        c4 = max(ch[0] // 4, self.ne)
        self.cv4 = nn.ModuleList(
            nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.ne, 1))
            for x in ch
        )

    def forward(self, x):
        if self.training:
            one2many, one2one = super()._forward_train(x)
            angle = [self.cv4[i](x[i]) for i in range(self.nl)]
            return one2many, one2one, angle

        det = super()._forward_inference(x)
        angle = torch.cat([self.cv4[i](x[i]).view(x[0].shape[0], self.ne, -1) for i in range(self.nl)], 2)
        angle = angle.sigmoid() * math.pi
        return det, angle
