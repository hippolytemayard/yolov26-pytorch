"""YOLOv26 classification head."""

import torch
import torch.nn as nn
from ..common import Conv


class Classify(nn.Module):
    def __init__(self, c1, c2=1000, k=1, s=1, p=None, g=1):
        super().__init__()
        c_ = 1280
        self.conv = Conv(c1, c_, k, s, p, g)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=0.0, inplace=True)
        self.linear = nn.Linear(c_, c2)

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[-1]
        x = self.pool(self.conv(x))
        return self.linear(self.drop(x.flatten(1)))
