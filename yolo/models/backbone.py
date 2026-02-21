"""YOLOv26 backbone."""

import torch
import torch.nn as nn
from .common import Conv, C3k2, SPPF, PSA, C2PSA


class Backbone(nn.Module):
    def __init__(self, width_mult=0.25, depth_mult=0.33, task='detect'):
        super().__init__()
        self.task = task

        def ch(c): return max(16, int(c * width_mult) // 8 * 8)
        def dp(d): return max(1, round(d * depth_mult))

        c0, c1, c2, c3 = ch(64), ch(128), ch(256), ch(512)
        c4 = c3 if width_mult >= 1.0 else ch(1024)
        use_c3k = width_mult >= 1.0

        self.stem = Conv(3, c0, k=3, s=2)
        
        self.stage1_conv = Conv(c0, c1, k=3, s=2)
        self.stage1_c3k2 = C3k2(c1, c2, n=dp(3), c3k=use_c3k, e=0.25)
        
        self.stage2_conv = Conv(c2, c2, k=3, s=2)
        self.stage2_c3k2 = C3k2(c2, c3, n=dp(3), c3k=use_c3k, e=0.25)
        
        self.stage3_conv = Conv(c3, c3, k=3, s=2)
        self.stage3_c3k2 = C3k2(c3, c3, n=dp(3), c3k=True, e=0.5)
        
        self.stage4_conv = Conv(c3, c4, k=3, s=2)
        self.stage4_c3k2 = C3k2(c4, c4, n=dp(3), c3k=True, e=0.5)

        if task == 'classify':
            self.sppf = C2PSA(c4, c4, n=dp(3), e=0.5)
            self.psa = None
        else:
            self.sppf = SPPF(c4, c4, k=5)
            self.psa = PSA(c4, c4, n=dp(3), e=0.5)

        self.out_channels = (c3, c3, c4)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1_c3k2(self.stage1_conv(x))
        p3 = self.stage2_c3k2(self.stage2_conv(x))
        p4 = self.stage3_c3k2(self.stage3_conv(p3))
        x = self.stage4_c3k2(self.stage4_conv(p4))
        x = self.sppf(x)
        p5 = self.psa(x) if self.psa else x
        return p3, p4, p5
