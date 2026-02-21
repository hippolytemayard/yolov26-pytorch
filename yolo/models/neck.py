"""YOLOv26 FPN neck."""

import torch
import torch.nn as nn
from .common import Conv, C3k2


class Neck(nn.Module):
    def __init__(self, in_channels, width_mult=0.25, depth_mult=0.33):
        super().__init__()
        c3_in, c4_in, c5_in = in_channels

        def ch(c): return max(16, int(c * width_mult) // 8 * 8)
        def dp(d): return max(1, round(d * depth_mult))

        c_n3, c_n4 = ch(256), ch(512)
        c_n5 = c_n4 if width_mult >= 1.0 else ch(1024)

        # Top-down
        self.upsample1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.c3k2_p4 = C3k2(c5_in + c4_in, c_n4, n=dp(3), c3k=True, e=0.5)
        
        self.upsample2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.c3k2_p3 = C3k2(c_n4 + c3_in, c_n3, n=dp(3), c3k=True, e=0.5)

        # Bottom-up
        self.downsample1 = Conv(c_n3, c_n3, k=3, s=2)
        self.c3k2_n4 = C3k2(c_n3 + c_n4, c_n4, n=dp(3), c3k=True, e=0.5)
        
        self.downsample2 = Conv(c_n4, c_n4, k=3, s=2)
        self.c3k2_n5 = C3k2(c_n4 + c5_in, c_n5, n=1, c3k=False, e=0.5, attn=True)

        self.out_channels = (c_n3, c_n4, c_n5)

    def forward(self, features):
        p3, p4, p5 = features

        # Top-down
        x = torch.cat([self.upsample1(p5), p4], dim=1)
        p4_td = self.c3k2_p4(x)
        
        x = torch.cat([self.upsample2(p4_td), p3], dim=1)
        n3 = self.c3k2_p3(x)

        # Bottom-up
        x = torch.cat([self.downsample1(n3), p4_td], dim=1)
        n4 = self.c3k2_n4(x)
        
        x = torch.cat([self.downsample2(n4), p5], dim=1)
        n5 = self.c3k2_n5(x)

        return n3, n4, n5
