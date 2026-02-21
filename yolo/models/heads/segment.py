"""YOLOv26 segmentation head."""

import copy
import torch
import torch.nn as nn
from ..common import Conv, Proto26
from .detect import Detect, make_anchors


class Segment(Detect):
    def __init__(self, nc=80, nm=32, npr=256, ch=()):
        super().__init__(nc, ch)
        self.nm = nm
        self.npr = npr
        c4 = max(ch[0] // 4, self.nm)

        self.cv4 = nn.ModuleList(
            nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nm, 1))
            for x in ch
        )
        self.one2one_cv4 = copy.deepcopy(self.cv4)
        self.proto = Proto26(ch, ch[0], self.nm, nc)

    def forward(self, x):
        p = self.proto(x)
        if self.training:
            one2many, one2one = super()._forward_train(x)
            mc_one2many = [self.cv4[i](x[i]) for i in range(self.nl)]
            return one2many, one2one, mc_one2many, p
        return self._forward_inference_segment(x, p)

    def _forward_inference_segment(self, x, protos):
        shape = x[0].shape
        bs = shape[0]

        y = [torch.cat((self.one2one_cv2[i](x[i]), self.one2one_cv3[i](x[i])), 1) for i in range(self.nl)]

        if self.shape != shape:
            self.anchors, self.strides = (t.transpose(0, 1) for t in make_anchors(y, self.stride, 0.5))
            self.shape = shape

        pred = torch.cat([yi.view(bs, self.no, -1) for yi in y], 2)
        box, cls = pred.split((self.reg_max * 4, self.nc), 1)
        lt, rb = box.chunk(2, 1)
        a = self.anchors.unsqueeze(0)
        dbox = torch.cat((a - lt, a + rb), 1) * self.strides
        det_pred = torch.cat((dbox, cls.sigmoid()), 1).permute(0, 2, 1)

        mc_list = [self.cv4[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)]
        mc_all = torch.cat(mc_list, dim=2).permute(0, 2, 1)

        det, indices = self._postprocess(det_pred, return_indices=True)
        batch_idx = torch.arange(bs, device=det.device)[:, None].expand(-1, indices.shape[1])
        mc_selected = mc_all[batch_idx, indices]

        return det, mc_selected, protos
