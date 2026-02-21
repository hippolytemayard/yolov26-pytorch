"""YOLOv26 detection head."""

import copy
import math
import torch
import torch.nn as nn
from ..common import Conv, DWConv


def make_anchors(feats, strides, grid_cell_offset=0.5):
    anchor_points, stride_tensor = [], []
    dtype, device = feats[0].dtype, feats[0].device
    for i, stride in enumerate(strides):
        _, _, h, w = feats[i].shape
        sx = torch.arange(w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing='ij')
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


class Detect(nn.Module):
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)
    max_det = 300

    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 1
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        c2 = max(16, ch[0] // 4, self.reg_max * 4)
        c3 = max(ch[0], min(self.nc, 100))

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1))
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1)
            ) for x in ch
        )
        self.one2one_cv2 = copy.deepcopy(self.cv2)
        self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward(self, x):
        if self.training:
            return self._forward_train(x)
        return self._forward_inference(x)

    def _forward_train(self, x):
        one2many = [torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1) for i in range(self.nl)]
        one2one = [torch.cat((self.one2one_cv2[i](x[i]), self.one2one_cv3[i](x[i])), 1) for i in range(self.nl)]
        return one2many, one2one

    def _forward_inference(self, x):
        shape = x[0].shape
        y = [torch.cat((self.one2one_cv2[i](x[i]), self.one2one_cv3[i](x[i])), 1) for i in range(self.nl)]

        if self.shape != shape:
            self.anchors, self.strides = (t.transpose(0, 1) for t in make_anchors(y, self.stride, 0.5))
            self.shape = shape

        pred = torch.cat([yi.view(shape[0], self.no, -1) for yi in y], 2)
        box, cls = pred.split((self.reg_max * 4, self.nc), 1)
        lt, rb = box.chunk(2, 1)
        a = self.anchors.unsqueeze(0)
        dbox = torch.cat((a - lt, a + rb), 1) * self.strides
        y = torch.cat((dbox, cls.sigmoid()), 1)
        return self._postprocess(y.permute(0, 2, 1))

    def _postprocess(self, preds, return_indices=False):
        batch_size, num_anchors, _ = preds.shape
        boxes, scores = preds.split([4, self.nc], dim=-1)
        max_det = self.max_det if self.export else min(self.max_det, num_anchors)

        max_scores, _ = scores.max(dim=-1)
        topk_indices = max_scores.topk(max_det, dim=-1).indices

        batch_idx = torch.arange(batch_size, device=preds.device)[:, None].expand(-1, max_det)
        topk_boxes = boxes[batch_idx, topk_indices]
        topk_scores = scores[batch_idx, topk_indices]
        topk_max_scores, topk_class_indices = topk_scores.max(dim=-1)

        result = torch.cat([
            topk_boxes,
            topk_max_scores.unsqueeze(-1),
            topk_class_indices.float().unsqueeze(-1)
        ], dim=-1)

        return (result, topk_indices) if return_indices else result

    def bias_init(self):
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)
        for a, b, s in zip(self.one2one_cv2, self.one2one_cv3, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)
