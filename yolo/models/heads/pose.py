"""YOLOv26 pose estimation head."""

import copy
import torch
import torch.nn as nn
from ..common import Conv
from .detect import Detect, make_anchors


class Pose(Detect):
    def __init__(self, nc=1, kpt_shape=(17, 3), ch=()):
        super().__init__(nc, ch)
        self.kpt_shape = kpt_shape
        self.nk = kpt_shape[0] * kpt_shape[1]
        self.nk_sigma = kpt_shape[0] * 2
        c4 = max(85, ch[0] // 4)

        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3)) for x in ch)
        self.cv4_kpts = nn.ModuleList(nn.Conv2d(c4, self.nk, 1) for _ in ch)
        self.cv4_sigma = nn.ModuleList(nn.Conv2d(c4, self.nk_sigma, 1) for _ in ch)

        self.one2one_cv4 = copy.deepcopy(self.cv4)
        self.one2one_cv4_kpts = nn.ModuleList(nn.Conv2d(c4, self.nk, 1) for _ in ch)
        self.one2one_cv4_sigma = nn.ModuleList(nn.Conv2d(c4, self.nk_sigma, 1) for _ in ch)

    def forward(self, x):
        if self.training:
            return self._forward_train(x)
        return self._forward_inference(x)

    def _forward_train(self, x):
        one2many_det, one2one_det = super()._forward_train(x)

        kpt_features = [self.cv4[i](x[i]) for i in range(self.nl)]
        one2many_kpts = [self.cv4_kpts[i](kpt_features[i]) for i in range(self.nl)]
        one2many_sigma = [self.cv4_sigma[i](kpt_features[i]) for i in range(self.nl)]

        one2one_features = [self.one2one_cv4[i](x[i]) for i in range(self.nl)]
        one2one_kpts = [self.one2one_cv4_kpts[i](one2one_features[i]) for i in range(self.nl)]
        one2one_sigma = [self.one2one_cv4_sigma[i](one2one_features[i]) for i in range(self.nl)]

        return (one2many_det, one2many_kpts, one2many_sigma), (one2one_det, one2one_kpts, one2one_sigma)

    def _forward_inference(self, x):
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

        kpt_list = [self.one2one_cv4_kpts[i](self.one2one_cv4[i](x[i])).view(bs, self.nk, -1) for i in range(self.nl)]
        kpts_all = torch.cat(kpt_list, dim=2)
        kpts_decoded = self._decode_kpts(kpts_all, self.anchors, self.strides)

        det, indices = self._postprocess(det_pred, return_indices=True)
        batch_idx = torch.arange(bs, device=det.device)[:, None].expand(-1, indices.shape[1])
        kpts_selected = kpts_decoded[batch_idx, indices]

        return torch.cat([det, kpts_selected], dim=-1)

    def _decode_kpts(self, kpts, anchors, strides):
        bs, nk, n = kpts.shape
        kpts = kpts.clone().permute(0, 2, 1).view(bs, n, self.kpt_shape[0], self.kpt_shape[1])
        kpts[..., 0] = (kpts[..., 0] + anchors[0].view(1, -1, 1)) * strides.view(1, -1, 1)
        kpts[..., 1] = (kpts[..., 1] + anchors[1].view(1, -1, 1)) * strides.view(1, -1, 1)
        if self.kpt_shape[1] == 3:
            kpts[..., 2] = kpts[..., 2].sigmoid()
        return kpts.view(bs, n, -1)
