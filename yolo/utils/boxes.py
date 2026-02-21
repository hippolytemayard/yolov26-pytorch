"""Box utilities."""

import numpy as np
import torch


def wh2xy(boxes):
    """[cx, cy, w, h] -> [x1, y1, x2, y2]"""
    x, y, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    stack = np.stack if isinstance(boxes, np.ndarray) else torch.stack
    return stack([x - w/2, y - h/2, x + w/2, y + h/2], axis=-1 if isinstance(boxes, np.ndarray) else -1)


def xy2wh(boxes):
    """[x1, y1, x2, y2] -> [cx, cy, w, h]"""
    x1, y1, x2, y2 = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    stack = np.stack if isinstance(boxes, np.ndarray) else torch.stack
    return stack([(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1], axis=-1 if isinstance(boxes, np.ndarray) else -1)


def letterbox(image, target_size=640, color=(114, 114, 114), auto=False, scaleup=True, stride=32):
    """Resize with letterbox padding."""
    h, w = image.shape[:2]
    ratio = target_size / max(h, w)
    if not scaleup:
        ratio = min(ratio, 1.0)
    
    new_w, new_h = int(w * ratio), int(h * ratio)
    dw, dh = target_size - new_w, target_size - new_h
    
    if auto:
        dw, dh = dw % stride, dh % stride
    dw, dh = dw / 2, dh / 2

    if ratio != 1.0:
        import cv2
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    import cv2
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color), ratio, (dw, dh)


def scale_boxes(boxes, orig_shape, ratio, pad):
    """Scale boxes from model input to original image."""
    boxes = boxes.copy()
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad[0]) / ratio, 0, orig_shape[1])
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad[1]) / ratio, 0, orig_shape[0])
    return boxes


def box_iou(box1, box2):
    """IoU between two box sets."""
    lt = torch.max(box1[:, None, :2], box2[None, :, :2])
    rb = torch.min(box1[:, None, 2:], box2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-7)


def nms(prediction, conf_thres=0.25, iou_thres=0.45, max_det=300, classes=None):
    """Non-Maximum Suppression."""
    batch_size = prediction.shape[0]
    output = [torch.zeros((0, 6), device=prediction.device)] * batch_size

    for xi, x in enumerate(prediction):
        if x.shape[-1] == 6:
            mask = x[:, 4] > conf_thres
            x = x[mask]
            if x.shape[0] == 0:
                continue
            if classes is not None:
                x = x[torch.isin(x[:, 5], torch.tensor(classes, device=x.device))]
            output[xi] = x[x[:, 4].argsort(descending=True)[:max_det]]
        else:
            conf = x[:, 4]
            mask = conf > conf_thres
            x, conf = x[mask], conf[mask]
            if x.shape[0] == 0:
                continue
            cls_conf, cls_pred = x[:, 5:].max(1)
            conf = conf * cls_conf
            mask = conf > conf_thres
            x, conf, cls_pred = x[mask], conf[mask], cls_pred[mask]
            if x.shape[0] == 0:
                continue
            if classes is not None:
                mask = torch.isin(cls_pred, torch.tensor(classes, device=x.device))
                x, conf, cls_pred = x[mask], conf[mask], cls_pred[mask]
            det = torch.cat([x[:, :4], conf.unsqueeze(1), cls_pred.float().unsqueeze(1)], dim=1)
            output[xi] = det[det[:, 4].argsort(descending=True)[:max_det]]

    return output
