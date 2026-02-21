"""Data augmentations."""

import math
import random
import cv2
import numpy as np


def letterbox(image, target_size=640, color=(114, 114, 114), auto=False, scale_fill=False, scale_up=True, stride=32):
    """Resize with letterbox padding."""
    shape = image.shape[:2]
    r = min(target_size / shape[0], target_size / shape[1])
    if not scale_up:
        r = min(r, 1.0)

    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = target_size - new_unpad[0], target_size - new_unpad[1]

    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scale_fill:
        dw, dh = 0.0, 0.0
        new_unpad = (target_size, target_size)
        r = target_size / shape[1], target_size / shape[0]

    dw, dh = dw / 2, dh / 2

    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return image, (r, r), (dw, dh)


def augment_hsv(image, hue_gain=0.015, sat_gain=0.7, val_gain=0.4):
    """HSV color-space augmentation (in-place)."""
    if not (hue_gain or sat_gain or val_gain):
        return
    
    r = np.random.uniform(-1, 1, 3) * [hue_gain, sat_gain, val_gain] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    dtype = image.dtype

    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x * r[0]) % 180).astype(dtype)
    lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
    lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

    hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR, dst=image)


def random_perspective(image, labels, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, border=(0, 0)):
    """Random perspective transformation."""
    height = image.shape[0] + border[0] * 2
    width = image.shape[1] + border[1] * 2

    C = np.eye(3)
    C[0, 2] = -image.shape[1] / 2
    C[1, 2] = -image.shape[0] / 2

    R = np.eye(3)
    a = random.uniform(-degrees, degrees)
    s = random.uniform(1 - scale, 1 + scale)
    R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)

    S = np.eye(3)
    S[0, 1] = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    S[1, 0] = math.tan(random.uniform(-shear, shear) * math.pi / 180)

    T = np.eye(3)
    T[0, 2] = random.uniform(0.5 - translate, 0.5 + translate) * width
    T[1, 2] = random.uniform(0.5 - translate, 0.5 + translate) * height

    M = T @ S @ R @ C

    if (border[0] != 0) or (border[1] != 0) or (M != np.eye(3)).any():
        image = cv2.warpAffine(image, M[:2], dsize=(width, height), borderValue=(114, 114, 114))

    n = len(labels)
    if n:
        xy = np.ones((n * 4, 3))
        xy[:, :2] = labels[:, [1, 2, 3, 4, 1, 4, 3, 2]].reshape(n * 4, 2)
        xy = xy @ M.T
        xy = xy[:, :2].reshape(n, 8)

        x, y = xy[:, [0, 2, 4, 6]], xy[:, [1, 3, 5, 7]]
        new = np.concatenate((x.min(1), y.min(1), x.max(1), y.max(1))).reshape(4, n).T
        new[:, [0, 2]] = new[:, [0, 2]].clip(0, width)
        new[:, [1, 3]] = new[:, [1, 3]].clip(0, height)

        indices = _box_candidates(labels[:, 1:5].T * s, new.T)
        labels = labels[indices]
        labels[:, 1:5] = new[indices]

    return image, labels


def _box_candidates(box1, box2, wh_thr=2, ar_thr=100, area_thr=0.1):
    w1, h1 = box1[2] - box1[0], box1[3] - box1[1]
    w2, h2 = box2[2] - box2[0], box2[3] - box2[1]
    ar = np.maximum(w2 / (h2 + 1e-16), h2 / (w2 + 1e-16))
    return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + 1e-16) > area_thr) & (ar < ar_thr)


def mosaic(images, labels_list, target_size=640):
    """Mosaic augmentation combining 4 images."""
    assert len(images) == 4
    s = target_size
    mosaic_img = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
    xc, yc = int(random.uniform(s * 0.5, s * 1.5)), int(random.uniform(s * 0.5, s * 1.5))
    labels4 = []

    for i, (img, labels) in enumerate(zip(images, labels_list)):
        h, w = img.shape[:2]
        if i == 0:
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif i == 1:
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif i == 2:
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        else:
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

        mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        pad_w, pad_h = x1a - x1b, y1a - y1b

        if len(labels):
            labels = labels.copy()
            labels[:, 1] = labels[:, 1] * w + pad_w
            labels[:, 2] = labels[:, 2] * h + pad_h
            labels[:, 3] = labels[:, 3] * w + pad_w
            labels[:, 4] = labels[:, 4] * h + pad_h
            labels4.append(labels)

    labels4 = np.concatenate(labels4, 0) if labels4 else np.zeros((0, 5))
    labels4[:, 1:5] = np.clip(labels4[:, 1:5], 0, s * 2)
    return mosaic_img, labels4


def mixup(image1, labels1, image2, labels2, alpha=32.0, beta=32.0):
    """MixUp augmentation (https://arxiv.org/abs/1710.09412)."""
    r = np.random.beta(alpha, beta)
    image = (image1 * r + image2 * (1 - r)).astype(np.uint8)
    return image, np.concatenate((labels1, labels2), 0)
