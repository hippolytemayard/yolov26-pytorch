#!/usr/bin/env python3
"""YOLOv26 inference."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from yolo import yolo_v26_n, yolo_v26_s, yolo_v26_m, yolo_v26_l, yolo_v26_x


COCO_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

COLORS = np.random.default_rng(42).uniform(0, 255, size=(len(COCO_NAMES), 3))

SKELETON = [
    [16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13],
    [6, 7], [6, 8], [7, 9], [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
    [2, 4], [3, 5], [4, 6], [5, 7]
]

POSE_COLORS = [
    (255, 128, 0), (255, 153, 51), (255, 178, 102), (230, 230, 0), (255, 153, 255),
    (153, 204, 255), (255, 102, 255), (255, 51, 255), (102, 178, 255), (51, 153, 255),
    (255, 153, 153), (255, 102, 102), (255, 51, 51), (153, 255, 153), (102, 255, 102),
    (51, 255, 51), (0, 255, 0), (0, 0, 255), (255, 0, 0)
]

INSTANCE_COLORS = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29), (207, 210, 49),
    (72, 249, 10), (146, 204, 23), (61, 219, 134), (26, 147, 52), (0, 212, 187),
    (44, 153, 168), (0, 194, 255), (52, 69, 147), (100, 115, 255), (0, 24, 236),
    (132, 56, 255), (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


def letterbox(image, target_size=640):
    h, w = image.shape[:2]
    ratio = target_size / max(h, w)
    new_w, new_h = int(w * ratio), int(h * ratio)
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    pad_w, pad_h = (target_size - new_w) / 2, (target_size - new_h) / 2
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)), ratio, (pad_w, pad_h)


def scale_boxes(boxes, orig_shape, ratio, pad):
    boxes = boxes.copy()
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad[0]) / ratio, 0, orig_shape[1])
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad[1]) / ratio, 0, orig_shape[0])
    return boxes


class YOLOPredictor:
    def __init__(self, weights, task='detect', device='auto', input_size=640, conf_threshold=0.25, class_names=None):
        self.task = task
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.class_names = class_names or COCO_NAMES
        self.device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else device if device != 'auto' else 'cpu')

        print(f"Loading {weights}")
        self.model = self._load_model(weights)
        self.model.to(self.device).eval()
        print(f"Model loaded on {self.device}")

    def _load_model(self, weights):
        ckpt = torch.load(weights, map_location='cpu', weights_only=False)
        task = ckpt.get('task', self.task)
        nc = ckpt.get('nc', 80)

        name = Path(weights).stem.lower()
        model_fn = {
            'n': yolo_v26_n, 's': yolo_v26_s, 'm': yolo_v26_m, 'l': yolo_v26_l, 'x': yolo_v26_x
        }.get(next((c for c in 'nslmx' if f'26{c}' in name), 'n'), yolo_v26_n)

        model = model_fn(nc=nc, task=task)
        state = ckpt.get('model', ckpt)
        if isinstance(state, torch.nn.Module):
            state = state.state_dict()
        model.load_state_dict(state, strict=False)
        return model.fuse()

    def preprocess(self, image):
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_resized, ratio, pad = letterbox(img_rgb, self.input_size)
        tensor = torch.from_numpy(img_resized.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0)
        return tensor, ratio, pad

    @torch.no_grad()
    def predict(self, image):
        orig_shape = image.shape[:2]
        tensor, ratio, pad = self.preprocess(image)
        outputs = self.model(tensor.to(self.device))

        result = {'detections': [], 'masks': None}

        if self.task == 'segment' and isinstance(outputs, tuple) and len(outputs) >= 3:
            det_out, mask_coeffs, protos = outputs
        else:
            det_out = outputs[0] if isinstance(outputs, tuple) else outputs
            mask_coeffs, protos = None, None

        if det_out is None or len(det_out) == 0:
            return result

        det_out = det_out[0].cpu().numpy()
        mask = det_out[:, 4] > self.conf_threshold
        det_indices = np.where(mask)[0]
        det_out = det_out[mask]

        if len(det_out) == 0:
            return result

        boxes_input = det_out[:, :4].copy()
        det_out[:, :4] = scale_boxes(det_out[:, :4], orig_shape, ratio, pad)

        for i, (det, orig_idx) in enumerate(zip(det_out, det_indices)):
            class_id = int(det[5])
            detection = {
                'bbox': det[:4].tolist(),
                'score': float(det[4]),
                'class_id': class_id,
                'class_name': self.class_names[class_id] if class_id < len(self.class_names) else f'class_{class_id}',
                'index': i,
                'orig_index': orig_idx,
            }
            if self.task == 'pose' and len(det) > 6:
                kpts = det[6:].reshape(-1, 3)
                kpts[:, 0] = (kpts[:, 0] - pad[0]) / ratio
                kpts[:, 1] = (kpts[:, 1] - pad[1]) / ratio
                detection['keypoints'] = kpts
            result['detections'].append(detection)

        if self.task == 'segment' and mask_coeffs is not None and protos is not None:
            result['masks'] = self._process_masks(mask_coeffs, protos, det_indices, orig_shape, ratio, pad, boxes_input)

        return result

    def _process_masks(self, mask_coeffs, protos, det_indices, orig_shape, ratio, pad, boxes_input):
        protos = protos[0].cpu().numpy()
        mask_coeffs = mask_coeffs[0].cpu().numpy()
        proto_h, proto_w = protos.shape[1:3]
        protos_flat = protos.reshape(protos.shape[0], -1)

        masks = []
        for i, idx in enumerate(det_indices):
            if idx >= mask_coeffs.shape[0] or i >= len(boxes_input):
                masks.append(np.zeros(orig_shape[:2], dtype=np.uint8))
                continue

            mask = 1 / (1 + np.exp(-np.dot(mask_coeffs[idx], protos_flat).reshape(proto_h, proto_w)))

            box = boxes_input[i]
            scale = proto_w / self.input_size
            px1, py1 = int(max(0, box[0] * scale)), int(max(0, box[1] * scale))
            px2, py2 = int(min(proto_w, box[2] * scale)), int(min(proto_h, box[3] * scale))

            mask_cropped = np.zeros_like(mask)
            if py2 > py1 and px2 > px1:
                mask_cropped[py1:py2, px1:px2] = mask[py1:py2, px1:px2]

            mask_up = cv2.resize(mask_cropped, (self.input_size, self.input_size))
            pad_w, pad_h = int(pad[0]), int(pad[1])
            unpad_h = self.input_size - 2 * pad_h if pad_h > 0 else self.input_size
            unpad_w = self.input_size - 2 * pad_w if pad_w > 0 else self.input_size
            mask_unpad = mask_up[pad_h:pad_h + unpad_h, pad_w:pad_w + unpad_w]
            mask_final = cv2.resize(mask_unpad, (orig_shape[1], orig_shape[0]))
            masks.append((mask_final > 0.5).astype(np.uint8))

        return masks

    def draw_results(self, image, result):
        image = image.copy()
        detections = result['detections']
        masks = result.get('masks')

        if masks and self.task == 'segment':
            mask_areas = sorted(enumerate(masks), key=lambda x: x[1].sum(), reverse=True)
            img_area = image.shape[0] * image.shape[1]
            for idx, mask in mask_areas:
                if mask.sum() > img_area * 0.4:
                    continue
                if mask.sum() > 0:
                    color = INSTANCE_COLORS[idx % len(INSTANCE_COLORS)]
                    image[mask > 0] = (image[mask > 0] * 0.4 + np.array(color) * 0.6).astype(np.uint8)

        if self.task == 'pose':
            for det in detections:
                if 'keypoints' not in det:
                    continue
                kpts = det['keypoints']
                for i, (start, end) in enumerate(SKELETON):
                    if start - 1 < len(kpts) and end - 1 < len(kpts):
                        x1, y1, c1 = kpts[start - 1]
                        x2, y2, c2 = kpts[end - 1]
                        if c1 > 0.5 and c2 > 0.5:
                            cv2.line(image, (int(x1), int(y1)), (int(x2), int(y2)), POSE_COLORS[i % len(POSE_COLORS)], 2)
                for x, y, conf in kpts:
                    if conf > 0.5:
                        cv2.circle(image, (int(x), int(y)), 4, (0, 255, 255), -1)
                        cv2.circle(image, (int(x), int(y)), 5, (0, 0, 0), 1)

        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            color = tuple(map(int, COLORS[det['class_id'] % len(COLORS)]))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class_name']}: {det['score']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
            cv2.putText(image, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return image


def main():
    parser = argparse.ArgumentParser(description='YOLOv26 Inference')
    parser.add_argument('--source', '-s', required=True)
    parser.add_argument('--weights', '-w', required=True)
    parser.add_argument('--task', '-t', default='detect', choices=['detect', 'segment', 'pose', 'obb'])
    parser.add_argument('--output', '-o', default=None)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()

    predictor = YOLOPredictor(args.weights, args.task, args.device, args.size, args.conf)
    
    image = cv2.imread(args.source)
    if image is None:
        print(f"Error: Could not read {args.source}")
        return

    start = time.time()
    result = predictor.predict(image)
    print(f"Found {len(result['detections'])} objects in {(time.time() - start) * 1000:.1f}ms")
    for det in result['detections']:
        print(f"  {det['class_name']}: {det['score']:.2f}")

    output = args.output or f"{Path(args.source).stem}_result.jpg"
    cv2.imwrite(output, predictor.draw_results(image, result))
    print(f"Saved to {output}")

    if args.show:
        cv2.imshow('YOLOv26', predictor.draw_results(image, result))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
