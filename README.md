# YOLOv26-PyTorch

A clean, modular PyTorch implementation of YOLOv26 supporting all five vision tasks: Object Detection, Instance Segmentation, Pose Estimation, Oriented Bounding Boxes (OBB), and Image Classification.

<p align="center">
  <img src="data/results/detect.jpg" width="32%" alt="Detection"/>
  <img src="data/results/segment.jpg" width="32%" alt="Segmentation"/>
  <img src="data/results/pose.jpg" width="32%" alt="Pose"/>
</p>

## Overview

This repository provides a standalone PyTorch implementation of the YOLOv26 architecture, independent of the Ultralytics framework. The codebase is designed to be readable, modular, and suitable for research and educational purposes.

### Key Features

- **Multi-task support**: Detection, Segmentation, Pose, OBB, Classification
- **End-to-end inference**: NMS-free design using one-to-one matching
- **Modular architecture**: Clean separation of backbone, neck, and task-specific heads
- **Pre-trained weights**: All model sizes (N, S, M, L, X) for all tasks

### Architecture

YOLOv26 introduces several architectural improvements:

- **Backbone**: CSPDarknet with C3k2 blocks and Partial Self-Attention (PSA)
- **Neck**: Feature Pyramid Network (FPN) with bottom-up and top-down pathways
- **Head**: Task-specific decoupled heads with dual-branch design (one2many/one2one)

## Installation

```bash
git clone https://github.com/your-username/yolov26-pytorch.git
cd yolov26-pytorch
pip install -e .
```

### Requirements

- Python >= 3.8
- PyTorch >= 2.0
- OpenCV, NumPy

## Pre-trained Weights

Pre-trained weights are available on [Google Drive](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link).

Download and place them in the `weights/` directory.

### Object Detection (COCO)

| Model | Params | FLOPs | mAP<sup>val</sup> | Weights |
|:------|:------:|:-----:|:-----------------:|:-------:|
| YOLOv26-N | 2.7M | 7.8G | 40.2 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-S | 9.6M | 24.4G | 47.6 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-M | 20.0M | 60.5G | 52.3 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-L | 43.0M | 138.9G | 54.7 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-X | 68.0M | 222.3G | 55.6 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |

### Instance Segmentation (COCO)

| Model | Params | mAP<sup>box</sup> | mAP<sup>mask</sup> | Weights |
|:------|:------:|:-----------------:|:------------------:|:-------:|
| YOLOv26-N-seg | 3.4M | 38.2 | 31.6 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-S-seg | 11.0M | 45.4 | 37.3 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-M-seg | 22.0M | 50.5 | 41.3 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-L-seg | 46.0M | 52.8 | 43.0 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-X-seg | 72.0M | 53.9 | 43.8 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |

### Pose Estimation (COCO-Pose)

| Model | Params | mAP<sup>pose</sup> | Weights |
|:------|:------:|:------------------:|:-------:|
| YOLOv26-N-pose | 3.5M | 52.7 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-S-pose | 12.0M | 63.3 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-M-pose | 24.0M | 68.4 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-L-pose | 49.0M | 70.6 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-X-pose | 77.0M | 71.3 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |

### Oriented Bounding Box (DOTA-v1)

| Model | Params | mAP<sup>OBB</sup> | Weights |
|:------|:------:|:-----------------:|:-------:|
| YOLOv26-N-obb | 2.8M | 78.0 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-S-obb | 9.9M | 80.4 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-M-obb | 21.0M | 81.5 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-L-obb | 44.0M | 82.0 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-X-obb | 69.0M | 82.2 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |

### Image Classification (ImageNet-1K)

| Model | Params | Top-1 | Top-5 | Weights |
|:------|:------:|:-----:|:-----:|:-------:|
| YOLOv26-N-cls | 3.5M | 73.0 | 91.2 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-S-cls | 8.1M | 78.0 | 93.8 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-M-cls | 14.0M | 80.4 | 95.0 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-L-cls | 34.0M | 82.1 | 95.8 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |
| YOLOv26-X-cls | 72.0M | 82.8 | 96.1 | [download](https://drive.google.com/drive/folders/1YxxGTsGIwnRukyLuP8YX1kHKFvJI84ia?usp=drive_link) |

> **Note**: Weights are converted from the official [Ultralytics YOLOv26](https://docs.ultralytics.com/models/yolo26/) release. Performance metrics are reported from the original publication.

## Inference

### Command Line

```bash
# Object Detection
python scripts/inference.py \
    --source path/to/image.jpg \
    --weights weights/yolo26s.pt \
    --task detect \
    --output results/

# Instance Segmentation
python scripts/inference.py \
    --source path/to/image.jpg \
    --weights weights/yolo26s-seg.pt \
    --task segment \
    --output results/

# Pose Estimation
python scripts/inference.py \
    --source path/to/image.jpg \
    --weights weights/yolo26s-pose.pt \
    --task pose \
    --output results/

# Oriented Bounding Box
python scripts/inference.py \
    --source path/to/image.jpg \
    --weights weights/yolo26s-obb.pt \
    --task obb \
    --output results/
```

### Python API

```python
import torch
from yolo import yolo_v26_s

# Load model
model = yolo_v26_s(nc=80, task='detect')
checkpoint = torch.load('weights/yolo26s.pt', map_location='cpu')
model.load_state_dict(checkpoint['model'], strict=False)
model.eval()

# Inference
img = torch.randn(1, 3, 640, 640)
with torch.no_grad():
    detections = model(img)

# detections: [batch, max_det, 6] where 6 = [x1, y1, x2, y2, conf, class]
```

### Using the Predictor Class

```python
from scripts.inference import YOLOPredictor
import cv2

predictor = YOLOPredictor(
    weights='weights/yolo26s-seg.pt',
    task='segment',
    conf_threshold=0.25
)

image = cv2.imread('image.jpg')
result = predictor.predict(image)

# Draw and save results
output = predictor.draw_results(image, result)
cv2.imwrite('output.jpg', output)
```

## Project Structure

```
yolov26-pytorch/
├── yolo/
│   ├── __init__.py
│   └── models/
│       ├── common.py      # Conv, C3k2, SPPF, PSA, Proto26
│       ├── backbone.py    # CSPDarknet backbone
│       ├── neck.py        # FPN neck
│       ├── yolo.py        # Main YOLO model
│       └── heads/
│           ├── detect.py  # Detection head
│           ├── segment.py # Segmentation head
│           ├── pose.py    # Pose estimation head
│           ├── obb.py     # Oriented bbox head
│           └── classify.py# Classification head
├── scripts/
│   ├── inference.py       # Inference script
│   └── transfer_weights.py# Weight conversion
├── weights/               # Model weights
└── data/                  # Sample images
```

## Roadmap

- [x] Inference pipeline for all 5 tasks
- [x] Pre-trained weight conversion
- [ ] Training scripts with data augmentation
- [ ] ONNX and TensorRT export
- [ ] Video inference support

## References

- [Ultralytics YOLOv26](https://docs.ultralytics.com/models/yolo26/)
- [YOLO Series](https://github.com/ultralytics/ultralytics)

## License

This project is released under the MIT License.

## Citation

If you use this implementation in your research, please cite:

```bibtex
@software{yolov26_pytorch,
  title={YOLOv26-PyTorch: A Clean Implementation of YOLOv26},
  year={2026},
  url={https://github.com/your-username/yolov26-pytorch}
}
```
