"""
Unit tests for YOLOv26 models.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from yolo import yolo_v26_n, yolo_v26_s, yolo_v26_m, yolo_v26_l, yolo_v26_x
from yolo.models import YOLO, YOLOClassify


class TestModelCreation:
    """Test model instantiation."""
    
    @pytest.mark.parametrize('model_fn', [yolo_v26_n, yolo_v26_s, yolo_v26_m, yolo_v26_l, yolo_v26_x])
    @pytest.mark.parametrize('task', ['detect', 'segment', 'pose', 'obb'])
    def test_model_creation(self, model_fn, task):
        """Test model can be created for all sizes and tasks."""
        nc = 80 if task in ['detect', 'segment'] else (1 if task == 'pose' else 15)
        model = model_fn(nc=nc, task=task)
        assert model is not None
        assert isinstance(model, YOLO)
    
    @pytest.mark.parametrize('model_fn', [yolo_v26_n, yolo_v26_s, yolo_v26_m, yolo_v26_l, yolo_v26_x])
    def test_classify_model_creation(self, model_fn):
        """Test classification model can be created."""
        model = model_fn(nc=1000, task='classify')
        assert model is not None
        assert isinstance(model, YOLOClassify)


class TestForwardPass:
    """Test forward pass."""
    
    def test_detect_forward_eval(self):
        """Test detection forward pass in eval mode."""
        model = yolo_v26_n(nc=80, task='detect')
        model.eval()
        
        x = torch.randn(1, 3, 640, 640)
        output = model(x)
        
        assert output is not None
        # In eval mode, should return tensor with detections
        assert output.shape[0] == 1  # batch size
        assert output.shape[-1] == 6  # x1, y1, x2, y2, score, class_id
    
    def test_detect_forward_train(self):
        """Test detection forward pass in training mode."""
        model = yolo_v26_n(nc=80, task='detect')
        model.train()
        
        x = torch.randn(1, 3, 640, 640)
        output = model(x)
        
        assert output is not None
        assert isinstance(output, tuple)
        # Training returns (one2many, one2one)
        one2many, one2one = output
        assert len(one2many) == 3  # 3 scales
        assert len(one2one) == 3
    
    def test_segment_forward(self):
        """Test segmentation forward pass."""
        model = yolo_v26_n(nc=80, task='segment')
        model.eval()
        
        x = torch.randn(1, 3, 640, 640)
        output = model(x)
        
        assert output is not None
        assert isinstance(output, tuple)
        # Returns (detections, mask_coeffs, prototypes)
        det, mc, proto = output
        assert det.shape[0] == 1
        assert proto.shape[0] == 1
    
    def test_pose_forward(self):
        """Test pose estimation forward pass."""
        model = yolo_v26_n(nc=1, task='pose')
        model.eval()
        
        x = torch.randn(1, 3, 640, 640)
        output = model(x)
        
        assert output is not None
        assert isinstance(output, tuple)
        # Returns (detections, keypoints)
        det, kpt = output
        assert det.shape[0] == 1
    
    def test_obb_forward(self):
        """Test OBB forward pass."""
        model = yolo_v26_n(nc=15, task='obb')
        model.eval()
        
        x = torch.randn(1, 3, 640, 640)
        output = model(x)
        
        assert output is not None
        assert isinstance(output, tuple)
        # Returns (detections, angles)
        det, angle = output
        assert det.shape[0] == 1
    
    def test_classify_forward(self):
        """Test classification forward pass."""
        model = yolo_v26_n(nc=1000, task='classify')
        model.eval()
        
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        
        assert output is not None
        assert output.shape == (1, 1000)


class TestModelFuse:
    """Test model fusion."""
    
    def test_fuse_detect(self):
        """Test fusion for detection model."""
        model = yolo_v26_n(nc=80, task='detect')
        model.eval()
        
        x = torch.randn(1, 3, 640, 640)
        out_before = model(x)
        
        model = model.fuse()
        out_after = model(x)
        
        # Outputs should be close
        assert torch.allclose(out_before, out_after, atol=1e-4)
    
    def test_fuse_classify(self):
        """Test fusion for classification model."""
        model = yolo_v26_n(nc=1000, task='classify')
        model.eval()
        
        x = torch.randn(1, 3, 224, 224)
        out_before = model(x)
        
        model = model.fuse()
        out_after = model(x)
        
        assert torch.allclose(out_before, out_after, atol=1e-4)


class TestModelSize:
    """Test model parameter counts."""
    
    @pytest.mark.parametrize('model_fn,expected_range', [
        (yolo_v26_n, (2_000_000, 4_000_000)),
        (yolo_v26_s, (8_000_000, 15_000_000)),
    ])
    def test_parameter_count(self, model_fn, expected_range):
        """Test that parameter counts are in expected range."""
        model = model_fn(nc=80, task='detect')
        num_params = sum(p.numel() for p in model.parameters())
        
        assert expected_range[0] < num_params < expected_range[1], \
            f"Expected {expected_range[0]}-{expected_range[1]} params, got {num_params}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
