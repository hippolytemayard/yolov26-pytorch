"""YOLOv26 heads."""

from .detect import Detect, make_anchors
from .segment import Segment
from .pose import Pose
from .obb import OBB
from .classify import Classify

__all__ = ["Detect", "Segment", "Pose", "OBB", "Classify", "make_anchors"]
