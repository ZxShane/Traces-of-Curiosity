#!/usr/bin/env python3
"""Jetson vision compatibility helpers with no ROS dependency."""

import torch
import torchvision


def _pure_torch_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    x1, y1, x2, y2 = boxes.unbind(dim=1)
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        index = order[0]
        keep.append(index)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(x1[index], x1[rest])
        yy1 = torch.maximum(y1[index], y1[rest])
        xx2 = torch.minimum(x2[index], x2[rest])
        yy2 = torch.minimum(y2[index], y2[rest])
        intersection = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        union = areas[index] + areas[rest] - intersection
        iou = intersection / union.clamp(min=1e-7)
        order = rest[iou <= iou_threshold]
    return torch.stack(keep).to(dtype=torch.long, device=boxes.device)


def ensure_torchvision_nms() -> bool:
    """Install a pure PyTorch NMS fallback for incomplete Jetson wheels."""
    try:
        boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.5, 0.5, 2.5, 2.5]])
        scores = torch.tensor([0.9, 0.8])
        torchvision.ops.nms(boxes, scores, 0.5)
        return False
    except (RuntimeError, NotImplementedError):
        torchvision.ops.nms = _pure_torch_nms
        return True
