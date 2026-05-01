"""Heuristic confidence maps for metric Depth Anything V2 output."""

from __future__ import annotations

import cv2
import numpy as np


def compute_depth_confidence(
    depth: np.ndarray,
    *,
    max_depth: float,
    prev_depth: np.ndarray | None = None,
    gradient_alpha: float = 8.0,
    temporal_alpha: float = 4.0,
    clip_margin: float = 0.98,
    min_confidence: float = 0.05,
) -> np.ndarray:
    """Return a 32FC1 confidence map in [0, 1] for a metric depth image.

    The cues are intentionally model-agnostic so cached and online DAV2 runs
    produce comparable uncertainty: local relative depth gradient, temporal
    depth flicker, invalid pixels, and max-depth clipping.
    """
    depth = depth.astype(np.float32, copy=False)
    eps = np.float32(1e-3)
    finite = np.isfinite(depth)
    valid = finite & (depth > eps)

    safe_depth = np.where(valid, depth, eps).astype(np.float32, copy=False)
    grad_x = cv2.Sobel(safe_depth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(safe_depth, cv2.CV_32F, 0, 1, ksize=3)
    rel_grad = np.sqrt(grad_x * grad_x + grad_y * grad_y) / np.maximum(safe_depth, eps)
    confidence = np.exp(-float(gradient_alpha) * rel_grad)

    if prev_depth is not None and prev_depth.shape == depth.shape:
        prev = prev_depth.astype(np.float32, copy=False)
        prev_valid = np.isfinite(prev) & (prev > eps)
        temporal = np.abs(depth - prev) / np.maximum(safe_depth, eps)
        temporal = np.where(valid & prev_valid, temporal, 0.0)
        confidence *= np.exp(-float(temporal_alpha) * temporal)

    if max_depth > 0.0 and clip_margin > 0.0:
        clipped = valid & (depth >= float(max_depth) * float(clip_margin))
        confidence = np.where(clipped, confidence * 0.25, confidence)

    confidence = np.where(valid, confidence, 0.0)
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, float(min_confidence), 1.0)
    confidence = np.where(valid, confidence, 0.0)
    return confidence.astype(np.float32, copy=False)
