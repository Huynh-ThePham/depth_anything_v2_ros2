#!/usr/bin/env python3
"""Build an offline Depth Anything V2 metric-depth cache from a ROS 2 bag."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import time

import cv2
from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import torch

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import rosbag2_py

from depth_anything_v2.metric_depth.depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2_ros2.confidence import compute_depth_confidence


def _configure_torch_runtime() -> None:
    """If DAV2_DISABLE_CUDNN=1|true|yes, disable cuDNN (CUDA convolutions still run)."""
    flag = os.environ.get("DAV2_DISABLE_CUDNN", "").lower()
    if flag in ("1", "true", "yes"):
        torch.backends.cudnn.enabled = False


MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}


def bag_uri(path: Path) -> str:
    path = path.expanduser().resolve()
    if path.is_file() and path.suffix == '.db3':
        return str(path.parent)
    return str(path)


def stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def image_to_bgr(bridge: CvBridge, msg):
    try:
        return bridge.imgmsg_to_cv2(msg, 'bgr8')
    except CvBridgeError:
        image = bridge.imgmsg_to_cv2(msg, 'passthrough')
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if msg.encoding.lower() == 'rgb8':
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image


def load_model(model_file: Path, encoder: str, max_depth: float, device: str):
    if encoder not in MODEL_CONFIGS:
        raise ValueError(f'unsupported encoder: {encoder}')
    if device != 'cpu' and not torch.cuda.is_available():
        print(f'[dav2-cache] requested {device}, but CUDA is unavailable; using cpu')
        device = 'cpu'
    model = DepthAnythingV2(**MODEL_CONFIGS[encoder], max_depth=max_depth)
    model.load_state_dict(torch.load(str(model_file), map_location=device))
    model.to(device).eval()
    return model, device


def main() -> int:
    _configure_torch_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag', type=Path, required=True, help='ROS 2 bag directory or .db3 file')
    parser.add_argument('--image-topic', required=True, help='RGB image topic to cache')
    parser.add_argument('--output-dir', type=Path, required=True, help='Output cache directory')
    parser.add_argument('--model-file', type=Path, required=True, help='Metric DAV2 checkpoint')
    parser.add_argument('--encoder', choices=sorted(MODEL_CONFIGS), default='vits')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-depth', type=float, default=80.0)
    parser.add_argument('--confidence-gradient-alpha', type=float, default=8.0)
    parser.add_argument('--confidence-temporal-alpha', type=float, default=4.0)
    parser.add_argument('--confidence-min', type=float, default=0.05)
    parser.add_argument('--limit', type=int, default=0, help='Stop after N images; 0 means all')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    depth_dir = args.output_dir / 'depth'
    depth_dir.mkdir(parents=True, exist_ok=True)
    confidence_dir = args.output_dir / 'confidence'
    confidence_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / 'manifest.csv'

    if manifest_path.exists() and not args.overwrite:
        print(f'error: {manifest_path} exists; pass --overwrite to replace it', file=sys.stderr)
        return 2

    model, device = load_model(args.model_file.expanduser(), args.encoder, args.max_depth, args.device)
    bridge = CvBridge()

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag_uri(args.bag), storage_id='sqlite3'),
        rosbag2_py.ConverterOptions('', ''),
    )
    topics = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if args.image_topic not in topics:
        print(f'error: topic {args.image_topic} not in bag. Available topics:', file=sys.stderr)
        for name in sorted(topics):
            print(f'  {name} ({topics[name]})', file=sys.stderr)
        return 1
    msg_type = get_message(topics[args.image_topic])

    rows = 0
    with manifest_path.open('w', newline='') as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow([
            'timestamp', 'stamp_sec', 'stamp_nanosec', 'depth_file', 'confidence_file', 'width', 'height',
            'encoder', 'device', 'max_depth', 'inference_ms',
            'confidence_mean', 'confidence_min'
        ])

        prev_depth = None
        with torch.no_grad():
            while reader.has_next():
                topic, data, _bag_time = reader.read_next()
                if topic != args.image_topic:
                    continue

                msg = deserialize_message(data, msg_type)
                stamp = stamp_to_sec(msg.header.stamp)
                image = image_to_bgr(bridge, msg)

                start = time.time()
                depth = model.infer_image(image)
                if device.startswith('cuda') and torch.cuda.is_available():
                    torch.cuda.synchronize()
                inference_ms = (time.time() - start) * 1000.0

                depth = np.clip(depth, 0.0, args.max_depth).astype(np.float32)
                confidence = compute_depth_confidence(
                    depth,
                    max_depth=args.max_depth,
                    prev_depth=prev_depth,
                    gradient_alpha=args.confidence_gradient_alpha,
                    temporal_alpha=args.confidence_temporal_alpha,
                    min_confidence=args.confidence_min,
                )
                prev_depth = depth.copy()
                depth_file = depth_dir / f'depth_{msg.header.stamp.sec}_{msg.header.stamp.nanosec:09d}.npy'
                confidence_file = confidence_dir / f'confidence_{msg.header.stamp.sec}_{msg.header.stamp.nanosec:09d}.npy'
                np.save(depth_file, depth)
                np.save(confidence_file, confidence)
                writer.writerow([
                    f'{stamp:.9f}', msg.header.stamp.sec, msg.header.stamp.nanosec,
                    str(depth_file.relative_to(args.output_dir)),
                    str(confidence_file.relative_to(args.output_dir)),
                    msg.width, msg.height, args.encoder, device, args.max_depth,
                    f'{inference_ms:.3f}',
                    f'{float(np.mean(confidence)):.6f}',
                    f'{float(np.min(confidence)):.6f}',
                ])
                rows += 1
                if rows % 50 == 0:
                    print(f'[dav2-cache] cached {rows} frames')
                if args.limit > 0 and rows >= args.limit:
                    break

    print(f'[dav2-cache] wrote {rows} depth frames -> {manifest_path}')
    return 0 if rows > 0 else 1


if __name__ == '__main__':
    sys.exit(main())
