#!/usr/bin/env python3
"""Publish cached Depth Anything V2 depth maps synchronized to incoming images."""

from __future__ import annotations

from bisect import bisect_left
import argparse
import csv
from pathlib import Path
import sys
import time

from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image


def stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class DepthCachePublisher(Node):
    def __init__(self) -> None:
        super().__init__('dav2_depth_cache_publisher')
        self.bridge = CvBridge()

        self.declare_parameter('manifest_file', '')
        self.declare_parameter('image_topic', '/cam0/image_raw')
        self.declare_parameter('depth_image_topic', '/dav2/depth')
        self.declare_parameter('confidence_image_topic', '/dav2/confidence')
        self.declare_parameter('max_dt', 0.03)
        self.declare_parameter('metrics_file', '')
        self.declare_parameter('allow_confidence_fallback', False)

        self.manifest_file = Path(
            self.get_parameter('manifest_file').get_parameter_value().string_value
        ).expanduser()
        self.image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.depth_image_topic = self.get_parameter('depth_image_topic').get_parameter_value().string_value
        self.confidence_image_topic = self.get_parameter(
            'confidence_image_topic'
        ).get_parameter_value().string_value
        self.max_dt = self.get_parameter('max_dt').get_parameter_value().double_value
        self.metrics_file = self.get_parameter('metrics_file').get_parameter_value().string_value
        self.allow_confidence_fallback = (
            self.get_parameter('allow_confidence_fallback').get_parameter_value().bool_value
        )

        if not self.manifest_file.is_file():
            raise FileNotFoundError(f'missing manifest_file: {self.manifest_file}')
        self.cache_root = self.manifest_file.parent
        self.entries = self.load_manifest(self.manifest_file)
        self.stamps = [entry[0] for entry in self.entries]
        self.hits = 0
        self.misses = 0

        self.metrics_handle = None
        self.metrics_writer = None
        if self.metrics_file:
            metrics_path = Path(self.metrics_file).expanduser()
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            self.metrics_handle = metrics_path.open('w', newline='')
            self.metrics_writer = csv.writer(self.metrics_handle)
            self.metrics_writer.writerow([
                'timestamp',
                'hit',
                'cache_timestamp',
                'dt',
                'lookup_ms',
                'confidence_file_found',
                'confidence_fallback_used',
                'confidence_mean',
                'confidence_min',
                'confidence_max',
            ])

        sensor_qos_profile = QoSProfile(
            durability=QoSDurabilityPolicy.VOLATILE,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.depth_pub = self.create_publisher(Image, self.depth_image_topic, sensor_qos_profile)
        self.confidence_pub = self.create_publisher(
            Image, self.confidence_image_topic, sensor_qos_profile
        )
        self.image_sub = self.create_subscription(
            Image, self.image_topic, self.image_callback, sensor_qos_profile
        )
        self.get_logger().info(
            f'Loaded {len(self.entries)} cached depth frames from {self.manifest_file}'
        )
        self.get_logger().info(
            f'Publishing cached depth on {self.depth_image_topic}, synchronized to {self.image_topic}'
        )
        self.get_logger().info(f'Publishing cached confidence on {self.confidence_image_topic}')

    def load_manifest(self, manifest_file: Path):
        entries = []
        with manifest_file.open(newline='') as f:
            for row in csv.DictReader(f):
                stamp = float(row['timestamp'])
                depth_file = Path(row['depth_file'])
                if not depth_file.is_absolute():
                    depth_file = self.cache_root / depth_file
                confidence_name = row.get('confidence_file', '')
                confidence_file = Path(confidence_name) if confidence_name else None
                if confidence_file is not None and not confidence_file.is_absolute():
                    confidence_file = self.cache_root / confidence_file
                entries.append((stamp, depth_file, confidence_file))
        entries.sort(key=lambda item: item[0])
        if not entries:
            raise RuntimeError(f'empty manifest: {manifest_file}')
        return entries

    def nearest_entry(self, stamp: float):
        idx = bisect_left(self.stamps, stamp)
        candidates = []
        if idx < len(self.entries):
            candidates.append(self.entries[idx])
        if idx > 0:
            candidates.append(self.entries[idx - 1])
        if not candidates:
            return None, float('inf')
        best = min(candidates, key=lambda item: abs(item[0] - stamp))
        return best, abs(best[0] - stamp)

    def image_callback(self, image_msg: Image) -> None:
        start = time.time()
        stamp = stamp_to_sec(image_msg.header.stamp)
        entry, dt = self.nearest_entry(stamp)

        if entry is None or dt > self.max_dt:
            self.misses += 1
            self.write_metrics(stamp, False, 0.0, dt, (time.time() - start) * 1000.0)
            return

        cache_stamp, depth_file, confidence_file = entry
        confidence_file_found = bool(confidence_file is not None and confidence_file.is_file())
        confidence_fallback_used = False
        confidence_mean = float('nan')
        confidence_min = float('nan')
        confidence_max = float('nan')
        try:
            depth = np.load(depth_file).astype(np.float32, copy=False)
            depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding='32FC1')
            if confidence_file_found:
                confidence = np.load(confidence_file).astype(np.float32, copy=False)
            else:
                confidence_path = str(confidence_file) if confidence_file is not None else '<missing manifest field>'
                if not self.allow_confidence_fallback:
                    self.get_logger().error(
                        'Cached confidence is missing and allow_confidence_fallback=false: '
                        f'{confidence_path}'
                    )
                    self.misses += 1
                    self.write_metrics(
                        stamp,
                        False,
                        cache_stamp,
                        dt,
                        (time.time() - start) * 1000.0,
                        confidence_file_found=False,
                        confidence_fallback_used=False,
                    )
                    return
                self.get_logger().warn(
                    'Cached confidence is missing; publishing all-ones fallback because '
                    f'allow_confidence_fallback=true: {confidence_path}'
                )
                confidence = np.ones(depth.shape, dtype=np.float32)
                confidence_fallback_used = True
            confidence_mean = float(np.nanmean(confidence))
            confidence_min = float(np.nanmin(confidence))
            confidence_max = float(np.nanmax(confidence))
            confidence_msg = self.bridge.cv2_to_imgmsg(confidence, encoding='32FC1')
        except (OSError, ValueError, CvBridgeError) as exc:
            self.get_logger().error(f'Failed to publish cached depth {depth_file}: {exc}')
            self.misses += 1
            self.write_metrics(stamp, False, cache_stamp, dt, (time.time() - start) * 1000.0)
            return

        depth_msg.header = image_msg.header
        confidence_msg.header = image_msg.header
        self.depth_pub.publish(depth_msg)
        self.confidence_pub.publish(confidence_msg)
        self.hits += 1
        self.write_metrics(
            stamp,
            True,
            cache_stamp,
            dt,
            (time.time() - start) * 1000.0,
            confidence_file_found=confidence_file_found,
            confidence_fallback_used=confidence_fallback_used,
            confidence_mean=confidence_mean,
            confidence_min=confidence_min,
            confidence_max=confidence_max,
        )

    def write_metrics(
        self,
        stamp: float,
        hit: bool,
        cache_stamp: float,
        dt: float,
        lookup_ms: float,
        confidence_file_found: bool = False,
        confidence_fallback_used: bool = False,
        confidence_mean: float = float('nan'),
        confidence_min: float = float('nan'),
        confidence_max: float = float('nan'),
    ):
        if self.metrics_writer is None:
            return
        self.metrics_writer.writerow([
            f'{stamp:.9f}',
            int(hit),
            f'{cache_stamp:.9f}',
            f'{dt:.9f}',
            f'{lookup_ms:.3f}',
            int(confidence_file_found),
            int(confidence_fallback_used),
            f'{confidence_mean:.6f}',
            f'{confidence_min:.6f}',
            f'{confidence_max:.6f}',
        ])
        self.metrics_handle.flush()

    def destroy_node(self) -> bool:
        if self.metrics_handle is not None:
            self.metrics_handle.close()
        return super().destroy_node()


def main(args=None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.parse_known_args(args)
    rclpy.init(args=args)
    node = None
    try:
        node = DepthCachePublisher()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
