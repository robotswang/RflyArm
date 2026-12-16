"""将单帧雷达点云投影到雷达自身坐标系的 XY 平面。"""

import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField

TOPIC = "/lidar/points"
HALF_WIDTH_M = 6.0
M_PER_PIXEL = 0.02


def read_xyz(msg):
    # 按字段偏移和行跨度读取，兼容额外的强度字段和填充字节。
    fields = {field.name: field for field in msg.fields}
    columns = []
    for name in ("x", "y", "z"):
        if name not in fields or fields[name].datatype != PointField.FLOAT32:
            raise ValueError(f"点云缺少 float32 类型的 {name} 字段")
        column = np.ndarray(
            (msg.height, msg.width), dtype=">f4" if msg.is_bigendian else "<f4",
            buffer=msg.data, offset=fields[name].offset,
            strides=(msg.row_step, msg.point_step),
        )
        columns.append(column.ravel())
    points = np.column_stack(columns)
    return points[np.isfinite(points).all(axis=1)]


def capture():
    points = None
    frame = None

    def on_cloud(msg):
        nonlocal points, frame
        if msg.width and msg.height:
            points = read_xyz(msg)
            frame = msg.header.frame_id

    rclpy.init()
    node = rclpy.create_node("project_lidar")
    try:
        # 单帧点云跨多个数据包，允许 DDS 重传缺失的分片。
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(PointCloud2, TOPIC, on_cloud, latest)
        print(f"等待 {TOPIC} 的有效点云", flush=True)
        deadline = time.monotonic() + 25
        while points is None or not len(points):
            if time.monotonic() >= deadline:
                raise TimeoutError("未收到有效点云，请检查雷达是否启用")
            rclpy.spin_once(node, timeout_sec=0.2)
        return frame, points
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def render(points):
    # +X 朝上、+Y 朝左。每个像素统计该位置上方的点数。
    radius = round(HALF_WIDTH_M / M_PER_PIXEL)
    size = radius * 2 + 1
    inside = (np.abs(points[:, :2]) <= HALF_WIDTH_M).all(axis=1)
    xy = points[inside, :2]
    rows, cols = (radius - np.rint(xy / M_PER_PIXEL).astype(int)).T
    counts = np.zeros((size, size), dtype=np.int32)
    np.add.at(counts, (rows, cols), 1)

    # 对数缩放让稀疏回波也可见。保留黑色背景，标注雷达原点与朝向。
    level = np.log1p(counts)
    intensity = (255 * level / max(level.max(), 1.0)).astype(np.uint8)
    image = cv2.applyColorMap(intensity, cv2.COLORMAP_VIRIDIS)
    image[counts == 0] = 0
    cv2.arrowedLine(image, (radius, radius), (radius, radius - 18), (0, 120, 255), 2)
    return image, counts


def main():
    output = Path(os.environ["RFLYARM_OUTPUT"])
    cv2.setNumThreads(1)
    frame, points = capture()
    image, counts = render(points)
    if not cv2.imwrite(str(output / "top_view.png"), image):
        raise OSError("无法保存俯视图")
    np.save(output / "counts.npy", counts)
    metrics = {
        "frame_id": frame,
        "valid_points": len(points),
        "projected_points": int(counts.sum()),
        "pixels_with_returns": int(np.count_nonzero(counts)),
        "meters_per_pixel": M_PER_PIXEL,
        "half_width_m": HALF_WIDTH_M,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"已投影 {counts.sum()} 个回波点，坐标系 {frame}")


if __name__ == "__main__":
    main()
