"""订阅手部相机，保存检测结果和单张标注图。"""

import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from src.detect import detect


def capture(topic):
    frame = None

    def on_image(msg):
        nonlocal frame
        # step 是每行实际字节数，可能包含填充。
        if msg.encoding != "rgb8":
            raise ValueError(f"需要 rgb8 图像，实际为 {msg.encoding}")
        rgb = np.ndarray(
            (msg.height, msg.width, 3), dtype=np.uint8,
            buffer=msg.data, strides=(msg.step, 3, 1),
        )
        if rgb.size and rgb.max() > 0:  # 跳过相机初始化时的黑帧
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    rclpy.init()
    node = rclpy.create_node("project_camera")
    try:
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(Image, topic, on_image, latest)
        print(f"等待 {topic} 的 RGB 图像", flush=True)
        deadline = time.monotonic() + 25
        while frame is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("未收到有效画面，请检查相机是否启用及话题名")
            rclpy.spin_once(node, timeout_sec=0.2)
        return frame
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    config = json.loads(Path("config/detector.json").read_text())
    output = Path(os.environ["RFLYARM_OUTPUT"])
    cv2.setNumThreads(1)
    frame = capture(config["topic"])
    annotated, boxes = detect(frame, config)
    if not cv2.imwrite(str(output / "detections.png"), annotated):
        raise OSError("写入检测图失败")

    metrics = {
        "topic": config["topic"],
        "width_px": frame.shape[1],
        "height_px": frame.shape[0],
        "contours": len(boxes),
        "boxes_xywh_px": boxes,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"标注了 {len(boxes)} 个轮廓，已保存检测图")


if __name__ == "__main__":
    main()
