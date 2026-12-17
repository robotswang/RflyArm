"""可替换为自定义识别算法。输入与输出图像均采用 OpenCV 的 BGR 排列。"""

import cv2
import numpy as np


def detect(frame, config):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, config["canny_low"], config["canny_high"])
    # 闭运算连接邻近边缘，仅保留足够大的外轮廓。
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    selected = sorted(contours, key=cv2.contourArea, reverse=True)
    annotated = frame.copy()
    boxes = []
    for contour in selected[:config["max_boxes"]]:
        if cv2.contourArea(contour) < config["min_area_px"]:
            break
        x, y, w, h = cv2.boundingRect(contour)
        boxes.append([x, y, w, h])
        cv2.drawContours(annotated, [contour], -1, (0, 200, 255), 1)
        cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), (90, 240, 60), 2)
        cv2.putText(annotated, str(len(boxes)), (x, max(y - 5, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 240, 60), 2)
    return annotated, boxes
