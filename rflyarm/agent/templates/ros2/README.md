# 位姿采集

从 `/drone/pose` 订阅 `geometry_msgs/msg/PoseStamped`，记录 30 个时间戳递增的样本。节点仅读取状态，平台静止时位置变化很小。

在实验页启动仿真并运行项目。`trajectory.csv` 包含仿真时间和 `map` 坐标系中的三轴位置，单位分别为秒和米。`metrics.json` 汇总采样时长、最高高度和末帧位置。

要延长采集时间，可调整 `main.py` 中的 `SAMPLES` 和等待上限。读其他话题时同时修改消息类型、回调和输出列。
