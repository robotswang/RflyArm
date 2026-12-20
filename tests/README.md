# 仿真验收

在仓库根目录执行。以下命令使用 Isaac Lab 虚拟环境内的 Python 和对应平台的 ROS 2。Ubuntu 使用 `python3 run.py`，Windows 也可改用 `.\run.cmd`。测试需要在该环境安装 pytest。`test` 默认收集全部保留的单元、引擎和 ROS 回归测试。

```sh
python run.py doctor
python run.py test -q -rs
python run.py check-flight
```

`check-flight` 在本机 ROS 域 168 启动独立的无界面仿真，检查锁定初态、控制订阅者、起飞、速度控制、超时刹停和位置保持。该域存在其他节点时会中止。

## 标准场景

使用干净的 ROS 域。在终端一启动 `python run.py sim --viz none`，等到日志出现 `Rflyarm ROS ready`。在相同域的终端二执行以下命令。

```sh
python run.py probe --timeout 30 --baseline tests/regression/standard_graph.json --topics-only
python run.py probe --seconds 5 --timeout 60 --baseline tests/regression/standard_graph.json
```

第一条只比较名称。第二条还核对方向、类型、可靠性、持久性和坐标系，并统计仿真时钟、状态、双路彩色图和点云。通过 `/lidar/points` 的样本确认雷达已就绪。严格比对会计入其他客户端的订阅端。请先退出额外的图像查看器、点云查看器和控制客户端。标准场景共有 26 个发布话题与 10 个订阅话题。回归测试核对[图基线](regression/standard_graph.json) 和 [应用层快照](regression/ros_contract.json)。

## 其他场景

关闭标准场景再切换。悬停运行 `python run.py sim --scenario hover --viz none`。等到仿真桥就绪，另开终端运行 `python run.py probe --seconds 5`。应看到 23 个发布话题、10 个订阅话题以及双相机同步样本。悬停不启动雷达和相关 TF。

固定场景使用 `python run.py sim --scenario fixed --viz none`，按标准场景核对图基线。固定和飞行拆灯分别使用 `python run.py task remove-bulb --fixed-remove-once --viz none` 与 `python run.py task remove-bulb --viz none`。检查固定平台单次旋拧的灯泡转角，以及完整任务的 `UNLOCKED` 和 `landing target reached at z=1.000 m` 日志。完成后任务会保持连接，按 Ctrl+C 退出。

## 章节实验复现

1. 用 `python run.py experiment --list` 列出实验编号，例：`python run.py experiment ch01 exp02 --headless`。两端用同一份代码、配置和样本。先检查各实验 `outputs/` 为空，或在独立副本中执行，防止把历史文件计入本次结果。
2. 建议先运行 1.2、7.1、7.2、9.1，再运行 1.1、4.1、7.3、8.1、9.2 和其余实验，以便关联分析使用本轮采集数据。全部 33 项均可使用 `--headless`，7.3 默认离线运行。
3. 每项检查退出码、非空的 `outputs/report.html` 与 CSV 文件。7.3 还要核实输入含有 7.1 和 7.2 的实测记录。程序执行状态与控制器的任务成功率、准入门限分别记录。
4. 无界面批量验证使用自动输入。9.1 的 `--record` 需要交互终端，16 章的 `--manual` 需要图形桌面和 Tk。`--attach` 会重置所接入的专用标准场景，不能与其他实验共享该实例。

## 结果解释

- 物理时钟按 4 ms 递增，状态按 20 ms 递增。点云的仿真时间间隔约 100 ms。最近 TF 与扫描时刻可能相差 8 ms，应按时间插值。
- `rtf` 是仿真推进时间与墙钟时间之比。全传感器场景在 RTX 5080 的无界面测试中约为 0.26。吞吐量会随机器和渲染负载变化。
- 同机多进程验收不涵盖图形桌面操作及跨系统、跨主机 DDS 互通。
