# 仿真架构

[run.py](../run.py) 把参数交给[命令行入口](../rflyarm/launch/cli.py)。[启动器](../rflyarm/launch/bootstrap.py) 选择 Isaac Lab 的 Python，设置 Isaac Sim 内置的 ROS 2（Ubuntu 22.04 用 Humble、Windows 11 用 Jazzy）与 Fast DDS 库路径。仿真和任务客户端在不同进程中运行，通过 ROS 2 通信。

| 模块 | 职责 |
|---|---|
| [rflyarm/core](../rflyarm/core) | 机器人规格、资产路径、时钟和坐标变换 |
| [simulation/runtime.py](../simulation/runtime.py) | 标准和固定场景的初始位姿、相机和雷达开关 |
| [simulation/hover](../simulation/hover) | 悬停入口、位置偏移、机械臂限速、飞行增益和双相机配置 |
| [simulation/engine](../simulation/engine) | 场景装配、物理步进、暂停、重置与资源清理 |
| [simulation/robot](../simulation/robot) | 飞行控制、旋翼动力学、机械臂轨迹和夹爪 |
| [simulation/world](../simulation/world) | 房间、灯泡、平台固定关节与传感器挂载 |
| [simulation/ros](../simulation/ros) | [话题定义](../simulation/ros/contract.py)、指令校验、反馈和任务客户端 |
| [tasks/bulb_removal](../tasks/bulb_removal) | 起飞、接触天花板、夹持、旋拧、解锁和返回 |

三种场景共用 [RuntimeProfile](../simulation/engine/profile.py) 和[物理循环](../simulation/engine/loop.py)。每 4 ms 仿真时间处理一次指令、更新控制器并推进 PhysX。每 5 步更新相机、旋翼、可视标记和可选雷达。雷达与 TF 复用当次渲染的机体位姿。

[公共实验模块](../rflyarm/experiment.py)负责配置加载、表格写入、图表字体和报告生成。章节入口按需加载绘图库，离线计算无需启动 Kit 或 ROS。在线实验复用[第 7 章的会话](../experiments/ch07/common/ros_session.py)，默认创建仅在本机发现的独立 ROS 域。Windows 新建进程组，Linux 新建会话。接入已有专用仿真时不回收其进程。在线实验通过[公开话题](ros2.md)收发状态和动作。[仿真管理](../simulation/ros/management.py)在物理线程中执行[控制指令](../simulation/engine/control.py)。暂停时继续处理 ROS 消息和窗口刷新。重置时复用原有 ROS 节点和传感器，恢复物理初值、重新绑定控制器，保持仿真时间单调。

启用 ROS 后，[场景重置模块](../simulation/engine/episode.py)通过世界固定关节支撑灯座，使灯座和灯泡可以一起移动。这个约束只在当前运行场景创建，不改动原始 USD 文件。

启用雷达时，Windows 先加载 Isaac Sim 原生 ROS 扩展，再导入应用层的 ROS 消息和 QoS 类。退出时先释放雷达写入器，再销毁 ROS 节点。任务客户端只管理自己启动的仿真进程树。

[场景资产](../Collected_World) 和 [机器人模型](../model) 按仓库相对路径加载。启动配置字段由 [rflyarm/config](../rflyarm/config) 校验。
