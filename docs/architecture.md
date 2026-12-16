# RflyArm 架构与兼容约定

## 依赖方向

应用入口负责选择运行环境和场景。规则任务通过 ROS 2 客户端发送指令，仿真在物理线程中更新状态。IL 录制与推理服务通过本机 Unix socket 交换帧，RL 直接操作并行环境的张量。

```text
python run.py
  ├─ 网页控制台 → rflyarm.agent → 对话计划 / ROS 2 实验项目
  ├─ 普通、固定、悬停场景 → simulation.engine → robot / world / sensors / ros
  ├─ 拆灯演示和示教 → tasks.bulb_removal → simulation.ros.task_client
  ├─ 固定 IL / 悬停 IL → learning.il_common → LeRobot 进程
  └─ 固定 RL / 悬停 RL → learning.rl_common → Isaac Lab 并行环境

各层共用 rflyarm.core 的关节、单位、时间和资产定义。
```

- [机器人规格](../rflyarm/core/robot_spec.py) 只依赖标准库。对外保留 `simulation.robot.spec` 的导入路径。关节顺序、归一化位置和物理弧度转换由此处定义。
- [入口环境](../rflyarm/launch/bootstrap.py) 在启动子进程时清理上一环境的 Python 和动态库变量。仿真和 PPO 使用 Isaac Lab 3.1.0 的 `.venv/bin/python`。仿真明确选择 Isaac Sim 6.2.0 的 PhysX 后端并加载随 Kit 提供的 Humble 库，外部节点使用系统 Humble，模型服务在 LeRobot 环境内运行。
- [资产定位](../rflyarm/core/assets.py) 以检出目录为锚点。保留 `Collected_World` 和 `model` 的相对结构。RL 可编辑安装需要包含共享包的完整仓库。
- [配置](../rflyarm/config/__init__.py) 按字段校验。默认配置在 `config/simulation/default.yaml`，可用 `RFLYARM_CONFIG` 或 `python run.py sim --config 文件` 指定。设备、相机、雷达及运动补偿可选。部署和采集所依赖的 250/50 Hz 时钟受兼容测试保护。
- 普通场景的 `RFLYARM_ENABLE_CAMERAS=0`、`RFLYARM_ENABLE_LIDAR=0` 可分别关闭 RGB-D 和雷达。只关闭相机时雷达仍需 RTX 渲染。运动补偿沿用 `RFLYARM_LIDAR_MOTION_BVH=1`，默认关闭。

## 仿真与控制

[场景配置对象](../simulation/engine/profile.py) 隔离初始位姿、控制增益、传感器调度及队列。普通入口与固定入口从 `simulation.runtime` 进入。空中入口从 `bulb_removal_hover_il.hover_runtime` 进入。它们共享 [场景初始化](../simulation/engine/scene.py)、[机器人控制](../simulation/engine/vehicle.py)、[步进循环](../simulation/engine/loop.py) 和 [清理流程](../simulation/engine/runtime.py)。

| 场景 | 平台初始状态 | 传感器与队列 |
|---|---|---|
| 普通 | 地面待机，等待 takeoff | 双相机与雷达按配置启用 |
| 固定 | 天花板下，初始锁定 | 沿用普通入口的传感器配置 |
| 悬停 | 空中启动，无平台固定关节 | 双相机强制在渲染步取样，状态和图像队列深度均为 1，默认不启动雷达 |

每个物理步依次处理 ROS 回调、已排队的任务命令、笛卡尔轨迹、关节和动力学，然后写入并推进 PhysX。每 5 步更新相机、旋翼、标记和可选雷达。旋翼、雷达挂载和 TF 复用当前渲染步的机体位姿。清理按注册顺序逆序执行，先释放雷达，再关闭 ROS 节点。

[ROS 2 通信配置](../simulation/ros/contract.py) 统一定义队列深度。状态、时钟、传感器和连续控制指令使用 `KEEP_LAST(1)`，按时间戳校验采样时刻与同步。起飞、锁定等离散事件通过 `/task/command` 发送，使用 `KEEP_LAST(10)`。

[ROS 桥](../simulation/ros/bridge.py) 负责创建节点、参数和端点。[指令适配](../simulation/ros/commands.py) 保持原始回调优先级。一个物理步最多处理 8 次回调，任务 JSON 在队列中等待物理线程处理。单独发送夹爪命令不会取消已有末端轨迹。飞行和机械臂速度控制分别在 `flight_velocity.py` 和 `arm_velocity.py` 中实现。

[状态发布](../simulation/ros/publishers.py) 区分三类时钟。

| 时间源 | 作用 |
|---|---|
| 物理步计数 | 每 4 ms 仿真时间发布 /clock，每 20 ms 发布同时间戳的位置、速度和关节反馈 |
| RTX / Fabric 时间 | 保留点云与 TF 的原生时间基准，包括启动预热偏移。按点云时间查询 TF 时应使用相邻变换插值 |
| 单调墙钟 | 用户指令接收超时，仿真变慢时仍按墙钟制动 |

## 网页实验

[控制台](agent.md) 在独立的本机 ROS 2 域中管理仿真。纯对话只返回文字。实验助手需确认动作计划后才执行。项目对话先展示多文件改动，保存与运行分开确认。运行时占用控制权，停止项目或异常退出后检查飞行制动及悬停状态。每次运行的源码快照、指标与输出存放在 `experiments/<项目名>/runs/`，不纳入 Git。

## 拆灯和学习任务

[测量条件](../tasks/bulb_removal/conditions.py) 用新反馈及仿真时钟判断 TCP 和夹爪是否稳定。[单次旋拧](../tasks/bulb_removal/sequence.py) 共享抓取、开合、旋转与偏差统计。固定示教先确认锁定，悬停示教有额外的稳定等待及可选采集握手。多次旋拧、起飞与降落由 [演示流程](../tasks/bulb_removal/demo.py) 负责。

`/task/states.progress_deg` 是剩余角度，完全锁紧为 180°。采集完成标记的 `final_rotation_rad` 表示已松开的弧度，计算方式为 `radians(180 - clamp(progress_deg, 0, 180))`。固定与悬停采集现在共用这个换算。历史完成标记和数据没有重写。

| 学习任务 | 观测 / 动作 | 独立保留的策略 |
|---|---|---|
| 固定 IL | 6 / 6 | 固定初态、偏移补偿、数据续采 |
| 悬停 IL | 18 / 6 | 世界系线速度、机体系角速度、姿态误差、安全检查、稳定握手 |
| 固定 RL | 23 / 6 | 固定根、60 Hz 策略、固定任务奖励与复位 |
| 悬停 RL | 38 / 6 | 100 Hz 物理、50 Hz 策略、批量飞控和按环境重置 |

悬停采集版本 v3 仍沿用 `hover_act_v2` 张量语义。推理服务验证字段顺序和维度。旧模型可以继续引用训练集元数据，新机器可携带显式导出的描述文件，详见 [悬停 IL 使用说明](../bulb_removal_hover_il/README.md)。RL 环境保留 Gym ID 和 PPO 检查点格式，细节见 [RL 公共模块](../learning/rl_common/README.md)。

## 新增场景或任务

1. 对于新单机仿真场景，构建 `RuntimeProfile`，复用 `launch`。增加传感器时明确挂载坐标、更新时间、话题和关闭动作。
2. 对于新规则任务，通过 `RflyarmTaskClient` 使用已有接口，单独定义动作顺序、成功判据和结果记录。
3. 对于新策略，明确观测与动作的名称、单位、维度、坐标系和样本频率。先用人工样本验证转换，再在真实仿真中回放。
4. 改造时运行 [分层验证](../tests/README.md)。涉及消息语义、时钟、QoS 或旧模型兼容性时保留可复现的旧版对照。
