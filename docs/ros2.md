# ROS 2 控制与反馈

话题方向以仿真器为准。标准场景的 [ROS 图基线](../tests/regression/standard_graph.json) 包含 26 个发布话题和 10 个订阅话题。悬停场景保留同名的 23 个发布话题和全部 10 个订阅话题，省略雷达点云及其两个 TF 话题。

| 模块 | 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|---|
| 飞行平台 | 输入 | `/drone/cmd_pose` | `geometry_msgs/msg/PoseStamped` | 已起飞后接受；`map` 下的飞行目标位姿 |
| 飞行平台 | 输入 | `/drone/cmd_vel` | `geometry_msgs/msg/TwistStamped` | 已起飞且平台未锁定时接受；`header.frame_id` 必须为 `map`；`linear.xyz` 为世界系期望线速度（m/s），`angular.z` 为期望偏航角速度（rad/s），默认 `auto` 模式按 `angular.x/y` 选择控制优先级 |
| 飞行平台 | 输出 | `/drone/pose` | `geometry_msgs/msg/PoseStamped` | `map` 下的位置与四元数姿态（50 Hz） |
| 飞行平台 | 输出 | `/drone/velocity` | `geometry_msgs/msg/TwistStamped` | PhysX 实测线速度（m/s）与角速度（rad/s），与位姿反馈使用相同仿真时间戳（50 Hz）；坐标系说明见下 |
| 夹爪 | 输入 | `/gripper/cmd_position` | `std_msgs/msg/Float64` | `data` 为归一化开度 `[-1, 1]`，`-1` 关闭、`+1` 打开，也可指定中间值 |
| 机械臂与夹爪 | 输入 | `/joint_command` | `sensor_msgs/msg/JointState` | `name` 可指定 `arm_joint1`、`arm_joint2`、`arm_joint3`、`arm_joint5`、`arm_joint6` 和 `gripper` 的任意非空子集。`position` 按相同顺序给出关节角（rad）或夹爪归一化开度 `[-1, 1]`，开度在仿真内部映射到主关节 `[-π/6, +π/6]` rad。`arm_joint4` 为被动腱索关节，不可命令 |
| 机械臂与夹爪 | 输出 | `/joint_states` | `sensor_msgs/msg/JointState` | 五个主动关节的位置（rad），以及 `gripper.position` 归一化反馈（`[-1,+1]`，50 Hz）；夹爪 `velocity` 仍为 rad/s，`effort` 仍为 N·m |
| 机械臂与夹爪 | 输入 | `/arm/cmd_ee_pos` | `std_msgs/msg/Float64MultiArray` | `flight_base`/FLU 下的夹爪 TCP 目标：`[x_m, y_m, z_m, pitch_rad, roll_rad]`；TCP 为 `arm_link6` 局部 +Z 方向固定偏移 0.16 m，夹爪不包含在此命令中 |
| 机械臂与夹爪 | 输出 | `/arm/ee_pos` | `std_msgs/msg/Float64MultiArray` | PhysX 实测夹爪 TCP 反馈：`[x_m, y_m, z_m, pitch_rad, roll_rad]`（50 Hz）；运行时持续与模型 FK 交叉校验 |
| 机械臂 | 输入 | `/arm/cmd_joint_vel` | `sensor_msgs/msg/JointState` | 五个主动关节名称与速度（rad/s），position 与 effort 留空 |
| 机械臂 | 输出 | `/arm/joint_velocity` | `sensor_msgs/msg/JointState` | 实测关节速度，与关节状态同时间戳 |
| 机械臂 | 输出 | `/arm/ee_pos_world` | `std_msgs/msg/Float64MultiArray` | 世界系 TCP 位姿 |
| 激光雷达 | 输出 | `/lidar/points` | `sensor_msgs/msg/PointCloud2` | `lidar_link`，10 Hz |
| 坐标变换 | 输出 | `/tf`、`/tf_static` | `tf2_msgs/msg/TFMessage` | `map → flight_base → lidar_link`，随雷达启用 |
| 拆灯任务 | 输入 | `/task/command` | `std_msgs/msg/String` | JSON 命令；仅支持 `takeoff` 和 `platform_lock` |
| 拆灯任务 | 输出 | `/task/states` | `std_msgs/msg/String` | 聚合 JSON 状态：`takeoff_enabled`、`platform_locked`、`bulb_state`、`progress_deg`、`flight_control_mode`、`velocity_control_mode`、`angular_limit_latched`、`angular_limit_reason`（50 Hz） |
| 仿真时钟 | 输出 | `/clock` | `rosgraph_msgs/msg/Clock` | 由物理步长推进的 ROS 仿真时间，每个物理步发布一次（250 Hz） |
| 仿真 | 输入 | `/sim/command` | `std_msgs/msg/String` | 暂停、恢复、重置、步进 |
| 仿真 | 输入 | `/sim/config` | `std_msgs/msg/String` | 局部更新本轮参数或指定下轮初始条件 |
| 仿真 | 输出 | `/sim/status` | `std_msgs/msg/String` | 运行状态、轮次、步数、配置和执行结果 |
| 飞行平台 | 输入 | `/drone/cmd_wrench` | `geometry_msgs/msg/WrenchStamped` | 机体系总推力与三轴力矩 |
| 飞行平台 | 输出 | `/drone/rotor_states` | `std_msgs/msg/String` | 六旋翼推力、转速和饱和状态 |
| 夹爪 | 输出 | `/gripper/wrench` | `geometry_msgs/msg/WrenchStamped` | 腕关节六维反力，含重力和惯性负载 |
| 传感器 | 输出 | `/imu/data` | `sensor_msgs/msg/Imu` | 机体系角速度、比力和姿态 |
| 传感器 | 输出 | `/gnss/fix` | `sensor_msgs/msg/NavSatFix` | 模拟 WGS84 定位 |
| 物体 | 输出 | `/ground_truth/objects` | `std_msgs/msg/String` | 灯泡和灯座的位姿与速度真值 |
| 接触 | 输出 | `/contact/states` | `std_msgs/msg/String` | 物理接触点、法向力和相对滑移速度 |
| RGB-D 相机 | 输出 | `<prefix>/color/image_raw` | `sensor_msgs/msg/Image` | RGB 图像，`rgb8`、640×480（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/color/camera_info` | `sensor_msgs/msg/CameraInfo` | RGB 相机内参与光学坐标系信息（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/depth/image_raw` | `sensor_msgs/msg/Image` | 到成像平面的深度图，`32FC1`、640×480（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | 深度相机内参与光学坐标系信息（50 Hz） |

## 仿真管理与上层实验

默认连续运行。手动飞行、遥操作和拆灯不需要发送任何仿真管理指令。各章独立开发 ROS 2 节点。需要按相同初始条件对比控制器、逐帧调试或等候上层计算时，可按下列顺序操作。

1. 向 `/sim/command` 发送 `{"action":"pause","request_id":"p1"}`。等待 `/sim/status` 返回相同的 `request_id` 和 `result="applied"`。暂停时物理步和 `/clock` 停止推进，通信保持可用。
2. 向 `/sim/config` 发送 `{"seed":7,"initial_pose":[0,0,1,0,0,0,1],"request_id":"c1"}`。核对 `config` 和 `pending`。
3. 向 `/sim/command` 发送 `{"action":"reset","request_id":"r1"}`。清空控制目标和任务队列，恢复关节、夹爪、灯泡和飞行平台。标准场景重新锁定，悬停场景恢复空中控制。重置后暂停，`episode_id` 加一，`step` 归零，全局仿真时钟不回退。请先停止上一轮动作流，避免旧发布者继续控制。
4. 设置动作，发送 `{"action":"step","steps":5,"request_id":"s1"}`。收到 `accepted` 表示已接收，等到 `applied` 再读取本轮反馈。物理步长 4 ms，5 步为 20 ms。步数默认 1，范围 1 到 10000，仅暂停时可用。末步补发状态。相机、雷达按原渲染节奏更新，单步不保证产生新图像或点云。
5. 发送 `{"action":"resume"}` 恢复连续运行。运行时也可直接重置。

以上两个输入和状态均为 `std_msgs/msg/String`，把 JSON 写入 `data`。使用独立 ROS 2 终端时可直接发送以下命令。

```powershell
ros2 --% topic pub --once /sim/command std_msgs/msg/String "{data: '{\"action\":\"pause\"}'}"
ros2 --% topic echo --once /sim/status
ros2 --% topic pub --once /sim/command std_msgs/msg/String "{data: '{\"action\":\"resume\"}'}"
```

状态随命令和约 2 Hz 墙钟心跳发布。检查 `state`（running、paused 或 stepping）、`scenario`、`episode_id`、`step`、`sim_time_ns`、`dt`、`remaining` 及最近一次命令的结果。输入可带字符串 `request_id` 关联响应，可加整数 `episode_id` 拒绝过期轮次。每次等待回执后再发下一条，重复发送会重复执行。参数无效返回 `rejected` 和 `error`。物理应用失败返回 `failed` 并暂停，修正配置后重新 `reset`。

### 配置字段

字段可组合，省略的字段沿用上次设置。未知字段和越界值整条拒绝。只修改配置不会切换启动场景或加载新资产。

| 字段 | 默认值 | 作用 | 生效时机 |
|---|---|---|---|
| `control_mode` | `"internal"` | 可选 `"wrench"` 外部推力控制 | 即时 |
| `wind_mps`、`external_force_n` | 各为 `[0,0,0]` | 世界系三轴风速和质心外力，分量绝对值上限 100 | 即时 |
| `battery_scale` | 1 | 单桨推力上限倍率，0.01 到 1，无电池放电模型 | 即时 |
| `seed` | 0 | IMU 与 GNSS 噪声的无符号 32 位随机种子，每次重置重新播种 | 即时 |
| `imu_noise_std`、`gnss_noise_m` | 各为 0 | 每轴独立高斯标准差，前者用于角速度和比力，范围 0 到 100，后者范围 0 到 1000 m | 即时 |
| `imu_enabled`、`gnss_enabled` | 各为 `true` | 分别开关两路测量输出，可模拟信号中断 | 即时 |
| `sensor_delay_ms` | 0 | IMU 和 GNSS 最小仿真延迟，整数 0 到 2000 ms，保留采样时间戳 | 即时 |
| `initial_pose` | `null` | 平台 `[x,y,z,qx,qy,qz,qw]`，位置单位 m，各轴绝对值 ≤ 100，z ≥ 0，单位四元数。置空恢复启动位姿 | 重置 |
| `target_offset_m` | `[0,0,0]` | 灯泡与灯座相对原场景的世界系平移，各轴 ±10 m | 重置 |
| `mass_scale`、`inertia_scale` | 各为 1 | 机体及各连杆的质量和转动惯量独立倍率，各为 0.1 到 10 | 重置 |
| `bulb_mass_kg` | 0.1 | 灯泡质量，0.001 到 10 kg | 重置 |
| `friction_scale`、`light_scale` | 各为 1 | 机器人和灯泡的动静摩擦倍率 0 到 10，场景灯光强度倍率 0 到 100 | 重置 |

`config` 是当前值，`pending` 是待重置的更改。倍率基于启动场景，不随重置累乘。风速非零时用相对风速 v 计算简化阻力 `0.5 × 1.225 × 0.1 × |v| × v`，与外力相加。风速为零关闭风阻项。

拆灯实验以 `/task/states` 的 `bulb_state="UNLOCKED"` 判断解锁。夹紧阶段也可能带动灯泡转动。记录每轮旋拧效果时应分别采样夹紧前、夹紧后和旋拧后的灯泡状态。

### 外部控制与观测

新增话题采用 `RELIABLE + VOLATILE + KEEP_LAST`，除 `/drone/cmd_wrench` 深度 1 外，其余深度 10。新增测量默认 50 Hz，JSON 观测含 `sim_time_ns`、`episode_id`、`step`。延迟与故障设置仅作用于 IMU、GNSS。

- 先按原流程起飞、解锁，设置 `{"control_mode":"wrench"}`。向 `/drone/cmd_wrench` 持续发送 `frame_id="flight_base"` 的消息。机体系为前、左、上，`force.z` 为非负总推力（N），`force.x/y` 必须为零，`torque.xyz` 为三轴力矩（N·m）。首条有效消息前沿用内部控制，接管后停发超过 0.5 秒墙钟时间会回到内部定点，暂停期间也会计时。恢复步进前可重新发送动作。
- `/drone/rotor_states` 按 `name` 顺序给出六桨的目标推力 `target_n`、滞后后实际推力 `thrust_n`、由推力常数反算的每秒转数 `rps`、饱和标志 `saturated`，以及单桨上限 `limit_n`、实际控制状态 `control_mode`。
- `/imu/data` 在 `flight_base` 输出真值四元数、角速度（rad/s）和质心速度差分得到的比力（m/s²），静止水平时 z 约为 +9.81。`/gnss/fix` 将 `map` 视作局部东、北、天坐标，采用虚拟 WGS84 原点 40°N、116°E、椭球高 0 m。
- `/ground_truth/objects` 的 `objects` 包含 `ceiling_bulb` 和 `ceiling_socket`，每项有 `id`、`position_m`、`orientation_xyzw`、`linear_velocity_mps`、`angular_velocity_radps`，均基于 `map`。
- `/gripper/wrench` 在 `arm_joint6` 子侧关节锚点报告反力和反力矩，包含重力、惯性和接触负载。重置第 0 步跳过旧反力，推进后再读取。
- `/contact/states` 的 `contacts` 按发布时最近的物理步采样。每项有物体路径 `actors`、世界系 `position_m`、`normal`、作用于第一刚体的法向力向量 `force_n`（不含切向摩擦力）、大小 `normal_force_n`、切向相对速度大小 `slip_m_s` 和间距 `separation_m`。无接触时为 `[]`，无法求速度时为 `null`。捕捉短时碰撞时逐个物理步推进。

## 相机与雷达

| 相机 | 话题前缀 | `frame_id` | 安装 |
|---|---|---|---|
| 手部相机 | `/hand_camera` | `hand_camera_optical_frame` | 随 `arm_link6` 运动，俯视夹爪 TCP 方向 |
| 头部相机 | `/head_camera` | `head_camera_optical_frame` | 固定于飞行平台，光轴朝平台中心 |

相机仅在有订阅者时传输图像。普通和固定场景使用 `BEST_EFFORT`，悬停使用 `RELIABLE`，图像队列深度为 1。关闭相机后仍可使用雷达。点云与最近一帧 TF 的时间戳可能有约 8 ms 偏差，按扫描时刻使用变换时请插值。

## 飞行平台

`/drone/velocity` 的线速度和角速度均在 `map` 下表达。线速度取自 `flight_base` 刚体质心，控制器内部使用机体系角速度。

速度控制通过现有飞控的速度环和旋翼动力学执行，不会持续强制写入物理速度。建议以 20–50 Hz 发布 `/drone/cmd_vel`；接收端超过 **0.5 秒**未收到有效速度指令时，会减速，并在停稳后锁定停止位置与朝向。超时按接收端的单调墙钟计时，与仿真速度、消息时间戳无关；`header.stamp` 可以为零。零速度指令采用同样的停止行为，持续发送零速度不会反复移动悬停目标。

输入的水平速度目标按向量范数限幅到 **2.5 m/s**，竖直速度目标限幅到 **±1.5 m/s**，偏航角速度目标限幅到 **±1.0 rad/s**。速度参考的水平变化率限制为 **2.2 m/s²**，竖直上升／下降变化率分别为 **4.5／3.5 m/s²**，偏航角速度变化率为 **1.5 rad/s²**；实际运动仍由物理动力学决定。NaN/Inf 和非 `map` 坐标系的指令会被拒绝，也不会刷新超时计时。

`velocity_control_mode` 默认为 `auto`。当 `angular.x` 或 `angular.y` 的绝对值超过 1e-6 时进入角速度优先模式，否则使用线速度优先模式。显式选择 `linear` 时拒绝超出该阈值的横滚和俯仰角速度。选择 `angular` 时优先跟踪三轴角速度和竖直速度，水平运动受姿态耦合影响。

最后被处理的有效位姿或速度指令决定控制模式：`/drone/cmd_pose` 切回位置控制，`/drone/cmd_vel` 切入速度控制。切换前应停止原有发布程序，避免两个指令流反复切换模式。平台锁定会清除速度控制状态，解锁后保持当前位置，不会恢复锁定前的速度指令。

## 指令队列与夹爪

控制指令均使用 `RELIABLE + VOLATILE + KEEP_LAST`。七个实时运动话题 `/drone/cmd_wrench`、`/drone/cmd_pose`、`/drone/cmd_vel`、`/arm/cmd_ee_pos`、`/arm/cmd_joint_vel`、`/joint_command`、`/gripper/cmd_position` 的队列深度各为 1。起飞与平台锁定属于任务事件，`/task/command` 深度为 10。

机械臂和夹爪可同时独立控制。通过 `/gripper/cmd_position` 控制夹爪时，`/joint_command` 中请只发送机械臂关节。原有 `/joint_command` 仍可单独指定 `gripper`，也可将机械臂和夹爪目标合并为一帧。请勿从两个接口同时发送夹爪目标。

同一话题只保留最新的未读运动目标。连续向 `/joint_command` 发送不同关节的局部目标时，后一条可能覆盖前一条。同一控制周期的关节目标应合并发送，分步动作应等待 `/joint_states` 反馈到位后再发送下一条。

完整控制示例见[手动拆灯时序](manual-sequence.md)。在独立 ROS 域运行[飞行检查](../tests/README.md)可以验证接收端超时后的刹停和位置保持。
