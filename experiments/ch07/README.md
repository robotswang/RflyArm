# 第 7 章　空中具身智能仿真平台

三个实验分别比较控制器、比较基座模式、评价试验证据。实验 1 和 2 通过 [ROS 2 话题](../../docs/ros2.md) 操作 RflyArm，实验 3 离线读取试验记录。实验中的力、姿态和准入门限用于数字仿真教学。

## 目录结构

`common/` 存放三个实验共用的文件。实验 1 和 2 使用 [ros_session.py](common/ros_session.py) 管理仿真进程、订阅话题并同步步进。[viewer.py](common/viewer.py) 启动本章使用的交互式三维场景。三个实验都使用 [report.py](common/report.py) 和 [report.css](common/report.css) 生成离线报告。

- [exp01_control_variables/](exp01_control_variables/) 对比控制器和不同工况。
- [exp02_anchor_vs_hover/](exp02_anchor_vs_hover/) 对比锚定与悬停模式。
- [exp03_acceptance_gate/](exp03_acceptance_gate/) 计算置信区间并检查准入门限。

每个实验目录中的 `.gitignore` 负责忽略本实验的 `outputs/`、日志和临时文件。

## 在 Windows 上运行

在仓库根目录（`C:\dev\RflyArm`）打开 PowerShell，复制对应实验下的命令。先用 `python --version` 确认终端能运行 Python。若打开了 Microsoft Store，请先将已安装的 Python 加入用户 PATH，重新打开终端。

- 脚本自动使用同级目录 `..\IsaacLab` 下的虚拟环境，无需手动激活。安装在其他位置时，用 `ISAACLAB_PATH` 指定 Isaac Lab 根目录，详见 [Windows 环境配置](../../docs/windows.md)。
- 实验 1、2 自动加载 ROS 2 Jazzy。实验 3 离线运行，不启动仿真或 ROS 2。未安装 Isaac Lab 时，实验 3 可直接使用装有 SciPy、PyYAML 和 Matplotlib 的当前 Python 环境。
- **实验 1、2 默认打开 Isaac Sim 三维窗口。** 在 5080 主机的 Windows 桌面（本机或 ToDesk）打开 PowerShell，直接运行对应命令即可。实验会自动启动标准场景，使用独立的本机 ROS 域，结束后关闭本次启动的窗口。实验 1 的视角覆盖起飞与对准区域，实验 2 的视角对准天花板附近的机械臂和灯泡。两个实验默认关闭相机和雷达传感器，仍保留三维视图。
- 通过 SSH 运行或不需要窗口时，在实验 1、2 的命令末尾追加 `--headless`。SSH 会话不会将三维窗口显示到 Windows 桌面。
- 如需保留窗口，先在桌面运行 `python experiments/ch07/common/viewer.py`，再在同一 ROS 域的另一终端给实验命令追加 `--attach`。这会**重置当前仿真**，只应连接专用于本实验的标准场景。实验沿用已有的显示模式，结束后场景保持暂停。向 `/sim/command` 发送 `{"action":"resume"}` 可继续。`--attach` 与 `--headless` 不能同时使用。
- 实验 1、2 默认每组使用 3 个种子，分别运行 24 次和 6 次试验。可追加 `--trials N --seed S` 调整次数和起始种子。快速检查时可将 `N` 设为 1。少量试验只能描述本批结果。

## 查看报告

每个实验结束后，双击该实验目录下的 `outputs/report.html`。报告包含本次配置、关键指标、结果分析和内嵌图表，可单独复制到其他电脑离线打开。CSV 和 PNG 仍保存在同一目录。

实验 2 的侧风报告单独保存在 `outputs/wind_y_3/report.html`（风速为 3 m/s 时）。实验 3 读取已有试验记录，若指定 `--output`，报告随统计文件写入指定目录。没有仿真记录时仅展示教学示例。

重复运行同一工况会覆盖对应输出，需要保留时请先复制 `outputs/`。这些文件不纳入 Git。

## 实验 1　统一初始条件下的控制变量对比

```powershell
python experiments/ch07/exp01_control_variables/run.py
```

目标为对准灯座在水平面上的投影，目标高度 1.55 m。每个种子生成一次初始水平位置扰动，四种工况和两种控制器复用同一扰动。每个种子运行 8 次。下一种子交换 PD 与 PID 的先后顺序。

| 工况 | 相对基准的唯一改变 |
|---|---|
| baseline | 无风、原灯位、原推力上限 |
| wind | 世界系 Y 向风速 3 m/s |
| lamp | 灯位相对平移 (0.20, −0.10, 0) m |
| thrust_limit | 单桨推力上限乘以 0.01，模拟极端限推工况。该值不代表电池剩余电量 |

两个姿态控制器共用位置外环和限幅，PID 增加姿态误差积分。通过 `/sim/config`、`/sim/command` 设置并重置工况，读取 `/ground_truth/objects`、`/drone/pose`、`/drone/velocity`、`/imu/data` 和 `/drone/rotor_states`。两种控制接口使用独立增益。

- 默认 `--actuation rate` 每 20 个物理步计算一次控制量，向 `/drone/cmd_vel` 发送世界系角速度和竖直速度。姿态环在上层运行，底层角速度内环每 4 ms 更新。等待步进完成期间，脚本按实际时间每 0.2 秒重发同一条指令，避免渲染慢时触发 0.5 秒超时制动。收到制动或倾角保护状态、步进结束或异常退出时停止重发。
- 可选 `--actuation wrench` 每个物理步向 `/drone/cmd_wrench` 发送机体系总推力与力矩。直接力矩控制对采样周期敏感，逐步通信较慢。同一批次应使用相同接口。两种模式的结果请分开归档。

默认对准时限为 6.4 s。末段连续至少 0.5 s 保持位置误差 ≤ 5 cm、倾角 ≤ 4°、速度 ≤ 0.08 m/s 计为成功。出现角度保护、过低高度、过大倾角或接触力超限时提前结束并记录。通信异常中断批次，不伪造失败样本。

查看 `telemetry.csv`、`trials.csv` 和 `comparison.csv`。对比表中 `delta_pp` 为变更组减参考组的成功率差（百分点），`delta_rmse_m` 为位置均方根误差差值。先在同一工况下比较 PD 和 PID，再固定控制器比较各工况与基准。若两组成功率相同，可继续比较误差、姿态响应和限幅记录。实机的气流、电池状态和起始位姿难以逐次完全复现，因而更难隔离单个变量的影响。

## 实验 2　锚定与悬停模式的策略对比

```powershell
python experiments/ch07/exp02_anchor_vs_hover/run.py
```

默认运行无风对比。如需单独运行 3 m/s 侧风对比，在上面这条命令末尾追加 `--wind-y 3`。

两组均从同一台标准场景的相同初始位姿开始。锚定组保留锁定，悬停组通过 `/task/command` 起飞解锁并通过 `/drone/cmd_pose` 定点。灯位在水平两轴各加入 ±2 mm 的配对扰动。两组向 `/arm/cmd_ee_pos` 和 `/gripper/cmd_position` 发送同一套定时动作。这里使用固定动作策略开展数字仿真，没有加载 ACT 权重或使用半物理设备。

**成功条件为旋拧阶段的松动角严格超过 30°。** 用 `/task/states` 的剩余角度在夹紧结束和旋拧结束时的差值计算，单独报告夹紧带来的角度变化。一次旋拧不要求整只灯泡解锁。

- `trajectory.csv` 保存 `/arm/ee_pos_world` 末端轨迹、基座漂移、倾角和灯泡进度。每 0.1 s 采样，另保留阶段边界。
- `contact.csv` 从 `/contact/states` 筛选夹爪与灯泡，在同一时刻累加接触点法向力大小。峰值来自收到的离散样本，无法捕捉全部瞬时冲击。
- `trials.csv` 和 `comparison.png` 汇总结果。默认无风，`--wind-y 3` 为两组施加相同的 Y 向风场设置并单独保存在 `outputs/wind_y_3/`。锁定时平台由约束支撑，悬停时受到风扰。观察基座移动如何改变末端世界轨迹、夹持力和旋拧角。固定基座上的动作没有补偿这些变化，迁移到悬停时可能失效。

## 实验 3　成功率置信区间与合取准入门

```powershell
python experiments/ch07/exp03_acceptance_gate/run.py
```

自动读取前两个实验现有的 `trials.csv`，包括实验 2 的侧风子目录。按实验、工况和控制器分组，同组拒绝重复种子。可指定 `--input 文件1 文件2`，用 `--output 目录` 单独保存。缺少实测记录时仅生成教学示例。

1. `intervals.csv` 按配置的样本量及组内全部记录计算双侧 95% Clopper–Pearson 区间，包含全成功和全失败两种边界。
2. `gates.csv` 要求成功率下界 ≥ 80%、不安全率 ≤ 2%、接触力峰值 ≤ 250 N、超时率 ≤ 1% 全部成立。每次试验的风险标记、超力或超时至多计为一次不安全事件。时间门限针对仿真任务时限，不能替代硬件实时性测试。
3. `examples.csv`、`counterexample.csv` 独立存储教学数据。反例中 100 次成功 99 次，综合分 98.7 分，但 4% 的不安全率超过 2% 门限，仍不通过。查看 `intervals.png` 区分示例区间和实际分组结果。

程序正常完成时，即使门限结果为 `FAIL` 也会保存全部统计结果。应区分样本不足、技能执行失败和安全条件超限。
