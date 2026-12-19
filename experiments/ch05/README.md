# 第 5 章　预备阶段控制技术

按 [Windows 环境配置](../../docs/windows.md) 准备 Isaac Sim、Isaac Lab 和 ROS 2。在 RflyArm 根目录的 PowerShell 中分别执行下列命令。脚本自动选择环境，默认启动可视化仿真，完成后打开独立的 `outputs/report.html`。同目录还会更新 CSV、图表和配置快照。

通过 SSH 运行可加 `--headless`。如已启动供实验独占的标准场景，可改用 `--attach`，脚本将重置并单步控制该场景，退出时保持暂停。两项实验都使用 [第 7 章通信脚本](../ch07/common/ros_session.py)，通过 `/drone/cmd_vel` 下发世界系速度，每次步进后重新读取机体位姿、速度与六桨推力。

## 实验 1　两种视觉伺服的对准对比

```powershell
python experiments/ch05/exp01_visual_servo/run.py
```

在同一仿真器中依次比较 IBVS 和 PBVS 的准确标定与焦距偏差组。四次飞行使用相同起点、参考图和噪声序列。在 `config.yaml` 中调整 `focal_bias_pct` 和 `pixel_noise_std`。

- 根据 `/ground_truth/objects` 中的灯座位姿与 `/drone/pose` 构造八个标志点的针孔投影。虚拟相机位于机体上方 0.55 m，向上观测，理想补偿滚转和俯仰，只随偏航旋转。内参取自[手部相机配置](../../simulation/world/scene_config.py)。没有从渲染图像检测特征。
- IBVS 用带噪像点、参考模板和理想深度求解图像交互矩阵，PBVS 用 PnP 重建相对位姿。两者均控制三轴平移和偏航，滚转、俯仰由飞控负责。
- 用 `trajectory.csv` 对照速度指令与飞行响应。`comparison.csv` 统计终点特征误差、中心误差与位姿误差，默认判据为位置误差不超过 25 mm 且角度误差不超过 1.5°。`center_case.csv` 是单独的几何反例，展示质心重合时仍可能存在距离和转角偏差。

## 实验 2　近壁悬停与附着流程

```powershell
python experiments/ch05/exp02_wall_attachment/run.py
```

在灯座侧方分别运行正常密封和漏气工况。先悬停，再对中、接近和柔顺接触。执行器完成锁止后，只有吸力、压缩、对中和静稳条件持续达标，才允许转移载荷。正常组目标为重力的 25%，保持后先卸载、再通气和后撤。漏气组确认超时则直接通气后撤。

顶壁与吸盘采用上层等效模型。以机体高度 7.4 m 为吸盘首次触壁位置，依据实测位移与速度计算弹簧阻尼反力，根据压差和有效面积计算吸力。近壁附加升力为实测六桨推力乘以 `wall_gain × exp(−d / decay_m)`，其中 d 为旋翼偏置与间隙之和。三力合成后经 `/sim/config` 的 `external_force_n` 作用于机体质心。整机运动与电机响应由 Isaac Sim 计算。该模型不含吸盘几何、吸附关节和偏置力矩，不能用于确认实物承载能力。

在 `events.csv` 检查状态顺序，对照 `telemetry.csv` 的 `lock_done`、`proof_passed`、`net_support_n`、`external_z_n` 和 `rotor_n`，用 `comparison.csv` 比较悬停推力、保持段载荷和退出间隙。可调整 `leak_factor`、`proof_factor` 或 `wall_gain` 观察变化。
