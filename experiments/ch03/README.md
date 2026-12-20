# 第 3 章　空中机器人建模与基础控制

在 Ubuntu 或 Windows 上，按[项目说明](../../README.md)配置环境后，从 RflyArm 仓库根目录运行下列命令。如系统仅提供 `python3`，请用它替换命令中的 `python`。

需要 NumPy、SciPy、Matplotlib 和 PyYAML。两个实验共用第 7 章的步进通信程序。脚本自动启动 Isaac Sim 并通过 ROS 2 运行实验。桌面模式下显示三维窗口，结束后打开报告。无桌面或批量运行时，在命令末尾加 `--headless`，仍会保存报告。

使用 `--attach` 可接入已有的专用标准场景。脚本会重置该场景，结束时保持暂停。`--attach` 与 `--headless` 互斥。

## 实验 1　浮动基座耦合模型的验证

```sh
python experiments/ch03/exp01_arm_coupling/run.py
```

使用第 2 章的 URDF 质量树，由五个主动关节目标预测 Y 向质心偏移与静态横滚补偿力矩变化。定点悬停后通过 `/joint_command` 伸臂。读取 `/joint_states` 做运动学重建，另用 `/drone/rotor_states` 的实际桨推力与分配矩阵换算力矩，用 `/drone/pose` 观察基座横滚。

本次默认参数的伸臂测试中，仿真器曾提示前向运动学与资产姿态的瞬时偏差约为 11.3 mm、0.042 rad。若需要毫米级末端精度，应另行核验关节状态、模型和测量时刻的一致性。

查看 `response.csv` 和 `comparison.csv`。比较首尾窗口均值之差，观察暂态的反作用。静态估计不包含关节加速度和基座姿态的耦合，不能把关节重建值当作独立的质心测量。可在 `config.yaml` 调整目标关节角和记录长度，先确认关节限位及伸臂空间。

## 实验 2　三类基础控制器的对比

```sh
python experiments/ch03/exp02_hover_control/run.py
```

在相同初始条件下分别运行 PID、离散 LQR 和受约束 MPC。利用 `/sim/config` 给定相同的一段 Y 向阵风。各组仅通过 `/drone/cmd_vel` 调节横向速度，底层速度与姿态环保持一致。LQR 与 MPC 共用一阶速度滞后模型及同一状态、输入代价。MPC 每次求解有界二次规划，只执行首个动作。

查看 `trajectory.csv` 和 `metrics.csv`。调节时间要求撤风后位置和速度均进入容差，并连续保持到记录结束且不少于设定采样数。未收敛时保留空值。对比指令限幅次数和单桨实际饱和次数，二者不能互相替代。修改阵风或限幅时请一次只改一个因素。

## 结果

每个实验的 `outputs/` 保留配置、原始轨迹、指标、PNG 以及可独立打开的 `report.html`。同一实验下次运行会更新这些文件。各自的 `.gitignore` 忽略运行产物。
