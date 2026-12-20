# 第 1 章　空中具身智能概论

在 Ubuntu 或 Windows 上，按[项目说明](../../README.md)配置环境后，从 RflyArm 仓库根目录运行下列命令。如系统仅提供 `python3`，请用它替换命令中的 `python`。

需要 NumPy、Matplotlib 和 PyYAML。实验 1 离线分析记录，实验 2 自动启动 Isaac Sim 并通过 ROS 2 采集数据。在图形桌面运行时，每项实验结束后自动打开报告。无桌面或批量运行时，在对应命令末尾加 `--headless`，只保存结果，不打开仿真窗口和浏览器。

## 实验 1　空中具身任务的判定

```sh
python experiments/ch01/exp01_task_criteria/run.py
```

直接分析 Isaac Sim 与 ROS 2 记录，无需启动仿真。默认读取实验 2 最近保存的 `inspection.csv` 和 `contact.csv`。两份文件不齐时，使用 [随附样本](exp01_task_criteria/samples/) 中同一轮仿真的 6 帧巡检记录和 146 帧操作记录，只保留分析所需的列。可在命令末尾追加 `--contact 文件路径`，单独指定实验 2 格式的接触记录。

- 巡检只记录飞行器到灯座的距离，没有机械臂指令。未测量接触力，力值和物体变化量留空。
- 按按钮使用独立教学模型，弹簧反力达到开关阈值后回撤。
- 换灯根据夹持结果改变下一条指令。检查接触力、灯泡角度变化和是否开始旋拧。默认忽略小于 0.5° 的角度变化，以减少数值抖动的干扰。

查看 `outputs/observations.csv` 的来源、观测和指令。`without_feedback` 是假定一直记录、按压或维持原动作的参考指令。`outputs/decisions.csv` 分别标出受力时的物体变化和反馈造成的动作切换，两项都成立才满足判据。改变 `config.yaml` 的 `min_force_n` 或 `min_angle_deg`，观察证据不足时判定如何变化。

## 实验 2　同一平台在两类任务下的闭环差异

```sh
python experiments/ch01/exp02_feedback_loop/run.py
```

沿用第 7 章的标准场景、独立 ROS 2 域和步进通信。两个任务从相同锚定位姿开始。信息采集阶段由 `/ground_truth/objects` 与 `/drone/pose` 计算灯座距离，作为理想观测，不使用真实相机图像。操作阶段通过 `/arm/cmd_ee_pos` 和 `/gripper/cmd_position` 执行对准、夹紧和单次旋拧。根据 `/contact/states` 的夹爪法向力决定继续或释放。仅检查局部操作，不宣称完成整灯更换。使用 `--attach` 会重置已有专用场景，请勿与 `--headless` 同用。

查看 `inspection.csv` 以及 `contact.csv` 的 `next_action`。可追加 `--contact-n 180` 观察未确认接触时的退出分支。力为采样时的法向力之和，腕力矩为含重力、惯性影响的模长，滑移速度无有效观测时留空。记录还可供第 6 章实验 2 回放。当前输出不会保存以前的批次，需保留时请先另存。

每个实验目录包含独立配置、入口及忽略规则。`common/` 保留章内共享的运行与报告工具。
