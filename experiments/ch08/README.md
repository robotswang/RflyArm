# 第 8 章　面向具身智能的世界模型基础

在 Windows 桌面的 PowerShell 中进入 `C:\dev\RflyArm`，运行对应命令。两个实验可独立运行，脚本自动使用 Isaac Lab 的 Python 环境，依赖 NumPy、PyYAML 和 Matplotlib。默认打开可视化报告。实验 2 还会启动 Isaac Sim 三维窗口。通过 SSH 测试时可追加 `--headless`。

## 模型与数据

任务取换灯过程的接近与夹持阶段。每隔 0.1 秒，模型输入为 Y、Z 方向的目标位置及闭合比例，状态为相对标称抓取点的末端位置和手指对灯泡的法向接触力之和，单位分别为 mm、N。

两个实验均使用 `common/world.py` 生成降阶训练数据，根据各自的 `config.yaml` 拟合带径向特征的岭回归状态增量模型。默认用 56 条轨迹拟合、24 条轨迹校准。各组随机流和轨迹相互独立。第 7 章的实测轨迹不参与训练或校准。

## 实验 1　世界模型的多步预测与校准

```powershell
python experiments/ch08/exp01_prediction/run.py
```

读取[实验 7.2](../ch07/exp02_anchor_vs_hover/) 的 Isaac Sim 夹紧与旋拧记录，按工况、基座模式、种子和回合分组。优先读取该实验 `outputs/` 和 `outputs/wind_y_*/` 中的 `trajectory.csv` 与 `config.json`。若无完整文件对，使用[随实验附带的 200 帧摘录](exp01_prediction/ch07_contact.csv)，包含种子 7020 的锚定和悬停记录，侧风分别为 0 和 3 m/s。无需启动仿真。

按 0.1 秒插值 TCP 位置和接触力。由于原始轨迹只标注阶段，闭合量按夹紧时长近似重建，抓取点目标保持不变。从同一组窗口起点递推预测未来 1 至 10 步，中途只用给定动作。按校准集各步残差的 90% 分位数确定位置圆盘半径和力区间半宽，然后在第 7 章记录上检查误差与覆盖率。

- `outputs/errors.csv` 中 `isaac_sim` 为实测窗口汇总，各回合单列，`reduced` 为另 24 条降阶确认轨迹的对照。从第一步起位置和力误差连续满足预算的时长即为可用预测范围，可能为零。
- `predictions.csv` 可逐窗核对最远一步的实测值、预测值及数据来源。`model.npz` 保存模型系数与校准半径。窗口重叠，边际覆盖率不能保证整条轨迹都在预测范围内。动作重建和跨环境差异也会影响误差。

## 实验 2　基于世界模型的动作选择

```powershell
python experiments/ch08/exp02_action_selection/run.py
```

脚本使用[第 7 章 ROS 2 客户端](../ch07/common/ros_session.py)启动标准仿真，也可追加 `--attach` 接入并重置独占的标准场景。锚定基座，先将夹爪移动到抓取点下方。点预测与预留校准裕度两组使用相同初态、随机种子和横向命令偏移。每轮枚举未来 3 步的 343 条候选序列，按位置、接触力和闭合变化量选出可行序列中代价最小的一条，仅执行首步。无解时张开夹爪、重新对准。

- 通过 `/arm/cmd_ee_pos` 和 `/gripper/cmd_position` 控制机械臂与夹爪。模型的闭合量 0、0.6、1 分段映射到夹爪行程的 0%、94%、100%，接触起点为教学近似，可调整 `contact_fraction`。
- 每 25 个物理步读取 `/arm/ee_pos_world`、`/contact/states` 并替换模型状态。用 `/joint_states` 核对夹爪响应。闭合位置按采样末值检查，限力按窗口内收到的最大接触力检查。横向扰动进入实际末端指令，读回的观测保持原值。
- `outputs/trajectory.csv` 按步记录决策前观测、指令、偏移、预测、执行反馈、可行序列数、回退和越界。`summary.csv`、`decision.png` 汇总两种方案。改变 `coverage` 或 `force_limit_n`，观察误差裕度对可行域和跟踪性能的影响。降阶校准不能保证在 Isaac Sim 中满足所有约束。

## 保存结果

各实验的 `outputs/report.html` 可独立打开，内含图表、数据分析及配置。`config.json` 记录本次参数。重复运行会更新同名文件，比较不同配置前请另存。输出、日志和临时文件由各实验独立忽略。
