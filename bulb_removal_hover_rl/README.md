# RFlyArm 自由悬浮拆灯强化学习

> 基于 Isaac Lab `ManagerBasedRLEnv` 和 RSL-RL PPO 的自由悬浮拆灯任务。

## 简介

内部飞控负责六旋翼平台悬停，PPO 只控制 5 个机械臂关节和 1 个夹爪命令，使灯泡逆时针旋松 30°。

| 项目 | 当前配置 |
| --- | --- |
| 环境 ID | `Isaac-RFlyArm-BulbRemoval-Hover-v0` |
| 物理频率 | 100 Hz，`sim.dt=0.01 s` |
| 策略频率 | 50 Hz，`decimation=2` |
| 回合长度 | 8 s，最多 400 个策略步 |
| 动作/观测 | 6 维动作，38 维观测 |
| 默认环境数 | 1024，可由 `--num_envs` 覆盖 |
| 平台初始/悬停位置 | `(0.06, -0.20, 0.295) m` |
| 灯泡位置 | `(0.0, 0.0, 0.907665) m` |
| 任务目标 | 旋松角 `-q_screw >= 30°` |

达到 30° 不会自动结束回合。回合只会因超时、平台线速度超限或平台角速度超限结束。

资产从父仓库读取：

```text
~/RflyArm/Collected_World/SubUSDs/rflyarm_flu.usda
~/RflyArm/Collected_World/SubUSDs/target_bulb.usd
```

## 安装

请先按[根目录安装说明](../README.md#安装)配置 Isaac Lab 3.1.0、Isaac Sim 6.2.0 和配套的 RSL-RL，再安装本任务。

```bash
cd ~/RflyArm/bulb_removal_hover_rl
uv pip install --python ~/IsaacLab/.venv/bin/python -e \
  source/bulb_removal_hover_rl
```

## 验证

[公共模块与回归验证](../learning/rl_common/README.md) 说明了如何检查策略输入、局部重置和分项奖励。

列出已注册环境：

```bash
cd ~/RflyArm/bulb_removal_hover_rl
~/IsaacLab/.venv/bin/python scripts/list_envs.py --keyword RFlyArm
```

输出应包含 `Isaac-RFlyArm-BulbRemoval-Hover-v0`。

运行零动作代理：

```bash
~/IsaacLab/.venv/bin/python scripts/zero_agent.py \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 \
  --num_envs 1
```

零动作保持机械臂默认位姿和夹爪张开，内部飞控仍持续悬停。正常情况下运行 400 步后由 `time_out` 截断。

运行随机动作代理，仅检查动作接口和环境步进：

```bash
~/IsaacLab/.venv/bin/python scripts/random_agent.py \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 \
  --num_envs 1
```

随机机械臂动作可能触发速度超限，不代表训练策略性能。

无界面运行使用 `--viz none`，需要 Kit 窗口时使用 `--viz kit`。

## 动作

PPO 输出 6 维动作；内部飞控是 0 维动作项，不占用策略输出。

| 维度 | 动作 | 语义 |
| --- | --- | --- |
| 0-4 | `arm_joint1/2/3/5/6` | 相对默认位置的关节目标偏移，单位 rad |
| 5 | `gripper_joint_r1` | 非负时张开到 `+0.5 rad`，负值时闭合到 `-0.5 rad` |

机械臂目标不是在当前关节角上累计的增量。`arm_joint4` 和夹爪随动关节不由策略直接控制。

## 观测

策略观测共 38 维，不使用相机、接触力或历史帧堆叠。

| 切片 | 内容 |
| --- | --- |
| `obs[0:12]` | 平台位置误差、姿态误差、线速度和角速度 |
| `obs[12:18]` | 5 个机械臂关节和主动夹爪的实际位置 |
| `obs[18:24]` | 上述 6 个关节相对默认速度；默认速度为 0 时即实际速度 |
| `obs[24:26]` | 灯泡螺纹关节相对位置和速度 |
| `obs[26:29]` | 抓取环坐标系中的 TCP 到抓取环向量 |
| `obs[29:32]` | TCP 相对目标抓取姿态的误差 |
| `obs[32:38]` | 上一步执行的 PPO 动作 |

旋松时 `obs[24]` 为负，旋松角取 `-obs[24]`；达到 30° 时约为 `obs[24] <= -pi/6`。

## 抓取门控

| 门控 | 条件 |
| --- | --- |
| `tcp_close` | TCP 到抓取环距离不超过 `0.06 m` |
| `pose_aligned` | TCP 与灯泡轴对齐分数不低于 `0.8` |
| `fingertips_enclosed` | 两指尖沿 TCP 局部 x 轴有序包围灯泡 |
| `fingertips_world_x_close` | 两指尖到抓取环的世界 x 距离均不超过 `0.005 m` |
| `grasp_envelope` | 上述四项同时满足，不要求夹爪闭合 |
| `effective_grasp` | `grasp_envelope` 成立且夹爪关节不高于 `-0.4 rad` |

## 奖励

当前主环境保留悬停稳定奖励，机械臂奖励权重与固定平台版一致。所有奖励由 Isaac Lab `RewardManager` 按 `step_dt=0.02 s` 计算。

| 奖励项 | 简要说明 | 权重 |
| --- | --- | ---: |
| `position` | 惩罚平台偏离悬停点 | `-0.5` |
| `attitude` | 惩罚平台偏离目标姿态 | `-0.5` |
| `linear_velocity` | 惩罚平台线速度 | `-0.05` |
| `angular_velocity` | 惩罚平台角速度 | `-0.20` |
| `failure_termination` | 线速度或角速度超限时处罚一次 | `-10000.0` |
| `approach_ee_bulb` | 鼓励 TCP 接近抓取环 | `2.0` |
| `align_ee_bulb` | 鼓励 TCP 对准灯泡轴 | `0.5` |
| `approach_gripper_bulb` | 鼓励有序包围后的两指尖接近抓取环 | `5.0` |
| `align_grasp_around_bulb` | 奖励两指尖有序包围灯泡 | `0.125` |
| `grasp_bulb` | 抓取包络内奖励夹爪闭合 | `0.5` |
| `rotate_progress` | 记录包络指标；有效抓取后奖励旋松角 | `7.5` |
| `multi_stage_rotate` | `1°/20°/30°` 分阶段旋转奖励 | `1.0` |
| `action_rate` | 惩罚 6 维机械臂/夹爪动作突变 | `-0.0001` |
| `joint_vel` | 惩罚 6 个受控关节速度 | `-0.0001` |

上述 9 个机械臂奖励项与固定平台版采用相同权重。

## 回合结束条件

| 终止项 | 条件 | 结果 |
| --- | --- | --- |
| `time_out` | 达到 8 s，即 400 个策略步 | truncation，不触发失败惩罚 |
| `linear_speed_out` | 平台线速度范数大于 `5 m/s`，或出现 NaN/Inf | termination，触发 `failure_termination` |
| `angular_speed_out` | 平台角速度范数大于 `4 rad/s`，或出现 NaN/Inf | termination，触发 `failure_termination` |

达到 30°、位置漂移、姿态倾斜和接触不会直接结束回合。

## 训练

从零开始训练：

```bash
cd ~/RflyArm/bulb_removal_hover_rl
~/IsaacLab/.venv/bin/python scripts/rsl_rl/train.py \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 \
  --num_envs 4096 \
  --max_iterations 10000 \
  --experiment_name bulb_removal_hover_30deg \
  --logger wandb \
  --log_project_name bulb_removal_hover_30deg \
  --viz none
```

训练结果保存在：

```text
logs/rsl_rl/bulb_removal_hover_30deg/<RUN_DIRECTORY>/
```

从兼容 checkpoint 续训：

```bash
~/IsaacLab/.venv/bin/python scripts/rsl_rl/train.py \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 \
  --num_envs 4096 \
  --max_iterations 10000 \
  --experiment_name bulb_removal_hover_30deg \
  --logger wandb \
  --log_project_name bulb_removal_hover_30deg \
  --viz none \
  --resume \
  --load_run RUN_DIRECTORY \
  --checkpoint model_N.pt
```

`RUN_DIRECTORY` 是实验目录下的运行时间目录。仅在动作、观测和奖励配置一致时续训；奖励结构改变后建议从零开始训练，避免沿用不匹配的 critic 和优化器状态。

## 部署

回放 checkpoint：

```bash
cd ~/RflyArm/bulb_removal_hover_rl
~/IsaacLab/.venv/bin/python scripts/rsl_rl/play.py \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 \
  --num_envs 1 \
  --checkpoint logs/rsl_rl/bulb_removal_hover_30deg/RUN_DIRECTORY/model_N.pt \
  --viz kit
```

回放时按 `Ctrl+C` 退出。脚本会在 checkpoint 所在 run 的 `exported/` 目录导出 `policy.pt` 和 `policy.onnx`。

录制 400 个策略步：

```bash
~/IsaacLab/.venv/bin/python scripts/rsl_rl/play.py \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 \
  --num_envs 1 \
  --checkpoint logs/rsl_rl/bulb_removal_hover_30deg/RUN_DIRECTORY/model_N.pt \
  --viz none \
  --video \
  --video_length 400
```

视频保存在 checkpoint 所在 run 的 `videos/play/` 目录。

## 项目架构

```text
bulb_removal_hover_rl/
├── scripts/
│   ├── list_envs.py               # 环境注册检查
│   ├── zero_agent.py              # 零动作验证
│   ├── random_agent.py            # 随机动作验证
│   ├── absolute_wrench_probe.py   # 悬停与扰动诊断
│   └── rsl_rl/
│       ├── train.py               # PPO 训练
│       └── play.py                # checkpoint 回放、导出和录像
├── source/bulb_removal_hover_rl/  # 环境与算法配置
└── logs/rsl_rl/                   # checkpoint、事件日志和导出模型
```
