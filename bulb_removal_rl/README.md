# RFlyArm Bulb Removal RL

> 基于 Isaac Lab `ManagerBasedRLEnv` 和 RSL-RL PPO 的 30°拆灯任务。

## 简介

策略控制 RFlyArm 的 5 个臂关节和 1 个夹爪，把吸顶灯泡逆时针旋松 30°。

- 灯泡通过 `ceiling_screw_joint` 与天花板相连，物理行程 `[-180°, 0°]`；松开进度直接用 `-q` 表示，任务目标 `30°`。
- 每次复位随机平移整个臂/平台底座 `dx, dy = ±5 mm`，高度和姿态不变。
- 回合长 `8.0 s`，控制频率 60 Hz（`decimation=1`），即 480 个控制步。终止条件只有超时，无提前成功或失败终止。
- 奖励区分「有效抓取」和「灯泡转动」：六个门控全部满足时旋转奖励才计入，避免空抓或碰飞灯泡获得奖励。

默认 4096 个并行环境。资产从父仓库读取：
`Collected_World/SubUSDs/rflyarm_flu.usda` 与 `target_bulb.usd`。

## 安装

请先按[根目录安装说明](../README.md#安装)配置 Isaac Lab 3.1.0、Isaac Sim 6.2.0 和配套的 RSL-RL，再安装本任务。

```bash
cd ~/RflyArm/bulb_removal_rl
uv pip install --python ~/IsaacLab/.venv/bin/python -e \
  source/bulb_removal_rl
```

## 验证

[公共模块与回归验证](../learning/rl_common/README.md) 说明了如何检查策略输入、局部重置和分项奖励。

列出已注册环境，确认安装成功：

```bash
~/IsaacLab/.venv/bin/python scripts/list_envs.py
```

运行零动作代理：

```bash
~/IsaacLab/.venv/bin/python scripts/zero_agent.py \
  --task Isaac-RFlyArm-BulbRemoval-v0 \
  --num_envs 1
```

该代理保持 5 个主动臂关节为 `0 rad`，并用非负原始动作保持夹爪主关节的
`+0.5 rad` 打开目标。

运行随机动作代理：

```bash
~/IsaacLab/.venv/bin/python scripts/random_agent.py \
  --task Isaac-RFlyArm-BulbRemoval-v0 \
  --num_envs 1
```

零动作和随机动作代理默认打开 Kit 窗口。追加 `--viz none --max_steps 100` 可无界面运行 100 步，也可按 `Ctrl+C` 结束。

## 动作

6 维连续动作，不做裁剪；关节限位由 USD 资产和 PhysX 关节约束保证。

| 维度 | 关节 | 语义 |
| --- | --- | --- |
| 0-4 | `arm_joint1/2/3/5/6` | `JointPositionAction`，相对 `q_default` 的位置偏移（弧度）。零动作即保持默认位姿 |
| 5 | `gripper_joint_r1` | `BinaryJointPositionAction`，非负→张开 `+0.5 rad`，负→闭合 `-0.5 rad` |

## 观测

策略输入共 23 维，开启观测扰动，不输入相机、接触力或力矩：

`6` 个动作控制关节绝对位置 + `6` 个相对速度
+ `1` 个灯泡关节角度 + `1` 个灯泡角速度
+ `3` 维 TCP→抓取环向量 + 上一步完整 `6` 维动作。

TCP 定义在 `link_6` 局部系：`p_TCP_world = p_link6_world + R_link6_world · [0, 0, 0.16]`。
末端和灯泡位姿均由 Isaac Lab 的 `FrameTransformer` 提供，末端与物体各用一个传感器，避免误把刚体位姿与坐标系位姿相减。

## 抓取门控

多个奖励项共用一组布尔门控。前四项构成「抓取包络」，作为 pre-grasp 判据，不要求夹爪闭合；六项全满足构成「有效抓取」。

| 门控 | 条件 |
| --- | --- |
| `tcp_close` | `‖p_TCP − p_grasp‖ ≤ 0.06 m` |
| `pose_aligned` | `-y_TCP · z_bulb ≥ 0.8` |
| `fingertips_enclosed` | 两指尖沿 TCP 局部 x 轴呈左负右正有序包夹 |
| `fingertips_world_x_close` | 两指尖与抓取环的世界 x 距离 ≤ `5 mm` |
| `gripper_closed` | 夹爪主关节 ≤ `-0.4 rad` |
| `effective_grasp` | 以上全部满足 |

`0.06 m` 由实测标定。夹爪在离灯泡轴 `43 mm` 处夹持，`grasp_ring` 位于轴上（径向偏移 `0.00 mm`），因此正确抓取时 `‖p_TCP − p_grasp‖` 不低于约 `42 mm`：实测闭合 `42.2 mm`、张开 `50.7-53.0 mm`。取 `50 mm` 时夹爪张开状态无法通过该门控，而包络不要求闭合；取 `60 mm` 时张开留约 `7 mm` 余量、闭合留约 `18 mm`，包络可作为 pre-grasp 判据。

## 奖励

| 奖励项 | 公式 | 权重 | 值域（加权） |
| --- | --- | --- | --- |
| `approach_ee_bulb` | `exp(-d/0.12)`，无硬阈值 | `2.0` | `(0, 2.0]`，`d=0` 时取 `2.0` |
| `align_ee_bulb` | `1 - arccos(-y_TCP·z_bulb)/π` | `0.5` | `[0, 0.5]` |
| `approach_gripper_bulb` | 包夹时 `(0.005-d_l)+(0.005-d_r)` | `5.0` | 未包夹恒 `0`；包夹时上界 `0.05`，指尖偏离超 `5 mm` 时为负 |
| `align_grasp_around_bulb` | TCP 局部 x 左负右正有序包围掩码 | `0.125` | `{0, 0.125}` |
| `grasp_bulb` | 有效包络 `× (0.5 - q_r1)` | `0.5` | `[0, 0.5]`（`q_r1` 命令域 `[-0.5, 0.5]`） |
| `rotate_progress` | 有效抓取 `× (-q_screw)` | `7.5` | `[0, 23.6]`（螺纹行程 `[-180°, 0°]`）；`30°` 处为 `3.93` |
| `multi_stage_rotate` | 有效抓取门控的 `1°/20°/30°` 三阶段 `0.5/1.0/1.0` | `1.0` | `{0, 0.5, 1.5, 2.5}` |
| `action_rate` | 6 维动作变化率 L2 | `-0.0001` | `≈ -0.001`（sigma `0.8875` 实测） |
| `joint_vel` | 6 个受控关节速度 L2 | `-0.0001` | `≈ -0.006`（sigma `0.8875` 实测） |

`rotate_progress` 同时统计七个回合级指标（各门控通过时间占比、最大旋转进度），经 `extras["log"]` 上报，用于区分真实成功和假成功。

## 训练

从零开始：

```bash
cd ~/RflyArm/bulb_removal_rl
~/IsaacLab/.venv/bin/python scripts/rsl_rl/train.py \
  --task Isaac-RFlyArm-BulbRemoval-v0 \
  --num_envs 4096 \
  --max_iterations 10000 \
  --experiment_name bulb_removal_30deg \
  --logger wandb \
  --log_project_name bulb_removal_30deg \
  --viz none
```

从已有 checkpoint 续训：

```bash
cd ~/RflyArm/bulb_removal_rl
~/IsaacLab/.venv/bin/python scripts/rsl_rl/train.py \
  --task Isaac-RFlyArm-BulbRemoval-v0 \
  --num_envs 4096 \
  --max_iterations 100000 \
  --experiment_name bulb_removal_30deg \
  --logger wandb \
  --log_project_name bulb_removal_30deg \
  --viz none \
  --resume \
  --load_run 2026-08-15_01-13-32 \
  --checkpoint model_6950.pt
```

`--load_run` 取 `logs/rsl_rl/bulb_removal_30deg/` 下的目录名。当前发布模型的血缘是
`2026-08-15_01-13-32`（`model_1300..model_6950`）→ `2026-08-16_01-51-15`（`model_6950..model_9000`）。

PPO 超参：actor/critic 均为 `[256, 128, 64]` ELU MLP，`num_steps_per_env=96`，学习率 `5e-4` 自适应调度，`desired_kl=0.02`，`gamma=0.99`，`lam=0.95`，`entropy_coef=1e-3`，checkpoint 每 50 次迭代保存。

## 部署

```bash
cd ~/RflyArm/bulb_removal_rl
~/IsaacLab/.venv/bin/python scripts/rsl_rl/play.py \
  --task Isaac-RFlyArm-BulbRemoval-v0 \
  --num_envs 1 \
  --checkpoint logs/rsl_rl/bulb_removal_30deg/2026-08-16_01-51-15/model_9000.pt \
  --viz kit
```

`--checkpoint` 相对上面 `cd` 进入的目录解析。

追加 `--video --video_length <步数>` 录制视频，落在 checkpoint 所在 run 目录的 `videos/play/` 下。`--video_length` 到达即退出，取值小于 480 时不覆盖完整回合。

测量指标使用下面的命令，跑满整个回合并输出统计：

```bash
cd ~/RflyArm/bulb_removal_rl
~/IsaacLab/.venv/bin/python scripts/rsl_rl/play.py \
  --task Isaac-RFlyArm-BulbRemoval-v0 \
  --num_envs 1 \
  --checkpoint logs/rsl_rl/bulb_removal_30deg/2026-08-16_01-51-15/model_9000.pt \
  --viz none \
  --seed 42 \
  --diagnose_grasp \
  --grasp_metrics_interval 0.0167
```

`--diagnose_grasp` 按 `--grasp_metrics_interval` 打印 `[GRASP_LIVE]` 行（六个门控的实时数值与布尔结果、各奖励分量取值、当前回合各门控的通过时间占比），回合末尾打印一行 `[REWARD_SUMMARY]` 汇总。该能力由本项目在 `play.py` 中新增。

## 单回合部署实验结果（10 次）

使用单个环境连续完成 10 次实验。每个回合完整运行 480 个控制步；控制频率为 60 Hz，对应 8.000 s 仿真时间。成功表示回合内物理松开角度曾严格大于 30°；回合结束松开角度取第 480 步物理推进完成后、自动复位前的最终值。首次达标控制步数从 1 开始计数，首次达标仿真时间为该步数除以 60。

| 次数 | 成功/失败 | 回合结束松开角度（°） | 首次达标控制步数（步） | 首次达标仿真时间（s） |
| ---: | :---: | ---: | ---: | ---: |
| 1 | 成功 | 140.598 | 143 | 2.383 |
| 2 | 成功 | 77.701 | 100 | 1.667 |
| 3 | 成功 | 173.369 | 66 | 1.100 |
| 4 | 成功 | 108.573 | 169 | 2.817 |
| 5 | 成功 | 59.329 | 92 | 1.533 |
| 6 | 成功 | 87.679 | 94 | 1.567 |
| 7 | 成功 | 108.053 | 60 | 1.000 |
| 8 | 成功 | 146.590 | 96 | 1.600 |
| 9 | 成功 | 41.581 | 375 | 6.250 |
| 10 | 成功 | 88.056 | 109 | 1.817 |

## 项目架构

```text
bulb_removal_rl/
├── scripts/
│   ├── list_envs.py                     # 列出 `Isaac-RFlyArm-` 前缀的已注册环境及其配置入口
│   ├── zero_agent.py                    # 零动作代理：臂关节保持 0 rad、夹爪保持张开，验证初态
│   ├── random_agent.py                  # 随机动作代理，验证动作空间与环境步进
│   └── rsl_rl/
│       ├── train.py                     # PPO 训练入口，支持 --resume 续训与 wandb 日志
│       ├── play.py                      # 部署入口，附 --diagnose_grasp 实时打印抓取门控
│       └── cli_args.py                  # RSL-RL 命令行参数定义，train 与 play 共用
├── source/bulb_removal_rl/
│   ├── setup.py                         # 包安装脚本，从 config/extension.toml 读取元数据
│   ├── pyproject.toml                   # 构建后端声明（setuptools + toml）
│   ├── config/extension.toml            # Kit 扩展清单：模块入口与依赖
│   ├── docs/CHANGELOG.rst               # 变更记录
│   └── bulb_removal_rl/
│       ├── ui_extension_example.py      # Kit UI 扩展示例（模板残留，任务不使用）
│       └── tasks/manager_based/bulb_removal_rl/
│           ├── __init__.py              # 注册 `Isaac-RFlyArm-BulbRemoval-v0`
│           ├── bulb_removal_rl_env_cfg.py   # 场景/动作/观测/事件/奖励/终止全部配置与阈值常量
│           ├── bulb_removal_rl_env.py       # ManagerBasedRLEnv 子类，挂接可视化
│           ├── visualization.py             # 仅渲染用标记：角度状态球与任务坐标轴
│           ├── agents/rsl_rl_ppo_cfg.py     # PPO 超参（网络结构、num_steps_per_env 等）
│           └── mdp/
│               ├── __init__.pyi         # 导出清单，lazy_export 的唯一数据源
│               ├── __init__.py          # 调用 lazy_export() 建立惰性命名空间
│               ├── spawners.py          # RFlyArm 与灯泡的 USD 生成，含关节速度/电枢参数
│               ├── observations.py      # 观测项：TCP/指尖/抓取环位姿、关节量、夹爪开度
│               ├── rewards.py           # 奖励项：TCP 接近、位姿对齐、有效抓取、旋转进度
│               ├── terminations.py      # 终止项定义（当前配置只启用超时）
│               └── episode_metrics.py   # 真实成功率统计，区分达标与假成功
├── logs/rsl_rl/<experiment>/<run>/      # 训练产物（checkpoints、tensorboard、exported/）
├── wandb/                               # Weights & Biases 本地运行记录
└── README.md
```
