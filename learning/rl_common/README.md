# RFlyArm 强化学习公共模块

两个 Gym 环境共享训练流程、机械规格、USD 查找、关节初始化与部分张量奖励公式。环境选择、重置、坐标变换、抓取条件、终止条件和 PPO 超参数仍由各自扩展管理。

| 任务 | Gym ID | 策略输入 / 输出 | 训练时随机化初始回合长度 |
| --- | --- | --- | --- |
| [固定平台](../../bulb_removal_rl/README.md) | `Isaac-RFlyArm-BulbRemoval-v0` | 23 / 6 | 开 |
| [自由悬停](../../bulb_removal_hover_rl/README.md) | `Isaac-RFlyArm-BulbRemoval-Hover-v0` | 38 / 6 | 关 |

两个任务保留原来的 `scripts/rsl_rl/train.py` 与 `play.py`。直接使用这些脚本时，在对应项目目录运行，日志仍写入该目录下的 `logs/rsl_rl/<experiment_name>`。悬停任务内置飞控不占用 PPO 输出维度。两套策略输入不同，加载检查点时应使用对应的任务。

## 验证

在仓库根目录执行。CPU 测试覆盖旧命令行参数、规格、奖励公式和轨迹记录。张量测试需要 PyTorch。

```bash
python -m pytest -q tests/rl
```

在装有 Isaac Lab 的主机上，以下命令分别运行两个并行环境。每次先用零动作步进，中途仅重置第一个环境，再执行固定种子的随机动作。脚本检查观测形状、奖励与局部重置，不启动训练或导出策略。

```bash
~/IsaacLab/isaaclab.sh -p -m learning.rl_common.smoke \
  --task Isaac-RFlyArm-BulbRemoval-v0 --num_envs 2 --steps 12 --viz none
~/IsaacLab/isaaclab.sh -p -m learning.rl_common.smoke \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 --num_envs 2 --steps 12 --viz none
```

加上 `--trace /tmp/rl-check.npz` 可记录动作、观测、奖励、终止和截断标志。分项奖励 `reward_terms` 与 `reward_names` 顺序一致，已经计入每步时间长度。不同任务和版本请使用不同输出路径。

加上 `--benchmark --num_envs 128 --steps 192`，检查完成后另做 32 步预热，再以相同种子测量随机动作下的并行环境吞吐量和 PyTorch 峰值分配。该指标不包含 PPO 参数更新，显存统计也不包含 PhysX 或渲染器自行分配的内存。
