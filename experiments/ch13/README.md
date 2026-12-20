# 第 13 章　基于预训练大模型的具身操作

在 Ubuntu 或 Windows 上，按[项目说明](../../README.md)配置环境后，从 RflyArm 仓库根目录运行下列命令。如系统仅提供 `python3`，请用它替换命令中的 `python`。

需要 PyTorch、Transformers、huggingface_hub、NumPy、Pillow、Matplotlib 和 PyYAML。实验 1 默认读取已有图集，实验 2 自动启动 Isaac Sim。在图形桌面运行时，每项实验结束后自动打开报告。无桌面或批量运行时，在对应命令末尾加 `--headless`，只保存结果，不打开仿真窗口和浏览器。

## 实验 1　预训练模型的零样本识别与微调

```sh
python experiments/ch13/exp01_zero_shot_lora/run.py
```

用三条英文描述对灯泡、螺口灯座、按钮做零样本分类。冻结 TinyCLIP，在视觉投影上学习两个秩为 4 的低秩因子。默认使用 18 张训练图与 36 张独立测试图，后者增加了视角和尺度变化。默认读取本章 [仿真图集](common/targets.jpg)。Isaac Sim RTX 渲染项目中的灯泡、灯座 USD 和本章单独建模的按钮。每类前 6 张为正面附近视角，后 12 张为更斜的视角，改变照明与背景。训练和测试共用物体模型，结果只衡量跨视角迁移。流程无需在线启动仿真。如需复采，在项目根目录执行 `python experiments/ch13/common/capture.py` 将覆盖图集。候选动作由类别映射，只用于解释可供性。

若已有真实图像，可追加 `--data ./lamp_data`。需先将来源互不重叠的数据放在 `train` 和 `test` 下，各含 `0`（灯泡）、`1`（灯座）、`2`（按钮）三个目录。每类读取按文件名排序的前 N 张 PNG 或 JPEG，数量由实验内 `config.yaml` 设定。固定测试集，改变每类训练张数即可比较数据需求。

输出包含预测明细、训练损失、分类混淆矩阵及本批次的适配权重 `lora.pt`。观察误分类会给出何种错误的交互建议。

## 实验 2　VLA 的分层部署与实时性

```sh
python experiments/ch13/exp02_vla_control/run.py
```

默认打开 Isaac Sim 三维窗口，通过 ROS 2 读取位姿并发送速度。使用已有独占标准场景时可追加 `--attach`，运行前会重置场景。`--attach` 与 `--headless` 互斥。高层由图文编码器、低秩适配和示教速度回归头组成，每次从固定种子独立拟合。默认指令选择灯座。用 `--target 0`、`--target 1` 或 `--target 2` 切换灯泡、灯座、按钮。实验采用简化的横向对准任务，使用预采集的三类 RTX 目标图块，每次按实测飞行器位置更新虚拟目标的水平偏移并闭环发送速度。没有使用相机检测器或通用机器人基础策略。

每 25 个物理步推理一次。读取 `/drone/pose`，输出限幅的 `/drone/cmd_vel`。当决策过期或识别置信度不足时，交给底层零速制动。记录同初态下的实测耗时与额外注入 140 ms 的对照组，检查 `closed_loop.csv` 中的降级原因、速度、误差。延迟通过消息年龄模拟，物理引擎按步推进。实际部署仍须测量整个相机与控制链路。

## 模型与报告

首次使用时自动获取固定版本的 [TinyCLIP 权重](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/tree/a2a8c6eaa2549ad66eb7c31b85022bf58273a26c)，并逐文件校验 SHA-256。本地缓存完整后可离线运行。离线安装可将该版本的 `model.safetensors`、`config.json`、`preprocessor_config.json`、`tokenizer.json` 放入用户主目录下的 `.cache/rflyarm/tinyclip-a2a8c6e/`，或设置 `RFLYARM_TINYCLIP` 指向这些文件所在目录。

各实验的 `outputs/report.html` 可单独离线查看。运行会更新本实验的 CSV、配置和 PNG，保留旧结果前请先另存。
