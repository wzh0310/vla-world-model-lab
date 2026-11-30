# VLA 微调模块（vla_finetune）

**基于 OpenVLA 的轻量化 LoRA / QLoRA 微调方案，面向桌面操作任务。** 本模块以
OpenVLA-7B（4bit NF4 量化）为底座，在 MuJoCo PushCube（Panda 机械臂推方块到红色目标）
任务上完成数据构建、微调、闭环评估、泛化与跨任务少样本适配的完整链路，并提供统一的
工程门面（配置驱动、一键启动、可干跑）。

> 本目录是**统一入口**，底层实现仍在 `src/vla_finetune/` 与 `vla/`，以子进程方式调用，
> 因此历史实验（tag `v1.7`~`v1.9`）的结果完全可复现。
> 所有数字均来自容器内 A6000 的真实实验，未做修饰；完整分析见
> `docs/VLA微调与泛化完整实验报告.md`。

---

## 1. 项目简介

视觉-语言-动作模型（VLA）把图像 patch token 与语言 token 拼接后送入语言主干统一
self-attn，直接自回归生成机器人动作。相比只吃状态或固定视觉输入的 BC / ACT 策略，
VLA 的潜在优势是**语言条件化**与**跨任务快速适配**。本模块要回答的问题是：这些优势
在真实可控的 PushCube 任务上是否成立，边界在哪里。

模块能力一览：

| 能力 | 入口 | 说明 |
|---|---|---|
| 单步 / 闭环推理 | `vla/inference/`、`vla_finetune/inference.py` | 官方 prompt + 7D 动作映射，`direct_phys` 直用物理位移 |
| 数据构建 | `vla/data/`、`vla_finetune/data/` | 25 条示教 → 语言标注 → 三元组 → 标准化 → HF Dataset / LeRobot |
| LoRA / QLoRA 微调 | `src/vla_finetune/`、`vla_finetune/train.py` | PEFT rank=8 / alpha=16，4bit NF4，冻结视觉塔 |
| 闭环与泛化评估 | `vla/eval/`、`vla_finetune/eval.py` | 指令 / 起点 / 目标泛化、少样本跨任务、与 ACT 同场景对比 |
| 演示与图表 | `vla/eval/record_demo_suite.py` 等 | 真实 rollout 视频、关键帧拼图、中文图表 |

**关键口径**：动作扩维固定为 `[dx,dy,dz,g] → [dx,dy,dz,0,0,0,g]`；统计量注册为项目
专属 key `pushcube_vla`（**禁止**沿用底座 `bridge_orig`）；闭环成功判据统一为方块中心
距目标 **< 0.03 m**。

---

## 2. 环境依赖

在项目 `vla` conda 环境中准备（所有操作在容器 `wzh-ai` 内执行）。模型权重不入库，
存放于仓库外的 `/data/wzh/robot/models/openvla-7b`。

### 2.1 核心依赖（版本锁定）

OpenVLA 自定义模型代码来自 HuggingFace 仓库内的 `modeling_prismatic.py` /
`processing_prismatic.py`，官方对三个核心包有**硬锁定**，不能简单升级到最新版：

| 包 | 版本 | 锁定原因 |
|---|---|---|
| Python | 3.12.16 | 容器既有环境 |
| torch | 2.6.0+cu124 | 满足 `>=2.2` |
| transformers | 4.40.1 | OpenVLA 硬锁定，更高版本破坏 `trust_remote_code` 加载 |
| tokenizers | 0.19.1 | OpenVLA 硬锁定 |
| timm | 0.9.10 | OpenVLA 硬锁定 |
| peft | 0.11.1 | 官方 LoRA 脚本默认版本 |
| accelerate | 0.30.1 | 新版 `dispatch_model` 会对 4bit 模型调用 `.to()` 而报错 |
| datasets | 3.6.0 | 与 huggingface-hub 0.36 兼容 |

```bash
PIP=/opt/miniconda3/envs/vla/bin/pip
$PIP install transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10 \
    peft==0.11.1 datasets==3.6.0 huggingface_hub==0.36.0 \
    accelerate==0.30.1 diffusers==0.30.3
$PIP check   # 期望：No broken requirements found
```

### 2.2 模型权重准备

底座为 `openvla/openvla-7b`（DINOv2 + SigLIP 双视觉编码器 + Llama-2 7B），本地约 15 GB。
官方 CDN 单连接仅 0.03–0.23 MB/s，实际使用 ModelScope 镜像三分片并行下载（约 25 分钟）：

```bash
/opt/miniconda3/envs/vla/bin/pip install modelscope
/opt/miniconda3/envs/vla/bin/modelscope download \
    --model zixiaoBios/openvla-7b \
    --local_dir /data/wzh/robot/models/openvla-7b
```

下载后核对三个 safetensors 分片大小为 6948961960 / 6971232040 / 1162406824 字节。
最简加载验证：`$VLA scripts/verify_openvla_load.py --model-dir /data/wzh/robot/models/openvla-7b --predict`。

### 2.3 显存参考（A6000 48GB 实测）

| 模式 | 加载耗时 | 显存分配/保留 | 单步推理 |
|---|---|---|---|
| bf16 | 11.7 s | 15.13 / 15.17 GB | 0.96 s |
| int4 NF4 | 35.0 s | 4.38 / 4.55 GB | 1.31 s |

int4 路径两个关键细节已固化到脚本：量化模型必须显式传 `device_map` 且加载后不能再
`.to()`；视觉编码器权重为 fp16，输入需同为 fp16。

---

## 3. 快速上手（三步复现）

以下命令均在**容器 `wzh-ai`、仓库根目录、`vla` 环境**执行。GPU 全流程约数十分钟。
统一设置 `MUJOCO_GL=egl`，否则观测图像为全零占位。

### 第 1 步 · 数据准备

从原始轨迹到可训练的三元组数据集（原始采集在 `mujoco` 环境，其余在 `vla` 环境）：

```bash
# 采集（EGL 离屏渲染，约十余分钟；已有 outputs/data/ 则跳过）
MUJOCO_GL=egl /opt/miniconda3/envs/mujoco/bin/python scripts/collect_vla_demos.py
# 校验 → 可视化抽检 → 语言标注与三元组配对
/opt/miniconda3/envs/vla/bin/python vla/data/audit_vla_quality.py
/opt/miniconda3/envs/vla/bin/python vla/data/build_vla_triplets.py
# 标准化：图像 resize 224 / RGB·CHW / [0,1]，动作 min-max → [-1,1]，类别分层 20/5
/opt/miniconda3/envs/vla/bin/python vla/data/preprocess_vla_data.py
```

### 第 2 步 · 微调训练

```bash
PY=/opt/miniconda3/envs/vla/bin/python
# 2a) 先干跑，确认命令链不占 GPU
$PY vla_finetune/train.py --profile default --dry-run
# 2b) 管线贯通验证
$PY vla_finetune/train.py --profile default --smoke
# 2c) 正式训练（Trainer 版 QLoRA，rank=8 / alpha=16，按 eval_loss 存最优 adapter）
$PY vla_finetune/train.py --profile default
# 2d) 配置驱动一键启动（如 rank 消融，命令行覆盖任意字段）
$PY vla_finetune/run.py --config vla_finetune/configs/run_ablation.yaml \
    --set args.lora_rank=16 --dry-run
```

配置分三类：`default.yaml`（默认）、`ablation.yaml`（秩消融固定 192 步）、
`fewshot.yaml`（跨任务续训）。口径约定见 `vla_finetune/configs/README.md`。

### 第 3 步 · 推理与评估

```bash
PY=/opt/miniconda3/envs/vla/bin/python
# 单样本推理（官方 prompt + 动作映射）
$PY vla_finetune/inference.py --instruction "push the cube into the red marked area"
# 闭环成功率评估
$PY vla_finetune/eval.py --suite closed \
    --adapter results/vla_finetune_tuned/best_adapter --max-steps 50
# 泛化评估（指令 / 起点 / 目标）
$PY vla_finetune/eval.py --suite generalization
# 少样本跨任务评估
$PY vla_finetune/eval.py --suite cross
# 重新生成演示视频与中文图表
MUJOCO_GL=egl $PY vla/eval/record_demo_suite.py --out-dir results/vla_demo
$PY vla/eval/plot_report_charts.py
```

---

## 4. 实验结果

### 4.1 秩消融：拟合-控制背离

固定 192 步、lr=1e-4、seed=42、alpha=2r，仅变秩：

| 秩 r | 可训练参数 | 最优 eval_loss | 闭环成功率 | 平均距离改善 |
| --- | --- | --- | --- | --- |
| 4 | 2.10M (0.054%) | 2.067 | 0/15 | -0.0098 m |
| 8 | 4.19M (0.108%) | 2.004 | 0/15 | -0.0782 m |
| 16 | 8.39M (0.215%) | 1.963 | 0/15 | -0.0996 m |

验证损失随秩单调下降，闭环却全部失败。**关键对照**：rank=8 仅把 linear 调度改为
constant，成功率从 0 跃升到 6/15=0.40。结论：短预算下 lr 过早退火是主因，而非秩不足。
详见 `docs/LoRA秩消融与固定预算下的拟合控制背离.md`。

### 4.2 泛化：与 ACT 同场景对比

| 维度 | VLA | ACT | 口径说明 |
| --- | --- | --- | --- |
| 新指令（未见中文） | 0/30 | 26/30 | ACT 无语言输入，实为固定场景重复，不可直接比 |
| 新起点（±5cm） | 3/20 (0.15) | 4/20 (0.20) | 可比 |
| 新目标位置 | 4/20 (0.20) | 1/20 (0.05) | 可比，VLA 更优 |
| 总体 | 7/70 (0.10) | 31/70 (0.443) | 受指令项口径影响，不宜直接比 |

可比的起点 / 目标维度上，VLA 在目标泛化上明显优于 ACT，起点泛化略弱。VLA 中文指令
属语种级 OOD（训练全英文），7/10 条有正向推动但无一达到判据。
详见 `docs/VLA与ACT泛化性同场景对比.md`。

### 4.3 少样本跨任务：5 条示教适配

新任务"推到左边 / 右边"（目标 y 方向偏移），从最优 adapter 续训（lr=2e-5、constant、60 步）：

| 策略 | 左 | 右 | 总体 | 平均距离改善 |
| --- | --- | --- | --- | --- |
| VLA 基线（未适配） | 3/5 | 0/5 | 3/10 (0.30) | -0.0231 m |
| VLA few-shot（5 条） | 2/5 | 4/5 | 6/10 (0.60) | -0.0937 m |
| ACT（同场景） | 0/5 | 0/5 | 0/10 (0.00) | +0.0282 m |

3 条右侧示教即把"推右"从 0 提升到 0.80；代价是左侧从 0.60 降到 0.40（轻微灾难性遗忘）。
详见 `docs/少样本跨任务泛化与横向对比.md`。

### 4.4 图表

| 图表 | 内容 |
|---|---|
| `results/vla_report_charts/train_loss_curve.png` | 训练损失 + 每 64 步验证损失，展示过拟合与最优检查点 |
| `results/vla_report_charts/ablation_eval_loss.png` | 秩消融验证损失下降 vs 成功率全零 |
| `results/vla_report_charts/success_overview.png` | 各实验闭环成功率总览（同一 <0.03m 判据） |
| `results/vla_ablation/`、`vla_generalization/`、`vla_cross_task/` | 原始对比柱状图与数据表 |

---

## 5. 演示素材

6 段演示视频全部来自微调模型真实闭环 rollout（最优 adapter，int4，50 步上限），
每段附 `demo_meta.json` 记录指令、场景、距离轨迹与成败，**6/6 成功**：

| 类别 | 指令 / 场景 | 距离变化 |
|---|---|---|
| 基础指令跟随 | "push the cube into the red marked area" | 0.200 → 0.027 m |
| 多指令表述 1 | "push the cube into the red marked area" | 0.200 → 0.027 m |
| 多指令表述 2 | "push the cube into the red target zone" | 0.200 → 0.019 m |
| 多指令表述 3 | "move the cube to the red target" | 0.200 → 0.028 m |
| 位置泛化 · 目标前移 | 标准指令，目标 x 前移 | 0.251 → 0.020 m |
| 位置泛化 · 目标侧移 | 标准指令，目标 y 侧移 | 0.204 → 0.028 m |

**关键帧拼图**（6 段 × 首 / 中 / 末帧，中文标注距离变化）：

![VLA 演示关键帧](../results/vla_demo/demo_keyframes.png)

**基础演示循环动图**：

![基础指令跟随](../results/vla_demo/basic_demo.gif)

单段视频与元数据位于 `results/vla_demo/<tag>/demo.mp4`，例如
`results/vla_demo/basic_instruction_0_037/demo.mp4`。3 种表述均在默认场景下经
**含逐帧渲染的同等条件**筛选验证成功（脚本 `vla/eval/_screen_instr.py`），非虚构；
标准指令 "push the cube to the red target" 在起点微扰场景实测会失败，故未用于演示。
重录：`MUJOCO_GL=egl $PY vla/eval/record_demo_suite.py --out-dir results/vla_demo`；
关键帧拼图与 GIF：`$PY vla/eval/gen_demo_assets.py`。

---

## 6. 关键避坑指南

以下四条是本项目反复验证的经验，按重要程度排序：

1. **Prompt 模板必须严格对齐官方**
   预训练 VLA 有固定 prompt 格式，微调时必须与预训练模板完全一致，否则模型无法正确
   理解指令、效果会极差甚至反向。本项目统一使用
   `In: What action should the robot take to {指令}?\nOut:`，且只对 7 个动作 token 位监督。
   同理，动作统计量 key 必须用项目专属的 `pushcube_vla`，沿用底座 `bridge_orig` 会让动作尺度全错。

2. **显存不足的分级优化方案**
   - 基础优化：必开 4bit 量化（本项目 int4 NF4 显存约 4.6 GB）、冻结视觉编码器、
     batch_size 设为 2、梯度累积步数加到 8。
   - 极致优化：降低图像分辨率到 192×192，仅对语言模型的注意力层做 LoRA。
   - 10G 以下显存可改用更小的基座模型（如基于 TinyLlama 的轻量 VLA 架构）。

3. **动作归一化是核心细节**
   训练前必须将动作归一化到 `[-1,1]`，推理时反归一化回真实物理空间；位移、夹爪不同
   维度要分别归一化，避免大数值维度主导 loss。本项目 4 维动作扩为 7 维后按维度
   min-max 归一化，注册为 `pushcube_vla`；微调推理用 `direct_phys`——模型 raw 前三维
   已是物理位移，直接作为增量，不做二次 scale 映射。

4. **泛化测试严格隔离训练数据**
   测试泛化时，指令、初始位置、目标位置必须完全不在训练集中出现，否则结果没有说服力。
   本项目用独立场景生成脚本（`vla/eval/gen_scenes.py`、`gen_cross_scenes.py`）构造未见
   起点 / 目标，中文指令属训练语种之外的 OOD；对比算法间保持场景与回合数一致，
   口径不可比处（如 ACT 无语言输入）均显式标注，不以数值掩盖差异。

---

## 7. 工程门面结构

```
vla_finetune/
├── README.md          本文件
├── __init__.py        包入口与版本号
├── train.py           微调主入口（配置加载 / 参数统一 / 路径校验 / 异常处理）
├── eval.py            批量评估与泛化测试（闭环 / 泛化 / 跨任务 / 汇总）
├── inference.py       单样本推理
├── run.py             配置驱动一键启动（--set KEY=VALUE 覆盖任意字段）
├── configs/           训练 / LoRA / 运行配置（见 configs/README.md）
├── data/              数据处理与格式转换脚本
└── utils/             动作归一化、可视化、运行时工具
```

设计原则：**单一职责**（门面只做配置、参数、校验、调度，模型与数据逻辑留在底层）、
**口径集中**（动作维度 / 归一化 key / LoRA 缩放集中在 `configs/`）、**统一异常**
（经 `PipelineError` 收敛，退出码 2）、**可干跑**（`--dry-run` 打印完整命令链）、
**向后兼容**（底层与历史结果零改动）。

门面与底层映射：

| 门面 | 底层脚本 | 说明 |
|---|---|---|
| `train.py` | `src/vla_finetune/train.py` | Trainer API QLoRA 实现 |
| `eval.py --suite closed` | `vla/eval/eval.py` | 闭环成功率评估 |
| `eval.py --suite generalization` | `vla/eval/eval_generalization_vla.py` | 指令 / 位置泛化 |
| `eval.py --suite cross` | `vla/eval/eval_cross_task.py` | 少样本跨任务 |
| `inference.py` | `vla/inference/inference.py` | 官方 prompt + 动作映射 |
| `run.py` | 上述门面 | 配置驱动分发 |

---

## 8. 深入阅读

- `docs/VLA微调与泛化完整实验报告.md` — 背景 / 方法 / 核心结果 / 结论与局限（总入口）
- `docs/OpenVLA环境与模型准备说明.md` — 依赖锁定与权重下载细节
- `docs/LoRA微调配置与数据集字段规范.md` — 配置与字段口径
- `docs/LoRA秩消融与固定预算下的拟合控制背离.md` — 秩消融与 lr 调度对照
- `docs/VLA与ACT泛化性同场景对比.md` — 三类泛化与横向对比
- `docs/少样本跨任务泛化与横向对比.md` — 5-shot 跨任务与遗忘代价
- `results/*/comparison_table.md`、`results/*/summary.json` — 原始数据与汇总
