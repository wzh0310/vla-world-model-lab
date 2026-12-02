# vla-world-model-lab

**具身智能实验室：世界模型 + 视觉-语言-动作（VLA）双主线。** 一条线从 MuJoCo 离线轨迹学习「图像 + 动作 → 隐状态 → 下一帧 / 奖励」的动力学模型，并在隐空间训练想象策略；另一条线基于 OpenVLA-7B 做轻量化 LoRA / QLoRA 微调，验证语言条件化、泛化与跨任务少样本适配。两条主线共用 PushCube 场景与统一成功判据（方块中心距目标 < 0.03 m），可独立复现。

> **定位边界**：本项目聚焦**算法层**——RSSM 动力学、多步开环想象、奖励 / 价值头、想象策略，以及 OpenVLA 的 LoRA / QLoRA 微调与闭环评估，全部在 MuJoCo（PushCube-v0 推立方体）离线轨迹与仿真环境上验证；**不涉及底层机器人控制**（电机驱动、实机部署、运动学 / 动力学求解均不在范围内）。所有数字来自容器内 A6000 的真实实验与 `results/` 中的原始文件，未做修饰。

**🎬 演示速览（点击视频链接查看完整推理过程）**

| 语言条件化世界模型（核心创新） | VLA 闭环操作 | 世界模型开环想象 |
|---|---|---|
| [▶ 指令切换演示](results/lang_demo/instruction_switch.mp4)<br/>![指令切换关键帧](results/lang_demo/instruction_keyframes.png) | [▶ 推方块闭环](results/vla_demo/basic_instruction_0_037/demo.mp4)<br/>![闭环关键帧](results/vla_demo/demo_keyframes.png) | [▶ 20 步开环预测](results/demo_world_model.mp4)<br/>![真实 vs 预测](demos/screenshots/grid_real_vs_pred20.png) |

**📊 核心结果图**

| 语言条件受控对比（创新点量化） | VLA 成功率总览 |
|---|---|
| ![受控指标对比](results/lang_demo/metrics_comparison.png) | ![成功率总览](results/vla_report_charts/success_overview.png) |

---

## 1. 项目简介

纯视觉强化学习在具身任务上样本昂贵：每一次策略改进都要与环境真实交互。世界模型给出的思路是——先用离线数据学一个"环境的内部模型"，让智能体在模型里**想象**未来轨迹、更新策略，把昂贵的真实交互替换为廉价的模型内 rollout。VLA 则把图像 patch token 与语言 token 拼接送入语言主干，直接自回归生成机器人动作，潜在优势是**语言条件化**与**跨任务快速适配**。本项目把两条路线放在同一任务下对照验证，并回答一个核心问题：**语言能否改变模型对未来的想象，而不只是直接出动作？**

**核心特性**

- **双模块并列**：世界模型（RSSM/MLP 动力学 + 想象策略）与轻量化 VLA（OpenVLA-7B + LoRA/QLoRA）各自成链、口径分明。
- **语言条件化创新**：把语言 embedding 注入 RSSM 动力学预测层，同一初始状态 + 相同动作下对不同指令给出可分辨预测；`lang_dim=0` 时逐层兼容旧检查点。
- **完整消融证据链**：维度 / 动力学 / KL / 想象步长 / 奖励头 / 泛化六组消融，回答"哪些组件真正有用"。
- **闭环评估**：统一 < 0.03 m 成功判据，覆盖指令、起点、目标泛化与跨任务少样本适配，并与 ACT 同场景对比。
- **工程化门面**：配置驱动的一键入口、`--dry-run`、dry-run/smoke 两阶段校验，四项质量治理与单元测试。

**两大并列模块**

| 模块 | 定位 | 核心问题 | 入口 |
|---|---|---|---|
| **世界模型**（`configs/`、`models/`、`trainer/`、`scripts/`） | DreamerV2 范式的算法层世界模型 + 语言条件化创新 | 长程预测与样本效率如何？语言能否注入动力学？哪些组件真正有用？ | `scripts/train_world_model.py`、`trainer/train_lang_finetune.py` |
| **VLA 微调**（`vla/`、`vla_finetune/`、`src/vla_finetune/`） | 基于 OpenVLA-7B 的轻量化 LoRA / QLoRA 方案 | 语言条件化、泛化与跨任务少样本适配是否成立？边界在哪？ | `vla_finetune/README.md`、`vla_finetune/run.py` |

两模块共用 PushCube 场景、离线轨迹来源与闭环成功判据，但**评估口径严格区分**：世界模型关注图像 / 隐空间预测指标（PSNR / SSIM / MSE），VLA 关注闭环任务成功率，二者不可混比。

> 训练 / 评估 / 可视化统一在 `vla` conda 环境（Python 3.12，transformers 4.40.1 + datasets 3.6.0 硬锁定）；数据采集与真实环境交互用 `mujoco` 环境；GPU 为 NVIDIA RTX A6000 48 GB。

---

## 2. 🎯 核心亮点

1. **语言条件化世界模型（核心创新）** — 把 MiniLM 384 维指令 embedding 投影到 32 维并注入 RSSM prior / posterior / GRU 输入，冻结视觉主干、仅微调动力学与语言投影；受控实验（同数据 / seed=0 / 10 epoch / 16 条测试序列）下指令差异度从基线的恒定 0 提升到 **0.000136**，机制对指令有可测响应。诚实结论：当前单一任务构造标注下 10 步 MSE **0.01266→0.01612**、SSIM **0.9189→0.8820**，预测质量**未提升基线**，不夸大效果。评测口径：受控同集对比，详见 `results/lang_finetune/quantitative_results.json`。

2. **RSSM 长程预测由循环 + 随机隐状态与 KL 正则共同支撑** — 统一口径（10 条开环 × 20 步）下 RSSM(stoch=48) 达 **PSNR 23.71 dB / SSIM 0.869**，纯前馈 MLP 仅 **17.61 dB / 0.398**；`free_bits` 从 1.0 调到 0.2 使单步 PSNR **23.38→29.08 dB**（+5.7 dB），完全移除 KL 则从第 1 步崩塌至 13.60 dB。评测口径：混合数据统一评估，详见 `results/abl_unified_metrics.json`。

3. **VLA 轻量化微调在泛化与少样本上显出优势，但拟合与控制背离** — 固定 192 步秩消融 4→16 验证损失 2.067→1.963 单调下降、闭环成功率却全为 0/15；仅改 constant 调度，rank=8 成功率升至 **6/15 = 0.40**。可比维度上新目标位置上 VLA **0.20** 优于 ACT 0.05，起点泛化 0.15 vs 0.20 接近；仅 5 条示教续训使跨任务成功率 **0.30→0.60**、"推右" 0→0.80。评测口径：闭环 < 0.03 m、15/20/30 回合，详见 `results/vla_ablation/`、`results/vla_generalization/`、`results/vla_cross_task/`。

---

## 3. 📁 仓库结构

```
vla-world-model-lab/
├── configs/                # 超参数 YAML（default.yaml 推荐；lang_condition.yaml 语言条件；entry.yaml 一键入口）
├── datasets/               # 序列数据集 EpisodicDataset + GPU 预加载采样 GPUSequenceSampler
├── models/                 # 世界模型核心模块
│   ├── encoder.py / decoder.py / reward_predictor.py   # Conv 编解码 + 奖励/价值头
│   ├── rssm.py             # RSSM（observe / imagine_step / rollout，支持语言条件增维）
│   ├── lang_condition.py   # 384→32 语言投影（创新点核心）
│   ├── mlp_dynamics.py     # 纯前馈动力学消融基线
│   ├── world_model.py / actor_critic.py / factory.py   # 推理封装 / 隐空间策略 / 模型工厂
├── trainer/                # 训练与评估实现
│   ├── train_lang_finetune.py / eval_lang_finetune.py   # 语言条件受控微调与量化
│   └── train_world_model.py / diag_kl.py
├── scripts/                # 规范运行脚本（训练 / 评估 / 消融 / 可视化 / gen_lang_demo.py）
├── language_conditioned_wm/# 创新点子模块 README（问题 / 方案 / 结果 / 演示）
├── vla/                    # VLA 推理模块：inference / eval / utils / data / configs
├── vla_finetune/           # VLA 微调统一门面：train.py / eval.py / run.py / configs / data
├── src/vla_finetune/       # VLA 微调底层实现（Trainer 版 QLoRA）
├── results/                # 实验结果、图表、演示视频（入库，可核验）
│   ├── lang_demo/ / lang_finetune/   # 语言条件演示与量化原始 JSON
│   ├── vla_demo/ / vla_ablation/ / vla_generalization/ / vla_cross_task/
│   └── vla_report_charts/  # VLA 中文实验图表
├── demos/                  # 世界模型关键帧 / GIF / 消融图（入库）
├── docs/                   # 中文技术文档与面试素材（含三篇语言条件化专题）
├── weights/                # 大权重不入库，获取方式见 weights/README.md
├── outputs/                # 数据 / 检查点 / 日志（不入 git）
├── train.py / eval.py / demo.py / _entry_common.py   # 配置驱动一键入口
└── README.md
```

---

## 4. 🚀 快速开始

### 4.1 环境安装

训练 / 评估 / 可视化用 `vla` 环境，数据采集与真实环境交互用 `mujoco` 环境，**严格隔离**（`gymnasium` 只装在 `mujoco`）。依赖见 `requirements.txt` / `environment.yml`，开发工具见 `requirements-dev.txt`。无头渲染需设 `MUJOCO_GL=egl`。

```bash
# vla 环境
conda create -n vla python=3.12 -y && conda activate vla
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy h5py matplotlib pillow scikit-image pyyaml tensorboard stable-baselines3
pip install transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10 peft==0.11.1 datasets==3.6.0 accelerate==0.30.1
# mujoco 环境（仅采集 / 真实交互）
conda create -n mujoco python=3.11 -y && conda activate mujoco
pip install mujoco gymnasium numpy h5py imageio
```

容器内解释器：`VLA=/opt/miniconda3/envs/vla/bin/python`，`MUJOCO=/opt/miniconda3/envs/mujoco/bin/python`。OpenVLA-7B 底座约 15 GB，不入库， preparation 见 `vla_finetune/README.md` 第 2 节。

### 4.2 一键运行

```bash
python train.py --dry-run      # 校验训练命令链，不占 GPU
python eval.py  --dry-run      # 校验评估入口
python demo.py  --dry-run      # 校验演示入口
# --config 切换整份配置；--set 覆盖点分路径参数，例如：
python train.py --set training.max_steps=200
```

默认参数见 `configs/entry.yaml`，世界模型本体超参以 `configs/default.yaml` 为准，路径由 `OPENVLA_MODEL_DIR` / `VLA_DATASET_DIR` / `OUTPUTS_DIR` 推导。

### 4.3 分步复现

**世界模型主线**（GPU 约 15 分钟）

```bash
# 在仓库根目录执行；按本机 conda 路径设置解释器
VLA=/opt/miniconda3/envs/vla/bin/python
MUJOCO=/opt/miniconda3/envs/mujoco/bin/python
$VLA trainer/train_ae.py --config configs/world_model.yaml --max-steps 1000
$VLA scripts/train_world_model.py --config configs/default.yaml --output-dir outputs/wm
$VLA scripts/eval_world_model.py --ckpt outputs/wm/checkpoints/wm_step004000.pt \
    --data outputs/data/trajectories.h5 --out-dir outputs/eval_quick --no-perceptual
$VLA scripts/visualize_predictions.py --out-dir results/visualization   # → 真实 vs 20 步预测视频
```

**语言条件化创新点**（需 `outputs/sfe_wm_10/checkpoints/wm_best.pt`）

```bash
$VLA scripts/build_language_embeddings.py                                   # MiniLM 384 维
$VLA trainer/train_lang_finetune.py --use_language_condition 0              # 基线
$VLA trainer/train_lang_finetune.py --use_language_condition 1              # 条件组
$VLA trainer/eval_lang_finetune.py                                          # → results/lang_finetune/
$VLA scripts/gen_lang_demo.py                                               # → results/lang_demo/
```

**VLA 微调与评估**（三步：数据 → 微调 → 闭环 / 泛化）

```bash
MUJOCO_GL=egl $MUJOCO scripts/collect_vla_demos.py                 # 采集 → 25 条 / 928 帧
$VLA vla/data/build_vla_triplets.py && $VLA vla/data/preprocess_vla_data.py
$VLA vla_finetune/train.py --profile default --dry-run             # 干跑校验
$VLA vla_finetune/train.py --profile default --smoke               # 管线贯通
$VLA vla_finetune/train.py --profile default                       # 正式 QLoRA（rank=8 / alpha=16）
$VLA vla_finetune/eval.py --suite closed --adapter results/vla_finetune_tuned/best_adapter
$VLA vla_finetune/eval.py --suite generalization && $VLA vla_finetune/eval.py --suite cross
```

> **口径约定**：动作固定扩维 `[dx,dy,dz,g] → [dx,dy,dz,0,0,0,g]`，统计量注册为项目专属 key `pushcube_vla`（禁止沿用底座 `bridge_orig`）；闭环成功判据统一为方块中心距目标 < 0.03 m。权重不入库，按上述命令从零训练或用 `--ckpt` 显式指定。

> **资源提示**：权重与数据集均不在仓库内；`--smoke` 会加载 7B 权重并触发编译，耗时较长且占显存，首次验收建议先跑 `--dry-run` 与 `pytest`，再决定是否执行冒烟。

### 4.4 代码质量与测试

Python 源码用 `black`（行宽 88）格式化，`isort` 用 black profile（含 `sys.path` 注入的入口脚本跳过以免破坏环境注册副作用）；在对应 conda 环境、仓库根目录执行 `pytest` 一键运行（`pytest.ini`），覆盖环境步进、数据集批次、模型前向与多步想象。许可证 MIT，见 `LICENSE`。

---

## 5. 📊 实验结果

所有数字来自 `results/` 原始文件；口径不可比处已显式标注，不混比世界模型预测指标与 VLA 成功率。

### 5.1 语言条件化世界模型（核心创新）

**解决的问题**：传统世界模型只学「当前观测 + 动作 → 未来」，无法响应语言指令，任务泛化性弱。本模块把语言从策略侧（VLA 直接出动作）前移到**世界模型侧**，探索"同一物理状态下，语言能否改变模型对未来的想象"。

**实现方案**：MiniLM 生成 384 维指令 embedding → `models/lang_condition.py` 线性投影到 32 维并归一化 → 拼接到 RSSM 的 prior / posterior / GRU 输入与 MLP 动力学末尾；编码器与解码器转置卷积冻结，仅微调 RSSM / 奖励头 / 价值头 / 解码适配层 / 语言投影。`lang_dim=0` 时走原路径，加载旧检查点按形状过滤跳过增维层（`configs/lang_condition.yaml`）。指令为按轨迹构造的 4 组语义变体（默认 / 推左 / 推右 / 远距离），原始动作完全相同——这是**标注增强**，用于验证区分度，不是"已学会按指令推左/推右"的证据。

**量化对比**（同数据 / seed=0 / 10 epoch / batch=32 / 同冻结范围 / 同起始权重 `sfe_wm_10`；测试固定 16 条序列，两组完全相同）：

| 指标 | 无语言条件（基线） | 有语言条件 | 差值（条件−基线） |
|---|---:|---:|---:|
| 单步重建 MSE | 0.00620 | 0.00863 | +0.00243 |
| 单步重建 SSIM | 0.9395 | 0.9181 | −0.0214 |
| 10 步预测 MSE（均） | 0.01266 | 0.01612 | +0.00346 |
| 10 步预测 SSIM（均） | 0.9189 | 0.8820 | −0.0369 |
| 隐状态预测误差（均） | 0.01276 | 0.03982 | +0.02707 |
| 指令差异度（left vs right） | 0.000000 | 0.000136 | — |

**诚实结论**：语言条件机制可用（对指令有可测响应），但在当前单一任务、构造语义标注下，条件组的重建与多步预测指标**略逊基线**，尚未带来预测质量提升；近义指令投影余弦相似度高达 0.996–1.0，区分度有限。不夸大、不美化。完整数据见 `results/lang_finetune/quantitative_results.json` 与 `docs/语言条件化世界模型受控微调与量化对比.md`。

**可视化样例**（同一初始状态 + 相同动作，六列为：真实未来 / 默认 / 推左 / 推右 / 远距离 / |左−右|×40 差异；三行为第 3 / 6 / 10 步）：

| 受控指标（柱状 + 逐步折线） | 指令区分度（差异 + 相似度） |
|---|---|
| ![受控指标](results/lang_demo/metrics_comparison.png) | ![指令区分度](results/lang_demo/conditioning_pairs.png) |

![典型样例1](results/lang_demo/typical_case_1.png)
*典型样例 1（轨迹 19，起点 18）；另见 `typical_case_2.png` / `typical_case_3.png`，采样元数据见 `results/lang_demo/demo_meta.json`。*

### 5.2 世界模型主实验与消融

| 结论 | 证据 |
|---|---|
| 长程想象可用 | RSSM(stoch=64) 20 步开环 **PSNR 23.997 dB / SSIM 0.8765**；独立测试集 15 条轨迹 20 步 **SSIM 0.7511**（门槛 ≥0.6）、奖励 **MAE 0.0242**（门槛 <0.5） |
| 循环 + 随机隐状态是关键 | 同口径 RSSM **23.71 dB / 0.869** vs 纯前馈 MLP **17.61 dB / 0.398** |
| KL 正则与 free bits 是命脉 | 移除 KL 第 1 步即崩塌（13.60 dB、SSIM≈0.15）；`free_bits` 1.0→0.2 单步 **+5.7 dB**（23.38→29.08） |
| 想象层学习链路成立但真实迁移未打通 | 探针回报 **−0.04→+0.85**；真实环境 20 回合成功率 **0%**、平均奖励 −2.485 |
| 样本效率结论需谨慎 | 10/30/50/100% 数据量真实成功率**全部 0%**，`sample_saving_factor=None`；PPO 60 万步（−0.52 / 0.093）优于 200 万步（−2.49 / 0.20），揭示后期策略坍缩 |
| 想象步长 / 奖励头有最优区间 | H=10 探针 **+0.433** 最优、H=20 退化到 +0.311；有奖励头 +0.433 vs 无奖励头 +0.153 |

**隐状态维度消融**（统一口径，10 条开环 × 20 步）：维度升高精度略好但边际递减（16→64 仅 +0.86 dB），32 维长程衰减最小。

| stoch | PSNR@1 | PSNR@10 | PSNR@20 | SSIM@20 | 1→20 衰减 |
|---|---:|---:|---:|---:|---:|
| 16 | 29.83 | 24.51 | 23.14 | 0.8613 | 6.69 |
| 32 | 29.56 | 24.75 | 23.75 | 0.8701 | 5.81 |
| 48 | 29.69 | 24.70 | 23.71 | 0.8689 | 5.97 |
| 64 | 29.98 | 25.14 | **23.997** | **0.8765** | 5.98 |

**泛化测试**：50 个未见场景成功率 0%（0/50），平均奖励 −2.4926，平均最终距离 0.1973 m；同场景口径下状态输入 IQL 为 76%、DT 为 48%，差距主要来自视觉世界模型保真度与 sim-to-real 间隙。

原始机器可读数据见 `results/ablation_results.json`、`results/abl_unified_metrics.json`、`results/sample_efficiency_summary.json`；图表见 `demos/ablation/`、`results/ablation_horizon.png`、`results/generalization_compare.png`。

### 5.3 VLA 微调：指令跟随、泛化与跨任务

**数据集与微调方案**：25 条专家轨迹 / 928 帧 / 20 条指令模板（5 类表述），起点 ±0.05 m 随机化，全部到达目标；标注 → 三元组 → 标准化（图像 resize 224、动作 min-max→[−1,1]、类别分层 20/5）→ HF Dataset / LeRobot v0.7.0（42 项校验通过）→ v1.0 图像+指令增强（训练集扩为 80 块 / 2980 帧，验证集不变）。微调用 OpenVLA-7B（4bit NF4，bf16 计算、fp16 视觉输入），PEFT rank=8 / alpha=16，冻结视觉塔；prompt 为 `In: What action should the robot take to {INSTRUCTION}?\nOut:`。

**秩消融：拟合与控制背离**（固定 192 步、lr=1e-4、seed=42、alpha=2r）：

| 秩 r | 可训练参数 | 最优 eval_loss | 闭环成功率 | 平均距离改善 |
|---|---:|---:|---:|---:|
| 4 | 2.10M (0.054%) | 2.067 | 0/15 | −0.0098 m |
| 8 | 4.19M (0.108%) | 2.004 | 0/15 | −0.0782 m |
| 16 | 8.39M (0.215%) | 1.963 | 0/15 | −0.0996 m |

验证损失随秩单调下降、闭环却全失败；**关键对照**：rank=8 仅把 linear 调度改为 constant，成功率升至 6/15 = 0.40——短预算下 lr 过早退火是主因，而非秩不足。

**指令跟随与泛化**：闭环演示覆盖基础指令、3 种同义表述与新目标位置（6 段真实 rollout 见 `results/vla_demo/`）。中文指令属语种级 OOD（训练全英文），7/10 条有正向推动但无一达到判据（0/30）；可比维度上 VLA 在目标泛化明显优于 ACT。

| 维度 | VLA | ACT | 口径说明 |
|---|---|---|---|
| 新指令（未见中文） | 0/30 | 26/30 | ACT 无语言输入，实为固定场景重复，不可直接比 |
| 新起点（±5 cm） | 3/20 (0.15) | 4/20 (0.20) | 可比 |
| 新目标位置 | 4/20 (0.20) | 1/20 (0.05) | 可比，VLA 更优 |
| 总体 | 7/70 (0.10) | 31/70 (0.443) | 受指令项口径影响，不宜直接比 |

**少样本跨任务**（"推到左 / 右"，从最优 adapter 续训 lr=2e-5、constant、60 步）：

| 策略 | 左 | 右 | 总体 | 平均距离改善 |
|---|---:|---:|---:|---:|
| VLA 基线（未适配） | 3/5 | 0/5 | 3/10 (0.30) | −0.0231 m |
| VLA few-shot（5 条） | 2/5 | 4/5 | 6/10 (0.60) | −0.0937 m |
| ACT（同场景） | 0/5 | 0/5 | 0/10 (0.00) | +0.0282 m |

3 条右侧示教即把"推右"从 0 提升到 0.80；代价是左侧从 0.60 降到 0.40（轻微灾难性遗忘）。图表见 `results/vla_report_charts/`、`results/vla_ablation/`、`results/vla_generalization/`、`results/vla_cross_task/`；完整分析见 `docs/VLA微调与泛化完整实验报告.md`。

### 5.4 失败分析与边界

- **真实环境成功率仍为 0%**（世界模型零样本迁移）：世界模型先验误差在 20 步想象中累积，PushCube 精细操作对偏差极敏感；"想象回报上升"不等于"真实性能上升"，奖励头在后验特征上训练、想象用先验特征，存在 model exploitation。
- **先验与后验仍有约 4 dB 差距**：free bits 修正后先验单步 29.08 dB、后验 33.00 dB，纯动力学预测仍略糊。
- **语言条件化未提升预测质量**：见 5.1 诚实结论；下一步需在多任务数据上引入对比学习提升指令区分度。
- **样本效率结论不成立**：任务描述中常见的"30% 数据量达到纯 PPO 80% 性能"在本实验中**不成立**——两组成功率全部饱和在 0 时，任何基于连续指标的"达标"都是失败水平之间的比较，属假阳性。

---

## 6. 🔗 关联项目

| 仓库 | 关系 | 链接 |
|---|---|---|
| `mujoco-studio-lab` | 上游：PushCube 环境、EGL 离屏渲染、专家轨迹来源 | [GitHub](https://github.com/wzh0310/mujoco-studio-lab) |
| `embodied-policy-zoo` | 横向：BC / ACT / PPO / IQL / DT 策略库，提供泛化与样本效率基准 | [GitHub](https://github.com/wzh0310/embodied-policy-zoo) |
| `embodied-portfolio` | 下游：项目主页与面试素材入口 | [GitHub](https://github.com/wzh0310/embodied-portfolio) |

本仓关键文档：`language_conditioned_wm/README.md`（创新点专题）、`vla_finetune/README.md`（VLA 主线）、`docs/语言条件化世界模型受控微调与量化对比.md`、`docs/VLA微调与泛化完整实验报告.md`、`docs/面试核心问题准备.md`。

---

### 6.1 技术链路（四仓闭环）

> **数据集跨仓兼容**：[`docs/跨仓数据集格式兼容说明.md`](docs/跨仓数据集格式兼容说明.md) —— 本仓采集脚本按文件路径复用上游 `collect_demos.py`，字段与 LeRobot 口径逐项对应。

四仓围绕**同一主线：面向桌面操作的具身智能算法研究**。以 MuJoCo `PushCube-v0`（Panda 推立方体到红色目标圆盘）为统一任务载体，纯仿真算法验证，不涉及底层控制或实机部署。统一技术链路如下（点击仓库名跳转）：

```
mujoco-studio-lab（环境与数据） → embodied-policy-zoo（策略学习） → vla-world-model-lab（世界模型 / VLA） → embodied-portfolio（汇总展示）
```

| 环节 | 仓库 | 在本链路中的职责 |
|---|---|---|
| ① 环境与数据 | [mujoco-studio-lab](https://github.com/wzh0310/mujoco-studio-lab) | MJCF 场景、`PushCube-v0` Gym/LeRobot 环境、专家轨迹采集、224×224 观测与奖励定义 |
| ② 策略学习 | [embodied-policy-zoo](https://github.com/wzh0310/embodied-policy-zoo) | 消费 ① 的环境与数据，统一实现 BC / ACT / PPO / IQL / DT，做评估、消融与泛化基准 |
| ③ 世界模型 / VLA | [vla-world-model-lab](https://github.com/wzh0310/vla-world-model-lab) | 复用 ① 的轨迹与 ② 的对比口径，做 RSSM 动力学、想象策略、语言条件化与 OpenVLA LoRA 微调 |
| ④ 汇总展示 | [embodied-portfolio](https://github.com/wzh0310/embodied-portfolio) | 汇总前三仓的结果、图表与演示，作为 GitHub Pages 主页 / 博客 / 面试素材入口 |

**统一术语口径**（四仓一致，避免同概念异名）：任务统一称 `PushCube`（推立方体到红色目标区）；Gym 环境 ID 统一为 `PushCube-v0`，LeRobot 命名空间为 `gym_push_cube/PushCube-v0`；观测为 `image` 224×224×3 uint8 与 `state` 13 维；动作为 `[dx,dy,dz,gripper]` 4 维末端增量；成功判据统一为立方体中心距目标 **< 0.03 m**；环境依赖分别用 `mujoco`（采集）、`lerobot`（策略）、`vla`（世界模型 / VLA）三个 conda 环境，兄弟仓库路径统一由 `STUDIO_LAB_ROOT` 推导。

## 7. 📝 参考文献 / 致谢

- Hafner et al., *DreamerV2: Mastering Atari with Discrete World Models* — RSSM 与想象策略参考架构（[arXiv:2010.02193](https://arxiv.org/abs/2010.02193)）。
- Kim et al., *OpenVLA: An Open-Source Vision-Language-Action Model* — 底座模型与 prompt / 动作映射口径（[arXiv:2406.09246](https://arxiv.org/abs/2406.09246)）。
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* — 轻量化微调方法（[arXiv:2106.09685](https://arxiv.org/abs/2106.09685)）。
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* — 4bit NF4 量化微调（[arXiv:2305.14314](https://arxiv.org/abs/2305.14314)）。
- Reimers & Gurevych, *Sentence-BERT* — 指令 embedding（MiniLM）来源（[arXiv:1908.10084](https://arxiv.org/abs/1908.10084)）。
- 环境：MuJoCo 仿真、PyTorch、HuggingFace Transformers / PEFT、LeRobot v0.7.0；硬件为容器内 NVIDIA RTX A6000 48 GB。数据来自本仓 MuJoCo PushCube 离线轨迹，未使用外部标注机构数据。
