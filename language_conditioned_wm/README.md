# 语言条件化世界模型（Language-Conditioned World Model）

> 本子模块是 `vla-world-model-lab` 的差异化创新点：**把自然语言指令作为条件信号注入 RSSM 动力学**，
> 让世界模型在同一初始状态、同一动作序列下，对不同指令给出可分辨的预测轨迹。
> 所有数字与图片均来自容器内真实 checkpoint 的真实推理，未做修饰。

## 一、创新点与定位

传统世界模型只学「当前观测 + 动作 → 未来」。本子模块额外引入语言条件：

- **输入**：图像观测 + 动作 + 指令 embedding（MiniLM 384 维 → 32 维投影）；
- **注入位置**：RSSM 的 prior / posterior / GRU 输入末尾拼接语言向量，MLP 动力学同构改造；
- **主干冻结**：编码器与解码器转置卷积不动，仅微调 RSSM / 奖励头 / 价值头 / 解码适配层 / 语言投影；
- **向后兼容**：`use_language_condition=False`（`lang_dim=0`）时与原检查点逐层完全一致，加载权重按形状过滤跳过增维层。

**差异化价值**：把「语言」从策略侧（VLA 直接出动作）前移到**世界模型侧**，
探索"同一物理状态下，语言能否改变模型对未来的想象"，为语言引导的想象规划提供接口。

## 二、实现思路

| 环节 | 文件 | 作用 |
|---|---|---|
| 语言投影 | `models/lang_condition.py` | 384→32 线性投影 + 归一化，输出可注入动力学的定长向量 |
| RSSM 改造 | `models/rssm.py` | prior / posterior / GRU 输入增维，`lang=None` 时走原路径 |
| MLP 动力学 | `models/mlp_dynamics.py` | 同构条件注入，支持两种动力学公平对比 |
| 装配工厂 | `models/factory.py` | `build_dynamics(..., lang_dim=...)` 按配置构造 |
| 标注生成 | `scripts/build_language_embeddings.py` | 100 条轨迹分配 4 组语义变体，MiniLM + mean pooling 生成 384 维 embedding |
| 微调训练 | `trainer/train_lang_finetune.py` | 冻结视觉主干，按 epoch 在固定验证集按重建 MSE 选最优权重 |
| 量化评估 | `trainer/eval_lang_finetune.py` | 单步 / 10 步 / 隐状态 / 指令响应度四组指标，受控对比 |
| 演示生成 | `scripts/gen_lang_demo.py` | 同一初始状态切换指令，生成视频 / 关键帧 / 典型样例 |
| 默认配置 | `configs/lang_condition.yaml` | 语言开关、维度、训练与评估超参 |

**指令标注口径**：按轨迹编号构造 4 组语义变体（默认 / 推左 / 推右 / 远距离），
每组 4 条同义描述；原始轨迹的动作完全相同。这是**标注增强**，用于验证条件机制区分度，
不是"已学会按指令推左/推右"的证据。

## 三、实验结果（受控微调）

两组严格受控：同数据、同 seed=0、同 10 epoch、同 batch=32、同冻结范围、同起始权重 `sfe_wm_10`，
唯一差异是语言开关。测试用固定子集（seed=2024，16 条序列），两组完全相同。

| 指标 | 无语言条件（基线） | 有语言条件 | 差值（条件−基线） |
|---|---:|---:|---:|
| 单步重建 MSE | 0.00620 | 0.00863 | +0.00243 |
| 单步重建 SSIM | 0.9395 | 0.9181 | −0.0214 |
| 10 步预测 MSE（均） | 0.01266 | 0.01612 | +0.00346 |
| 10 步预测 SSIM（均） | 0.9189 | 0.8820 | −0.0369 |
| 隐状态预测误差（均） | 0.01276 | 0.03982 | +0.02707 |
| 指令差异度（left vs right） | 0.000000 | 0.000136 | — |

**诚实结论**：语言条件机制可用（对指令有可测响应），但在当前单一任务、构造语义标注下，
条件组的重建与多步预测指标**略逊基线**，尚未带来预测质量提升。近义指令的投影余弦相似度
高达 0.996–1.0，区分度有限。不夸大、不美化。

完整量化表见 `../results/lang_finetune/metrics_table.md` 与
`../docs/语言条件化世界模型受控微调与量化对比.md`；原始数据在 `../results/lang_finetune/quantitative_results.json`。

### 对比图表

| 受控指标（柱状 + 逐步折线） | 指令区分度（差异 + 相似度） |
|---|---|
| ![受控指标](../results/lang_demo/metrics_comparison.png) | ![指令区分度](../results/lang_demo/conditioning_pairs.png) |

## 四、演示素材

### 4.1 指令切换视频

`results/lang_demo/instruction_switch.mp4`：同一初始画面（共用 warmup 隐状态）+ 相同动作序列，
仅切换想象阶段的语言向量，并排展示默认 / 推左 / 推右 / 远距离四种指令的 10 步预测；
最后一栏是 |左−右| 差异图（放大 40×，真实平均绝对差在画面上标注）。

关键帧拼图：

![指令切换关键帧](../results/lang_demo/instruction_keyframes.png)

### 4.2 三组典型可视化样例

同一初始状态 + 相同动作，六列分别为：真实未来 / 默认 / 推左 / 推右 / 远距离 / |左−右|×40 差异。
三行对应第 3 / 6 / 10 步。差异图放大 40× 便于观察，原始指标见上一节图表。

**样例 1**（轨迹 19，起点 18）

![典型样例1](../results/lang_demo/typical_case_1.png)

**样例 2**（轨迹 61，起点 13）

![典型样例2](../results/lang_demo/typical_case_2.png)

**样例 3**（轨迹 7，起点 9）

![典型样例3](../results/lang_demo/typical_case_3.png)

采样元数据、各指令对的平均绝对差见 `../results/lang_demo/demo_meta.json`。

## 五、复现命令

均在 `vla` 环境、仓库根目录执行：

```bash
# 1) 生成语言 embedding（MiniLM + mean pooling，不装 sentence-transformers）
/opt/miniconda3/envs/vla/bin/python scripts/build_language_embeddings.py

# 2) 受控微调（约 1 分钟/组，需 outputs/sfe_wm_10/checkpoints/wm_best.pt）
/opt/miniconda3/envs/vla/bin/python trainer/train_lang_finetune.py --use_language_condition 0
/opt/miniconda3/envs/vla/bin/python trainer/train_lang_finetune.py --use_language_condition 1

# 3) 量化评估 + 原始图表
/opt/miniconda3/envs/vla/bin/python trainer/eval_lang_finetune.py

# 4) 指令切换演示素材（视频 / 关键帧 / 三组典型样例 / 对比图表）
/opt/miniconda3/envs/vla/bin/python scripts/gen_lang_demo.py
```

检查点按 `.gitignore` 惯例不入库；embedding 文件 `outputs/data/lang_embeddings.npz` 不入 git，需本地生成。

## 六、边界与后续方向

1. 指令是构造的语义变体，原始动作一致；当前差异度只证明**机制响应**，不代表方向控制已学会。
2. 测试子集与训练数据同源（同一 HDF5 窗口采样），非严格 held-out；两组同集对比保证公平。
3. 近义指令的 embedding 余弦相似度接近 1，可考虑引入对比学习或更细粒度的语言标注提升区分度。
4. 条件化指标略逊基线，与增维层随机初始化、单一任务数据有关；下一步在多任务数据上验证收益。

## 七、关联文档

- `../docs/语言条件化世界模型技术方案.md`：方案设计与兼容加载细节
- `../docs/语言条件化世界模型可行性验证结果.md`：机制验证与检查点兼容验证
- `../docs/语言条件化世界模型受控微调与量化对比.md`：完整受控实验报告
- `../vla_finetune/README.md`：VLA 主线（语言在策略侧）的对照阅读
