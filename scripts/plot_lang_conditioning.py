# -*- coding: utf-8 -*-
"""语言条件化世界模型结果图（中文标注）。

左：训练 150 步 loss 下降（从日志解析）；右：三组指令对的预测帧差异。
数据全部来自真实运行，不虚构。"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ROOT = Path("/data/wzh/robot/vla-world-model-lab")
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
if Path(FONT).exists():
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.sans-serif"] = [fm.FontProperties(fname=FONT).get_name()]
plt.rcParams["axes.unicode_minus"] = False

# 训练日志 loss
log = (ROOT / "outputs/train_lang_150.log").read_text(
    encoding="utf-8", errors="replace"
)
steps, losses = [], []
for line in log.splitlines():
    m = re.search(r"step (\d+)/150 .* loss=([\d.]+)", line)
    if m:
        steps.append(int(m.group(1)))
        losses.append(float(m.group(2)))

cmp = json.load(
    open(
        ROOT / "results/lang_conditioning/conditioning_comparison.json",
        encoding="utf-8",
    )
)
labels = ["默认 vs 左", "默认 vs 右", "左 vs 右"]
vals = [
    cmp["pairs"][k]["pred_mean_abs_diff"]
    for k in ("default_vs_left", "default_vs_right", "left_vs_right")
]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
ax.plot(steps, losses, "o-", color="#2b6cb0", linewidth=2, markersize=5)
ax.set_xlabel("训练步数")
ax.set_ylabel("总损失")
ax.set_title("语言条件化训练：150 步损失下降")
ax.grid(alpha=0.3)
ax.text(
    0.98,
    0.95,
    f"{losses[0]:.3f} → {losses[-1]:.3f}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=11,
    color="#c53030",
)

ax = axes[1]
bars = ax.bar(labels, vals, color=["#38a169", "#3182ce", "#a0aec0"])
for b, v in zip(bars, vals):
    ax.text(
        b.get_x() + b.get_width() / 2,
        v,
        f"{v:.6f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )
ax.set_ylabel("预测帧平均绝对差")
ax.set_title("不同指令下的预测差异（训练后）")
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(0, max(vals) * 1.25)

plt.tight_layout()
out = ROOT / "results/lang_conditioning/lang_conditioning_results.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print("SAVED", out, "steps=", len(steps), "vals=", [round(v, 6) for v in vals])
