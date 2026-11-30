#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""语言条件化世界模型演示素材生成（全部基于真实 checkpoint 与真实数据）。

产出：
  results/lang_demo/instruction_switch.mp4      同一初始画面/相同动作，切换指令的预测动画
  results/lang_demo/instruction_keyframes.png      关键帧拼图
  results/lang_demo/typical_case_1..3.png          三组典型可视化样例
  results/lang_demo/metrics_comparison.png         受控指标柱状图 + 逐步折线图
  results/lang_demo/conditioning_pairs.png         三组指令对差异度
  results/lang_demo/demo_meta.json                 真实采样与差异度元数据

诚实边界：指令是按轨迹编号构造的语义变体，原始动作完全相同。
差异可视化只证明条件注入对指令有响应，不代表模型已学会"推左/推右"。
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "trainer"), os.path.join(ROOT, "datasets")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fast_loader import GPUSequenceSampler
from eval_lang_finetune import (  # noqa: E402  复用已验证的模型装配与常量
    COND_CKPT,
    HORIZON,
    LANG_NPZ,
    TEST_SEED,
    WARMUP,
    build,
)

OUT = os.path.join(ROOT, "results/lang_demo")
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
DIFF_GAIN = 40  # 差异放大倍数，画面中显式标注
GROUPS = [(0, "默认指令"), (1, "推左指令"), (2, "推右指令"), (3, "远距离指令")]
GROUP_EN = {0: "default", 1: "left", 2: "right", 3: "far"}


def font(size):
    if os.path.exists(FONT_PATH):
        return ImageFont.truetype(FONT_PATH, size)
    return ImageFont.load_default()


def to_uint8(t):
    """(C,H,W) 张量 [-1,1] -> (H,W,C) uint8 [0,255]。"""
    a = t.detach().float().clamp(-1, 1).cpu().permute(1, 2, 0).numpy()
    return (np.clip(a * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)


def cvt(arr, size):
    resample = getattr(Image, "Resampling", Image).BICUBIC
    img = arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
    return np.asarray(img.resize((size, size), resample), dtype=np.uint8)


def draw_panel(canvas, xy, img, title, size, subtitle=None):
    x, y = xy
    draw = ImageDraw.Draw(canvas)
    draw.text((x, y), title, font=font(max(15, size // 9)), fill=(25, 35, 50))
    thumb = Image.fromarray(cvt(img, size))
    canvas.paste(thumb, (x, y + size // 6))
    draw.rectangle(
        [x, y + size // 6, x + size, y + size // 6 + size],
        outline=(190, 198, 210),
        width=2,
    )
    if subtitle:
        draw.text(
            (x, y + size // 6 + size + 4),
            subtitle,
            font=font(max(12, size // 12)),
            fill=(90, 100, 115),
        )


def make_video_frame(init_img, real, trajs, step, size=300):
    """构造一帧：同一初始画面 + 相同动作下 4 条指令预测 + 放大差异。"""
    cols, rows = 3, 2
    pad, head, foot = 24, 84, 62
    w = pad * 2 + cols * (size + 18) + 140
    h = head + rows * (size + size // 6 + 30) + foot
    canvas = Image.new("RGB", (w, h), (248, 250, 252))
    d = ImageDraw.Draw(canvas)
    d.text(
        (pad, 16),
        "语言条件化世界模型｜同一初始画面 + 相同动作，切换指令",
        font=font(23),
        fill=(16, 26, 42),
    )
    d.text(
        (pad, 52),
        f"开环预测第 {step + 1} / {HORIZON} 步  ·  差异图放大 {DIFF_GAIN}×",
        font=font(17),
        fill=(90, 102, 120),
    )

    init_thumb = Image.fromarray(cvt(init_img, 118))
    canvas.paste(init_thumb, (w - pad - 118, 14))
    d.text(
        (w - pad - 118, 14 + 118),
        "初始画面（共用）",
        font=font(13),
        fill=(90, 102, 120),
    )

    panels = [
        ("真实未来帧", real[step], None),
        ("默认指令预测", trajs[0][step], None),
        ("推左指令预测", trajs[1][step], None),
        ("推右指令预测", trajs[2][step], None),
        ("远距离指令预测", trajs[3][step], None),
    ]
    diff = np.abs(
        trajs[1][step].astype(np.float32) - trajs[2][step].astype(np.float32)
    ).mean(axis=2)
    diff_img = np.clip(diff * 255 * DIFF_GAIN, 0, 255).astype(np.uint8)
    panels.append(
        ("|左−右| 差异放大", diff_img, f"真实平均绝对差={float(diff.mean() / 255):.6f}")
    )

    for i, (title, img, sub) in enumerate(panels):
        c, r = i % cols, i // cols
        x = pad + c * (size + 18)
        y = head + r * (size + size // 6 + 30)
        draw_panel(canvas, (x, y), img, title, size, sub)

    d.text(
        (pad, h - foot + 12),
        "诚实说明：指令是按轨迹编号构造的语义变体，动作完全相同；"
        "差异仅证明机制响应，不代表已学会方向控制。",
        font=font(15),
        fill=(120, 70, 45),
    )
    return canvas


def make_typical(case_id, init_img, real, trajs, steps=(2, 5, 9)):
    size = 196
    cols = 6
    pad, head, foot = 20, 74, 34
    w = pad * 2 + cols * (size + 10)
    h = head + len(steps) * (size + 34) + foot
    canvas = Image.new("RGB", (w, h), (248, 250, 252))
    d = ImageDraw.Draw(canvas)
    d.text(
        (pad, 14),
        f"典型样例 {case_id}｜同一初始状态 + 相同动作，不同指令的预测",
        font=font(21),
        fill=(16, 26, 42),
    )
    headers = ["真实未来", "默认", "推左", "推右", "远距离", "|左−右|×40"]
    for c, title in enumerate(headers):
        x = pad + c * (size + 10)
        d.text((x, head - 26), title, font=font(15), fill=(40, 55, 75))

    for r, step in enumerate(steps):
        y = head + r * (size + 34)
        imgs = [
            real[step],
            trajs[0][step],
            trajs[1][step],
            trajs[2][step],
            trajs[3][step],
        ]
        diff = np.abs(
            trajs[1][step].astype(np.float32) - trajs[2][step].astype(np.float32)
        ).mean(axis=2)
        imgs.append(np.clip(diff * 255 * DIFF_GAIN, 0, 255).astype(np.uint8))
        for c, img in enumerate(imgs):
            x = pad + c * (size + 10)
            canvas.paste(Image.fromarray(cvt(img, size)), (x, y))
            d.rectangle([x, y, x + size, y + size], outline=(190, 198, 210), width=2)
        d.text(
            (pad, y + size + 3), f"第 {step + 1} 步", font=font(13), fill=(95, 105, 120)
        )
    d.text(
        (pad, h - foot + 4),
        "注：差异图放大 40× 便于观察；原始指标见 metrics_comparison.png。",
        font=font(14),
        fill=(120, 70, 45),
    )
    path = os.path.join(OUT, f"typical_case_{case_id}.png")
    canvas.save(path)
    return path


def make_keyframes(trajs, real, steps=(2, 5, 9)):
    size = 196
    cols = 4
    pad, head = 20, 68
    w = pad * 2 + cols * (size + 10)
    h = head + len(steps) * (size + 30) + 20
    canvas = Image.new("RGB", (w, h), (248, 250, 252))
    d = ImageDraw.Draw(canvas)
    d.text(
        (pad, 14),
        "指令切换关键帧｜列=四种指令，行=第 3/6/10 步",
        font=font(20),
        fill=(16, 26, 42),
    )
    for c, (_, name) in enumerate(GROUPS):
        d.text(
            (pad + c * (size + 10), head - 24), name, font=font(15), fill=(40, 55, 75)
        )
    for r, step in enumerate(steps):
        y = head + r * (size + 30)
        for c in range(cols):
            x = pad + c * (size + 10)
            canvas.paste(Image.fromarray(cvt(trajs[c][step], size)), (x, y))
            d.rectangle([x, y, x + size, y + size], outline=(190, 198, 210), width=2)
        d.text(
            (pad, y + size + 2), f"第 {step + 1} 步", font=font(13), fill=(95, 105, 120)
        )
    path = os.path.join(OUT, "instruction_keyframes.png")
    canvas.save(path)
    return path


def make_charts():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    if os.path.exists(FONT_PATH):
        fm.fontManager.addfont(FONT_PATH)
        plt.rcParams["font.sans-serif"] = [
            fm.FontProperties(fname=FONT_PATH).get_name()
        ]
    plt.rcParams["axes.unicode_minus"] = False

    q = json.load(
        open(
            os.path.join(ROOT, "results/lang_finetune/quantitative_results.json"),
            encoding="utf-8",
        )
    )
    base, cond, delta = q["base"], q["cond"], q["delta"]
    steps = np.arange(1, HORIZON + 1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    names = ["单步 MSE", "10步 MSE(均)", "隐状态误差(均)"]
    bv = [
        base["one_step"]["mse"],
        base["multi_step"]["mse_mean"],
        base["latent"]["err_mean"],
    ]
    cv = [
        cond["one_step"]["mse"],
        cond["multi_step"]["mse_mean"],
        cond["latent"]["err_mean"],
    ]
    x = np.arange(3)
    b1 = ax.bar(x - 0.18, bv, 0.36, label="无语言条件（基线）", color="#7f8c9b")
    b2 = ax.bar(x + 0.18, cv, 0.36, label="有语言条件", color="#d62728")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():.5f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xticks(x, names)
    ax.set_ylabel("误差（越低越好）")
    ax.set_title("受控对比：条件化未降低误差（真实结果）")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    ax.plot(
        steps,
        base["multi_step"]["mse_by_step"],
        "o-",
        color="#7f8c9b",
        label="无语言条件（基线）",
    )
    ax.plot(
        steps,
        cond["multi_step"]["mse_by_step"],
        "s-",
        color="#d62728",
        label="有语言条件",
    )
    ax.set_xlabel("开环预测步数")
    ax.set_ylabel("重建 MSE")
    ax.set_title("多步预测误差随步长变化（条件化略高）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(
        steps,
        base["multi_step"]["ssim_by_step"],
        "o-",
        color="#7f8c9b",
        label="无语言条件（基线）",
    )
    ax.plot(
        steps,
        cond["multi_step"]["ssim_by_step"],
        "s-",
        color="#d62728",
        label="有语言条件",
    )
    ax.set_xlabel("开环预测步数")
    ax.set_ylabel("SSIM（越高越好）")
    ax.set_title("多步结构相似度随步长变化")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    dv = [
        base["instruction"]["left_vs_right_pred_abs_diff"],
        cond["instruction"]["left_vs_right_pred_abs_diff"],
    ]
    bars = ax.bar(
        ["无语言条件（基线）", "有语言条件"],
        dv,
        color=["#7f8c9b", "#2b6cb0"],
        width=0.5,
    )
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{bar.get_height():.6f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylabel("同一状态/动作下 left vs right 预测平均绝对差")
    ax.set_title("指令响应度：仅条件组非零")
    ax.grid(axis="y", alpha=0.3)
    ax.text(
        0.5,
        0.62,
        "该值证明条件注入对指令有响应，\n不代表模型已学会方向控制。",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        color="#8a4b2a",
    )

    fig.suptitle(
        "语言条件化世界模型：受控微调量化对比（同数据 / seed / 轮次 / 冻结范围）",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(OUT, "metrics_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_pair_chart():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    if os.path.exists(FONT_PATH):
        fm.fontManager.addfont(FONT_PATH)
        plt.rcParams["font.sans-serif"] = [
            fm.FontProperties(fname=FONT_PATH).get_name()
        ]
    plt.rcParams["axes.unicode_minus"] = False

    c = json.load(
        open(
            os.path.join(
                ROOT, "results/lang_conditioning/conditioning_comparison.json"
            ),
            encoding="utf-8",
        )
    )
    labels = ["默认 vs 左", "默认 vs 右", "左 vs 右"]
    keys = ("default_vs_left", "default_vs_right", "left_vs_right")
    vals = [c["pairs"][k]["pred_mean_abs_diff"] for k in keys]
    cos = [c["pairs"][k]["proj_cosine"] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bars = axes[0].bar(
        labels, vals, color=["#2b6cb0", "#2b6cb0", "#d62728"], width=0.55
    )
    for b, v in zip(bars, vals):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{v:.6f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[0].set_ylabel("预测帧平均绝对差")
    axes[0].set_title("不同指令的预测帧差异（机制验证）")
    axes[0].grid(axis="y", alpha=0.3)
    bars = axes[1].bar(labels, cos, color="#38a169", width=0.55)
    for b, v in zip(bars, cos):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[1].set_ylim(0.99, 1.001)
    axes[1].set_ylabel("语言投影余弦相似度")
    axes[1].set_title("近义指令投影高度相似（区分度有限）")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("指令区分度：机制可用但语义差异微弱", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = os.path.join(OUT, "conditioning_pairs.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sampler = GPUSequenceSampler(
        os.path.join(ROOT, "outputs/data/trajectories.h5"),
        seq_len=WARMUP + HORIZON,
        image_size=64,
        device=device,
        seed=TEST_SEED,
    )
    raw = np.load(LANG_NPZ, allow_pickle=True)
    lang_emb = raw["embeddings"]
    gids = raw["group_ids"]
    model = build(COND_CKPT, device)
    if not model["enabled"]:
        raise SystemExit("条件模型未启用语言输入，无法生成指令切换演示")

    def vec_of_group(g):
        idx = int(np.where(gids == g)[0][0])
        return model["proj"](
            torch.as_tensor(
                lang_emb[idx], dtype=torch.float32, device=device
            ).unsqueeze(0)
        )

    rng = np.random.default_rng(TEST_SEED)
    sel = sampler.index[rng.integers(0, len(sampler.index), size=3)]
    meta = {
        "checkpoint": COND_CKPT,
        "test_seed": TEST_SEED,
        "warmup": WARMUP,
        "horizon": HORIZON,
        "diff_gain": DIFF_GAIN,
        "note": "同一 warmup 状态 + 相同动作；仅想象阶段切换语言向量。"
        "指令为构造语义变体，差异只证明机制响应。",
        "cases": [],
    }

    all_frames = []
    for ci, (tid, s0) in enumerate(sel):
        tid, s0 = int(tid), int(s0)
        imgs = sampler.images[tid][s0 : s0 + WARMUP + HORIZON].float()
        acts = sampler.actions[tid][s0 : s0 + WARMUP + HORIZON]
        if imgs.shape[0] < WARMUP + HORIZON:
            continue
        emb_all, _ = model["enc"](imgs.reshape(WARMUP + HORIZON, 3, 64, 64))
        emb_all = emb_all.view(WARMUP + HORIZON, -1)
        lang0 = vec_of_group(0)
        state = model["rssm"].initial_state(1, device=device)
        for t in range(WARMUP):
            state, _ = model["rssm"].observe(
                state, acts[t].unsqueeze(0), emb_all[t].unsqueeze(0), lang=lang0
            )
        trajs = []
        for g, _ in GROUPS:
            lang = vec_of_group(g)
            states, _ = model["rssm"].imagine_rollout(
                state, acts[WARMUP:].unsqueeze(0), lang=lang, sample=False
            )
            pred = model["rssm"].decode_rollout(states, model["dec"]).clamp(-1, 1)
            trajs.append(np.stack([to_uint8(pred[k][0]) for k in range(HORIZON)]))
        real = np.stack([to_uint8(imgs[t]) for t in range(WARMUP, WARMUP + HORIZON)])
        init = to_uint8(imgs[0])
        diffs = {
            f"{GROUP_EN[a]}_vs_{GROUP_EN[b]}": float(
                np.abs(trajs[a].astype(np.float32) - trajs[b].astype(np.float32)).mean()
                / 255
            )
            for a, b in ((0, 1), (0, 2), (1, 2), (0, 3))
        }
        meta["cases"].append(
            {
                "tid": tid,
                "start": s0,
                "instruction_group": (int(gids[tid]) if tid < len(gids) else None),
                "pred_abs_diff": diffs,
            }
        )
        make_typical(ci + 1, init, real, trajs)
        if ci == 0:
            make_keyframes(trajs, real)
            for k in range(HORIZON):
                frame = make_video_frame(init, real, trajs, k)
                all_frames.append(frame)

    tmpdir = tempfile.mkdtemp(prefix="lang_demo_")
    for i, frame in enumerate(all_frames):
        frame.save(os.path.join(tmpdir, f"f_{i:03d}.png"))
    video = os.path.join(OUT, "instruction_switch.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        "2",
        "-i",
        os.path.join(tmpdir, "f_%03d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        video,
    ]
    subprocess.run(cmd, check=True)
    meta["video"] = "results/lang_demo/instruction_switch.mp4"
    meta["charts"] = ["metrics_comparison.png", "conditioning_pairs.png"]
    make_charts()
    make_pair_chart()
    with open(os.path.join(OUT, "demo_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("[DEMO] frames:", len(all_frames), "cases:", len(meta["cases"]))
    for c in meta["cases"]:
        print("[DEMO]", c["tid"], c["start"], c["pred_abs_diff"])
    print("GEN_LANG_DEMO_OK", flush=True)


if __name__ == "__main__":
    main()
