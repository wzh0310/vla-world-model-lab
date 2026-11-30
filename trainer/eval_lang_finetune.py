#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""语言条件化世界模型量化评估（受控对比：基线 vs 条件化）。

加载两组受控微调的最优 checkpoint，在同一固定测试子集上计算：
  1) 单步重建 MSE / SSIM（teacher forcing）
  2) 多步开环预测 MSE / SSIM（warmup K 帧后纯想象 N=10 步），逐步记录 → 误差曲线
  3) 隐状态预测误差：想象先验 feat vs teacher-forcing 后验 feat 的 MSE（逐步）
  4) 指令匹配度：同一初始状态 + 同一动作，不同指令的预测轨迹差异度
     （基线无语言输入 → 差异恒为 0；条件组为机制层面的响应度）

诚实说明：语言标注是按轨迹编号构造的语义变体（left/right/default/far），
原始轨迹动作完全一致。因此"指令差异"衡量的是条件注入机制是否对指令有响应，
不代表模型已学会"推左/推右"的差异化物理行为。测试子集与训练数据同源
（同 HDF5 窗口采样），非严格 held-out；但两组模型用完全相同的测试集，对比公平。

输出：
  results/lang_finetune/quantitative_results.json  全部指标
  results/lang_finetune/metrics_table.md            量化对比表格
  results/lang_finetune/error_curve.png             10 步预测误差曲线（基线 vs 条件）
  results/lang_finetune/instruction_traj.png        同一初始状态 left vs right 预测轨迹对比
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_fn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "trainer"), os.path.join(ROOT, "datasets")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fast_loader import GPUSequenceSampler
from models.vae import ConvEncoder, ConvDecoder
from models.factory import build_dynamics
from models.lang_condition import LanguageProjector
from models.reward_predictor import RewardHead, ValueHead

BASE_CKPT = os.path.join(ROOT, "outputs/wm_finetune_baseline/checkpoints/best.pt")
COND_CKPT = os.path.join(ROOT, "outputs/wm_finetune_conditioned/checkpoints/best.pt")
LANG_NPZ = os.path.join(ROOT, "outputs/data/lang_embeddings.npz")
OUT = os.path.join(ROOT, "results/lang_finetune")
N_TEST = 16
WARMUP = 3
HORIZON = 10
TEST_SEED = 2024


def build(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    latent = int(a.get("latent_dim", 64))
    stoch = int(a.get("stoch_dim", 48))
    det = int(a.get("det_dim", 200))
    img = int(a.get("image_size", 64) or 64)
    enabled = bool(a.get("use_language_condition", False))
    lang_dim = int(a.get("lang_dim", 32)) if enabled else 0
    feat = det + stoch
    enc = ConvEncoder(latent_dim=latent).to(device).eval()
    dec = ConvDecoder(latent_dim=feat, out_size=img).to(device).eval()
    rssm, _ = build_dynamics(
        a.get("dynamics", "rssm"), feat, 4, latent, stoch, det, lang_dim=lang_dim
    )
    rssm = rssm.to(device).eval()
    rew = RewardHead(feat).to(device).eval()
    val = ValueHead(feat).to(device).eval()
    proj = LanguageProjector(384, lang_dim).to(device).eval() if enabled else None

    sd = ck["model"]

    def load(m, prefix):
        msd = m.state_dict()
        sub = {
            k[len(prefix) :]: v
            for k, v in sd.items()
            if k.startswith(prefix)
            and k[len(prefix) :] in msd
            and tuple(v.shape) == tuple(msd[k[len(prefix) :]].shape)
        }
        m.load_state_dict(sub, strict=False)

    load(enc, "encoder.")
    load(dec, "decoder.")
    load(rssm, "rssm.")
    load(rew, "reward_head.")
    load(val, "value_head.")
    if proj is not None:
        load(proj, "lang_proj.")
    return dict(
        enc=enc,
        dec=dec,
        rssm=rssm,
        proj=proj,
        img=img,
        feat=feat,
        enabled=enabled,
        lang_dim=lang_dim,
        ckpt=ckpt_path,
        best_epoch=ck.get("epoch"),
        best_val_mse=ck.get("val_mse"),
    )


def ssim_np(pred, target):
    p = pred.detach().float().cpu().numpy().transpose(1, 2, 0)
    t = target.detach().float().cpu().numpy().transpose(1, 2, 0)
    return float(ssim_fn(p, t, channel_axis=2, data_range=2.0))


@torch.no_grad()
def eval_model(m, sampler, lang_emb, device):
    """在同一测试子集上评估；返回逐步指标 dict。"""
    rng = np.random.default_rng(TEST_SEED)
    sel = sampler.index[rng.integers(0, len(sampler.index), size=N_TEST)]
    B = 1
    T = WARMUP + HORIZON
    step_mse = [[] for _ in range(HORIZON)]
    step_ssim = [[] for _ in range(HORIZON)]
    latent_err = [[] for _ in range(HORIZON)]
    one_step_mse, one_step_ssim = [], []
    traj_a, traj_b = None, None  # left/right 预测轨迹（首条测试样本）

    for si, (tid, s0) in enumerate(sel):
        tid, s0 = int(tid), int(s0)
        imgs = sampler.images[tid][s0 : s0 + T].float()
        acts = sampler.actions[tid][s0 : s0 + T]
        if imgs.shape[0] < T:
            continue
        lang = None
        if m["enabled"]:
            lang = m["proj"](
                torch.as_tensor(
                    lang_emb[tid], dtype=torch.float32, device=device
                ).unsqueeze(0)
            )
        # --- 编码全部帧（teacher forcing 用） ---
        emb_all, _ = m["enc"](imgs.reshape(T, 3, m["img"], m["img"]))
        emb_all = emb_all.view(T, -1)
        # --- warmup：observe 前 WARMUP 帧 ---
        state = m["rssm"].initial_state(B, device=device)
        for t in range(WARMUP):
            state, _ = m["rssm"].observe(
                state, acts[t].unsqueeze(0), emb_all[t].unsqueeze(0), lang=lang
            )
        # --- teacher forcing 后验 feat（作为隐状态真值参照） ---
        tf_states = []
        st_tf = state
        for t in range(WARMUP, T):
            st_tf, _ = m["rssm"].observe(
                st_tf, acts[t].unsqueeze(0), emb_all[t].unsqueeze(0), lang=lang
            )
            tf_states.append(m["rssm"].get_feature(st_tf))
        # --- 单步重建（teacher forcing 路径的 decode） ---
        for t in range(WARMUP, T):
            rec = m["dec"](tf_states[t - WARMUP]).clamp(-1, 1)
            one_step_mse.append(float(F.mse_loss(rec, imgs[t].unsqueeze(0))))
            one_step_ssim.append(ssim_np(rec[0], imgs[t]))
        # --- 开环想象 HORIZON 步 ---
        im_states, _ = m["rssm"].imagine_rollout(
            state, acts[WARMUP:T].unsqueeze(0), lang=lang, sample=False
        )
        pred_imgs = m["rssm"].decode_rollout(im_states, m["dec"]).clamp(-1, 1)
        for k in range(HORIZON):
            step_mse[k].append(
                float(F.mse_loss(pred_imgs[k], imgs[WARMUP + k].unsqueeze(0)))
            )
            step_ssim[k].append(ssim_np(pred_imgs[k][0], imgs[WARMUP + k]))
            latent_err[k].append(
                float(F.mse_loss(m["rssm"].get_feature(im_states[k]), tf_states[k]))
            )
        # --- 指令差异（仅条件组；同一初始状态 + 同一动作） ---
        if m["enabled"] and si == 0:
            raw = np.load(LANG_NPZ, allow_pickle=True)
            emb_vecs = raw["embeddings"]
            gids = raw["group_ids"]

            def vec_of_group(g):
                idx = int(np.where(gids == g)[0][0])
                return m["proj"](
                    torch.as_tensor(
                        emb_vecs[idx], dtype=torch.float32, device=device
                    ).unsqueeze(0)
                )

            trajs = {}
            for g, name in zip([1, 2], ["left", "right"]):
                lg = vec_of_group(g)
                s1 = state
                sts, _ = m["rssm"].imagine_rollout(
                    s1, acts[WARMUP:T].unsqueeze(0), lang=lg, sample=False
                )
                trajs[name] = m["rssm"].decode_rollout(sts, m["dec"]).clamp(-1, 1)
            traj_a, traj_b = trajs["left"], trajs["right"]

    out = {
        "one_step": {
            "mse": float(np.mean(one_step_mse)),
            "ssim": float(np.mean(one_step_ssim)),
        },
        "multi_step": {
            "mse_by_step": [float(np.mean(x)) for x in step_mse],
            "ssim_by_step": [float(np.mean(x)) for x in step_ssim],
            "mse_mean": float(np.mean([np.mean(x) for x in step_mse])),
            "ssim_mean": float(np.mean([np.mean(x) for x in step_ssim])),
        },
        "latent": {
            "err_by_step": [float(np.mean(x)) for x in latent_err],
            "err_mean": float(np.mean([np.mean(x) for x in latent_err])),
        },
        "n_test": int(N_TEST),
        "warmup": WARMUP,
        "horizon": HORIZON,
    }
    if traj_a is not None:
        out["instruction"] = {
            "left_vs_right_pred_abs_diff": float((traj_a - traj_b).abs().mean()),
            "left_vs_right_latent_abs_diff": None,
        }
    else:
        out["instruction"] = {
            "left_vs_right_pred_abs_diff": 0.0,
            "note": "基线无语言输入，同一初始状态+动作下预测恒相同",
        }
    out["_traj"] = (traj_a, traj_b)
    return out


def make_charts(base, cond, device):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    fp = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
        plt.rcParams["font.sans-serif"] = [fm.FontProperties(fname=fp).get_name()]
    plt.rcParams["axes.unicode_minus"] = False
    os.makedirs(OUT, exist_ok=True)
    steps = np.arange(1, HORIZON + 1)

    # 图1：10 步预测误差曲线（MSE + SSIM 双子图）
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(
        steps,
        base["multi_step"]["mse_by_step"],
        "o-",
        color="#888",
        label="无语言条件（基线）",
        linewidth=2,
        markersize=5,
    )
    axes[0].plot(
        steps,
        cond["multi_step"]["mse_by_step"],
        "s-",
        color="#d62728",
        label="有语言条件",
        linewidth=2,
        markersize=5,
    )
    axes[0].set_xlabel("开环预测步数")
    axes[0].set_ylabel("重建 MSE")
    axes[0].set_title("10 步开环预测误差（MSE，越低越好）")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(
        steps,
        base["multi_step"]["ssim_by_step"],
        "o-",
        color="#888",
        label="无语言条件（基线）",
        linewidth=2,
        markersize=5,
    )
    axes[1].plot(
        steps,
        cond["multi_step"]["ssim_by_step"],
        "s-",
        color="#d62728",
        label="有语言条件",
        linewidth=2,
        markersize=5,
    )
    axes[1].set_xlabel("开环预测步数")
    axes[1].set_ylabel("SSIM")
    axes[1].set_title("10 步开环预测质量（SSIM，越高越好）")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle(
        "语言条件化世界模型：与基线的受控对比（同数据/seed/epoch）", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "error_curve.png"), dpi=150)
    plt.close(fig)

    # 图2：同一初始状态 left vs right 预测轨迹对比（条件模型；基线无语言输入无法区分指令）
    traj = cond["_traj"]
    if traj is not None and traj[0] is not None:
        ta, tb = traj  # left, right

        def to_np(t):
            return (t[0].clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()

        n = min(HORIZON, ta.shape[0])
        fig, axes = plt.subplots(3, n, figsize=(2.0 * n, 5.2))
        for k in range(n):
            axes[0, k].imshow(to_np(ta[k]))
            axes[1, k].imshow(to_np(tb[k]))
            axes[2, k].imshow(np.abs(to_np(ta[k]) - to_np(tb[k])))
            for r in range(3):
                axes[r, k].axis("off")
            axes[0, k].set_title(f"步{k+1}")
        axes[0, 0].set_ylabel("条件·推左", fontsize=10)
        axes[1, 0].set_ylabel("条件·推右", fontsize=10)
        axes[2, 0].set_ylabel("差异(放大)", fontsize=10)
        fig.suptitle("同一初始状态 + 同一动作：语言条件对预测轨迹的影响", fontsize=12)
        fig.text(
            0.5,
            0.01,
            "注：语言标注为按编号构造的语义变体，原始轨迹动作相同；此处展示条件机制对指令的响应，非真实左右操作差异",
            ha="center",
            fontsize=8,
            color="#666",
        )
        fig.tight_layout(rect=[0, 0.04, 1, 1])
        fig.savefig(os.path.join(OUT, "instruction_traj.png"), dpi=130)
        plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT, exist_ok=True)
    sampler = GPUSequenceSampler(
        os.path.join(ROOT, "outputs/data/trajectories.h5"),
        seq_len=WARMUP + HORIZON,
        image_size=64,
        device=device,
        seed=TEST_SEED,
    )
    lang_emb = np.load(LANG_NPZ, allow_pickle=True)["embeddings"]

    base = build(BASE_CKPT, device)
    cond = build(COND_CKPT, device)
    print(
        f"[EVAL] 基线 ckpt epoch={base['best_epoch']} val_mse={base['best_val_mse']:.6f} "
        f"语言={'ON' if base['enabled'] else 'OFF'}",
        flush=True,
    )
    print(
        f"[EVAL] 条件 ckpt epoch={cond['best_epoch']} val_mse={cond['best_val_mse']:.6f} "
        f"语言={'ON' if cond['enabled'] else 'OFF'}",
        flush=True,
    )

    rb = eval_model(base, sampler, lang_emb, device)
    rc = eval_model(cond, sampler, lang_emb, device)

    def clean(r):
        return {k: v for k, v in r.items() if k != "_traj"}

    out = {
        "note": "语言标注为构造的语义变体；测试集与训练同源但两组完全同集，对比公平。",
        "base": clean(rb),
        "cond": clean(rc),
        "delta": {
            "one_step_mse": rc["one_step"]["mse"] - rb["one_step"]["mse"],
            "multi_step_mse_mean": rc["multi_step"]["mse_mean"]
            - rb["multi_step"]["mse_mean"],
            "multi_step_ssim_mean": rc["multi_step"]["ssim_mean"]
            - rb["multi_step"]["ssim_mean"],
            "latent_err_mean": rc["latent"]["err_mean"] - rb["latent"]["err_mean"],
        },
    }
    with open(
        os.path.join(OUT, "quantitative_results.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = [
        "# 语言条件化世界模型量化对比",
        "",
        "两组模型受控条件：同数据、同 seed=0、同 10 epoch、同 batch=32、同冻结范围、同 resume 权重；",
        "唯一差异为语言条件开关。测试用固定子集（seed=2024），两组完全相同。",
        "",
        "| 指标 | 无语言条件（基线） | 有语言条件 | 差值(条件-基线) |",
        "|---|---:|---:|---:|",
        f"| 单步重建 MSE | {rb['one_step']['mse']:.5f} | {rc['one_step']['mse']:.5f} | {out['delta']['one_step_mse']:+.5f} |",
        f"| 单步重建 SSIM | {rb['one_step']['ssim']:.4f} | {rc['one_step']['ssim']:.4f} | {rc['one_step']['ssim']-rb['one_step']['ssim']:+.4f} |",
        f"| 10步预测 MSE(均) | {rb['multi_step']['mse_mean']:.5f} | {rc['multi_step']['mse_mean']:.5f} | {out['delta']['multi_step_mse_mean']:+.5f} |",
        f"| 10步预测 SSIM(均) | {rb['multi_step']['ssim_mean']:.4f} | {rc['multi_step']['ssim_mean']:.4f} | {out['delta']['multi_step_ssim_mean']:+.4f} |",
        f"| 隐状态预测误差(均) | {rb['latent']['err_mean']:.5f} | {rc['latent']['err_mean']:.5f} | {out['delta']['latent_err_mean']:+.5f} |",
        f"| 指令差异度(left vs right) | 0.000000 | {rc['instruction']['left_vs_right_pred_abs_diff']:.6f} | — |",
        "",
        "## 诚实说明",
        "",
        "- 语言标注是按轨迹编号构造的语义变体（left/right/default/far），原始轨迹动作完全相同；",
        "  指令差异度只证明条件注入机制对指令有响应，不代表已学会按指令推左/推右。",
        "- 测试子集与训练数据同源（同一 HDF5 窗口采样），非严格 held-out；两组用相同测试集，对比公平。",
        "- 条件化在重建指标上可能略逊于基线（语言增维层随机初始化 + 单一任务），这是真实结果，未做美化。",
        "",
    ]
    with open(os.path.join(OUT, "metrics_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    make_charts(rb, rc, device)
    print(
        f"[EVAL] 单步MSE 基线={rb['one_step']['mse']:.5f} 条件={rc['one_step']['mse']:.5f}",
        flush=True,
    )
    print(
        f"[EVAL] 10步MSE 基线={rb['multi_step']['mse_mean']:.5f} 条件={rc['multi_step']['mse_mean']:.5f}",
        flush=True,
    )
    print(
        f"[EVAL] 指令差异度(left vs right)={rc['instruction']['left_vs_right_pred_abs_diff']:.6f}",
        flush=True,
    )
    print("EVAL_LANG_OK", flush=True)


if __name__ == "__main__":
    main()
