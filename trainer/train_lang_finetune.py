#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""语言条件化世界模型受控微调（受控对比实验用）。

与既有 trainer/train_world_model_lang.py 的关系：
  - 复用其 WorldModelLang 结构与权重迁移逻辑；
  - 新增三件事：① 冻结视觉主干（encoder + decoder.deconv）；
               ② 按 epoch 训练并在固定验证子集上选最优 checkpoint；
               ③ 把每 epoch 指标写入 training_log.json，供量化对比消费。

受控口径：条件组与基线组除 --use-language-condition / --output-dir 外，
其余超参（seed、数据、epoch、steps、lr、冻结范围、resume 权重）完全一致。

用法（vla 环境）：
  # 基线（无语言条件）
  python trainer/train_lang_finetune.py --no-language-condition \
      --output-dir outputs/wm_finetune_baseline --epochs 10
  # 条件组
  python trainer/train_lang_finetune.py --use-language-condition \
      --output-dir outputs/wm_finetune_conditioned --epochs 10
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "trainer"), os.path.join(ROOT, "datasets")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fast_loader import GPUSequenceSampler
from train_world_model_lang import WorldModelLang, load_lang_emb
from train_world_model import kl_gaussian, discounted_returns, lr_at_step


def parse_args():
    ap = argparse.ArgumentParser(description="语言条件化世界模型受控微调")
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--data", default=os.path.join(ROOT, "outputs/data/trajectories.h5")
    )
    ap.add_argument(
        "--ae-ckpt", default=os.path.join(ROOT, "outputs/checkpoints/ae_best.pt")
    )
    ap.add_argument(
        "--lang-emb", default=os.path.join(ROOT, "outputs/data/lang_embeddings.npz")
    )
    ap.add_argument(
        "--resume",
        default=os.path.join(ROOT, "outputs/sfe_wm_10/checkpoints/wm_best.pt"),
    )
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--stoch-dim", type=int, default=48)
    ap.add_argument("--det-dim", type=int, default=200)
    ap.add_argument("--dynamics", default="rssm", choices=["rssm", "mlp"])
    ap.add_argument("--seq-len", type=int, default=20)
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="每 epoch 步数；默认 = 全部序列窗口数 // batch_size（完整遍历）",
    )
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--free-bits", type=float, default=0.2)
    ap.add_argument("--kl-scale", type=float, default=1.5)
    ap.add_argument("--reward-scale", type=float, default=2.0)
    ap.add_argument("--value-scale", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lang-dim", type=int, default=32)
    ap.add_argument("--use-language-condition", action="store_true", default=None)
    ap.add_argument("--no-language-condition", action="store_true")
    ap.add_argument(
        "--freeze-visual",
        action="store_true",
        default=True,
        help="冻结 encoder + decoder.deconv 视觉主干（默认开启）",
    )
    ap.add_argument("--no-freeze-visual", action="store_true")
    ap.add_argument("--val-batches", type=int, default=4)
    ap.add_argument("--val-seed", type=int, default=9999)
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.config:
        import yaml

        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        explicit = {t[2:].replace("-", "_") for t in sys.argv if t.startswith("--")}
        lc = cfg.get("language_condition", {})
        if "use_language_condition" not in explicit and lc.get("enabled") is not None:
            args.use_language_condition = bool(lc["enabled"])
    if args.no_language_condition:
        args.use_language_condition = False
    elif args.use_language_condition:
        args.use_language_condition = True
    else:
        args.use_language_condition = False
    if args.no_freeze_visual:
        args.freeze_visual = False
    return args


def ssim_batch(pred, target):
    """(B,3,H,W) in [-1,1] -> 平均 SSIM（skimage，data_range=2）。"""
    from skimage.metrics import structural_similarity as ssim

    vals = []
    for i in range(pred.shape[0]):
        p = pred[i].detach().float().cpu().numpy().transpose(1, 2, 0)
        t = target[i].detach().float().cpu().numpy().transpose(1, 2, 0)
        vals.append(ssim(p, t, channel_axis=2, data_range=2.0))
    return float(np.mean(vals))


@torch.no_grad()
def validate(model, sampler, lang_emb, enabled, args):
    """固定验证子集（独立 RNG，不受训练采样影响）：teacher-forced 重建 MSE + SSIM。"""
    model.eval()
    rng = np.random.default_rng(args.val_seed)
    sel = sampler.index[
        rng.integers(0, len(sampler.index), size=args.batch_size * args.val_batches)
    ]
    mse_sum, ssim_sum, n = 0.0, 0.0, 0
    B = args.batch_size
    for k in range(args.val_batches):
        choose = sel[k * B : (k + 1) * B]
        imgs = torch.stack(
            [
                sampler.images[int(t)][int(s) : int(s) + args.seq_len].float()
                for t, s in choose
            ]
        )
        acts = torch.stack(
            [sampler.actions[int(t)][int(s) : int(s) + args.seq_len] for t, s in choose]
        )
        bb, T = imgs.shape[:2]
        lang = None
        if enabled:
            lang = model.project_lang(lang_emb[choose[:, 0]])
        emb, _ = model.encoder(
            imgs.reshape(bb * T, 3, args.image_size, args.image_size)
        )
        emb = emb.view(bb, T, -1)
        state = model.rssm.initial_state(bb, device=args.device)
        for t in range(T):
            state, _ = model.rssm.observe(state, acts[:, t], emb[:, t], lang=lang)
            recon = model.decoder(model.rssm.get_feature(state)).clamp(-1, 1)
            mse_sum += float(F.mse_loss(recon, imgs[:, t]))
            ssim_sum += ssim_batch(recon, imgs[:, t])
            n += 1
    model.train()
    return mse_sum / max(n, 1), ssim_sum / max(n, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    enabled = bool(args.use_language_condition)
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    sampler = GPUSequenceSampler(
        args.data,
        seq_len=args.seq_len,
        image_size=args.image_size,
        device=args.device,
        seed=args.seed,
    )
    steps_per_epoch = args.steps_per_epoch or max(
        1, len(sampler.index) // args.batch_size
    )
    total_steps = steps_per_epoch * args.epochs
    print(
        f"[CFG] 语言条件={'ON' if enabled else 'OFF'} 冻结视觉={args.freeze_visual} "
        f"epochs={args.epochs} steps/epoch={steps_per_epoch} total={total_steps} "
        f"batch={args.batch_size}",
        flush=True,
    )

    lang_emb = None
    if enabled:
        lang_emb, _ = load_lang_emb(args.lang_emb, args.device)

    model = WorldModelLang(
        args.latent_dim,
        args.stoch_dim,
        args.det_dim,
        args.ae_ckpt,
        args.device,
        image_size=args.image_size,
        dynamics=args.dynamics,
        lang_dim=args.lang_dim,
        use_lang=enabled,
    ).to(args.device)

    # 迁移预训练主干（按形状过滤，跳过语言增维层）
    st = torch.load(args.resume, map_location=args.device, weights_only=False)
    model_sd = model.state_dict()
    fit, skipped = {}, []
    for k, v in st["model"].items():
        if k in model_sd:
            if tuple(v.shape) != tuple(model_sd[k].shape):
                skipped.append(k)
                continue
            fit[k] = v
    model.load_state_dict(fit, strict=False)
    print(
        f"[WM] 迁移预训练 {args.resume} step={st.get('step')} | "
        f"加载 {len(fit)} 项，语言增维跳过 {skipped}",
        flush=True,
    )

    # 冻结视觉主干：encoder + decoder.deconv；保留 decoder.project 适配层与动力学可训练
    if args.freeze_visual:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        for p in model.decoder.deconv.parameters():
            p.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-5)
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(
        f"[WM] 可训练参数 {n_train:,}/{n_all:,} ({100*n_train/n_all:.1f}%)", flush=True
    )

    log = {
        "args": vars(args),
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "train": [],
        "val": [],
        "best": None,
    }
    model.train()
    t0 = time.time()
    step = 0
    best_mse = float("inf")

    for epoch in range(1, args.epochs + 1):
        acc = {"rec": 0.0, "kl": 0.0, "rew": 0.0, "val": 0.0, "n": 0}
        for _ in range(steps_per_epoch):
            sel = sampler.index[
                sampler.rng.integers(0, len(sampler.index), size=args.batch_size)
            ]
            L = args.seq_len
            imgs = torch.stack(
                [sampler.images[int(t)][int(s) : int(s) + L].float() for t, s in sel]
            )
            acts = torch.stack(
                [sampler.actions[int(t)][int(s) : int(s) + L] for t, s in sel]
            )
            rews = torch.stack(
                [sampler.rewards[int(t)][int(s) : int(s) + L] for t, s in sel]
            )
            B, T = imgs.shape[:2]
            lang = None
            if enabled:
                lang = model.project_lang(lang_emb[sel[:, 0]])
            vt = discounted_returns(rews, args.gamma)
            lr = lr_at_step(step, args.lr, args.warmup_steps, total_steps)
            for g in opt.param_groups:
                g["lr"] = lr

            emb, _ = model.encoder(
                imgs.reshape(B * T, 3, args.image_size, args.image_size)
            )
            emb = emb.view(B, T, -1)
            state = model.rssm.initial_state(B, device=args.device)
            s_rec = s_kl = s_rew = s_val = 0.0
            for t in range(T):
                state, info = model.rssm.observe(
                    state, acts[:, t], emb[:, t], lang=lang
                )
                feat = model.rssm.get_feature(state)
                rec = F.mse_loss(model.decoder(feat), imgs[:, t])
                kl = kl_gaussian(
                    info["prior_mu"],
                    info["prior_logvar"],
                    info["post_mu"],
                    info["post_logvar"],
                    model.rssm.min_std,
                )
                kl = kl.mean(dim=-1).clamp_min(args.free_bits).mean()
                rew = F.mse_loss(
                    model.reward_head(feat).squeeze(-1), rews[:, t].squeeze(-1)
                )
                val = F.mse_loss(model.value_head(feat).squeeze(-1), vt[:, t])
                s_rec += rec
                s_kl += kl
                s_rew += rew
                s_val += val
            loss = (
                s_rec / T
                + args.kl_scale * s_kl / T
                + args.reward_scale * s_rew / T
                + args.value_scale * s_val / T
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            opt.step()
            step += 1
            acc["rec"] += float(s_rec / T)
            acc["kl"] += float(s_kl / T)
            acc["rew"] += float(s_rew / T)
            acc["val"] += float(s_val / T)
            acc["n"] += 1
            if step % args.log_interval == 0:
                n = acc["n"]
                print(
                    f"[TRAIN] ep{epoch} step {step}/{total_steps} "
                    f"rec={acc['rec']/n:.5f} kl={acc['kl']/n:.4f} "
                    f"rew={acc['rew']/n:.5f} loss={loss.item():.4f} "
                    f"gnorm={gnorm.item():.3f} {time.time()-t0:.0f}s",
                    flush=True,
                )
                acc = {"rec": 0.0, "kl": 0.0, "rew": 0.0, "val": 0.0, "n": 0}

        val_mse, val_ssim = validate(model, sampler, lang_emb, enabled, args)
        improved = val_mse < best_mse
        if improved:
            best_mse = val_mse
            torch.save(
                {
                    "model": model.state_dict(),
                    "step": step,
                    "epoch": epoch,
                    "val_mse": val_mse,
                    "val_ssim": val_ssim,
                    "args": vars(args),
                },
                os.path.join(ckpt_dir, "best.pt"),
            )
        rec = {
            "epoch": epoch,
            "step": step,
            "train_loss": float(loss.item()),
            "val_mse": val_mse,
            "val_ssim": val_ssim,
            "best": bool(improved),
        }
        log["train"].append(rec)
        log["val"].append({"epoch": epoch, "mse": val_mse, "ssim": val_ssim})
        print(
            f"[VAL] epoch {epoch}/{args.epochs} val_mse={val_mse:.6f} "
            f"val_ssim={val_ssim:.4f} {'★BEST' if improved else ''}",
            flush=True,
        )

    log["best"] = {
        "epoch": int(np.argmin([v["mse"] for v in log["val"]])) + 1,
        "val_mse": best_mse,
    }
    with open(
        os.path.join(args.output_dir, "training_log.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(
        f"[DONE] 语言={'ON' if enabled else 'OFF'} best_epoch={log['best']['epoch']} "
        f"best_val_mse={best_mse:.6f} 用时={time.time()-t0:.0f}s",
        flush=True,
    )
    print("FINETUNE_DONE", flush=True)


if __name__ == "__main__":
    main()
