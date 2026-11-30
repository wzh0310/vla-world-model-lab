#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""语言条件化世界模型训练（dev-optimize 分支新增）。

在原有四损失训练循环基础上，加入可选语言条件分支：
  1) 用 build_language_embeddings.py 预生成的 (100,384) embedding，按轨迹 tid 对齐；
  2) LanguageProjector 把 384 维句向量投影为 lang_dim（默认 32）条件向量；
  3) 每步 observe(imagine) 时把 lang 拼接到动力学输入；
  4) 损失公式与原版完全一致（输入增维不改 loss）。

开关：--use-language-condition / --no-language-condition，默认由 YAML 决定。
关闭时行为与原 trainer/train_world_model.py 完全一致，便于受控对比。

用法（vla 环境）：
  python trainer/train_world_model_lang.py --config configs/lang_condition.yaml \
      --resume outputs/sfe_wm_10/checkpoints/wm_best.pt --max-steps 200 --batch-size 16
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "datasets"))
sys.path.insert(0, ROOT)
from fast_loader import GPUSequenceSampler
from models.vae import ConvEncoder, ConvDecoder
from models.factory import build_dynamics, build_reward_heads
from models.lang_condition import LanguageProjector
from trainer.train_world_model import (
    kl_gaussian,
    discounted_returns,
    kl_scale_at_step,
    lr_at_step,
    curriculum_len,
)


def parse_args():
    ap = argparse.ArgumentParser(description="语言条件化世界模型训练")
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
    ap.add_argument("--output-dir", default=os.path.join(ROOT, "outputs/wm_lang"))
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--stoch-dim", type=int, default=48)
    ap.add_argument("--det-dim", type=int, default=200)
    ap.add_argument("--dynamics", default="rssm", choices=["rssm", "mlp"])
    ap.add_argument("--seq-len", type=int, default=20)
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--free-bits", type=float, default=0.2)
    ap.add_argument("--kl-scale", type=float, default=1.5)
    ap.add_argument("--reward-scale", type=float, default=2.0)
    ap.add_argument("--value-scale", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lang-dim", type=int, default=32)
    ap.add_argument(
        "--use-language-condition",
        action="store_true",
        default=None,
        help="启用语言条件（覆盖配置）",
    )
    ap.add_argument(
        "--no-language-condition",
        action="store_true",
        help="关闭语言条件（覆盖配置，用于对照）",
    )
    ap.add_argument("--resume", default=None, help="从原世界模型检查点迁移主干权重")
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--save-interval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.config:
        apply_config(args)
    if args.no_language_condition:
        args.use_language_condition = False
    elif args.use_language_condition:
        args.use_language_condition = True
    return args


def apply_config(args):
    import yaml

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg.get("data", {})
    m = cfg.get("model", {})
    r = m.get("rssm", {})
    t = cfg.get("training", {}).get("world_model", {})
    lc = cfg.get("language_condition", {})
    explicit = {tok[2:].replace("-", "_") for tok in sys.argv if tok.startswith("--")}
    mapping = {
        "data": os.path.join(ROOT, d["hdf5_path"]) if d.get("hdf5_path") else args.data,
        "lang_emb": (
            os.path.join(ROOT, lc["emb_path"]) if lc.get("emb_path") else args.lang_emb
        ),
        "seq_len": d.get("seq_len"),
        "image_size": d.get("image_size"),
        "batch_size": d.get("batch_size"),
        "seed": d.get("seed"),
        "latent_dim": m.get("latent_dim"),
        "dynamics": m.get("dynamics"),
        "stoch_dim": r.get("stoch_dim"),
        "det_dim": r.get("det_dim"),
        "lr": t.get("lr"),
        "max_steps": t.get("max_steps"),
        "free_bits": t.get("free_bits"),
        "kl_scale": t.get("kl_scale"),
        "reward_scale": t.get("reward_scale"),
        "value_scale": t.get("value_scale"),
        "lang_dim": lc.get("lang_dim"),
        "use_language_condition": lc.get("enabled"),
    }
    for key, value in mapping.items():
        if value is not None and key not in explicit:
            setattr(args, key, value)


class WorldModelLang(nn.Module):
    def __init__(
        self,
        latent_dim,
        stoch_dim,
        det_dim,
        ae_ckpt,
        device,
        image_size=64,
        dynamics="rssm",
        lang_dim=32,
        use_lang=True,
    ):
        super().__init__()
        self.use_lang = bool(use_lang)
        self.lang_dim = int(lang_dim) if self.use_lang else 0
        self.encoder = ConvEncoder(latent_dim=latent_dim)
        feat_dim = det_dim + stoch_dim
        self.decoder = ConvDecoder(latent_dim=feat_dim, out_size=image_size)
        self.rssm, _ = build_dynamics(
            dynamics,
            feat_dim,
            4,
            latent_dim,
            stoch_dim,
            det_dim,
            lang_dim=self.lang_dim,
        )
        self.dynamics = dynamics
        self.reward_head, self.value_head = build_reward_heads(feat_dim)
        self.lang_proj = (
            LanguageProjector(384, self.lang_dim) if self.use_lang else None
        )
        # 迁移 AE 权重
        state = torch.load(ae_ckpt, map_location=device, weights_only=False)
        ae_dim = state.get("latent_dim", latent_dim)
        if ae_dim != latent_dim:
            raise ValueError(f"AE 隐维度 {ae_dim} 与 --latent-dim {latent_dim} 不一致")
        enc_sd = {
            k[len("encoder.") :]: v
            for k, v in state["model"].items()
            if k.startswith("encoder.")
        }
        self.encoder.load_state_dict(enc_sd)
        dec_sd = {
            k[len("decoder.deconv.") :]: v
            for k, v in state["model"].items()
            if k.startswith("decoder.deconv.")
        }
        self.decoder.deconv.load_state_dict(dec_sd)
        print(
            f"[WM] 已从 AE 迁移 encoder / decoder.deconv（AE step={state.get('step')}）",
            flush=True,
        )

    def project_lang(self, raw):
        return self.lang_proj(raw) if (self.use_lang and raw is not None) else None

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_lang_emb(path, device):
    z = np.load(path)
    emb = torch.as_tensor(z["embeddings"], dtype=torch.float32, device=device)
    traj_ids = [str(x) for x in z["traj_ids"]]
    print(
        f"[LANG] 已加载 {len(traj_ids)} 条语言 embedding, dim={emb.shape[-1]}, "
        f"groups={len(set(z.get('group_ids', [0])))}",
        flush=True,
    )
    return emb, traj_ids


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    enabled = bool(args.use_language_condition)
    print(
        f"[CFG] 语言条件={'开启' if enabled else '关闭'} lang_dim={args.lang_dim} "
        f"dynamics={args.dynamics} max_steps={args.max_steps}",
        flush=True,
    )

    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    sampler = GPUSequenceSampler(
        args.data,
        seq_len=args.seq_len,
        image_size=args.image_size,
        device=args.device,
        seed=args.seed,
    )
    print(f"[WM] 采样器 {len(sampler)} 序列", flush=True)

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

    # 迁移原世界模型主干权重：跳过因语言增维而形状不匹配的层（保留随机初始化）
    if args.resume:
        st = torch.load(args.resume, map_location=args.device, weights_only=False)
        model_sd = model.state_dict()
        fit, skipped = {}, []
        for k, v in st["model"].items():
            if k in model_sd:
                if tuple(v.shape) != tuple(model_sd[k].shape):
                    skipped.append(k)
                    continue
                fit[k] = v
        missing, unexpected = model.load_state_dict(fit, strict=False)
        print(
            f"[WM] 续训主干 {args.resume} step={st.get('step')} | "
            f"缺失 {len(missing)} 项，语言增维跳过 {skipped}（随机初始化）",
            flush=True,
        )
        if unexpected:
            print(f"[WM] 多余权重（忽略）: {unexpected[:5]}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    print(f"[WM] 参数量={model.count_parameters():,}", flush=True)

    model.train()
    t0 = time.time()
    step = 0
    acc = {"rec": 0.0, "kl": 0.0, "rew": 0.0, "val": 0.0, "n": 0}
    while step < args.max_steps:
        # 一次采样同时拿到 index，保证语言条件与图像序列严格对齐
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
        # 语言条件：按 batch 内每条序列的 tid 取对应 embedding（与图像同一 sel）
        lang = None
        if enabled:
            tids = sel[:, 0]
            lang_raw = lang_emb[tids]
            lang = model.project_lang(lang_raw)
        value_target = discounted_returns(rews, args.gamma)
        lr = lr_at_step(step, args.lr, args.warmup_steps, args.max_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        flat_x = imgs.reshape(B * T, 3, args.image_size, args.image_size)
        embeds, _ = model.encoder(flat_x)
        embeds = embeds.view(B, T, -1)
        state = model.rssm.initial_state(B, device=args.device)
        total_rec = total_kl = total_rew = total_val = 0.0
        for t in range(T):
            state, info = model.rssm.observe(state, acts[:, t], embeds[:, t], lang=lang)
            feat = model.rssm.get_feature(state)
            recon = model.decoder(feat)
            rec_t = F.mse_loss(recon, imgs[:, t])
            kl_t = kl_gaussian(
                info["prior_mu"],
                info["prior_logvar"],
                info["post_mu"],
                info["post_logvar"],
                model.rssm.min_std,
            )
            kl_t = kl_t.mean(dim=-1).clamp_min(args.free_bits).mean()
            pred_r = model.reward_head(feat).squeeze(-1)
            rew_t = F.mse_loss(pred_r, rews[:, t].squeeze(-1))
            pred_v = model.value_head(feat).squeeze(-1)
            val_t = F.mse_loss(pred_v, value_target[:, t])
            total_rec += rec_t
            total_kl += kl_t
            total_rew += rew_t
            total_val += val_t
        loss = (
            total_rec / T
            + args.kl_scale * total_kl / T
            + args.reward_scale * total_rew / T
            + args.value_scale * total_val / T
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        step += 1
        acc["rec"] += float(total_rec / T)
        acc["kl"] += float(total_kl / T)
        acc["rew"] += float(total_rew / T)
        acc["val"] += float(total_val / T)
        acc["n"] += 1
        if step % args.log_interval == 0 or step == 1:
            n = acc["n"]
            print(
                f"[WM] step {step}/{args.max_steps} rec={acc['rec']/n:.5f} "
                f"kl={acc['kl']/n:.4f} rew={acc['rew']/n:.5f} val={acc['val']/n:.5f} "
                f"loss={loss.item():.4f} gnorm={grad_norm.item():.3f} "
                f"lang={'ON' if enabled else 'OFF'} {time.time()-t0:.0f}s",
                flush=True,
            )
            acc = {"rec": 0.0, "kl": 0.0, "rew": 0.0, "val": 0.0, "n": 0}
        if step % args.save_interval == 0 or step == args.max_steps:
            path = os.path.join(ckpt_dir, f"wm_lang_step{step:06d}.pt")
            torch.save(
                {"model": model.state_dict(), "step": step, "args": vars(args)}, path
            )
            print(f"[WM] 检查点: {path}", flush=True)

    print(
        f"[WM] 训练完成 {time.time()-t0:.0f}s | 语言条件={'ON' if enabled else 'OFF'}",
        flush=True,
    )
    print("TRAIN_LANG_DONE", flush=True)


if __name__ == "__main__":
    main()
