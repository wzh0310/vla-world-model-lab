#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""语言条件化世界模型验证（本阶段核心交付）。

验证三件事（全部真实运行，不虚构）：
  1) 加载原预训练世界模型权重（sfe_wm_10, stoch=48/det=200, SSIM=0.9372），
     关闭语言条件时 RSSM 结构与原版一致、1 batch 前向输出维度正确；
  2) 开启语言条件后，语言分支（投影器 + 动力学输入增维）可正常初始化，
     1 batch 前向无报错、输出维度不变；
  3) 同一初始状态 + 同一动作序列，两组不同指令 embedding 下的开环预测
     产生可测差异（平均绝对差 > 0），证明"语言条件能改变预测轨迹"。

用法（vla 环境）：
  python trainer/verify_lang_cond.py \
      --resume outputs/sfe_wm_10/checkpoints/wm_best.pt
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from models.vae import ConvEncoder, ConvDecoder
from models.factory import build_dynamics
from models.lang_condition import LanguageProjector, make_lang
from models.reward_predictor import RewardHead, ValueHead


def build_from_ckpt(ckpt_path, device, lang_dim=0):
    """从原检查点构建模型；lang_dim>0 时为主干迁移 + 语言层随机初始化。"""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    latent = int(a.get("latent_dim", 64))
    stoch = int(a.get("stoch_dim", 48))
    det = int(a.get("det_dim", 200))
    img = int(a.get("image_size", 64) or 64)
    dyn = str(a.get("dynamics", "rssm") or "rssm")
    feat = det + stoch
    enc = ConvEncoder(latent_dim=latent).to(device)
    dec = ConvDecoder(latent_dim=feat, out_size=img).to(device)
    rssm, _ = build_dynamics(dyn, feat, 4, latent, stoch, det, lang_dim=lang_dim)
    rssm = rssm.to(device)
    rew = RewardHead(feat).to(device)
    val = ValueHead(feat).to(device)
    proj = LanguageProjector(384, lang_dim).to(device) if lang_dim > 0 else None

    sd = ck["model"]

    def strip(prefix, module):
        model_sd = module.state_dict()
        keys = {}
        skipped = []
        for k, v in sd.items():
            if not k.startswith(prefix):
                continue
            sub = k[len(prefix) :]
            # 跳过因语言条件增维而形状不匹配的层（保留随机初始化）
            if sub in model_sd and tuple(v.shape) != tuple(model_sd[sub].shape):
                skipped.append(sub)
                continue
            keys[sub] = v
        if not keys:
            return None, 0, skipped
        missing, unexpected = module.load_state_dict(keys, strict=False)
        return module, len(missing), skipped

    enc, _, _ = strip("encoder.", enc)
    dec, _, _ = strip("decoder.", dec)
    rssm, rssm_missing, rssm_skipped = strip("rssm.", rssm)
    rew, _, _ = strip("reward_head.", rew) if rew is not None else (None, 0, [])
    val, _, _ = strip("value_head.", val) if val is not None else (None, 0, [])
    print(
        f"[V] 主干迁移完成: stoch={stoch} det={det} feat={feat} dyn={dyn} "
        f"| rssm 缺失键={rssm_missing} 语言增维跳过={rssm_skipped}",
        flush=True,
    )
    return dict(
        enc=enc,
        dec=dec,
        rssm=rssm,
        rew=rew,
        val=val,
        proj=proj,
        feat=feat,
        img=img,
        stoch=stoch,
        det=det,
        args=a,
    )


def forward_batch(m, B, T, device, lang=None, sample=False):
    """1 batch 前向：编码 -> observe(T) -> imagine(T) -> decode。"""
    imgs = torch.randn(B, T, 3, m["img"], m["img"], device=device)
    acts = torch.rand(B, T, 4, device=device) * 2 - 1
    with torch.no_grad():
        emb, _ = m["enc"](imgs.reshape(B * T, 3, m["img"], m["img"]))
        emb = emb.view(B, T, -1)
        st = m["rssm"].initial_state(B, device=device)
        for t in range(T):
            st, _ = m["rssm"].observe(st, acts[:, t], emb[:, t], lang=lang)
        states, _ = m["rssm"].imagine_rollout(st, acts, lang=lang, sample=sample)
        feats = torch.stack([m["rssm"].get_feature(s) for s in states], 0)  # (T,B,F)
        preds = m["rssm"].decode_rollout(states, m["dec"]).clamp(-1, 1)
    return preds, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--resume",
        default=os.path.join(ROOT, "outputs/sfe_wm_10/checkpoints/wm_best.pt"),
    )
    ap.add_argument(
        "--lang-emb", default=os.path.join(ROOT, "outputs/data/lang_embeddings.npz")
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results/lang_conditioning/verify_result.json"),
    )
    args = ap.parse_args()
    torch.manual_seed(42)
    B, T = 4, 6

    result = {"checkpoint": args.resume, "batch": B, "seq": T, "device": args.device}

    # 1) 关闭语言条件：验证与原版结构一致
    m_off = build_from_ckpt(args.resume, args.device, lang_dim=0)
    preds_off, feats_off = forward_batch(m_off, B, T, args.device)
    assert preds_off.shape == (T, B, 3, m_off["img"], m_off["img"]), preds_off.shape
    assert feats_off.shape == (T, B, m_off["feat"]), feats_off.shape
    result["off"] = {
        "pred_shape": list(preds_off.shape),
        "feat_shape": list(feats_off.shape),
        "pred_mean": float(preds_off.mean()),
    }
    print(
        f"[V1] 关闭语言: pred={tuple(preds_off.shape)} feat={tuple(feats_off.shape)} OK",
        flush=True,
    )

    # 2) 开启语言条件：语言分支初始化 + 前向
    lang_dim = 32
    m_on = build_from_ckpt(args.resume, args.device, lang_dim=lang_dim)
    z = np.load(args.lang_emb)
    emb_np = z["embeddings"]
    groups = (
        z["group_names"] if "group_names" in z else np.array(["g0", "g1", "g2", "g3"])
    )
    raw0 = (
        torch.as_tensor(emb_np[0], dtype=torch.float32, device=args.device)
        .unsqueeze(0)
        .expand(B, -1)
    )
    raw1 = (
        torch.as_tensor(emb_np[1], dtype=torch.float32, device=args.device)
        .unsqueeze(0)
        .expand(B, -1)
    )
    lang0 = m_on["proj"](raw0)
    lang1 = m_on["proj"](raw1)
    assert lang0.shape == (B, lang_dim)
    preds0, feats0 = forward_batch(m_on, B, T, args.device, lang=lang0, sample=False)
    preds1, feats1 = forward_batch(m_on, B, T, args.device, lang=lang1, sample=False)
    assert preds0.shape == preds_off.shape
    result["on"] = {
        "lang_dim": lang_dim,
        "proj_params": m_on["proj"].count_parameters(),
        "pred_shape": list(preds0.shape),
        "lang_src": [str(groups[0]), str(groups[1])],
    }

    # 3) 两组指令的开环预测差异（固定随机种子下比较）
    torch.manual_seed(42)
    preds0, feats0 = forward_batch(m_on, B, T, args.device, lang=lang0, sample=False)
    torch.manual_seed(42)
    preds1, feats1 = forward_batch(m_on, B, T, args.device, lang=lang1, sample=False)
    img_diff = float((preds0 - preds1).abs().mean())
    feat_diff = float((feats0 - feats1).abs().mean())
    cos_lang = float(torch.nn.functional.cosine_similarity(lang0[0], lang1[0], dim=0))
    result["conditioning"] = {
        "pred_mean_abs_diff": img_diff,
        "feat_mean_abs_diff": feat_diff,
        "lang_cosine": cos_lang,
        "distinguishable": bool(img_diff > 1e-6),
    }
    print(
        f"[V2] 开启语言: lang_dim={lang_dim} pred={tuple(preds0.shape)} OK", flush=True
    )
    print(
        f"[V3] 双指令差异: 预测帧平均绝对差={img_diff:.6f} 隐特征差={feat_diff:.6f} "
        f"语言余弦={cos_lang:.4f} 可区分={img_diff > 1e-6}",
        flush=True,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[V] 结果已保存 {args.out}", flush=True)
    assert img_diff > 1e-6, "语言条件未产生可测差异（投影器可能退化为零）"
    print("VERIFY_LANG_OK", flush=True)


if __name__ == "__main__":
    main()
