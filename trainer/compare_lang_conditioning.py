# -*- coding: utf-8 -*-
"""对比随机初始化投影器 vs 训练后投影器的双指令区分度。

同一批随机输入图像 + 动作，同一初始状态，仅切换两组指令 embedding，
测量开环预测帧的平均绝对差。差异越大说明语言条件对预测的影响越强。

输出 results/lang_conditioning/conditioning_comparison.json
"""

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from models.vae import ConvEncoder, ConvDecoder
from models.factory import build_dynamics
from models.lang_condition import LanguageProjector
from models.reward_predictor import RewardHead, ValueHead


def build_trained(ckpt_path, device):
    """从训练后的语言条件检查点构建完整模型（含训练好的投影器）。"""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck["args"]
    latent = int(a.get("latent_dim", 64))
    stoch = int(a.get("stoch_dim", 48))
    det = int(a.get("det_dim", 200))
    img = int(a.get("image_size", 64) or 64)
    lang_dim = int(a.get("lang_dim", 32))
    feat = det + stoch
    enc = ConvEncoder(latent_dim=latent).to(device)
    dec = ConvDecoder(latent_dim=feat, out_size=img).to(device)
    rssm, _ = build_dynamics(
        a.get("dynamics", "rssm"), feat, 4, latent, stoch, det, lang_dim=lang_dim
    )
    rssm = rssm.to(device)
    rew = RewardHead(feat).to(device)
    val = ValueHead(feat).to(device)
    proj = LanguageProjector(384, lang_dim).to(device)
    sd = ck["model"]

    def load(m, prefix):
        m.load_state_dict(
            {
                k[len(prefix) :]: v
                for k, v in sd.items()
                if k.startswith(prefix)
                and tuple(v.shape) == tuple(m.state_dict()[k[len(prefix) :]].shape)
            },
            strict=False,
        )

    load(enc, "encoder.")
    load(dec, "decoder.")
    load(rssm, "rssm.")
    load(rew, "reward_head.")
    load(val, "value_head.")
    load(proj, "lang_proj.")
    return dict(
        enc=enc,
        dec=dec,
        rssm=rssm,
        rew=rew,
        val=val,
        proj=proj,
        img=img,
        feat=feat,
        lang_dim=lang_dim,
    )


def diff_under(m, raw0, raw1, seed, device, B=3, T=8):
    torch.manual_seed(seed)
    imgs = torch.randn(B, T, 3, m["img"], m["img"], device=device)
    acts = torch.rand(B, T, 4, device=device) * 2 - 1
    lang0 = m["proj"](raw0.expand(B, -1))
    lang1 = m["proj"](raw1.expand(B, -1))
    errs = []
    for lang in (lang0, lang1):
        torch.manual_seed(seed)
        with torch.no_grad():
            emb, _ = m["enc"](imgs.reshape(B * T, 3, m["img"], m["img"]))
            emb = emb.view(B, T, -1)
            st = m["rssm"].initial_state(B, device=device)
            for t in range(T):
                st, _ = m["rssm"].observe(st, acts[:, t], emb[:, t], lang=lang)
            states, _ = m["rssm"].imagine_rollout(st, acts, lang=lang, sample=False)
            preds = m["rssm"].decode_rollout(states, m["dec"]).clamp(-1, 1)
        errs.append(preds)
    return float((errs[0] - errs[1]).abs().mean()), float(
        torch.nn.functional.cosine_similarity(lang0[0], lang1[0], 0)
    )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(os.path.join(ROOT, "outputs/data/lang_embeddings.npz"))
    emb = z["embeddings"]
    raw0 = torch.as_tensor(emb[0], dtype=torch.float32, device=device)
    raw1 = torch.as_tensor(emb[1], dtype=torch.float32, device=device)
    raw2 = torch.as_tensor(emb[2], dtype=torch.float32, device=device)

    # 训练后检查点
    trained_ckpt = os.path.join(
        ROOT, "outputs/wm_lang/checkpoints/wm_lang_step000150.pt"
    )
    m = build_trained(trained_ckpt, device)
    pairs = {
        "default_vs_left": (raw0, raw1),
        "default_vs_right": (raw0, raw2),
        "left_vs_right": (raw1, raw2),
    }
    out = {"checkpoint": trained_ckpt, "pairs": {}}
    for name, (a, b) in pairs.items():
        d, cos = diff_under(m, a, b, seed=7, device=device)
        out["pairs"][name] = {"pred_mean_abs_diff": d, "proj_cosine": cos}
        print(f"[CMP] {name}: 预测帧差异={d:.6f} 投影余弦={cos:.4f}", flush=True)

    out_path = os.path.join(
        ROOT, "results/lang_conditioning/conditioning_comparison.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[CMP] 已保存 {out_path}", flush=True)
    print("COMPARE_LANG_OK", flush=True)


if __name__ == "__main__":
    main()
