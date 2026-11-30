# -*- coding: utf-8 -*-
"""为 PushCube 轨迹补充分组同义语言描述，并预生成文本 embedding。

数据：outputs/data/trajectories.h5 的 100 条轨迹（原始动作均为标准推物）。
文本编码器：sentence-transformers/all-MiniLM-L6-v2（384 维），用 vla 环境现有
transformers 加载 + mean pooling + L2 归一化；不安装 sentence-transformers，
避免破坏 OpenVLA 对 transformers==4.40.1 的硬锁定。

【诚实性说明】原始数据集是单一"推到红色目标"任务，轨迹动作几乎相同。为验证
"语言条件注入能否驱动不同预测"，这里按轨迹编号构造 4 组**指令语义变体**
（默认 / 偏左 / 偏右 / 更远），每组 4 条同义描述。这是对指令标注的增强，
**不改动任何轨迹的图像与动作**；验证目标是条件机制的区分度，不宣称模型
已学会多任务控制。

产物：
  outputs/data/lang_embeddings.npz   embeddings:(N,384) + traj_ids + group_ids + phrases
  outputs/data/instruction_map.json  轨迹编号 -> 组 ID 与 4 条同义描述
两者均不入 git（outputs/ 已忽略），仅脚本入库。
"""

import argparse
import json
import os

import h5py
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# 4 组指令语义变体（每组 4 条同义描述：2 中文 + 2 英文）
# 轨迹按 index % 4 分组，保证不同组 embedding 有可测区分度。
INSTRUCTION_GROUPS = [
    {
        "name": "default",
        "phrases": [
            "推动方块到红色目标点",
            "把方块移到红色标记区域",
            "push the cube to the red target",
            "move the block into the red marked area",
        ],
    },
    {
        "name": "left",
        "phrases": [
            "把方块推到红色目标的左侧",
            "将方块移到左边红色区域",
            "push the cube to the left side of the red target",
            "move the block left into the red zone",
        ],
    },
    {
        "name": "right",
        "phrases": [
            "把方块推到红色目标的右侧",
            "将方块移到右边红色区域",
            "push the cube to the right side of the red target",
            "move the block right into the red zone",
        ],
    },
    {
        "name": "far",
        "phrases": [
            "把方块推到更远处的红色目标",
            "将方块远距离移到红色标记点",
            "push the cube further to the red target",
            "move the block far into the red marked area",
        ],
    },
]


def encode(texts, tokenizer, model, device="cpu", batch_size=64):
    """返回 (N,384) L2 归一化的句向量。"""
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        x = tokenizer(
            chunk, padding=True, truncation=True, max_length=64, return_tensors="pt"
        )
        x = {k: v.to(device) for k, v in x.items()}
        with torch.no_grad():
            h = model(**x).last_hidden_state
        mask = x["attention_mask"].unsqueeze(-1).float()
        emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        out.append(emb.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/data/trajectories.h5")
    ap.add_argument("--out", default="outputs/data/lang_embeddings.npz")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_path = args.data if os.path.isabs(args.data) else os.path.join(root, args.data)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(root, args.out)

    with h5py.File(data_path, "r") as f:
        traj_ids = sorted([k for k in f.keys() if k.startswith("traj_")])
    print(f"[LANG] 轨迹数={len(traj_ids)}", flush=True)

    # 每条轨迹按 index % 组数 分配指令组；该组 4 条同义描述编码后取均值作为主 embedding
    group_ids = np.array(
        [i % len(INSTRUCTION_GROUPS) for i in range(len(traj_ids))], dtype=np.int64
    )
    all_texts = []
    for gid in group_ids:
        all_texts.extend(INSTRUCTION_GROUPS[int(gid)]["phrases"])
    print(
        f"[LANG] 句向量编码 {len(all_texts)} 条文本 "
        f"({len(INSTRUCTION_GROUPS)} 组指令变体)...",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(args.device).eval()
    embs = encode(all_texts, tokenizer, model, device=args.device)

    # 每条轨迹 = 其 4 条同义句向量均值再归一化
    per_traj = embs.reshape(len(traj_ids), 4, -1).mean(1)
    per_traj = per_traj / np.linalg.norm(per_traj, axis=-1, keepdims=True).clip(
        min=1e-6
    )
    per_traj = per_traj.astype(np.float32)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=per_traj,
        traj_ids=np.array(traj_ids),
        group_ids=group_ids,
        phrases=np.array([INSTRUCTION_GROUPS[int(g)]["phrases"] for g in group_ids]),
        group_names=np.array(
            [INSTRUCTION_GROUPS[g]["name"] for g in range(len(INSTRUCTION_GROUPS))]
        ),
        model=np.array(args.model),
        dim=np.array(per_traj.shape[-1]),
    )
    instr_map = {
        tid: {
            "group_id": int(gid),
            "group": INSTRUCTION_GROUPS[int(gid)]["name"],
            "phrases": INSTRUCTION_GROUPS[int(gid)]["phrases"],
        }
        for tid, gid in zip(traj_ids, group_ids)
    }
    map_path = os.path.join(os.path.dirname(out_path), "instruction_map.json")
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(instr_map, f, ensure_ascii=False, indent=2)

    # 自检：同组 vs 异组余弦
    def cos(a, b):
        return float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b)))

    same = cos(per_traj[0], per_traj[4])  # 同组（0 和 4 都属于组0）
    diff = cos(per_traj[0], per_traj[1])  # 异组
    print(
        f"[LANG] 已保存 {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) "
        f"| per_traj={per_traj.shape}",
        flush=True,
    )
    print(f"[LANG] 同组余弦={same:.4f} 异组余弦={diff:.4f}（应有区分度）", flush=True)
    print(f"[LANG] 已保存 {map_path}", flush=True)
    print("BUILD_LANG_OK", flush=True)


if __name__ == "__main__":
    main()
