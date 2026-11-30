# -*- coding: utf-8 -*-
"""语言条件注入工具：把文本 embedding 投影为条件向量，供动力学拼接使用。

设计原则（与技术方案一致）：
- 主干（encoder / decoder / RSSM 主体）零改动；语言条件以**可选参数**注入。
- use_language_condition=False 时，动力学走原路径，旧检查点严格兼容。
- 语言投影器是独立的 nn.Module，可随训练优化；推理时可冻结。

对外接口：
  LanguageProjector(in_dim=384, lang_dim=32) -> (B,lang_dim)
  make_lang(raw_emb, projector, enabled)      便捷封装：raw(384) -> proj(lang_dim) 或 None
"""

from typing import Optional

import torch
import torch.nn as nn


class LanguageProjector(nn.Module):
    """把 MiniLM 句向量（384 维）投影到低维语言条件向量。

    两层 MLP + LayerNorm，输出 L2 归一化——与上游 embedding 的归一化口径一致，
    避免不同批次尺度漂移影响动力学输入。
    """

    def __init__(self, in_dim: int = 384, lang_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        if min(in_dim, lang_dim, hidden_dim) < 1:
            raise ValueError("语言投影维度必须为正整数")
        self.in_dim, self.lang_dim = int(in_dim), int(lang_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.lang_dim),
            nn.LayerNorm(self.lang_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """把预训练语言 embedding 投影到动力学输入维度。

        Args:
            x: MiniLM 句向量，形状 (B, in_dim)，默认 in_dim=384。

        Returns:
            torch.Tensor: 形状 (B, lang_dim) 的条件向量。"""
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.shape[-1] != self.in_dim:
            raise ValueError(
                f"语言 embedding 维度应为 {self.in_dim}，得到 {x.shape[-1]}"
            )
        out = self.net(x.float())
        return torch.nn.functional.normalize(out, p=2, dim=-1)

    def count_parameters(self) -> int:
        """统计语言投影层参数量。

        Returns:
            int: 参数个数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_lang(
    raw_emb: Optional[torch.Tensor],
    projector: Optional[LanguageProjector],
    enabled: bool,
) -> Optional[torch.Tensor]:
    """把原始文本 embedding 经投影器得到条件向量；未启用或无投影器时返回 None。

    enabled=False 的讨论：即使传入 raw_emb 也返回 None，保证动力学走原路径。
    """
    if not enabled or raw_emb is None or projector is None:
        return None
    return projector(raw_emb)


if __name__ == "__main__":
    torch.manual_seed(0)
    proj = LanguageProjector(384, 32)
    x = torch.randn(5, 384)
    y = proj(x)
    assert y.shape == (5, 32)
    assert torch.allclose(y.norm(dim=-1), torch.ones(5), atol=1e-5)
    assert make_lang(x, proj, False) is None
    assert make_lang(x, proj, True).shape == (5, 32)
    print(f"LANG_CONDITION_OK 投影器参数={proj.count_parameters():,}")
