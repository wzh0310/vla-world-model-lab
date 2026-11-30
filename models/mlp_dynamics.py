# -*- coding: utf-8 -*-
"""纯 MLP 动力学基线（消融对照）+ 可选语言条件。

【本分支新增】lang_dim（默认 0=关闭）：observe 的 obs_mlp 输入拼 lang；
imagine_step 的 img_mlp 输入拼 lang。接口与 RSSM 一致，便于语言条件的消融对比。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class MLPState:
    """MLP 动力学的确定性隐状态容器。"""

    feat: torch.Tensor

    def features(self) -> torch.Tensor:
        return self.feat


class MLPDynamics(nn.Module):
    """MLP 基线动力学：无随机隐状态，用 GRU + 全连接替代 RSSM。"""

    def __init__(
        self,
        feat_dim: int = 264,
        action_dim: int = 4,
        embed_dim: int = 64,
        hidden_dim: int = 512,
        min_std: float = 0.1,
        lang_dim: int = 0,
    ):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.action_dim = int(action_dim)
        self.embed_dim = int(embed_dim)
        self.min_std = float(min_std)
        self.stoch_dim = 0
        self.det_dim = int(feat_dim)
        self.lang_dim = int(lang_dim)
        if self.lang_dim < 0:
            raise ValueError("lang_dim 不能为负")

        self.obs_mlp = nn.Sequential(
            nn.Linear(
                self.feat_dim + action_dim + embed_dim + self.lang_dim, hidden_dim
            ),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.feat_dim),
        )
        self.img_mlp = nn.Sequential(
            nn.Linear(self.feat_dim + action_dim + self.lang_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.feat_dim),
        )

    def initial_state(self, batch_size: int, device=None) -> MLPState:
        """构造批次初始隐状态。

        Args:
            batch_size: 批次大小。
            device: 张量所在设备。

        Returns:
            MLPState: 初始隐状态。"""
        return MLPState(feat=torch.zeros(batch_size, self.feat_dim, device=device))

    @staticmethod
    def _info(feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = torch.zeros_like(feat)
        return {"prior_mu": feat, "prior_logvar": z, "post_mu": feat, "post_logvar": z}

    @staticmethod
    def _check_lang(lang, batch, device, lang_dim):
        if lang is None or lang_dim == 0:
            return None
        if lang.ndim == 1:
            lang = lang.unsqueeze(0)
        if lang.shape[-1] != lang_dim:
            raise ValueError(f"语言条件维度应为 {lang_dim}，得到 {lang.shape[-1]}")
        if lang.shape[0] == 1 and batch > 1:
            lang = lang.expand(batch, -1)
        return lang.to(device)

    def observe(
        self,
        state: MLPState,
        action: torch.Tensor,
        embed: torch.Tensor,
        lang: Optional[torch.Tensor] = None,
    ) -> Tuple[MLPState, Dict[str, torch.Tensor]]:
        """用观测与动作更新隐状态并输出特征。

        Returns:
            tuple: (new_state, features, info)。"""
        if embed.ndim == 1:
            embed = embed.unsqueeze(0)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        lang = self._check_lang(lang, action.shape[0], state.feat.device, self.lang_dim)
        parts = [state.feat, action, embed] + ([lang] if lang is not None else [])
        feat = self.obs_mlp(torch.cat(parts, dim=-1))
        return MLPState(feat=feat), self._info(feat)

    def imagine_step(
        self,
        state: MLPState,
        action: torch.Tensor,
        lang: Optional[torch.Tensor] = None,
        sample: bool = True,
    ) -> Tuple[MLPState, Dict[str, torch.Tensor]]:
        """给定动作做一步状态转移。

        Returns:
            tuple: (new_state, features)。"""
        if action.ndim == 1:
            action = action.unsqueeze(0)
        lang = self._check_lang(lang, action.shape[0], state.feat.device, self.lang_dim)
        parts = [state.feat, action] + ([lang] if lang is not None else [])
        feat = self.img_mlp(torch.cat(parts, dim=-1))
        return MLPState(feat=feat), self._info(feat)

    def imagine_rollout(
        self,
        initial_state: MLPState,
        actions: torch.Tensor,
        lang: Optional[torch.Tensor] = None,
        sample: bool = True,
    ) -> Tuple[List[MLPState], List[dict]]:
        """沿动作序列展开多步想象。

        Args:
            initial_state: 起始隐状态。
            actions: 动作序列，形状 (B, T, action_dim)。
            lang: 可选语言条件向量。
            sample: 保留参数以与 RSSM 接口一致。

        Returns:
            tuple: (states, infos)，长度均为 T 的隐状态列表与转移信息列表。"""
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(
                actions, dtype=torch.float32, device=initial_state.feat.device
            )
        if actions.ndim == 1:
            actions = actions.reshape(1, 1, -1)
        elif actions.ndim == 2:
            actions = actions.unsqueeze(0)
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"动作维度应为 {self.action_dim}，得到 {actions.shape[-1]}"
            )
        B = initial_state.feat.shape[0]
        if actions.shape[0] == 1 and B > 1:
            actions = actions.expand(B, -1, -1)
        if actions.shape[0] != B:
            raise ValueError(f"动作 batch={actions.shape[0]} 与状态 batch={B} 不一致")
        states, infos = [], []
        s = initial_state
        for k in range(actions.shape[1]):
            s, info = self.imagine_step(s, actions[:, k], lang=lang, sample=sample)
            states.append(s)
            infos.append(info)
        return states, infos

    def get_feature(self, state: MLPState) -> torch.Tensor:
        """把隐状态映射为下游特征向量。"""
        return state.features()

    def decode_rollout(
        self, states: List[MLPState], decoder: nn.Module
    ) -> torch.Tensor:
        """解码想象轨迹特征为图像序列。"""
        if len(states) == 0:
            raise ValueError("states 不能为空")
        feats = torch.stack([self.get_feature(s) for s in states], dim=0)
        N, B, F = feats.shape
        out = decoder(feats.reshape(N * B, F))
        return out.reshape(N, B, *out.shape[-3:])

    def count_parameters(self) -> int:
        """统计模块可训练参数量。

        Returns:
            int: 参数个数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)
    F, A, E = 264, 4, 64
    dyn = MLPDynamics(feat_dim=F, embed_dim=E, lang_dim=32)
    s = dyn.initial_state(3)
    lang = torch.randn(3, 32)
    s1, _ = dyn.observe(s, torch.randn(3, A), torch.randn(3, E), lang=lang)
    assert dyn.get_feature(s1).shape == (3, F)
    states, _ = dyn.imagine_rollout(s1, torch.randn(3, 10, A), lang=lang, sample=False)
    assert len(states) == 10
    print("MLP_LANG_OK", tuple(dyn.get_feature(s1).shape))
