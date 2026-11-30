# -*- coding: utf-8 -*-
"""RSSM（Recurrent State Space Model）动力学模型 —— DreamerV2 风格 + 可选语言条件。

【本分支新增】语言条件化（dev-optimize）：
  - __init__ 新增 lang_dim（默认 0 = 关闭，与旧检查点严格兼容）；
  - observe / imagine_step / imagine_rollout 增加可选 lang 参数 (B,lang_dim)，
    在 GRU 输入与先验/后验网络输入末尾拼接语言条件向量；
  - lang=None 或 lang_dim=0 时走原路径，数值行为与改造前完全一致。
  视觉编码器与解码器主干不变，仅动力学输入增维。

核心数据流（每一步 t）：
    observe(prev_state, action, embed, lang=None)   : 用真实图像嵌入做后验推断
      h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}, lang])    # lang 可选拼接
      post_params = MLP([h_t, embed_t, lang])         # 后验 q(z_t | h_t, x_t, lang)
      z_t = tanh(mu + eps*sigma)
    imagine_step(state, action, lang=None)          : 无真实图像，纯动力学先验预测一步
      h' = GRU(h, [z, a, lang])                      # 复用同一个 GRU
      prior_params = MLP([h', lang])                 # 先验 p(z' | h', lang)
      z' = tanh(mu + eps*sigma)
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RSSMState:
    """RSSM 隐状态容器：确定性 det 与随机 stoch 两部分。"""

    det: torch.Tensor
    stoch: torch.Tensor

    def features(self) -> torch.Tensor:
        """拼接确定性与随机隐状态作为下游输入。

        Returns:
            torch.Tensor: 形状 (B, det_dim + stoch_dim) 的特征。"""
        return torch.cat([self.det, self.stoch], dim=-1)


class RSSM(nn.Module):
    """DreamerV2 风格 RSSM：确定性 GRU + 对角高斯随机态 + 可选语言条件。"""

    def __init__(
        self,
        stoch_dim: int = 64,
        det_dim: int = 200,
        action_dim: int = 4,
        hidden_dim: int = 256,
        embed_dim: Optional[int] = None,
        min_std: float = 0.1,
        lang_dim: int = 0,
    ):
        super().__init__()
        if min(stoch_dim, det_dim, action_dim, hidden_dim) < 1:
            raise ValueError("所有维度必须为正整数")
        if not 0.0 < min_std < 1.0:
            raise ValueError("min_std 必须在 (0,1) 内")
        if lang_dim < 0:
            raise ValueError("lang_dim 不能为负")
        self.stoch_dim, self.det_dim = int(stoch_dim), int(det_dim)
        self.action_dim, self.min_std = int(action_dim), float(min_std)
        self.embed_dim = embed_dim
        self.lang_dim = int(lang_dim)

        # 语言条件拼接到 GRU 输入与先验/后验输入
        gru_in = self.stoch_dim + self.action_dim + self.lang_dim
        self.gru = nn.GRUCell(gru_in, self.det_dim)
        # 先验输入 = det + lang
        self.prior = nn.Sequential(
            nn.Linear(self.det_dim + self.lang_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * self.stoch_dim),
        )
        # 后验输入 = det + embed + lang
        self.posterior = nn.Sequential(
            nn.Linear(self.det_dim + (embed_dim or 0) + self.lang_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * self.stoch_dim),
        )
        if embed_dim is not None:
            self._post_in = nn.Identity()
        else:
            self._post_in = None

    def _ensure_posterior_input(self, embed_dim: int):
        if (
            self._post_in is None
            or self.posterior[0].in_features != self.det_dim + embed_dim + self.lang_dim
        ):
            hidden = self.prior[0].out_features
            self.posterior = nn.Sequential(
                nn.Linear(self.det_dim + embed_dim + self.lang_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 2 * self.stoch_dim),
            ).to(self.prior[0].weight.device)
            self._post_in = nn.Identity()
            self.embed_dim = embed_dim

    def initial_state(self, batch_size: int, device=None) -> "RSSMState":
        """构造批次初始隐状态（零 det 与零 stoch）。

        Args:
            batch_size: 批次大小。
            device: 张量所在设备。

        Returns:
            RSSMState: 初始隐状态。"""
        det = torch.zeros(batch_size, self.det_dim, device=device)
        stoch = torch.tanh(torch.zeros(batch_size, self.stoch_dim, device=device))
        return RSSMState(det=det, stoch=stoch)

    @staticmethod
    def _sample(mu: torch.Tensor, logvar: torch.Tensor, min_std: float) -> torch.Tensor:
        std = F.softplus(logvar) + min_std
        return torch.tanh(mu + torch.randn_like(mu) * std)

    @staticmethod
    def _check_lang(lang: Optional[torch.Tensor], batch: int, device, lang_dim: int):
        """校验语言条件形状；返回 None 表示不启用。"""
        if lang is None or lang_dim == 0:
            return None
        if lang.ndim == 1:
            lang = lang.unsqueeze(0)
        if lang.shape[-1] != lang_dim:
            raise ValueError(f"语言条件维度应为 {lang_dim}，得到 {lang.shape[-1]}")
        if lang.shape[0] == 1 and batch > 1:
            lang = lang.expand(batch, -1)
        if lang.shape[0] != batch:
            raise ValueError(
                f"语言条件 batch={lang.shape[0]} 与状态 batch={batch} 不一致"
            )
        return lang.to(device)

    def _transition(
        self,
        state: RSSMState,
        action: torch.Tensor,
        lang: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if action.ndim == 1:
            action = action.unsqueeze(0)
        if action.shape[-1] != self.action_dim:
            raise ValueError(f"动作维度应为 {self.action_dim}，得到 {action.shape[-1]}")
        parts = [state.stoch, action]
        if self.lang_dim > 0 and lang is not None:
            lang = self._check_lang(
                lang, action.shape[0], state.det.device, self.lang_dim
            )
            if lang is not None:
                parts.append(lang)
        x = torch.cat(parts, dim=-1)
        return self.gru(x, state.det)

    def observe(
        self,
        state: RSSMState,
        action: torch.Tensor,
        embed: torch.Tensor,
        lang: Optional[torch.Tensor] = None,
    ) -> Tuple[RSSMState, Dict[str, torch.Tensor]]:
        """用观测 embed 与动作后验更新隐状态，同时产生先验与 KL 项。

        Args:
            state: 上一步隐状态。
            action: 单步动作 (B, action_dim)。
            embed: 单步观测编码 (B, embed_dim)。
            lang: 可选语言条件向量 (B, lang_dim)。

        Returns:
            tuple: (new_state, posterior, prior, kl, features)。"""
        if embed.ndim == 1:
            embed = embed.unsqueeze(0)
        if self.embed_dim is None or self._post_in is None:
            self._ensure_posterior_input(embed.shape[-1])
        elif (
            self.posterior[0].in_features
            != self.det_dim + embed.shape[-1] + self.lang_dim
        ):
            self._ensure_posterior_input(embed.shape[-1])
        det = self._transition(state, action, lang)
        B = det.shape[0]
        lang = self._check_lang(lang, B, det.device, self.lang_dim)

        prior_in = det if lang is None else torch.cat([det, lang], dim=-1)
        prior_mu, prior_logvar = self.prior(prior_in).chunk(2, dim=-1)
        post_in = (
            torch.cat([det, embed], dim=-1)
            if lang is None
            else torch.cat([det, embed, lang], dim=-1)
        )
        post_mu, post_logvar = self.posterior(post_in).chunk(2, dim=-1)
        stoch = self._sample(post_mu, post_logvar, self.min_std)
        new_state = RSSMState(det=det, stoch=stoch)
        info = {
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "post_mu": post_mu,
            "post_logvar": post_logvar,
        }
        return new_state, info

    def imagine_step(
        self,
        state: RSSMState,
        action: torch.Tensor,
        lang: Optional[torch.Tensor] = None,
        sample: bool = True,
    ) -> Tuple[RSSMState, Dict[str, torch.Tensor]]:
        """在给定动作下进行一步先验转移，不依赖观测。

        Returns:
            tuple: (new_state, prior, features)。"""
        det = self._transition(state, action, lang)
        B = det.shape[0]
        lang = self._check_lang(lang, B, det.device, self.lang_dim)
        prior_in = det if lang is None else torch.cat([det, lang], dim=-1)
        prior_mu, prior_logvar = self.prior(prior_in).chunk(2, dim=-1)
        if sample:
            stoch = self._sample(prior_mu, prior_logvar, self.min_std)
        else:
            stoch = torch.tanh(prior_mu)
        return RSSMState(det=det, stoch=stoch), {
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
        }

    def imagine_rollout(
        self,
        initial_state: RSSMState,
        actions: torch.Tensor,
        lang: Optional[torch.Tensor] = None,
        sample: bool = True,
    ) -> Tuple[list, list]:
        """沿动作序列展开多步想象轨迹。

        Args:
            initial_state: 起始隐状态。
            actions: 动作序列，形状 (B, T, action_dim)。
            lang: 可选语言条件向量。
            sample: 是否从分布采样随机隐状态。

        Returns:
            tuple: (states, infos)，长度均为 T 的隐状态列表与先验信息列表。"""
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(
                actions, dtype=torch.float32, device=initial_state.det.device
            )
        if actions.ndim == 1:
            actions = actions.reshape(1, 1, -1)
        elif actions.ndim == 2:
            actions = actions.unsqueeze(0)
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"动作维度应为 {self.action_dim}，得到 {actions.shape[-1]}"
            )
        B = initial_state.det.shape[0]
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

    def get_feature(self, state: RSSMState) -> torch.Tensor:
        """从隐状态提取供奖励/价值头与解码器使用的特征。"""
        return state.features()

    def decode_rollout(self, states: list, decoder: nn.Module) -> torch.Tensor:
        """把想象轨迹的隐状态特征送入解码器得到重建帧。"""
        if len(states) == 0:
            raise ValueError("states 不能为空")
        feats = torch.stack([self.get_feature(s) for s in states], dim=0)
        N, B, F = feats.shape
        out = decoder(feats.reshape(N * B, F))
        if out.ndim < 3:
            raise ValueError("decoder 需输出 (batch, C, H, W) 图像张量")
        return out.reshape(N, B, *out.shape[-3:])

    def count_parameters(self) -> int:
        """统计模块可训练参数量。

        Returns:
            int: 参数个数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, EMBED, ACT = 3, 64, 4
    # 无语言条件：与原版完全一致
    rssm = RSSM(stoch_dim=64, det_dim=200, action_dim=ACT, embed_dim=EMBED)
    s = rssm.initial_state(B)
    s1, info = rssm.observe(s, torch.randn(B, ACT), torch.randn(B, EMBED))
    assert rssm.get_feature(s1).shape == (B, 264)
    states, _ = rssm.imagine_rollout(s1, torch.randn(B, 10, ACT))
    assert len(states) == 10
    print(f"RSSM_NO_LANG_OK feat={tuple(rssm.get_feature(s1).shape)}")
    # 有语言条件
    rssm2 = RSSM(
        stoch_dim=64, det_dim=200, action_dim=ACT, embed_dim=EMBED, lang_dim=32
    )
    s = rssm2.initial_state(B)
    lang = torch.randn(B, 32)
    s1, info = rssm2.observe(s, torch.randn(B, ACT), torch.randn(B, EMBED), lang=lang)
    assert rssm2.get_feature(s1).shape == (B, 264)
    states, _ = rssm2.imagine_rollout(s1, torch.randn(B, 10, ACT), lang=lang)
    assert len(states) == 10
    # 不同语言 -> 不同预测
    lang_b = torch.randn(B, 32)
    states_b, _ = rssm2.imagine_rollout(
        s1, torch.randn(B, 10, ACT), lang=lang_b, sample=False
    )
    diff = (
        torch.stack([x.stoch for x in states]).mean()
        - torch.stack([x.stoch for x in states_b]).mean()
    )
    print(
        f"RSSM_LANG_OK feat={tuple(rssm2.get_feature(s1).shape)} 双指令差异={float(diff):.5f}"
    )
