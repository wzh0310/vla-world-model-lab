# -*- coding: utf-8 -*-
"""世界模型动力学前向与多步想象测试（RSSM 与 MLP 基线）。"""

import torch

from models.factory import build_dynamics


def _build(kind, lang_dim=0):
    return build_dynamics(
        kind,
        feat_dim=12,
        action_dim=4,
        embed_dim=8,
        stoch_dim=4,
        det_dim=8,
        hidden_dim=16,
        lang_dim=lang_dim,
    )


def test_rssm_observe_and_imagine():
    """RSSM 后验更新维度正确，想象轨迹长度与动作序列一致。"""
    dynamics, feat_dim = _build("rssm")
    assert feat_dim == 12
    batch, horizon = 2, 3
    state = dynamics.initial_state(batch)
    actions = torch.randn(batch, horizon, 4)
    embeds = torch.randn(batch, horizon, 8)

    # observe 消费单步 (B, dim) 张量，序列维度由调用方逐帧推进。
    posterior = state
    for t in range(horizon):
        posterior, info = dynamics.observe(posterior, actions[:, t], embeds[:, t])
    assert posterior.det.shape == (batch, 8)
    assert posterior.stoch.shape == (batch, 4)
    assert "prior_mu" in info and "post_mu" in info

    states, infos = dynamics.imagine_rollout(posterior, actions[:, :2])
    assert len(states) == 2 and len(infos) == 2
    assert dynamics.get_feature(states[0]).shape == (batch, 12)


def test_mlp_observe_and_imagine():
    """MLP 基线返回同样形状的隐状态与信息字典。"""
    dynamics, feat_dim = _build("mlp")
    assert feat_dim == 12
    batch = 2
    state = dynamics.initial_state(batch)
    action = torch.randn(batch, 4)
    embed = torch.randn(batch, 8)

    new_state, info = dynamics.observe(state, action, embed)
    assert new_state.feat.shape == (batch, 12)
    assert isinstance(info, dict)

    next_state, _ = dynamics.imagine_step(new_state, action)
    assert next_state.feat.shape == (batch, 12)
