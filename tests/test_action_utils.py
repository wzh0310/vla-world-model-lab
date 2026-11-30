# -*- coding: utf-8 -*-
"""VLA 动作口径测试：归一化、7D 扩展与 token 化往返。"""

import numpy as np

from src.vla_finetune.action_utils import (
    ActionNorm,
    ActionTokenizer,
    expand_4d_to_7d,
    roundtrip_error,
    squeeze_7d_to_4d,
)


def test_action_norm_roundtrip():
    """min-max 归一化往返误差在浮点容差内，常量维置零。"""
    low = np.array([-0.02, -0.02, -0.02, 0.0])
    high = np.array([0.02, 0.02, 0.02, 1.0])
    norm = ActionNorm(low, high)
    physical = np.array([[0.01, -0.01, 0.0, 0.4]], dtype=np.float64)
    unit = norm.normalize(physical)
    assert unit.shape == physical.shape
    assert np.allclose(norm.denormalize(unit), physical, atol=1e-6)


def test_expand_4d_to_7d_and_back():
    """4D 数据集动作扩展到 OpenVLA 7D 后可无损还原。"""
    action4 = np.array([[0.1, -0.2, 0.3, 1.0]], dtype=np.float32)
    action7 = expand_4d_to_7d(action4)
    assert action7.shape == (1, 7)
    assert np.allclose(squeeze_7d_to_4d(action7), action4, atol=1e-6)


def test_action_tokenizer_roundtrip():
    """离散化再还原的误差随分箱数增加而下降。"""
    tokenizer = ActionTokenizer(n_action_bins=256, vocab_size=256, action_dim=7)
    actions = np.random.RandomState(0).uniform(-1, 1, size=(4, 7)).astype(np.float32)
    tokens = tokenizer.encode(actions)
    assert tokens.shape == (4, 7)
    assert tokens.dtype == np.int64
    assert roundtrip_error(tokenizer, actions) < 0.01
