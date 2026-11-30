# -*- coding: utf-8 -*-
"""语言条件投影测试：开关关闭返回 None，开启后维度匹配。"""

import torch

from models.lang_condition import LanguageProjector, make_lang


def test_projector_output_shape():
    """384 维句向量投影为指定的低维条件向量。"""
    projector = LanguageProjector(in_dim=384, lang_dim=32)
    raw = torch.randn(5, 384)
    out = projector(raw)
    assert out.shape == (5, 32)
    assert projector.count_parameters() > 0


def test_make_lang_switch():
    """关闭开关或未给投影器时返回 None，保证旧路径兼容。"""
    projector = LanguageProjector(in_dim=384, lang_dim=32)
    raw = torch.randn(2, 384)
    assert make_lang(raw, projector, enabled=False) is None
    assert make_lang(raw, None, enabled=True) is None
    assert make_lang(raw, projector, enabled=True).shape == (2, 32)
