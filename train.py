#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键训练入口：默认读取 configs/entry.yaml 的 train 段。

本仓 configs/default.yaml 是世界模型本体的权威超参数配置，专供
trainer/train_world_model.py 使用；一键入口另用 configs/entry.yaml，
两者互不覆盖。

用法（仓库根目录、vla 环境）：
    python train.py --dry-run
    python train.py --set train.args.config=vla_finetune/configs/run_ablation.yaml
"""

import sys

from _entry_common import dispatch

if __name__ == "__main__":
    sys.exit(dispatch("一键训练入口（配置驱动）", "train", "configs/entry.yaml"))
