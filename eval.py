#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键评估入口：默认读取 configs/entry.yaml 的 eval 段。

用法（仓库根目录、vla 环境）：
    python eval.py --dry-run
    python eval.py --config configs/entry.yaml
"""

import sys

from _entry_common import dispatch

if __name__ == "__main__":
    sys.exit(dispatch("一键评估入口（配置驱动）", "eval", "configs/entry.yaml"))
