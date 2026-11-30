#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键演示入口：默认读取 configs/entry.yaml 的 demo 段。

用法（仓库根目录、vla 环境）：
    python demo.py --dry-run
    python demo.py --set demo.args.out-dir=results/demo_custom
"""

import sys

from _entry_common import dispatch

if __name__ == "__main__":
    sys.exit(dispatch("一键演示入口（配置驱动）", "demo", "configs/entry.yaml"))
