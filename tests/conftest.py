# -*- coding: utf-8 -*-
"""测试环境准备：把仓库根加入 sys.path，使 models/src 可直接导入。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
