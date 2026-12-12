"""把项目内可复用模块（reference/、tools/）加入 sys.path。

`reference/damage_model.py` 是公式的唯一来源；`tools/` 里的极简 YAML 读取与
性格表也直接复用，避免引擎另写一份解析器导致数据解释不一致。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # seer-ai-plan/
REFERENCE = ROOT / "reference"
TOOLS = ROOT / "tools"

for _path in (REFERENCE, TOOLS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
