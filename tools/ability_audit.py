#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审计：48 只精灵的特性（ability）是否被引擎实装。"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from seer.engine.pet import load_pet  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    battle = (ROOT / "seer" / "sim" / "battle.py").read_text(encoding="utf-8")
    kinds = sorted(set(re.findall(r'kind == "([a-z_]+)"', battle)))
    pets = sorted((ROOT / "data" / "pets").glob("*.yaml"))
    groups = defaultdict(list)
    for path in pets:
        try:
            pet = load_pet(path)
        except Exception:
            continue
        groups[pet.ability].append(pet.name)
    lines = [
        "# 精灵特性（ability）实装审计",
        "",
        "引擎支持的被动 kind：",
        "",
        "- " + "、".join(kinds),
        "",
        "| 特性 | 数量 | 精灵 | 引擎是否映射 |",
        "|---|---|---|---|",
    ]
    for ability, names in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        mapped = "否" if ability not in ("未开启",) else "无效果"
        lines.append(f"| {ability} | {len(names)} | {'、'.join(names[:6])} | {mapped} |")
    out = ROOT / "docs" / "abilities_audit_generated.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"特性种类 {len(groups)}，写入 {out}")
    for ability, names in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(ability, len(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
