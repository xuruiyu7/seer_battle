#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审计：扫描所有精灵技能，找出“描述里有机制但解析结果为空/缺项”的技能。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from seer.engine.effects import parse_effect  # noqa: E402
from seer.engine.pet import load_pet  # noqa: E402

KEYWORDS = {
    "回复": ("heal_fraction", "heal_flat", "heal_per_turn", "drain_fraction", "regen"),
    "恢复": ("heal_fraction", "heal_flat", "heal_per_turn", "drain_fraction", "regen"),
    "吸取": ("drain_fraction",),
    "抵挡": ("protect",),
    "免疫": ("immune",),
    "命中后": ("status",),
    "令对方": ("status",),
    "改变": ("stat",),
    "消除": ("clear_opponent_stages", "steal_stages", "clear_fields"),
    "先制": (),
    "威力": ("power_if_first", "power_if_last", "power_if_target_low", "ramp_power", "random_power", "field_type_boost", "power_if_target_status"),
}


def audit_move(move: dict) -> list:
    text = str(move.get("effect") or "")
    spec = parse_effect(text)
    missing = []
    for word, keys in KEYWORDS.items():
        if not keys:
            continue
        if word in text and not any(spec.get(key) for key in keys):
            missing.append(word)
    if int(move.get("power") or 0) == 0 and not spec:
        missing.append("属性技无效果")
    return missing


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    pets = sorted((ROOT / "data" / "pets").glob("*.yaml"))
    rows = []
    for path in pets:
        try:
            pet = load_pet(path)
        except Exception:
            continue
        for move in pet.moves:
            missing = audit_move(move)
            if missing:
                rows.append((pet.name, move["name"], ",".join(missing), str(move.get("effect") or "")))
    print(f"共 {len(rows)} 条疑似缺效果")
    for name, move, missing, text in rows:
        print(f"{name} | {move} | {missing} | {text[:60]}")
    out = ROOT / "docs" / "effect_audit.md"
    lines = ["# 技能效果解析审计（自动生成）", "", f"共 {len(rows)} 条疑似缺效果。", ""]
    lines += ["| 精灵 | 技能 | 缺 | 描述 |", "|---|---|---|---|"]
    for name, move, missing, text in rows:
        lines.append(f"| {name} | {move} | {missing} | {text[:50]} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
