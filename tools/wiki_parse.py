#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""解析赛尔号 BWIKI 的 wikitext（走 MediaWiki API，避免前端截断）。

页面本身是 JS 渲染，直接 web_fetch 会被导航截断；正确入口：

    精灵: https://wiki.biligame.com/seer/api.php?action=parse&page=精灵:359&prop=wikitext&format=json
    技能: https://wiki.biligame.com/seer/api.php?action=parse&page=技能:10882&prop=wikitext&format=json

本模块只做“文本 → 结构化字段”，不负责联网（CI 里可用 requests/urllib 取回文本再传进来）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def extract_wikitext(payload: str) -> str:
    """从 API 的 JSON 响应里取出 parse.wikitext；也接受纯 wikitext。"""
    text = payload.strip()
    if text.startswith('{"'):
        data = json.loads(text)
        return data["parse"]["wikitext"]
    return text


def parse_kv(wikitext: str) -> Dict[str, str]:
    """解析 `{{模板 |键=值 ...}}` 形式的键值对。"""
    fields: Dict[str, str] = {}
    for line in wikitext.splitlines():
        line = line.strip()
        if not line.startswith("|") or "=" not in line:
            continue
        key, value = line[1:].split("=", 1)
        fields[key.strip()] = value.strip()
    return fields


TYPE_MAP = {
    "物理攻击": "physical",
    "特殊攻击": "special",
    "属性攻击": "status",
}


def parse_skill(payload: str) -> dict:
    fields = parse_kv(extract_wikitext(payload))
    raw_type = fields.get("技能类型", "").strip()
    if raw_type not in TYPE_MAP:
        raise ValueError(f"未知技能类型：{raw_type!r}")
    accuracy_text = fields.get("命中率", "100%").strip()
    always_hit = "必中" in accuracy_text
    if always_hit:
        accuracy = 100
    else:
        accuracy = int(accuracy_text.rstrip("%")) if accuracy_text else 100
    return {
        "id": int(fields.get("技能序号", 0)),
        "name": fields.get("技能名称", ""),
        "category": TYPE_MAP[raw_type],
        "type": fields.get("技能属性", "?"),
        "power": int(fields.get("威力", "0") or 0),
        "pp": int(fields.get("次数", "0") or 0),
        "priority": int(fields.get("先制", "0") or 0),
        "accuracy": accuracy,
        "always_hit": always_hit,
        "crit_rate": fields.get("暴击概率", "1/16"),
        "effect": fields.get("技能效果", ""),
    }


def parse_pet(payload: str) -> dict:
    fields = parse_kv(extract_wikitext(payload))
    skills: List[Tuple[int, int]] = []
    for chunk in fields.get("技能", "").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split("-")
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        level = int(parts[1]) if parts[1].isdigit() else 0  # 21890-0-追加
        skills.append((int(parts[0]), level))
    types = [part.strip() for part in fields.get("属性", "").split("/") if part.strip()]
    return {
        "id": int(fields.get("ID", 0)),
        "name": fields.get("名称", ""),
        "types": types,
        "gender": fields.get("性别", ""),
        "base_stats": {
            "hp": int(fields.get("体力", 0)),
            "atk": int(fields.get("攻击", 0)),
            "def": int(fields.get("防御", 0)),
            "spa": int(fields.get("特攻", 0)),
            "spd": int(fields.get("特防", 0)),
            "spe": int(fields.get("速度", 0)),
        },
        "total": int(fields.get("总和", 0)),
        "skills": skills,
    }


def parse_file(path: Path) -> dict:
    return parse_pet(path.read_text(encoding="utf-8"))


__all__ = [
    "extract_wikitext",
    "parse_kv",
    "parse_skill",
    "parse_pet",
    "parse_file",
]
