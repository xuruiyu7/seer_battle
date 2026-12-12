#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""极简 YAML 输出（与 `validate_data.load_pet_text` 的解析规则配套）。

只覆盖 `data/pets/*.yaml` 的写法：顶层键值、行内 map/list、`moves` 列表。
字符串按需加双引号；数字保持整数。
"""

from __future__ import annotations

import re
from typing import Dict, List, Mapping

TOP_KEYS = (
    "id",
    "name",
    "build",
    "gender",
    "types",
    "level",
    "iv",
    "nature",
    "ability",
    "trait",
    "flags",
    "evs",
    "actual_stats",
    "base_stats_derived",
    "stat_bonus",
    "stat_bonus_note",
    "base_stats_note",
    "moves",
    "obtained",
    "source",
    "status",
)

MOVE_KEYS = (
    "name",
    "type",
    "category",
    "power",
    "accuracy",
    "always_hit",
    "pp",
    "pp_max",
    "priority",
    "effect",
    "hits",
    "power_note",
    "type_note",
)

_NEEDS_QUOTE = re.compile(r'[",{}\[\]:#]|^\s|\s$')


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        text = str(value)
        return text
    text = str(value)
    if text == "" or _NEEDS_QUOTE.search(text):
        return _quote(text)
    return text


def flow_map(data: Mapping[str, object], keys) -> str:
    parts: List[str] = []
    for key in keys:
        if key in data and data[key] is not None and data[key] != "":
            parts.append(f"{key}: {scalar(data[key])}")
    return "{" + ", ".join(parts) + "}"


def dump_pet(pet: Mapping[str, object]) -> str:
    lines: List[str] = []
    for key in TOP_KEYS:
        if key not in pet or key == "moves":
            continue
        value = pet[key]
        if isinstance(value, Mapping):
            lines.append(f"{key}: {flow_map(value, value.keys())}")
        elif isinstance(value, list):
            inner = ", ".join(scalar(item) for item in value)
            lines.append(f"{key}: [{inner}]")
        else:
            lines.append(f"{key}: {scalar(value)}")
    lines.append("moves:")
    for move in pet.get("moves") or []:
        lines.append("  - " + flow_map(move, MOVE_KEYS))
    return "\n".join(lines) + "\n"


__all__ = ["dump_pet", "scalar", "flow_map", "TOP_KEYS", "MOVE_KEYS"]
