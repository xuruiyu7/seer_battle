# -*- coding: utf-8 -*-
"""装备/刻印/称号：数据结构、加载与合并。

数据来源未确认前只提供结构；真实数值确认后往 `data/equipment/*.yaml` 填即可。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")
SLOTS = ("weapon", "armor", "emblem", "title")


@dataclass(frozen=True)
class Equipment:
    id: str
    name: str
    slot: str
    stats: Dict[str, int] = field(default_factory=dict)


def _parse(text: str) -> dict:
    data: Dict[str, object] = {}
    stats: Dict[str, int] = {}
    in_stats = False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.startswith("stats:"):
            in_stats = True
            continue
        if in_stats and line.startswith("  "):
            key, _, value = line.strip().partition(":")
            key = key.strip()
            if key not in STAT_KEYS:
                raise ValueError(f"未知能力项 {key}")
            stats[key] = int(value.strip())
            continue
        in_stats = False
        key, _, value = line.partition(":")
        data[key.strip()] = value.strip()
    data["stats"] = stats
    return data


def load_equipment(path: Path | str) -> Equipment:
    path = Path(path)
    data = _parse(path.read_text(encoding="utf-8"))
    for required in ("id", "name", "slot"):
        if not data.get(required):
            raise ValueError(f"{path.name}: 缺少 {required}")
    if data["slot"] not in SLOTS:
        raise ValueError(f"{path.name}: slot 必须是 {SLOTS}")
    return Equipment(
        id=str(data["id"]),
        name=str(data["name"]),
        slot=str(data["slot"]),
        stats=dict(data["stats"]),
    )


def load_equipments(directory: Path | str) -> List[Equipment]:
    directory = Path(directory)
    return [load_equipment(path) for path in sorted(directory.glob("*.yaml"))]


def apply_equipment(stats: Dict[str, int], items: Iterable[Equipment]) -> Dict[str, int]:
    """返回加上装备后的新字典，不修改入参。"""
    result = dict(stats)
    for item in items:
        for key, value in item.stats.items():
            if key not in STAT_KEYS:
                raise ValueError(f"未知能力项 {key}")
            result[key] = result.get(key, 0) + int(value)
    return result


__all__ = ["Equipment", "STAT_KEYS", "SLOTS", "load_equipment", "load_equipments", "apply_equipment"]
