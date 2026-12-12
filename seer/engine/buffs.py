# -*- coding: utf-8 -*-
"""私有服自定义 buff：加载、查询、对能力值的静态修正。

P0 只做两类安全 hook：

- `stat_mods`：直接把加成写进六项（例如 体力 +30）；
- `move_overrides`：按技能名查覆盖参数（先制、暴击率等），由调用方决定怎么用。

`needs_design=true` 的条目（秒杀、场地、反弹、PP 被动等）只保留原始数据，
引擎不会擅自解释成规则。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class BuffRule:
    id: int
    name: str
    text: str
    tags: tuple = ()
    stat_mods: Dict[str, int] = field(default_factory=dict)
    move_overrides: tuple = ()
    passives: tuple = ()
    needs_design: bool = False

    def override_for(self, move_name: str) -> Optional[dict]:
        for override in self.move_overrides:
            if override.get("move") == move_name:
                return dict(override)
        return None


def load_buffs(path: Path | str) -> Dict[int, BuffRule]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rules = data.get("rules")
    if not isinstance(rules, list):
        raise ValueError("custom_buffs.json: rules 必须是列表")
    result: Dict[int, BuffRule] = {}
    for rule in rules:
        rid = int(rule["id"])
        if rid in result:
            raise ValueError(f"custom_buffs.json: id {rid} 重复")
        result[rid] = BuffRule(
            id=rid,
            name=str(rule.get("name", "")),
            text=str(rule.get("text", "")),
            tags=tuple(rule.get("tags", ())),
            stat_mods=dict(rule.get("stat_mods") or {}),
            move_overrides=tuple(rule.get("move_overrides") or ()),
            passives=tuple(rule.get("passive") or ()),
            needs_design=bool(rule.get("needs_design", False)),
        )
    return result


def apply_stat_mods(stats: Dict[str, int], buff: Optional[BuffRule]) -> Dict[str, int]:
    """把 buff 的六项加成加到 stats 上，返回新字典（不修改入参）。"""
    result = dict(stats)
    if buff is None:
        return result
    for key, value in buff.stat_mods.items():
        if key not in result:
            raise KeyError(f"buff {buff.id} 的 stat_mods 含未知项 {key}")
        result[key] += int(value)
    return result


def designed_rules(rules: Iterable[BuffRule]) -> List[BuffRule]:
    """需要人工设计规则才能实现的 buff。"""
    return [rule for rule in rules if rule.needs_design]


BUFFS_PATH = Path(__file__).resolve().parents[2] / "data" / "custom_buffs.json"
_BUFF_CACHE: Optional[Dict[int, BuffRule]] = None


def buff_for(pet_id) -> Optional[BuffRule]:
    """按精灵序号取专属 buff；没有则返回 None。"""
    global _BUFF_CACHE
    if _BUFF_CACHE is None:
        _BUFF_CACHE = load_buffs(BUFFS_PATH)
    try:
        key = int(str(pet_id).strip())
    except (TypeError, ValueError):
        return None
    return _BUFF_CACHE.get(key)


__all__ = ["BuffRule", "load_buffs", "apply_stat_mods", "designed_rules", "buff_for"]
