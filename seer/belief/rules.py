# -*- coding: utf-8 -*-
"""PVP 组队规则：精灵分数（6 只合计 ≤ 上限）与禁用精灵。

数据在 data/meta/pvp_rules.json（每周会调，换周只改这个文件）。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

RULES_FILE = Path(__file__).resolve().parents[2] / "data" / "meta" / "pvp_rules.json"


def _key(species) -> str:
    return str(species).lstrip("0") or "0"


@lru_cache(maxsize=1)
def load_rules() -> dict:
    data = json.loads(RULES_FILE.read_text(encoding="utf-8"))
    data["_points"] = {_key(k): int(v[0]) for k, v in data["points"].items()}
    data["_banned_ids"] = {_key(k) for k in data.get("banned", {}) if k != "?"}
    data["_banned_names"] = set(data.get("banned", {}).values())
    return data


def cap() -> int:
    return int(load_rules()["cap"])


def points(species) -> int:
    rules = load_rules()
    return rules["_points"].get(_key(species), int(rules.get("unlisted_points", 0)))


def is_banned(species, name: str = "") -> bool:
    rules = load_rules()
    return _key(species) in rules["_banned_ids"] or (bool(name) and name in rules["_banned_names"])


def team_points(species: Iterable) -> int:
    return sum(points(s) for s in species)


def check_team(members: Iterable[Tuple[str, str]]) -> List[str]:
    """members: (物种序号, 名字)。返回违规说明（空列表 = 合法）。"""
    members = list(members)
    problems: List[str] = []
    banned = [name for species, name in members if is_banned(species, name)]
    if banned:
        problems.append(f"禁用精灵：{'、'.join(banned)}")
    total = team_points(species for species, _ in members)
    if total > cap():
        problems.append(f"分数 {total} 超过上限 {cap()}")
    species = [_key(s) for s, _ in members]
    if len(set(species)) != len(species):
        problems.append("同一物种不能带两只")
    return problems


def table() -> Dict[str, int]:
    return dict(load_rules()["_points"])


__all__ = ["load_rules", "cap", "points", "is_banned", "team_points", "check_team", "table", "RULES_FILE"]
