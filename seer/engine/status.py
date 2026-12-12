# -*- coding: utf-8 -*-
"""异常状态。

规则来自 `data/status_rules.json`（按玩家提供的游戏内状态表整理）：

- 控制类（麻痹/害怕/疲惫/睡眠/石化）：一定回合内无法行动；
- 中毒：每回合扣最大体力 1/8，重复进入时当回合扣除翻倍；
- 烧伤：每回合扣 1/8，且攻击技能初始威力 ×0.5；
- 寄生：每回合扣 1/8，并给对手回复等量；
- 冻伤：每回合扣 1/8；
- 睡眠：被攻击技能命中（未 MISS）时解除。

“每回合扣血”的时机按表描述是**对手行动开始时**，战斗里由 `Battle` 在每次行动前结算。
这个模块只负责规则数值与判定，不负责施加状态。
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional

RULES_PATH = Path(__file__).resolve().parents[2] / "data" / "status_rules.json"

STATUS_NAMES = (
    "none",
    "paralysis",
    "poison",
    "burn",
    "leech",
    "frostbite",
    "afraid",
    "fatigue",
    "sleep",
    "petrify",
)

#: 中文名 → 内部 key（日志/数据里两种写法都接受）
ALIASES = {
    "麻痹": "paralysis",
    "中毒": "poison",
    "烧伤": "burn",
    "寄生": "leech",
    "冻伤": "frostbite",
    "害怕": "afraid",
    "疲惫": "fatigue",
    "睡眠": "sleep",
    "石化": "petrify",
}


@lru_cache(maxsize=1)
def load_rules(path: str | Path = RULES_PATH) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if "status" not in data:
        raise ValueError("status_rules.json 缺少 status")
    return data


def normalize_status(status: str) -> str:
    if status in ALIASES:
        return ALIASES[status]
    if status not in STATUS_NAMES and status != "none":
        raise KeyError(f"未知异常状态：{status}")
    return status


def _spec(status: str, rules: Optional[Mapping] = None) -> dict:
    data = rules or load_rules()
    return data["status"].get(normalize_status(status)) or {}


def is_control(status: str, rules: Optional[Mapping] = None) -> bool:
    return _spec(status, rules).get("kind") == "control"


def skip_statuses(rules: Optional[Mapping] = None) -> tuple:
    data = rules or load_rules()
    return tuple(
        key for key, spec in data["status"].items() if spec.get("kind") == "control"
    )


def tick_damage(status: str, max_hp: int, rules: Optional[Mapping] = None) -> int:
    """回合开始的持续伤害；没有持续伤害返回 0。"""
    fraction = float(_spec(status, rules).get("tick_fraction", 0))
    if fraction <= 0:
        return 0
    return max(1, math.floor(max_hp * fraction))


def attack_power_multiplier(status: str, rules: Optional[Mapping] = None) -> float:
    """烧伤对攻击技能初始威力的修正。"""
    return float(_spec(status, rules).get("attack_power_multiplier", 1.0))


def heals_opponent(status: str, rules: Optional[Mapping] = None) -> bool:
    return bool(_spec(status, rules).get("heal_opponent", False))


def wakes_on_hit(status: str, rules: Optional[Mapping] = None) -> bool:
    return bool(_spec(status, rules).get("wake_on_hit", False))


def reapply_doubles(status: str, rules: Optional[Mapping] = None) -> bool:
    return bool(_spec(status, rules).get("reapply_doubles", False))


def has_turn_range(status: str, rules: Optional[Mapping] = None) -> bool:
    """该异常是否在规则表里配置了持续回合范围（如控制 1–2 回合、烧伤/中毒/冻伤 1–3 回合）。"""
    spec = _spec(status, rules)
    return "min_turns" in spec or "max_turns" in spec


def min_turns(status: str, rules: Optional[Mapping] = None) -> int:
    return int(_spec(status, rules).get("min_turns", 1))


def max_turns(status: str, rules: Optional[Mapping] = None) -> int:
    return max(1, int(_spec(status, rules).get("max_turns", 1)))


def default_turns(status: str, rules: Optional[Mapping] = None) -> int:
    """施加有回合上限的状态时的默认持续回合数（取上限）；无上限（如寄生）返回 0。"""
    return max_turns(status, rules) if has_turn_range(status, rules) else 0


def speed_multiplier(status: str, rules: Optional[Mapping] = None) -> float:
    """保留接口：目前没有状态改速度。"""
    return float(_spec(status, rules).get("speed_multiplier", 1.0))


__all__ = [
    "ALIASES",
    "STATUS_NAMES",
    "load_rules",
    "normalize_status",
    "is_control",
    "skip_statuses",
    "tick_damage",
    "attack_power_multiplier",
    "heals_opponent",
    "wakes_on_hit",
    "reapply_doubles",
    "has_turn_range",
    "min_turns",
    "max_turns",
    "default_turns",
    "speed_multiplier",
]
