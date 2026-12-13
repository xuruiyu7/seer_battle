# -*- coding: utf-8 -*-
"""伤害分布：引擎唯一入口，默认带上客户端实测的全局 ×2。"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import Dict, Mapping, Optional

from seer.engine import paths  # noqa: F401
from seer.engine.types import split_type_name
import damage_model
from damage_model import CRIT_RATE_DEFAULT, prob_at_least, summarize

#: 官方公式没有全局倍率；保留参数只为做实验对照（默认 1）。
GLOBAL_MULTIPLIER = 1


@lru_cache(maxsize=2048)
def _stab_cached(move_type: str, attacker_types: tuple) -> float:
    if move_type in (None, "", "?") or not attacker_types:
        return 1.0
    if move_type in attacker_types:
        return 1.5
    parts = split_type_name(move_type)
    return 1.5 if parts and all(p in attacker_types for p in parts) else 1.0


def stab_multiplier(move_type: str, attacker_types) -> float:
    """本系补正：单属性命中任一自身属性 → 1.5；双属性合写技能（如「水龙」）分属性全属自身属性 → 1.5；否则 1.0。"""
    return _stab_cached(move_type, tuple(attacker_types or ()))


def move_damage(
    *,
    power: int,
    atk: int,
    df: int,
    type_mult: Fraction | float = 1,
    stab: Fraction | float = 1,
    crit_rate: Fraction | float = CRIT_RATE_DEFAULT,
    global_multiplier: Fraction | float = GLOBAL_MULTIPLIER,
    level: int = 100,
    floor_mode: str = "single",
    rounding: str = "floor",
) -> Dict[int, Fraction]:
    """单次技能的伤害分布（威力 0 / 免疫时返回 {0: 1}）。

    分布是纯函数结果（精确 Fraction，算一次约 2ms），按参数缓存；
    返回副本，调用方可以放心修改。
    """
    return dict(
        _cached_distribution(
            level, power, atk, df, type_mult, stab, crit_rate, global_multiplier, floor_mode, rounding
        )
    )


def expected_move_damage(
    *,
    power: int,
    atk: int,
    df: int,
    type_mult: Fraction | float = 1,
    stab: Fraction | float = 1,
    crit_rate: Fraction | float = CRIT_RATE_DEFAULT,
    global_multiplier: Fraction | float = GLOBAL_MULTIPLIER,
    level: int = 100,
) -> float:
    """单次技能的期望伤害（float，缓存；策略打分用，比逐项求和快约 30 倍）。"""
    return _cached_expected(level, power, atk, df, type_mult, stab, crit_rate, global_multiplier)


@lru_cache(maxsize=200_000)
def _cached_expected(level, power, atk, df, type_mult, stab, crit_rate, global_multiplier) -> float:
    dist = _cached_distribution(level, power, atk, df, type_mult, stab, crit_rate, global_multiplier, "single", "floor")
    return sum(damage * float(prob) for damage, prob in dist)


@lru_cache(maxsize=200_000)
def _cached_distribution(level, power, atk, df, type_mult, stab, crit_rate, global_multiplier, floor_mode, rounding):
    return tuple(
        damage_model.damage_distribution(
            level=level,
            power=power,
            atk=atk,
            df=df,
            type_mult=type_mult,
            stab=stab,
            crit_rate=crit_rate,
            global_multiplier=global_multiplier,
            floor_mode=floor_mode,
            rounding=rounding,
        ).items()
    )


def ko_probability(
    *,
    power: int,
    atk: int,
    df: int,
    hp: int,
    type_mult: Fraction | float = 1,
    stab: Fraction | float = 1,
    crit_rate: Fraction | float = CRIT_RATE_DEFAULT,
    global_multiplier: Fraction | float = GLOBAL_MULTIPLIER,
    level: int = 100,
) -> Fraction:
    """一击斩杀概率 P(伤害 >= hp)。"""
    dist = move_damage(
        power=power,
        atk=atk,
        df=df,
        type_mult=type_mult,
        stab=stab,
        crit_rate=crit_rate,
        global_multiplier=global_multiplier,
        level=level,
    )
    return prob_at_least(dist, hp)


def expected_damage(
    *,
    power: int,
    atk: int,
    df: int,
    type_mult: Fraction | float = 1,
    stab: Fraction | float = 1,
    crit_rate: Fraction | float = CRIT_RATE_DEFAULT,
    global_multiplier: Fraction | float = GLOBAL_MULTIPLIER,
    level: int = 100,
) -> Fraction:
    dist = move_damage(
        power=power,
        atk=atk,
        df=df,
        type_mult=type_mult,
        stab=stab,
        crit_rate=crit_rate,
        global_multiplier=global_multiplier,
        level=level,
    )
    return damage_model.expected_damage(dist)


def distribution_summary(
    *,
    power: int,
    atk: int,
    df: int,
    target_hp: int,
    type_mult: Fraction | float = 1,
    stab: Fraction | float = 1,
    crit_rate: Fraction | float = CRIT_RATE_DEFAULT,
    global_multiplier: Fraction | float = GLOBAL_MULTIPLIER,
    level: int = 100,
) -> damage_model.DamageSummary:
    dist = move_damage(
        power=power,
        atk=atk,
        df=df,
        type_mult=type_mult,
        stab=stab,
        crit_rate=crit_rate,
        global_multiplier=global_multiplier,
        level=level,
    )
    return summarize(dist, target_hp)


__all__ = [
    "GLOBAL_MULTIPLIER",
    "move_damage",
    "ko_probability",
    "expected_damage",
    "distribution_summary",
    "stab_multiplier",
]
