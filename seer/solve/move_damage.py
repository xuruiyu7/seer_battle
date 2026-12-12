# -*- coding: utf-8 -*-
"""从技能描述生成伤害分布（支持多段攻击），供 DP 使用。"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Dict

from seer.engine.pet import PetProfile
from seer.engine.types import effectiveness
from damage_model import damage_distribution
from seer.solve.move_effects import power_multiplier_chance


def _mult(stage: int) -> float:
    return 1 + stage / 2 if stage >= 0 else 1 / (1 - stage / 2)


def hits_range(move: dict) -> tuple:
    text = str(move.get("effect") or "")
    match = re.search(r"(\d+)\s*[~～-]\s*(\d+)\s*次攻击", text)
    if match:
        return int(match.group(1)), int(match.group(2))
    match = re.search(r"做\s*(\d+)\s*次攻击", text)
    if match:
        n = int(match.group(1))
        return n, n
    return 1, 1


def move_damage_distribution(
    attacker: PetProfile,
    defender: PetProfile,
    move: dict,
    atk_stage: int = 0,
    df_stage: int = 0,
) -> Dict[int, float]:
    """返回 {总伤害: 概率}；多段用卷积，段数按均匀分布。"""
    power = int(move.get("power") or 0)
    if power <= 0:
        return {0: 1.0}
    category = move.get("category")
    if category == "special":
        atk, df = attacker.computed_stats()["spa"], defender.computed_stats()["spd"]
    else:
        atk, df = attacker.computed_stats()["atk"], defender.computed_stats()["def"]
    per_hit = damage_distribution(
        level=attacker.level,
        power=power,
        atk=int(atk * _mult(atk_stage)),
        df=int(df * _mult(df_stage)),
        type_mult=effectiveness(move.get("type"), defender.types),
        stab=1.5 if move.get("type") in attacker.types else 1.0,
    )
    low, high = hits_range(move)
    if low == high == 1:
        base = {int(d): float(p) for d, p in per_hit.items()}
        return _apply_power_multiplier(move, base)
    counts = list(range(low, high + 1))
    weight = 1.0 / len(counts)
    total: Dict[int, float] = {}
    for n in counts:
        acc: Dict[int, float] = {0: 1.0}
        for _ in range(n):
            nxt: Dict[int, float] = {}
            for a, pa in acc.items():
                for b, pb in per_hit.items():
                    key = a + int(b)
                    nxt[key] = nxt.get(key, 0.0) + pa * float(pb)
            acc = nxt
        for value, prob in acc.items():
            total[value] = total.get(value, 0.0) + weight * prob
    return _apply_power_multiplier(move, total)


def _apply_power_multiplier(move: dict, dist: Dict[int, float]) -> Dict[int, float]:
    spec = power_multiplier_chance(move)
    if not spec:
        return {k: v for k, v in dist.items() if v > 1e-12}
    prob, mult = spec
    out: Dict[int, float] = {}
    for damage, p in dist.items():
        out[damage] = out.get(damage, 0.0) + (1 - prob) * p
        out[damage * mult] = out.get(damage * mult, 0.0) + prob * p
    return {k: v for k, v in out.items() if v > 1e-12}
