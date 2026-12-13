# -*- coding: utf-8 -*-
"""特征 v3 = v2（56 维）+ 技能槽/替补槽描述（47 维），给“价值头 + 策略头”共用。

策略头要预测“四个技能 + 五个替补里该用哪个”，所以网络必须知道**每个槽位是什么**：
v2 只给了“最好一击/横扫威胁”这类聚合量，没有“第 2 个技能是 150 威力本系、还剩 3 次”这种信息。

- 技能槽 4 × 10 = 40 维：PP 比例、威力/150、物理、特殊、命中率、先制/3、
  对在场对手的属性倍率/4、本系、是强化技、是回复技；
- 替补槽 5 × 3 = 15 维：血量比例、对对方在场精灵的 1v1 胜率（-1~1）、是否还活着。

合计 56 + 40 + 15 = 111 维。
"""

from __future__ import annotations

from typing import List

import numpy as np

from seer.arena.evaluation import counter_multiplier, race  # noqa: F401  (保持与 v2 相同的依赖)
from seer.engine.damage import stab_multiplier
from seer.engine.effects import parse_effect
from seer.engine.types import effectiveness
from seer.learn.features2 import features_list as features_v2_list

MOVE_SLOTS = 4
BENCH_SLOTS = 5
MOVE_FEATURES = 10
BENCH_FEATURES = 3


def _other(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def _move_flags(move: dict) -> tuple:
    spec = move.get("_spec")
    if spec is None:
        spec = parse_effect(str(move.get("effect") or ""))
        move["_spec"] = spec
    is_setup = any(c.get("target") == "self" and int(c.get("delta", 0)) > 0 for c in spec.get("stat", []))
    is_heal = bool(spec.get("heal_fraction") or spec.get("heal_flat") or spec.get("regen"))
    return (1.0 if is_setup else 0.0, 1.0 if is_heal else 0.0)


def _move_block(pet, foe) -> List[float]:
    block: List[float] = []
    foe_types = tuple(foe.profile.types) if not foe.fainted else ()
    for i in range(MOVE_SLOTS):
        if i >= len(pet.moves):
            block += [0.0] * MOVE_FEATURES
            continue
        move = pet.moves[i]
        power = int(move.get("power") or 0)
        category = str(move.get("category") or "")
        pp = move.get("pp")
        pp_max = move.get("pp_max") or pp or 1
        pp_ratio = (float(pp) / float(pp_max)) if pp is not None else 1.0
        acc = float(move.get("accuracy") or 100) / 100.0
        prio = float(move.get("priority") or 0) / 3.0
        if foe_types and str(move.get("type") or "") not in ("", "?"):
            eff = float(effectiveness(str(move["type"]), foe_types)) / 4.0
            stab = 1.0 if stab_multiplier(str(move["type"]), pet.profile.types) > 1.0 else 0.0
        else:
            eff, stab = 1.0 / 4.0, 0.0
        is_setup, is_heal = _move_flags(move)
        block += [
            pp_ratio,
            min(1.0, power / 150.0),
            1.0 if category == "physical" else 0.0,
            1.0 if category == "special" else 0.0,
            acc,
            prio,
            eff,
            stab,
            is_setup,
            is_heal,
        ]
    return block


def _bench_block(battle, side: str, foe) -> List[float]:
    team = battle.teams[side]
    active = battle.active[side]
    block: List[float] = []
    slots = 0
    for index, pet in enumerate(team):
        if index == active:
            continue
        block += [
            pet.hp / pet.max_hp if not pet.fainted else 0.0,
            float(race(pet, foe)) if not pet.fainted and not foe.fainted else -1.0,
            0.0 if pet.fainted else 1.0,
        ]
        slots += 1
        if slots == BENCH_SLOTS:
            break
    block += [0.0] * (BENCH_SLOTS - slots) * BENCH_FEATURES
    return block


def features_list(battle, side: str) -> List[float]:
    other = _other(side)
    me, foe = battle._side(side), battle._side(other)
    return features_v2_list(battle, side) + _move_block(me, foe) + _bench_block(battle, side, foe)


def features(battle, side: str) -> np.ndarray:
    return np.asarray(features_list(battle, side), dtype=np.float32)


def features_v4p_list(battle, side: str) -> List[float]:
    """v4（122 维）+ 4 技能槽 + 5 替补槽（55 维）= 177 维，供双头价值+策略网络用。"""
    from seer.learn.features4 import features_list as features_v4_list

    other = _other(side)
    me, foe = battle._side(side), battle._side(other)
    return features_v4_list(battle, side) + _move_block(me, foe) + _bench_block(battle, side, foe)


def features_v4p(battle, side: str) -> np.ndarray:
    return np.asarray(features_v4p_list(battle, side), dtype=np.float32)


def feature_size() -> int:
    from seer.learn.features import feature_size as v1_size

    return v1_size() + 8 + MOVE_SLOTS * MOVE_FEATURES + BENCH_SLOTS * BENCH_FEATURES


__all__ = ["features", "features_list", "features_v4p", "features_v4p_list", "feature_size", "MOVE_SLOTS", "BENCH_SLOTS"]
