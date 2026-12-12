# -*- coding: utf-8 -*-
"""抽象状态上的 1v1 均衡：血量离散 + 按能力项的强化档 + 单步矩阵 + 值迭代。

这是“先抽象、再 CFR”的最小实验：
- 状态 = 双方血量档 + 每侧跟踪的能力项档位；
- 每个状态解一个矩阵博弈（行=我方技能，列=对手技能）；
- 矩阵收益 = 立即胜负 + 下一状态的估值（值迭代）；
- 终局/回合上限直接给 1/0/0.5。

局限：暂不含异常、PP、换人；强化档是按能力项粗分（0/1/2 档）。
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from seer.engine.combatant import Combatant
from seer.sim.battle import Battle
from seer.solve.matrix_game import solve

StateKey = Tuple[int, ...]


@dataclass
class AbstractConfig:
    buckets: int = 4
    rollouts: int = 10
    iterations: int = 2
    turn_cap: int = 4
    # 每侧跟踪哪些能力项的档位（如 ("spa", "spd")）；空 = 不跟踪强化
    stage_stats: tuple = ()
    stage_levels: int = 2
    record_history: bool = False


def _bucket(hp: int, max_hp: int, buckets: int) -> int:
    if hp <= 0:
        return 0
    ratio = hp / max_hp
    return min(buckets - 1, max(0, int(ratio * buckets)))


def _stat_bucket(pet: Combatant, stat: str, levels: int) -> int:
    if levels <= 0:
        return 0
    return min(levels - 1, max(0, pet.stages.get(stat)))


def _key(battle: Battle, config: AbstractConfig) -> StateKey:
    key: List[int] = [
        _bucket(battle.p1.hp, battle.p1.max_hp, config.buckets),
        _bucket(battle.p2.hp, battle.p2.max_hp, config.buckets),
    ]
    for pet in (battle.p1, battle.p2):
        for stat in config.stage_stats:
            key.append(_stat_bucket(pet, stat, config.stage_levels))
    return tuple(key)


def _snapshot(pet_a, pet_b, key: StateKey, config: AbstractConfig) -> Battle:
    a = Combatant.from_pet(pet_a)
    b = Combatant.from_pet(pet_b)
    a.apply_damage(a.max_hp - int((key[0] + 0.5) / config.buckets * a.max_hp))
    b.apply_damage(b.max_hp - int((key[1] + 0.5) / config.buckets * b.max_hp))
    offset = 2
    for pet in (a, b):
        for stat in config.stage_stats:
            pet.stages.set(stat, key[offset])
            offset += 1
    return Battle([a], [b], seed=0)


def _reward(battle: Battle) -> float:
    if not battle.finished:
        return evaluate(battle)
    winner = battle.result["winner"]
    return 1.0 if winner == "p1" else 0.0


def evaluate(battle: Battle) -> float:
    """启发式估值：血量差为主（平局截断用，避免奖励拖回合）。"""
    if battle.finished:
        return _reward(battle)
    return 0.5 + 0.5 * (battle.p1.hp / battle.p1.max_hp - battle.p2.hp / battle.p2.max_hp)


def _states(config: AbstractConfig) -> List[StateKey]:
    hp_range = range(1, config.buckets)
    stage_range = range(config.stage_levels)
    per_side = len(config.stage_stats)
    states: List[StateKey] = []
    for hp1, hp2 in itertools.product(hp_range, hp_range):
        stage_combos = itertools.product(stage_range, repeat=2 * per_side)
        for combo in stage_combos:
            states.append((hp1, hp2) + combo)
    return states


def solve_abstract(
    pet_a,
    pet_b,
    moves_a: Sequence[str],
    moves_b: Sequence[str],
    config: AbstractConfig | None = None,
    seed: int = 0,
) -> Dict[str, object]:
    config = config or AbstractConfig()
    states = _states(config)
    value: Dict[StateKey, float] = {state: 0.5 for state in states}
    strategies: Dict[StateKey, dict] = {}
    history: List[Dict[StateKey, float]] = []
    rng = random.Random(seed)

    for _ in range(config.iterations):
        new_value: Dict[StateKey, float] = {}
        for state in states:
            base = _snapshot(pet_a, pet_b, state, config)
            matrix: List[List[float]] = []
            for move_a in moves_a:
                row: List[float] = []
                for move_b in moves_b:
                    total = 0.0
                    for _roll in range(config.rollouts):
                        battle = base.clone()
                        battle.rng = random.Random(rng.randrange(1 << 30))
                        battle.step({"kind": "move", "move": move_a}, {"kind": "move", "move": move_b})
                        if battle.finished:
                            total += _reward(battle)
                        elif battle.turn >= config.turn_cap:
                            total += evaluate(battle)
                        else:
                            total += value.get(_key(battle, config), 0.5)
                    row.append(total / config.rollouts)
                matrix.append(row)
            solution = solve(matrix)
            strategies[state] = {
                "value": float(solution.value),
                "row": [float(x) for x in solution.row],
                "col": [float(x) for x in solution.col],
            }
            new_value[state] = float(solution.value)
        value = new_value
        if config.record_history:
            history.append(dict(new_value))
    result: Dict[str, object] = {"config": config, "value": value, "strategies": strategies}
    if config.record_history:
        result["history"] = history
    return result
