# -*- coding: utf-8 -*-
"""给定状态的矩阵博弈：用模拟估计每个动作对的胜率，再解零和博弈。

这是“一步矩阵 + 固定后续策略”的近似：状态（HP、能力等级、异常）由调用方
在 `Battle` 上设好；首回合强制指定动作，之后用给定策略跑完，统计胜率。
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence

from seer.sim.battle import Battle

PolicyA = Callable[[Battle], str]
PolicyB = Callable[[Battle, random.Random], dict]
DEFAULT_TURN_LIMIT = 60


def payoff_matrix(
    battle: Battle,
    moves_a: Sequence[str],
    moves_b: Sequence[str],
    policy_a: PolicyA,
    policy_b: PolicyB,
    *,
    games: int = 120,
    seed: int = 0,
    turn_limit: int = DEFAULT_TURN_LIMIT,
) -> List[List[float]]:
    """返回 P(A 胜) 矩阵，行=A 的首回合动作，列=B 的首回合动作。"""
    matrix: List[List[float]] = []
    for move_a in moves_a:
        row: List[float] = []
        for move_b in moves_b:
            wins = 0
            for index in range(games):
                clone = battle.clone()
                clone.rng = random.Random(seed + index)
                rng = random.Random(seed + index + 99991)
                clone.step({"kind": "move", "move": move_a}, {"kind": "move", "move": move_b})
                while not clone.finished and clone.turn < turn_limit:
                    clone.step(
                        {"kind": "move", "move": policy_a(clone)}, policy_b(clone, rng)
                    )
                if clone.result and clone.result["winner"] == "p1":
                    wins += 1
            row.append(wins / games)
        matrix.append(row)
    return matrix


def solve_state(
    battle: Battle,
    moves_a: Sequence[str],
    moves_b: Sequence[str],
    policy_a: PolicyA,
    policy_b: PolicyB,
    *,
    games: int = 120,
    seed: int = 0,
) -> Dict[str, object]:
    """返回 {value, row(混合), col(混合), matrix}。"""
    from seer.solve.matrix_game import solve

    matrix = payoff_matrix(
        battle, moves_a, moves_b, policy_a, policy_b, games=games, seed=seed
    )
    solution = solve(matrix)
    return {
        "value": float(solution.value),
        "row": [float(x) for x in solution.row],
        "col": [float(x) for x in solution.col],
        "matrix": matrix,
    }


__all__ = ["payoff_matrix", "solve_state"]
