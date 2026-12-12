# -*- coding: utf-8 -*-
"""首发选择：在对手队伍未知时，选“对物种池平均胜率最高”的精灵。

思路：把候选首发与全部可能对手做 1v1 快速模拟，取平均胜率；
这是“泛用首发”启发式，不涉及对手具体阵容。
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from seer.sim.duel import duel_win_rate


def choose_lead(
    members: Sequence,
    opponents: Sequence,
    *,
    games: int = 5,
    seed: int = 0,
) -> Tuple[int, List[float]]:
    """返回 (最优首发下标, 每个成员的平均胜率)。"""
    scores: List[float] = []
    for member in members:
        rates = [
            duel_win_rate(member, opponent, games=games, seed=seed + index)
            for index, opponent in enumerate(opponents)
        ]
        scores.append(sum(rates) / len(rates) if rates else 0.0)
    best = max(range(len(scores)), key=lambda index: scores[index])
    return best, scores


def choose_lead_vs(
    members: Sequence,
    enemy_members: Sequence,
    *,
    games: int = 5,
    seed: int = 0,
) -> Tuple[int, List[float]]:
    """已知对手阵容时的首发：对敌方 6 只的平均胜率。"""
    return choose_lead(members, enemy_members, games=games, seed=seed)


__all__ = ["choose_lead", "choose_lead_vs"]
