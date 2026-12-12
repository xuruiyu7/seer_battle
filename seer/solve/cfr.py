# -*- coding: utf-8 -*-
"""CFR（反事实遗憾最小化）的最小实现：正则形博弈。

用途：验证“AI 自己探索出混合策略”的求解器。
- 输入：收益矩阵（行=我方，列=对手，行玩家最大化）
- 输出：平均策略（双方）与对局值
- 局限：目前只覆盖“同时出招”的正则形；顺序博弈/状态抽象是下一步。

算法：标准遗憾匹配 + CFR+（regret 截断到 0），平均策略按迭代轮次加权。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence

Matrix = Sequence[Sequence[float]]


@dataclass
class CFRResult:
    value: float
    row: List[float]
    col: List[float]
    iterations: int
    history: List[float]


def _regret_matching(regret: List[float], rng: random.Random) -> List[float]:
    positive = [max(0.0, r) for r in regret]
    total = sum(positive)
    if total <= 0:
        return [1.0 / len(regret)] * len(regret)
    return [p / total for p in positive]


def _sample(strategy: List[float], rng: random.Random) -> int:
    roll = rng.random()
    cumulative = 0.0
    for index, prob in enumerate(strategy):
        cumulative += prob
        if roll <= cumulative:
            return index
    return len(strategy) - 1


def solve_cfr(matrix: Matrix, *, iterations: int = 5000, seed: int = 0) -> CFRResult:
    """用 CFR+ 求正则形零和博弈的近似纳什均衡。"""
    rows, cols = len(matrix), len(matrix[0])
    if any(len(row) != cols for row in matrix):
        raise ValueError("矩阵每行长度必须一致")
    rng = random.Random(seed)
    row_regret = [0.0] * rows
    col_regret = [0.0] * cols
    row_sum = [0.0] * rows
    col_sum = [0.0] * cols
    history: List[float] = []

    for t in range(1, iterations + 1):
        x = _regret_matching(row_regret, rng)
        y = _regret_matching(col_regret, rng)
        # 对局值（双方按当前策略混合）
        value = sum(x[i] * y[j] * matrix[i][j] for i in range(rows) for j in range(cols))
        # 反事实遗憾：行为 i 的收益 vs 对手当前策略
        for i in range(rows):
            action_value = sum(y[j] * matrix[i][j] for j in range(cols))
            row_regret[i] = max(0.0, row_regret[i] + action_value - value)
        for j in range(cols):
            action_value = sum(x[i] * matrix[i][j] for i in range(rows))
            col_regret[j] = max(0.0, col_regret[j] + value - action_value)
        # 平均策略（线性权重 1..T）
        for i in range(rows):
            row_sum[i] += t * x[i]
        for j in range(cols):
            col_sum[j] += t * y[j]
        history.append(value)

    def normalize(values: List[float]) -> List[float]:
        total = sum(values)
        if total <= 0:
            return [1.0 / len(values)] * len(values)
        return [v / total for v in values]

    average_row = normalize(row_sum)
    average_col = normalize(col_sum)
    average_value = sum(
        average_row[i] * average_col[j] * matrix[i][j] for i in range(rows) for j in range(cols)
    )
    return CFRResult(
        value=average_value,
        row=average_row,
        col=average_col,
        iterations=iterations,
        history=history,
    )


def best_response(matrix: Matrix, opponent_mix: Sequence[float]) -> tuple:
    """给定对手混合策略，返回 (最优行下标, 各行动收益)。

    用途：验证“搜索假设对手贪心”本质是对纯策略的最佳响应，容易被针对。
    """
    rows = len(matrix)
    cols = len(matrix[0])
    if len(opponent_mix) != cols:
        raise ValueError("对手混合策略长度必须等于列数")
    values = [
        sum(opponent_mix[j] * matrix[i][j] for j in range(cols)) for i in range(rows)
    ]
    return max(range(rows), key=lambda i: values[i]), values


__all__ = ["CFRResult", "solve_cfr", "best_response"]
