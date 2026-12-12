# -*- coding: utf-8 -*-
"""小矩阵零和博弈的精确解。

约定：矩阵 A[i][j] 是"行玩家（P1）选 i、列玩家（P2）选 j"时 P1 的收益，
P1 最大化、P2 最小化。返回博弈值 v 与双方的最优混合策略。

实现：
- 2×2 用闭式解（快，DP 每个状态都要用）；
- 一般小矩阵用支撑枚举（support enumeration）+ 分数高斯消元，结果精确。
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class GameSolution:
    value: Fraction
    row: Tuple[Fraction, ...]
    col: Tuple[Fraction, ...]


def _as_fraction(value) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(value).limit_denominator(10**6)


def solve_2x2(a, b, c, d) -> GameSolution:
    """2×2 零和博弈闭式解。

    A = [[a, b],
         [c, d]]
    """
    a, b, c, d = (_as_fraction(x) for x in (a, b, c, d))
    lower = max(min(a, b), min(c, d))  # 行玩家的 maximin（纯策略）
    upper = min(max(a, c), max(b, d))  # 列玩家的 minimax（纯策略）
    if lower == upper:
        value = lower
        if min(a, b) >= value:
            row = (Fraction(1), Fraction(0))
        else:
            row = (Fraction(0), Fraction(1))
        if max(a, c) <= value:
            col = (Fraction(1), Fraction(0))
        else:
            col = (Fraction(0), Fraction(1))
        return GameSolution(value=value, row=row, col=col)

    det = a + d - b - c
    if det == 0:  # 退化：极值点即纯策略
        raise ValueError("2x2 矩阵退化，无法求混合解")
    value = (a * d - b * c) / det
    p = (d - c) / det  # 行玩家选第 1 行的概率
    q = (d - b) / det  # 列玩家选第 1 列的概率
    return GameSolution(
        value=value,
        row=(p, 1 - p),
        col=(q, 1 - q),
    )


def _solve_linear(matrix: List[List[Fraction]], rhs: List[Fraction]) -> List[Fraction]:
    """分数高斯消元，解 n×n 线性方程组。"""
    n = len(matrix)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise ValueError("线性方程组奇异")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        aug[col] = [x / pivot_value for x in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor:
                aug[r] = [x - factor * y for x, y in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def solve(matrix: Sequence[Sequence]) -> GameSolution:
    """任意小矩阵（建议 ≤6×6）的精确解：先查鞍点，再支撑枚举。"""
    rows = [[_as_fraction(x) for x in row] for row in matrix]
    n, m = len(rows), len(rows[0])
    if any(len(row) != m for row in rows):
        raise ValueError("矩阵每行长度必须一致")
    if n == 2 and m == 2:
        return solve_2x2(rows[0][0], rows[0][1], rows[1][0], rows[1][1])

    lower = max(min(row) for row in rows)
    upper = min(max(rows[i][j] for i in range(n)) for j in range(m))
    if lower == upper:
        i = next(i for i in range(n) if min(rows[i]) == lower)
        j = next(j for j in range(m) if max(rows[i2][j] for i2 in range(n)) == upper)
        row = tuple(Fraction(1) if k == i else Fraction(0) for k in range(n))
        col = tuple(Fraction(1) if k == j else Fraction(0) for k in range(m))
        return GameSolution(value=lower, row=row, col=col)

    max_support = min(n, m)
    for size in range(2, max_support + 1):
        for row_support in combinations(range(n), size):
            for col_support in combinations(range(m), size):
                try:
                    solution = _support_solution(rows, row_support, col_support)
                except ValueError:
                    continue
                if solution is not None:
                    return solution
    raise ValueError("未找到最优支撑（矩阵可能是退化的）")


def _support_solution(rows, row_support, col_support):
    """尝试给定支撑，返回 GameSolution；不满足最优性时返回 None。"""
    k = len(row_support)
    n, m = len(rows), len(rows[0])
    # 未知量：x_1..x_k, v；方程：对每个 j∈J，sum_i x_i A_ij = v；sum x = 1
    matrix: List[List[Fraction]] = []
    rhs: List[Fraction] = []
    for j in col_support:
        matrix.append([rows[i][j] for i in row_support] + [Fraction(-1)])
        rhs.append(Fraction(0))
    matrix.append([Fraction(1)] * k + [Fraction(0)])
    rhs.append(Fraction(1))
    try:
        solved = _solve_linear(matrix, rhs)
    except ValueError:
        return None
    x, value = solved[:k], solved[k]
    if any(xi <= 0 for xi in x):
        return None
    # 行策略必须让所有列都不优于 v
    for j in range(m):
        payoff = sum(x[idx] * rows[i][j] for idx, i in enumerate(row_support))
        if payoff < value:
            return None

    # 对偶：求列策略 y
    matrix = []
    rhs = []
    for i in row_support:
        matrix.append([rows[i][j] for j in col_support] + [Fraction(-1)])
        rhs.append(Fraction(0))
    matrix.append([Fraction(1)] * k + [Fraction(0)])
    rhs.append(Fraction(1))
    try:
        solved_y = _solve_linear(matrix, rhs)
    except ValueError:
        return None
    y, value_y = solved_y[:k], solved_y[k]
    if value_y != value or any(yj < 0 for yj in y):
        return None
    # 列策略必须让所有行都不差于 v
    for i in range(n):
        payoff = sum(y[idx] * rows[i][j] for idx, j in enumerate(col_support))
        if payoff > value:
            return None

    row_strategy = [Fraction(0)] * n
    for idx, i in enumerate(row_support):
        row_strategy[i] = x[idx]
    col_strategy = [Fraction(0)] * m
    for idx, j in enumerate(col_support):
        col_strategy[j] = y[idx]
    return GameSolution(value=value, row=tuple(row_strategy), col=tuple(col_strategy))


__all__ = ["GameSolution", "solve", "solve_2x2"]
