# -*- coding: utf-8 -*-
"""零和矩阵博弈的快速近似解（搜索里每个节点都要解，精确分数解太慢）。

Regret Matching+（交替更新 + 线性加权平均），numpy 实现。
9×9 矩阵 500 次迭代约 5ms，可利用度（exploitability）通常 < 1e-3 × 收益范围。
精确解见 `matrix_game.solve`，测试里两者对照。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class FastSolution:
    value: float
    row: np.ndarray
    col: np.ndarray
    exploitability: float


def _pure_saddle(a: np.ndarray):
    """有纯策略鞍点时直接返回（搜索里很常见：一方有绝对占优的招）。"""
    row_min = a.min(axis=1)
    col_max = a.max(axis=0)
    i = int(row_min.argmax())
    j = int(col_max.argmin())
    if np.isclose(row_min[i], col_max[j]):
        row = np.zeros(a.shape[0]); row[i] = 1.0
        col = np.zeros(a.shape[1]); col[j] = 1.0
        return FastSolution(float(a[i, j]), row, col, 0.0)
    return None


def solve_fast(matrix: Sequence[Sequence[float]], iterations: int = 500) -> FastSolution:
    """A[i][j] 为行玩家收益，行玩家最大化。返回近似均衡与可利用度。"""
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.size == 0:
        raise ValueError("需要非空二维矩阵")
    saddle = _pure_saddle(a)
    if saddle is not None:
        return saddle
    m, n = a.shape
    regret_row = np.zeros(m)
    regret_col = np.zeros(n)
    avg_row = np.zeros(m)
    avg_col = np.zeros(n)
    row = np.full(m, 1.0 / m)
    col = np.full(n, 1.0 / n)
    for t in range(1, iterations + 1):
        # 行玩家更新
        payoff_row = a @ col
        regret_row = np.maximum(regret_row + payoff_row - row @ payoff_row, 0.0)
        total = regret_row.sum()
        row = regret_row / total if total > 0 else np.full(m, 1.0 / m)
        avg_row += t * row
        # 列玩家更新（最小化）
        payoff_col = -(row @ a)
        regret_col = np.maximum(regret_col + payoff_col - col @ payoff_col, 0.0)
        total = regret_col.sum()
        col = regret_col / total if total > 0 else np.full(n, 1.0 / n)
        avg_col += t * col
    row = avg_row / avg_row.sum()
    col = avg_col / avg_col.sum()
    best_row = float((a @ col).max())
    best_col = float((row @ a).min())
    return FastSolution(float(row @ a @ col), row, col, best_row - best_col)


def solve_worlds(matrices: Sequence[np.ndarray], weights: Sequence[float] | None = None, iterations: int = 2000,
                 priors: Sequence[np.ndarray] | None = None, tremble: float = 0.0):
    """多世界零和博弈：行玩家（看不到对手隐藏信息）在所有世界共用一个混合策略 x；
    列玩家知道自己处在哪个世界 w，在每个世界各自选 y_w。行收益 = Σ_w p_w · xᵀ M_w y_w。

    tremble>0 时列玩家实际执行 (1-ε)·y_w + ε·prior_w（“手抖”均衡）：对手偶尔会按常见打法走，
    从而把“只在对手最优应对下持平、其余情况更差”的弱劣势招挤出推荐。

    返回 (x, [y_w 实际执行分布], value, row_values)，row_values[i] = Σ_w p_w (M_w y_w)[i]。
    """
    mats = [np.asarray(m, dtype=float) for m in matrices]
    if not mats:
        raise ValueError("需要至少一个矩阵")
    m = mats[0].shape[0]
    if any(a.shape[0] != m for a in mats):
        raise ValueError("各世界的行数必须一致")
    w = np.full(len(mats), 1.0 / len(mats)) if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
    eps = float(tremble)
    qs = []
    for k, a in enumerate(mats):
        q = None if priors is None or priors[k] is None else np.asarray(priors[k], dtype=float)
        if q is None or q.shape[0] != a.shape[1] or q.sum() <= 0:
            q = np.full(a.shape[1], 1.0 / a.shape[1])
        qs.append(q / q.sum())

    def effective(c, q):
        return (1.0 - eps) * c + eps * q if eps > 0 else c

    regret_row = np.zeros(m)
    avg_row = np.zeros(m)
    row = np.full(m, 1.0 / m)
    regret_cols = [np.zeros(a.shape[1]) for a in mats]
    avg_cols = [np.zeros(a.shape[1]) for a in mats]
    cols = [np.full(a.shape[1], 1.0 / a.shape[1]) for a in mats]
    for t in range(1, iterations + 1):
        payoff_row = sum(wk * (a @ effective(c, q)) for wk, a, c, q in zip(w, mats, cols, qs))
        regret_row = np.maximum(regret_row + payoff_row - row @ payoff_row, 0.0)
        total = regret_row.sum()
        row = regret_row / total if total > 0 else np.full(m, 1.0 / m)
        avg_row += t * row
        for k, a in enumerate(mats):
            payoff_col = -(row @ a)
            regret_cols[k] = np.maximum(regret_cols[k] + payoff_col - cols[k] @ payoff_col, 0.0)
            total = regret_cols[k].sum()
            cols[k] = regret_cols[k] / total if total > 0 else np.full(a.shape[1], 1.0 / a.shape[1])
            avg_cols[k] += t * cols[k]
    row = avg_row / avg_row.sum()
    ys = [effective(c / c.sum(), q) for c, q in zip(avg_cols, qs)]
    row_values = sum(wk * (a @ y) for wk, a, y in zip(w, mats, ys))
    value = float(row @ row_values)
    return row, ys, value, row_values


def solve_worlds_robust(matrices: Sequence[np.ndarray], priors: Sequence[np.ndarray] | None = None,
                        tremble: float = 0.25, delta: float = 0.03, robust_delta: float = 0.12,
                        iterations: int = 2000):
    """均衡选择：先解手抖均衡；在“胜率与最优相差不到 delta”的候选招里，保留最坏情况
    接近最好、或期望胜率显著高于稳健招的选项，再在这些招里重解均衡。

    同时出招的博弈里常有多招在对手最优应对下打平、但对手换个常见打法时差距很大
    （例如先制收割 vs 后手大招）；纳什解本身不区分，会被模拟噪声随机挑一个。
    这一步剔除“胜率仅持平但最坏情况惨败”的赌博招，同时保留更高期望胜率的强势强化招。

    返回 (x, ys, value, row_values, robust_rows)。robust_rows 为保留下来的行下标。
    """
    mats = [np.asarray(m, dtype=float) for m in matrices]
    row, ys, value, rv = solve_worlds(mats, iterations=iterations, priors=priors, tremble=tremble)
    m = mats[0].shape[0]
    if m <= 1:
        return row, ys, value, rv, list(range(m))
    w = np.full(len(mats), 1.0 / len(mats))
    worst = np.zeros(m)
    for k, (a, y) in enumerate(zip(mats, ys)):
        q = None if priors is None or priors[k] is None else np.asarray(priors[k], dtype=float)
        plausible = y >= 0.02
        if q is not None and q.shape[0] == a.shape[1]:
            plausible |= (q / max(q.sum(), 1e-12)) >= 0.05
        if not plausible.any():
            plausible[:] = True
        worst += w[k] * a[:, plausible].min(axis=1)
    best = float(rv.max())
    cand = [i for i in range(m) if rv[i] >= best - delta]
    best_worst = max(worst[i] for i in cand)
    safe = [i for i in cand if worst[i] >= best_worst - robust_delta]
    best_safe_rv = max(rv[i] for i in safe)
    keep = [i for i in cand if (worst[i] >= best_worst - robust_delta) or (rv[i] > best_safe_rv + 0.01)]
    if len(keep) == len(cand) and all(row[i] < 0.01 for i in range(m) if i not in keep):
        return row, ys, value, rv, keep
    sub = [a[keep, :] for a in mats]
    sub_row, ys2, value2, _ = solve_worlds(sub, iterations=iterations, priors=priors, tremble=tremble)
    full_row = np.zeros(m)
    full_row[keep] = sub_row
    rv2 = sum(wk * (a @ y) for wk, a, y in zip(w, mats, ys2))
    full_value = float(full_row @ rv2)
    # 均衡价值守卫：剔除后均衡胜率实际下降超过 0.75%，说明被剔除行在混合均衡里确实有用，保留原均衡
    if full_value < value - 0.015:
        return row, ys, value, rv, list(range(m))
    keep_set = set(keep)
    rv_out = np.array([rv2[i] if i in keep_set else min(rv[i], rv2[i]) for i in range(m)], dtype=float)
    return full_row, ys2, float(full_row @ rv_out), rv_out, keep


__all__ = ["FastSolution", "solve_fast", "solve_worlds", "solve_worlds_robust"]
