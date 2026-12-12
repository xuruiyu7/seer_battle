# -*- coding: utf-8 -*-
"""首发选择博弈（Lead Selection）：给定我方 6 只队伍与对手队伍（或对手池），求解最优首发分布。

原理：
- 对固定的两支 6 只队伍（我方 6 种首发 × 对方 6 种首发 = 36 组），用 6v6 AI 实打估算胜率矩阵 M[i, j]；
- 解零和矩阵博弈 M（`solve_fast`），输出我方最优首发混合策略、每只当首发的期望胜率与最差胜率；
- 若输入是一整个对手阵容池（含权重），则对对手池加权平均每个首发的胜率，给出稳健首发排序。

    python -m seer.team.lead --team "saved:我的队伍" --games 4
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from seer.arena.arena import _Pool, play_game
from seer.arena.bots import make_bot
from seer.engine.pet import PetProfile
from seer.learn.model import DEFAULT_MODEL
from seer.solve.fast_matrix import solve_fast

_LEAD_BOT: Dict[str, object] = {}


def _get_bot(spec: str):
    if spec not in _LEAD_BOT:
        _LEAD_BOT[spec] = make_bot(spec)
    return _LEAD_BOT[spec]


def reorder_lead(team: Sequence[PetProfile], lead_index: int) -> List[PetProfile]:
    """把第 lead_index 只（0-based）放到首位，其余保持原顺序。"""
    items = list(team)
    if lead_index == 0:
        return items
    return [items[lead_index]] + items[:lead_index] + items[lead_index + 1 :]


def _eval_lead_task(task) -> Tuple[int, int, float]:
    i, j, team_a, team_b, bot_spec, games, seed = task
    bot = _get_bot(bot_spec)
    wins = 0.0
    for k in range(games):
        # 交换座位抵消 p1/p2 偏差
        w1 = play_game(bot, bot, team_a, team_b, seed + k * 2)
        wins += 1.0 if w1 == "p1" else (0.5 if w1 == "draw" else 0.0)
        w2 = play_game(bot, bot, team_b, team_a, seed + k * 2 + 1)
        wins += 1.0 if w2 == "p2" else (0.5 if w2 == "draw" else 0.0)
    return i, j, wins / (2 * games)


def lead_matrix(
    team_a: Sequence[PetProfile],
    team_b: Sequence[PetProfile],
    *,
    bot: str = "",
    games_per_cell: int = 2,
    seed: int = 0,
    workers: int = 12,
    pool: "_Pool" = None,
) -> dict:
    """计算 6×6 首发胜率矩阵并求纳什均衡。games_per_cell 为每格交换座位的对数（总计 2*games_per_cell 局/格）。"""
    bot_spec = bot or (f"nn1:{DEFAULT_MODEL}" if DEFAULT_MODEL.exists() else "search1")
    na, nb = len(team_a), len(team_b)
    tasks = [
        (i, j, reorder_lead(team_a, i), reorder_lead(team_b, j), bot_spec, games_per_cell, seed + (i * nb + j) * 100)
        for i in range(na)
        for j in range(nb)
    ]
    own_pool = pool is None and workers > 1
    if own_pool:
        pool = _Pool(workers)
    try:
        results = pool.map(_eval_lead_task, tasks) if pool is not None else [_eval_lead_task(t) for t in tasks]
    finally:
        if own_pool:
            pool.close()
    mat = np.zeros((na, nb), dtype=float)
    for i, j, rate in results:
        mat[i, j] = rate
    sol = solve_fast(mat, iterations=500)
    return {
        "names_a": [p.name for p in team_a],
        "names_b": [p.name for p in team_b],
        "matrix": np.round(mat, 4).tolist(),
        "value": round(float(sol.value), 4),
        "strategy_a": np.round(sol.row, 4).tolist(),
        "strategy_b": np.round(sol.col, 4).tolist(),
        "avg_winrate_a": np.round(mat.mean(axis=1), 4).tolist(),
        "min_winrate_a": np.round(mat.min(axis=1), 4).tolist(),
    }


def best_lead_against_pool(
    team: Sequence[PetProfile],
    opponents: Sequence[Tuple[Sequence[PetProfile], float]],
    *,
    bot: str = "",
    games_per_opp: int = 2,
    seed: int = 0,
    workers: int = 12,
    pool: "_Pool" = None,
) -> dict:
    """给定我方队伍与带权对手阵容池，评估我方每只精灵做首发对抗整个环境的期望胜率。"""
    bot_spec = bot or (f"nn1:{DEFAULT_MODEL}" if DEFAULT_MODEL.exists() else "search1")
    n = len(team)
    tasks = []
    for i in range(n):
        reordered = reorder_lead(team, i)
        for j, (opp, _) in enumerate(opponents):
            tasks.append((i, j, reordered, list(opp), bot_spec, games_per_opp, seed + (i * len(opponents) + j) * 100))
    own_pool = pool is None and workers > 1
    if own_pool:
        pool = _Pool(workers)
    try:
        results = pool.map(_eval_lead_task, tasks) if pool is not None else [_eval_lead_task(t) for t in tasks]
    finally:
        if own_pool:
            pool.close()
    mat = np.zeros((n, len(opponents)), dtype=float)
    for i, j, rate in results:
        mat[i, j] = rate
    weights = np.array([w for _, w in opponents], dtype=float)
    weights = weights / max(weights.sum(), 1e-12)
    expected = mat @ weights
    sol = solve_fast(mat, iterations=500)
    ranking = sorted(
        [
            {
                "slot": i + 1,
                "name": team[i].name,
                "expected_winrate": round(float(expected[i]), 4),
                "min_winrate": round(float(mat[i].min()), 4),
                "nash_prob": round(float(sol.row[i]), 4),
            }
            for i in range(n)
        ],
        key=lambda row: -row["expected_winrate"],
    )
    return {
        "best_lead_index": ranking[0]["slot"] - 1,
        "best_lead_name": ranking[0]["name"],
        "ranking": ranking,
        "nash_value": round(float(sol.value), 4),
    }


def main(argv=None) -> int:
    from seer.belief.team_prior import load_team_prior
    from seer.play.server import build_team

    parser = argparse.ArgumentParser(description="P6 首发选择博弈")
    parser.add_argument("--team", required=True, help="队伍（如 saved:名字 / team:sample_d / meta:random）")
    parser.add_argument("--opp", default="", help="指定对手队伍（留空则对随机常见阵容池评估）")
    parser.add_argument("--opps", type=int, default=8, help="未指定 --opp 时抽几支常见对手队")
    parser.add_argument("--games", type=int, default=2, help="每格交换座位对数（总计 2*games 局）")
    parser.add_argument("--bot", default="", help="对战评测 bot（默认 nn1:value.npz）")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    team = build_team(args.team, rng)
    if args.opp:
        opp = build_team(args.opp, rng)
        report = lead_matrix(team, opp, bot=args.bot, games_per_cell=args.games, seed=args.seed, workers=args.workers)
    else:
        prior = load_team_prior("meta")
        opps = [([prior.library.sample_build(s, rng).profile for s in prior.sample_team(rng)], 1.0) for _ in range(args.opps)]
        report = best_lead_against_pool(team, opps, bot=args.bot, games_per_opp=args.games, seed=args.seed, workers=args.workers)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["reorder_lead", "lead_matrix", "best_lead_against_pool"]
