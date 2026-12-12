# -*- coding: utf-8 -*-
"""评测场：bot 两两对打，固定队伍池、交换座位、同 seed 配对，给出胜率与 95% 区间。

每个 (bot A, bot B, 队伍 X, 队伍 Y, seed) 打两局：A 用 X 打 B 用 Y，再 B 用 X 打 A 用 Y，
抵消队伍强弱与先后手（p1/p2）偏差。用怀旧服 PvP 规则（`Battle.pvp`：倒下方与对方同时决定
替补+技能，50 回合上限按体力/速度判定）。

    python -m seer.arena.arena --bots random greedy rule search1 --pairs 10
"""

from __future__ import annotations

import argparse
import itertools
import math
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from seer.arena.bots import make_bot
from seer.sim.battle import Battle
from seer.sim.teams import load_teams

def play_game(bot1, bot2, team1, team2, seed: int) -> str:
    battle = Battle.pvp(team1, team2, seed=seed)
    rngs = {"p1": random.Random(seed * 2 + 1), "p2": random.Random(seed * 2 + 2)}
    bots = {"p1": bot1, "p2": bot2}
    while not battle.finished:
        battle.apply({side: bots[side](battle, side, rngs[side]) for side in battle.decision_sides()})
    return (battle.result or {}).get("winner", "draw")


def wilson(wins: float, games: int, z: float = 1.96) -> Tuple[float, float]:
    if games == 0:
        return 0.0, 1.0
    p = wins / games
    denom = 1 + z * z / games
    centre = (p + z * z / (2 * games)) / denom
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class PairResult:
    a: str
    b: str
    wins: int = 0
    losses: int = 0
    draws: int = 0
    seconds: float = 0.0

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def score(self) -> float:
        """A 的得分率（平局算半场）。"""
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0


#: 本机实测：大量进程同时加载 numpy 会偶发启动崩溃（Windows 提交内存/页面文件限制）。
#: 24 必崩、16 偶发；默认上限 12，并且整场比赛复用一个进程池、崩了自动减半重试。
MAX_WORKERS = 12

_WORKER_BOTS: Dict[str, object] = {}


def _bot(name: str):
    if name not in _WORKER_BOTS:
        _WORKER_BOTS[name] = make_bot(name)
    return _WORKER_BOTS[name]


def _play_task(task) -> str:
    """一局（进程池里跑）：返回 A 的结果 win/loss/draw。"""
    name_a, name_b, team_x, team_y, game_seed, a_first = task
    if a_first:
        winner = play_game(_bot(name_a), _bot(name_b), team_x, team_y, game_seed)
        a_side = "p1"
    else:
        winner = play_game(_bot(name_b), _bot(name_a), team_x, team_y, game_seed)
        a_side = "p2"
    if winner == "draw":
        return "draw"
    return "win" if winner == a_side else "loss"


class _Pool:
    """可复用、崩溃后自动减半重建的进程池。"""

    def __init__(self, workers: int):
        self.workers = min(workers, MAX_WORKERS)
        self.pool = None

    def map(self, fn, tasks):
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool

        while self.workers > 1:
            if self.pool is None:
                self.pool = ProcessPoolExecutor(max_workers=self.workers)
            try:
                return list(self.pool.map(fn, tasks, chunksize=1))
            except BrokenProcessPool:
                self.pool.shutdown(cancel_futures=True)
                self.pool = None
                self.workers //= 2
                print(f"[arena] 进程池崩溃，减到 {self.workers} 个进程重试", file=sys.stderr, flush=True)
        return [fn(task) for task in tasks]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None


def run_pair(
    name_a: str, name_b: str, team_pairs: Sequence[Tuple], seed: int = 0, workers: int = 1, pool: "_Pool" = None
) -> PairResult:
    """A、B 在每组队伍上交换座位各打一局。workers>1 时用进程池并行（结果与串行相同）。"""
    result = PairResult(name_a, name_b)
    tasks = [
        (name_a, name_b, team_x, team_y, seed + index, a_first)
        for index, (team_x, team_y) in enumerate(team_pairs)
        for a_first in (True, False)
    ]
    start = time.perf_counter()
    own_pool = pool is None and workers > 1
    if own_pool:
        pool = _Pool(workers)
    try:
        outcomes = pool.map(_play_task, tasks) if pool is not None else [_play_task(task) for task in tasks]
    finally:
        if own_pool:
            pool.close()
    for outcome in outcomes:
        if outcome == "draw":
            result.draws += 1
        elif outcome == "win":
            result.wins += 1
        else:
            result.losses += 1
    result.seconds = time.perf_counter() - start
    return result


def bradley_terry(results: List[PairResult], names: Sequence[str], iterations: int = 200) -> Dict[str, float]:
    """由两两得分拟合 Elo（以 random=0 或第一个 bot 为基准）。"""
    strength = {name: 1.0 for name in names}
    for _ in range(iterations):
        updated = {}
        for name in names:
            won = 0.0
            denom = 0.0
            for r in results:
                if name not in (r.a, r.b):
                    continue
                other = r.b if r.a == name else r.a
                w = r.wins + 0.5 * r.draws if r.a == name else r.losses + 0.5 * r.draws
                won += w + 0.5  # 平滑，避免全胜发散
                denom += (r.games + 1) / (strength[name] + strength[other])
            updated[name] = won / denom if denom else strength[name]
        strength = updated
    base = "random" if "random" in strength else names[0]
    return {name: 400 * math.log10(strength[name] / strength[base]) for name in names}


def team_pairs_from_pool(count: int, seed: int) -> List[Tuple]:
    teams = load_teams()
    names = sorted(teams)
    pairs = [(a, b) for a, b in itertools.product(names, names) if a != b]
    random.Random(seed).shuffle(pairs)
    chosen = (pairs * (count // len(pairs) + 1))[:count]
    return [(teams[a].members, teams[b].members) for a, b in chosen]


def hidden_team_pairs(count: int, seed: int) -> List[Tuple]:
    """不完全信息评测用：双方队伍都从先验库抽（物种 + 配置），配置对对手是隐藏的。"""
    from seer.belief.library import default_library

    library = default_library()
    rng = random.Random(10_000 + seed)
    return [(library.sample_team(rng), library.sample_team(rng)) for _ in range(count)]


def meta_team_pairs(count: int, seed: int, source: str = "meta") -> List[Tuple]:
    """按阵容先验（倾向强阵容）抽物种，再按配置先验抽配置。source="pets" 用 data/pets 的 49 只。"""
    from seer.belief.team_prior import load_team_prior

    prior = load_team_prior(source)
    rng = random.Random(20_000 + seed)

    def team():
        return [prior.library.sample_build(s, rng).profile for s in prior.sample_team(rng)]

    return [(team(), team()) for _ in range(count)]


def run_tournament(
    bot_names: Sequence[str],
    pairs: int = 10,
    seed: int = 0,
    log=print,
    workers: int = 1,
    against: Sequence[str] = (),
    hidden: bool = False,
    meta: bool = False,
    team_pool: str = "",
) -> Tuple[List[PairResult], Dict[str, float]]:
    """两两对打；给了 `against` 时只打 bot_names × against（新 bot 对基准）。
    hidden=True：队伍从先验库随机抽配置（P4 不完全信息评测）。"""
    if team_pool:
        team_pairs = meta_team_pairs(pairs, seed, team_pool)
    elif meta:
        team_pairs = meta_team_pairs(pairs, seed)
    elif hidden:
        team_pairs = hidden_team_pairs(pairs, seed)
    else:
        team_pairs = team_pairs_from_pool(pairs, seed)
    results = []
    matchups = (
        [(a, b) for a in bot_names for b in against if a != b] if against else list(itertools.combinations(bot_names, 2))
    )
    names = list(dict.fromkeys(list(bot_names) + list(against)))
    pool = _Pool(workers) if workers > 1 else None
    try:
        for a, b in matchups:
            result = run_pair(a, b, team_pairs, seed=seed, pool=pool)
            low, high = wilson(result.wins + 0.5 * result.draws, result.games)
            log(f"{a:>8} vs {b:<8} {result.wins:>3}胜 {result.losses:>3}负 {result.draws:>2}平  "
                f"得分率 {result.score:.1%} [{low:.0%}, {high:.0%}]  {result.seconds:.0f}s", flush=True)
            results.append(result)
    finally:
        if pool is not None:
            pool.close()
    elo = bradley_terry(results, names)
    log("Elo（random=0）：" + "  ".join(f"{n} {elo[n]:+.0f}" for n in sorted(elo, key=elo.get, reverse=True)))
    return results, elo


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="bot 两两对打评测")
    parser.add_argument("--bots", nargs="+", default=["random", "greedy", "rule", "search1"])
    parser.add_argument("--pairs", type=int, default=10, help="每对 bot 打多少组队伍配对（每组 2 局）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="并行进程数")
    parser.add_argument("--against", nargs="*", default=[], help="只和这些基准 bot 打")
    parser.add_argument("--hidden", action="store_true", help="队伍从先验库抽配置（不完全信息评测）")
    parser.add_argument("--meta", action="store_true", help="队伍按阵容先验从常见配置库抽（视频转录）")
    parser.add_argument("--team-pool", default="", choices=["", "meta", "pets"], help="按阵容先验从指定库抽队伍")
    args = parser.parse_args(argv)
    run_tournament(args.bots, args.pairs, args.seed, workers=args.workers, against=args.against, hidden=args.hidden,
                   meta=args.meta, team_pool=args.team_pool)
    return 0


if __name__ == "__main__":
    sys.exit(main())
