# -*- coding: utf-8 -*-
"""引擎速度基准：step / clone / 贪心策略 / 整局吞吐（6v6，样本队伍）。

    python tools/bench_engine.py [--seconds 5]

搜索和自博弈的规模由这里的数字决定；改引擎后跑一次，防止性能回退。
2026-11-25 基线（本机，Python 3.11）：step ≈ 17k/s，clone ≈ 31k/s，贪心整局 ≈ 1.3k 步/s。
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seer.sim.battle import Battle  # noqa: E402
from seer.sim.selfplay import greedy_action, play, random_action  # noqa: E402
from seer.sim.teams import load_teams  # noqa: E402


def _rate(fn, seconds: float) -> float:
    count = 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        count += fn()
    return count / (time.perf_counter() - start)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args(argv)
    teams = load_teams()
    p1, p2 = teams["sample_a"].members, teams["sample_b"].members

    battle = Battle(p1, p2, seed=1, auto_replace=False)
    rng = random.Random(0)

    def one_step():
        nonlocal battle
        if battle.finished:
            battle = Battle(p1, p2, seed=rng.randrange(10**6), auto_replace=False)
        battle.apply({s: random_action(battle, s, rng) for s in battle.decision_sides()})
        return 1

    print(f"step（随机动作）: {_rate(one_step, args.seconds):,.0f} /s")
    print(f"clone           : {_rate(lambda: (battle.clone(), 1)[1], args.seconds):,.0f} /s")

    seeds = iter(range(10**9))

    def one_game(policy):
        def run():
            game = Battle(p1, p2, seed=next(seeds), auto_replace=False)
            return play(game, seed=game.seed, p1_policy=policy, p2_policy=policy)["turns"]
        return run

    print(f"整局（随机）     : {_rate(one_game(random_action), args.seconds):,.0f} 步/s")
    print(f"整局（贪心）     : {_rate(one_game(greedy_action), args.seconds):,.0f} 步/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
