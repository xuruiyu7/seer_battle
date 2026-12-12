# -*- coding: utf-8 -*-
"""打印按评测场同一分布抽出的队伍配对，方便人工检查阵容强度与分数。

    python tools/show_teams.py --pairs 10 --seed 510

seed 与 iterate.py 的门槛评测一致：第 r 轮用 meta_team_pairs(pairs, 500 + r)，
所以 --seed 510 就是第 10 轮那 200 局用的前 10 对队伍。
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from seer.arena.arena import meta_team_pairs  # noqa: E402
from seer.belief import rules  # noqa: E402


def label(profile) -> str:
    """配置标签：存档 / 极速 / 耐久（来自 build 的 |speed / |bulk 后缀）。"""
    build = str(profile.build)
    if "|speed" in build:
        return "极速"
    if "|bulk" in build:
        return "耐久"
    return "存档"


def describe(members) -> str:
    bits = []
    for profile in members:
        pts = rules.points(profile.id)
        mark = "" if pts else "*"     # * = 规则表里没这只精灵的分数（记 0）
        bits.append(f"{profile.name}[{label(profile)}·{profile.nature}]{pts}{mark}")
    return "  ".join(bits)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="抽样展示评测场用的队伍")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=510)
    parser.add_argument("--source", default="meta")
    args = parser.parse_args(argv)

    pairs = meta_team_pairs(args.pairs, args.seed, args.source)
    print(f"seed={args.seed}  共 {len(pairs)} 对（每对交换座位打 2 局）  分数上限 {rules.cap()}\n")
    totals = []
    for i, (team_a, team_b) in enumerate(pairs, 1):
        pa = rules.team_points(p.id for p in team_a)
        pb = rules.team_points(p.id for p in team_b)
        totals += [pa, pb]
        print(f"配对 {i}")
        print(f"  A {pa:>3}/{rules.cap()}  {describe(team_a)}")
        print(f"  B {pb:>3}/{rules.cap()}  {describe(team_b)}")
        problems = rules.check_team((p.id, p.name) for p in team_a) + rules.check_team((p.id, p.name) for p in team_b)
        if problems:
            print(f"  !! 违规：{'；'.join(problems)}")
        print()
    print(f"{len(totals)} 支队伍：平均 {sum(totals)/len(totals):.1f} 分，最高 {max(totals)}，最低 {min(totals)}，"
          f"满分（{rules.cap()}）队数 {sum(1 for t in totals if t >= rules.cap())}")
    print("带 * 的精灵在 data/meta/pvp_rules.json 里没有分数（记 0）：总分被低估，100 分上限对它们不生效。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
