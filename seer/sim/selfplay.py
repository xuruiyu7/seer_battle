# -*- coding: utf-8 -*-
"""随机策略与自对弈（P1 起始骨架）。

用途：在没有搜索/学习之前，先让 6v6 引擎跑完整对局，确认
- 动作合法（PP、替补、倒下）；
- 对局能在有限回合内结束；
- 同 seed 可复现。

后续把 `random_action` 换成搜索/网络策略即可，接口不变。
"""

from __future__ import annotations

import random
from typing import Optional

from seer.sim.battle import Battle

TURN_LIMIT = 100


def random_action(battle: Battle, side: str, rng: random.Random) -> dict:
    actions = battle.legal_actions(side)
    if not actions:
        raise RuntimeError(f"{side} 没有合法动作")
    return rng.choice(actions)


def _best_expected_damage(attacker, defender, moves) -> float:
    from seer.engine.damage import expected_move_damage, stab_multiplier
    from seer.engine.types import effectiveness

    best = 0.0
    for move in moves:
        power = int(move.get("power") or 0)
        if power <= 0:
            continue
        move_type = move.get("type")
        type_mult = (
            effectiveness(move_type, defender.profile.types)
            if move_type not in (None, "", "?")
            else 1.0
        )
        special = str(move.get("category") or "physical") == "special"
        atk = attacker.stats["spa"] if special else attacker.stats["atk"]
        df = defender.stats["spd"] if special else defender.stats["def"]
        expected = expected_move_damage(
            power=power,
            atk=atk,
            df=df,
            type_mult=type_mult,
            stab=stab_multiplier(move_type, attacker.profile.types),
            crit_rate=1 / 16,
            level=attacker.profile.level,
        )
        best = max(best, expected)
    return best


def switch_score(battle: Battle, side: str, index: int, turn_cost: float = 0.0) -> float:
    """候选换人价值：能打多少、会挨多少，再扣回合成本与节奏分。"""
    opponent = battle.teams["p2" if side == "p1" else "p1"][
        battle.active["p2" if side == "p1" else "p1"]
    ]
    candidate = battle.teams[side][index]
    our = _best_expected_damage(candidate, opponent, candidate.moves)
    theirs = _best_expected_damage(opponent, candidate, opponent.moves)
    return (
        3.0 * our / max(1, opponent.hp)
        - 2.5 * theirs / max(1, candidate.max_hp)
        + 0.2
        - turn_cost
    )


def greedy_action(battle: Battle, side: str, rng: random.Random) -> dict:
    """6v6 贪心：技能用 1v1 决斗评分，换人给固定基础分，再取最高。"""
    from seer.sim.duel import score_move

    legal = battle.legal_actions(side)
    if legal and legal[0]["kind"] == "replace":
        # 替补回合：先按克制/血量选上场精灵，再在“它已上场”的局面里按 1v1 评分选技能
        slots = sorted({a["slot"] for a in legal})
        slot = max(slots, key=lambda s: switch_score(battle, side, s - 1) + rng.random() * 1e-6)
        options = [a for a in legal if a["slot"] == slot]
        if len(options) == 1:
            return options[0]
        view = battle.clone()
        view.active[side] = slot - 1
        pet = view.teams[side][slot - 1]
        return max(options, key=lambda a: score_move(view, side, pet.move_by_name(a["move"])) + rng.random() * 1e-6)

    best = None
    best_score = -1e9
    for action in legal:
        if action["kind"] == "pass":
            value = -1e6  # 只有技能全空时才会出现；有换人选项时换人更好
            if value > best_score:
                best_score, best = value, action
            continue
        if action["kind"] == "move":
            pet = battle.teams[side][battle.active[side]]
            move = pet.move_by_name(action["move"])
            value = score_move(battle, side, move)
        else:
            value = switch_score(battle, side, action["slot"] - 1)  # 换人：看克制/血量
        value += rng.random() * 1e-6
        if value > best_score:
            best_score, best = value, action
    if best is None:
        raise RuntimeError(f"{side} 没有合法动作")
    return best


def play(
    battle: Battle,
    *,
    seed: int = 0,
    turn_limit: int = TURN_LIMIT,
    p1_policy=None,
    p2_policy=None,
) -> dict:
    """跑完一局；返回 {result, turns, log}。超过 turn_limit 记平局。"""
    rng = random.Random(seed)
    p1_policy = p1_policy or (lambda b, s, r: random_action(b, s, r))
    p2_policy = p2_policy or (lambda b, s, r: random_action(b, s, r))
    policies = {"p1": p1_policy, "p2": p2_policy}
    while not battle.finished and battle.turn < turn_limit:
        # 替补阶段只有倒下方决策（auto_replace=False 时出现），否则双方同时出招
        battle.apply({side: policies[side](battle, side, rng) for side in battle.decision_sides()})
    if not battle.finished:
        battle.result = {"winner": "draw", "turns": battle.turn}
    return {"result": dict(battle.result or {}), "turns": battle.turn, "log": battle.to_log()}


def win_rate(games: int, team1, team2, *, seed: int = 0, policy=None, p2_policy=None) -> dict:
    """双方策略下跑 N 局，统计胜率（同 seed 序列可复现）。"""
    wins = {"p1": 0, "p2": 0, "draw": 0}
    for index in range(games):
        battle = Battle(team1, team2, seed=seed + index, battle_id=f"selfplay-{index}")
        result = play(
            battle,
            seed=seed + index,
            p1_policy=policy,
            p2_policy=p2_policy or policy,
        )
        wins[result["result"]["winner"]] += 1
    return {"games": games, **wins}


def main(argv=None) -> int:
    import argparse
    from seer.sim.teams import load_teams

    parser = argparse.ArgumentParser(description="6v6 随机自对弈")
    parser.add_argument("--team-a", default="sample_a")
    parser.add_argument("--team-b", default="sample_b")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", choices=("random", "greedy"), default="greedy")
    args = parser.parse_args(argv)
    teams = load_teams()
    policy = greedy_action if args.policy == "greedy" else None
    stats = win_rate(
        args.games, teams[args.team_a].members, teams[args.team_b].members,
        seed=args.seed, policy=policy,
    )
    print(
        f"{teams[args.team_a].name} vs {teams[args.team_b].name}（{args.policy}）: "
        f"{stats['p1']} 胜 / {stats['p2']} 负 / {stats['draw']} 平（{stats['games']} 局）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["TURN_LIMIT", "random_action", "greedy_action", "play", "win_rate", "main"]
