# -*- coding: utf-8 -*-
"""1v1 决斗模拟：把属性技/异常状态算进来。

与 `seer/solve` 的精确解不同，这里用**启发式策略 + 蒙特卡洛**：
- 不换人、不用道具、不扣 PP（`ignore_pp=True`）；
- 技能效果按 `effects.parse_effect` 结算（强化、异常、回复、保护、多段等）；
- 策略按“期望伤害 + 效果价值”打分，选最高分技能。

这是近似解，用来回答“算上属性技和异常后谁更强”；精确解仍用于纯对攻下界。
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from seer.engine.damage import expected_move_damage, move_damage, stab_multiplier
from seer.engine.effects import parse_effect
from seer.engine.status import attack_power_multiplier
from seer.engine.types import effectiveness
from seer.sim.battle import Battle


def _actor(battle: Battle, side: str):
    return battle.teams[side][battle.active[side]]


def _expected_damage(battle: Battle, side: str, move: dict, opponent) -> float:
    """某技能对当前对手的期望伤害（含本系/克制/会心）。"""
    power = int(move.get("power") or 0)
    if power <= 0:
        return 0.0
    actor = _actor(battle, side)
    move_type = move.get("type")
    type_mult = effectiveness(move_type, opponent.profile.types) if move_type not in (None, "", "?") else 1.0
    category = str(move.get("category") or "physical")
    if category == "physical":
        power = max(1, int(power * attack_power_multiplier(actor.status)))
        atk, df = actor.staged("atk"), opponent.staged("def")
    else:
        atk, df = actor.staged("spa"), opponent.staged("spd")
    expected = expected_move_damage(
        power=power,
        atk=atk,
        df=df,
        type_mult=type_mult,
        stab=stab_multiplier(move_type, actor.profile.types),
        crit_rate=1 / 16,
        level=actor.profile.level,
    )
    # 命中率折算：期望伤害 = 命中率 × 命中后的伤害
    from seer.engine.stages import accuracy_multiplier

    override = actor.buff.override_for(move.get("name", "")) if actor.buff is not None else None
    if move.get("always_hit") or (override and override.get("always_hit")):
        hit_rate = 1.0
    else:
        acc = float(override.get("accuracy", move.get("accuracy", 100)) if override else move.get("accuracy", 100))
        hit_rate = acc / 100.0 * accuracy_multiplier(actor.stages.get("acc"))
    return expected * min(1.0, hit_rate)


def _race_score(battle: Battle, side: str, spec: dict) -> float:
    """强化招的“比赛价值”：提速反超、或少一发击杀，都是赢下 1v1 的关键。"""
    actor = _actor(battle, side)
    opponent = _actor(battle, "p2" if side == "p1" else "p1")
    self_changes = [c for c in spec.get("stat", []) if c["target"] == "self" and c["delta"] > 0]
    if not self_changes:
        return 0.0
    best_self = max(
        (_cached_expected(battle, side, m, opponent) for m in actor.moves if int(m.get("power") or 0) > 0),
        default=0.0,
    )
    best_opp = max(
        (
            _cached_expected(battle, "p2" if side == "p1" else "p1", m, actor)
            for m in opponent.moves
            if int(m.get("power") or 0) > 0
        ),
        default=0.0,
    )
    if best_self <= 0 or best_opp <= 0:
        return 0.0
    ttk_self = -(-opponent.hp // int(best_self))
    ttk_opp = -(-actor.hp // int(best_opp))
    bonus = 0.0
    spe_delta = sum(c["delta"] for c in self_changes if c["stat"] == "spe")
    slower = actor.staged("spe") <= opponent.staged("spe")
    if spe_delta and slower:
        new_speed = actor.staged("spe") * (1.5 if spe_delta == 1 else 2.0)
        if new_speed > opponent.staged("spe") and ttk_self <= ttk_opp:
            bonus += 3.0  # 提速后先手且对拼不亏：这是 1v1 的胜负手
    if any(c["stat"] in ("atk", "spa") for c in self_changes) and ttk_self > ttk_opp:
        reduced = -(-opponent.hp // int(best_self * 1.5))
        if reduced < ttk_self:
            bonus += 1.5
    return bonus


def score_move(battle: Battle, side: str, move: dict) -> float:
    actor = _actor(battle, side)
    opponent = _actor(battle, "p2" if side == "p1" else "p1")
    spec = parse_effect(str(move.get("effect") or ""))
    power = int(move.get("power") or 0)
    score = 0.0

    if power > 0:
        move_type = move.get("type")
        type_mult = effectiveness(move_type, opponent.profile.types) if move_type not in (None, "", "?") else 1.0
        category = str(move.get("category") or "physical")
        if category == "physical":
            power = max(1, int(power * attack_power_multiplier(actor.status)))
            atk, df = actor.staged("atk"), opponent.staged("def")
        else:
            atk, df = actor.staged("spa"), opponent.staged("spd")
        dist = move_damage(
            power=power,
            atk=atk,
            df=df,
            type_mult=type_mult,
            stab=stab_multiplier(move_type, actor.profile.types),
            crit_rate=1 / 16,
            level=actor.profile.level,
        )
        expected = _cached_expected(battle, side, move, opponent)
        hits = spec.get("multi_hit")
        if hits:
            expected *= (hits[0] + hits[1]) / 2  # 多段：按平均段数折算
            minimum = min(dist) * hits[0]
        else:
            minimum = min(dist)
        score += 3.0 * expected / max(1, opponent.hp)
        if expected >= opponent.hp:
            score += 2.0
        if minimum >= opponent.hp:
            score += 4.0

    for change in spec.get("stat", []):
        chance = float(change.get("chance", 1.0))
        if change["target"] == "self" and change["delta"] > 0:
            score += 0.06 * change["delta"] * chance
        elif change["target"] == "opponent" and change["delta"] < 0:
            score += 0.05 * abs(change["delta"]) * chance
    score += _race_score(battle, side, spec)
    if spec.get("status"):
        score += 0.25 * float(spec["status"].get("chance", 1.0))
    if spec.get("heal_fraction"):
        missing = 1.0 - actor.hp / actor.max_hp
        score += 0.8 * missing * float(spec["heal_fraction"])
    if spec.get("heal_flat"):
        score += 0.5 * min(1.0, float(spec["heal_flat"]) / actor.max_hp)
    if spec.get("protect"):
        score += 0.15
    if spec.get("clear_opponent_stages") or spec.get("steal_stages"):
        positive = sum(max(0, stage) for stage in opponent.stages.as_dict().values())
        score += 0.05 * positive
    if spec.get("guaranteed_crit"):
        score += 0.1
    return score


def greedy_action(battle: Battle, side: str, rng: random.Random) -> dict:
    moves = [move for move in _actor(battle, side).moves if int(move.get("pp") or 1) > 0]
    if not moves:
        moves = list(_actor(battle, side).moves)
    scored: List[Tuple[float, dict]] = [
        (score_move(battle, side, move) + rng.random() * 1e-6, {"kind": "move", "move": move["name"]})
        for move in moves
    ]
    scored.sort(key=lambda item: -item[0])
    return scored[0][1]


def _cached_expected(battle: Battle, side: str, move: dict, opponent) -> float:
    """带缓存的期望伤害：只随双方能力等级/状态变化，与当前 HP 无关。"""
    actor = _actor(battle, side)
    key = (
        side,
        move["name"],
        tuple(sorted(actor.stages.as_dict().items())),
        tuple(sorted(opponent.stages.as_dict().items())),
        actor.status,
    )
    cache = battle.__dict__.setdefault("_dmg_cache", {})
    if key not in cache:
        cache[key] = _expected_damage(battle, side, move, opponent)
    return cache[key]


def search_action(
    battle: Battle,
    side: str,
    depth: int = 2,
    rng: random.Random | None = None,
    opponent_model: str = "greedy",
    mix_p: float = 0.5,
    samples: int = 1,
) -> dict:
    """两层前瞻：我方走 a1 → 对手回应 → 我方再走 a2 → 评估。

    `opponent_model`：
    - "greedy"：对手按 `greedy_action` 建模（快）；
    - "lookahead"：对手按 1 层前瞻建模（更接近“对手也会思考”，慢约 2 倍）；
    - "mixed"：按 `mix_p` 概率用贪心、其余用前瞻（折中）。
    """
    rng = rng or random.Random(0)
    opponent_side = "p2" if side == "p1" else "p1"
    moves = [action for action in battle.legal_actions(side) if action["kind"] == "move"]
    if not moves:
        return battle.legal_actions(side)[0]

    def reply_of(state: Battle) -> dict:
        if opponent_model == "lookahead":
            return lookahead_action(state, opponent_side, rng)
        if opponent_model == "mixed" and rng.random() < mix_p:
            return greedy_action(state, opponent_side, rng)
        if opponent_model == "mixed":
            return lookahead_action(state, opponent_side, rng)
        return greedy_action(state, opponent_side, rng)

    def value_after(action: dict, depth_left: int) -> float:
        clone = battle.clone()
        reply = reply_of(clone)
        if side == "p1":
            clone.step(action, reply)
        else:
            clone.step(reply, action)
        if clone.finished or depth_left <= 1:
            return _state_value(clone, side)
        best = -1e9
        for follow in clone.legal_actions(side):
            if follow["kind"] != "move":
                continue
            inner = clone.clone()
            inner_reply = reply_of(inner)
            if side == "p1":
                inner.step(follow, inner_reply)
            else:
                inner.step(inner_reply, follow)
            best = max(best, _state_value(inner, side))
        return best

    scored = [(sum(value_after(action, depth) for _ in range(max(1, samples))) / max(1, samples), action)
              for action in moves]
    scored.sort(key=lambda item: -item[0])
    return scored[0][1]


def deep_search_action(
    battle: Battle,
    side: str,
    plies: int = 3,
    beam: int = 4,
    rng: random.Random | None = None,
    opponent_model: str = "greedy",
    leaf_value=None,
    samples: int = 1,
) -> dict:
    """更深的前瞻：递归 `plies` 个我方回合，对手按 greedy/lookahead 回应。

    plies=2 约等于旧 search_action(depth=2)；plies=3/4 才能看到“强化→少掉血→反杀”。
    beam 限制每层保留的动作数，控制分支。
    """
    rng = rng or random.Random(0)
    opponent_side = "p2" if side == "p1" else "p1"

    def reply(state: Battle) -> dict:
        if opponent_model == "lookahead":
            return lookahead_action(state, opponent_side, rng)
        if opponent_model == "hybrid":
            return hybrid_action(state, opponent_side, rng)
        return greedy_action(state, opponent_side, rng)

    def value(state: Battle, depth_left: int) -> float:
        if state.finished:
            return _state_value(state, side)
        if depth_left <= 0:
            return leaf_value(state, side) if leaf_value else _state_value(state, side)
        actions = [action for action in state.legal_actions(side) if action["kind"] == "move"]
        if not actions:
            return _state_value(state, side)
        scored = []
        for action in actions:
            clone = state.clone()
            other = reply(clone)
            if side == "p1":
                clone.step(action, other)
            else:
                clone.step(other, action)
            scored.append((value(clone, depth_left - 1), action))
        scored.sort(key=lambda item: -item[0])
        return scored[0][0]

    best = None
    best_value = -1e9
    for action in [a for a in battle.legal_actions(side) if a["kind"] == "move"]:
        total = 0.0
        for sample_index in range(max(1, samples)):
            clone = battle.clone()
            # 每次采样用不同随机流，否则 clone 的 RNG 状态相同、采样无效
            clone.rng = random.Random(battle.seed * 1000003 + battle.turn * 97 + sample_index)
            other = reply(clone)
            if side == "p1":
                clone.step(action, other)
            else:
                clone.step(other, action)
            total += value(clone, plies - 1)
        score = total / max(1, samples) + rng.random() * 1e-6
        if score > best_value:
            best_value, best = score, action
    return best or battle.legal_actions(side)[0]



def _move_spec(actor, move: dict) -> dict:
    """解析技能效果，并合并精灵专属 buff 的覆盖（如 S8 主场强化）。"""
    spec = parse_effect(str(move.get("effect") or ""))
    buff = getattr(actor, "buff", None)
    override = buff.override_for(move["name"]) if buff is not None else None
    if not override:
        return spec
    effects = override.get("replace_effects") or []
    if not effects:
        effects = override.get("add_effects") or []
    if not effects:
        return spec
    stats = []
    for effect in effects:
        if effect.get("kind") != "stat_stage":
            continue
        stats.append(
            {
                "target": effect.get("target", "self"),
                "stat": effect.get("stat"),
                "delta": int(effect.get("delta", 0)),
                "chance": 1.0,
            }
        )
    if stats:
        spec = dict(spec)
        spec["stat"] = stats
    return spec


def hybrid_action(battle: Battle, side: str, rng: random.Random) -> dict:
    """混合策略：lookahead 为主，但对手强化 ≥2 档时优先消除强化。

    动机：1 层前瞻对“清掉对方防御强化”的长期收益不敏感，会一直打低伤害技能。
    """
    actor = _actor(battle, side)
    opponent = _actor(battle, "p2" if side == "p1" else "p1")
    # 最高优先级：能击杀就直接击杀（不能被“清强化/弱化”抢走）
    for move in actor.moves:
        if int(move.get("power") or 0) <= 0:
            continue
        expected = _cached_expected(battle, side, move, opponent)
        if expected >= opponent.hp:
            return {"kind": "move", "move": move["name"]}
    positive = sum(max(0, stage) for stage in opponent.stages.as_dict().values())
    if positive >= 2:
        for move in actor.moves:
            spec = _move_spec(actor, move)
            if spec.get("clear_opponent_stages") or spec.get("steal_stages"):
                return {"kind": "move", "move": move["name"]}
    # 对手两发内能杀我、且我方慢：优先用“全属性弱化”类技能（降攻/降速换生存）
    other = "p2" if side == "p1" else "p1"
    threat = max(
        (
            _cached_expected(battle, other, move, actor)
            for move in opponent.moves
            if int(move.get("power") or 0) > 0
        ),
        default=0.0,
    )
    if threat >= 0.45 * actor.hp and actor.staged("spe") <= opponent.staged("spe"):
        for move in actor.moves:
            spec = _move_spec(actor, move)
            debuffs = [
                change
                for change in spec.get("stat", [])
                if change["target"] == "opponent" and change["delta"] < 0
            ]
            if len(debuffs) >= 3 and any(change["stat"] in ("atk", "spa") for change in debuffs):
                return {"kind": "move", "move": move["name"]}
    # 速度翻转型强化：现在慢、强化后更快，且血量健康 → 先强化抢回先手
    if actor.hp >= 0.5 * actor.max_hp and actor.staged("spe") <= opponent.staged("spe"):
        from seer.engine.stages import StageSet

        best_move = None
        best_gain = 0
        for move in actor.moves:
            spec = _move_spec(actor, move)
            speed_gain = sum(
                change["delta"]
                for change in spec.get("stat", [])
                if change["target"] == "self" and change["stat"] == "spe" and change["delta"] > 0
            )
            if speed_gain <= 0:
                continue
            trial = StageSet()
            current = actor.stages.get("spe")
            trial.set("spe", max(-6, min(6, current + speed_gain)))
            new_speed = int(actor.stats["spe"] * trial.multiplier("spe"))
            if new_speed > opponent.staged("spe") and speed_gain > best_gain:
                best_gain, best_move = speed_gain, move
        if best_move is not None:
            return {"kind": "move", "move": best_move["name"]}
    # 首回合全属性弱化：一步估值看不到降攻/降速收益；只在第 1 回合、对方无强化时使用，避免反复刷弱化
    if battle.turn == 0 and all(stage <= 0 for stage in opponent.stages.as_dict().values()):
        for move in actor.moves:
            spec = _move_spec(actor, move)
            debuffs = [
                change
                for change in spec.get("stat", [])
                if change["target"] == "opponent" and change["delta"] < 0
            ]
            if len(debuffs) >= 3 and any(change["stat"] in ("atk", "spa") for change in debuffs):
                return {"kind": "move", "move": move["name"]}
    # 必败局面（每种动作一步后都被击杀）：退回贪心，按期望伤害选，而不是随机挑
    opponent_action = greedy_action(battle, other, rng)
    all_lost = True
    for action in battle.legal_actions(side):
        clone = battle.clone()
        if side == "p1":
            clone.step(action, opponent_action)
        else:
            clone.step(opponent_action, action)
        if not (clone.finished and clone.result and clone.result["winner"] != side):
            all_lost = False
            break
    if all_lost:
        return greedy_action(battle, side, rng)
    return lookahead_action(battle, side, rng)


def _state_value(battle: Battle, side: str) -> float:
    me = _actor(battle, side)
    opponent = _actor(battle, "p2" if side == "p1" else "p1")
    if battle.finished:
        winner = battle.result.get("winner") if battle.result else None
        if winner == "draw":
            return 0.0
        if winner == side:
            # 同样获胜时优先保留更多体力、更早结束，避免平手随机选到无效回合
            return 100.0 + me.hp / max(1, me.max_hp) - battle.turn * 0.05
        return -100.0 - opponent.hp / max(1, opponent.max_hp)
    value = me.hp / me.max_hp - opponent.hp / opponent.max_hp
    value += 0.03 * sum(me.stages.as_dict().values())
    value -= 0.03 * sum(opponent.stages.as_dict().values())
    if opponent.status != "none":
        value += 0.05
    if me.status != "none":
        value -= 0.05
    # 先手权：速度更高一方 +0.15（降速类技能的价值主要在这里）
    if me.staged("spe") > opponent.staged("spe"):
        value += 0.15
    return value


def lookahead_action(battle: Battle, side: str, rng: random.Random) -> dict:
    """1 层前瞻：我方每个动作 + 对手贪心回应，选结果状态最好的。"""
    other = "p2" if side == "p1" else "p1"
    opponent_action = greedy_action(battle, other, rng)
    best = None
    best_value = -1e9
    for action in battle.legal_actions(side):
        clone = battle.clone()
        if side == "p1":
            clone.step(action, opponent_action)
        else:
            clone.step(opponent_action, action)
        value = _state_value(clone, side) + rng.random() * 1e-4
        if value > best_value:
            best_value, best = value, action
    return best or battle.legal_actions(side)[0]


def duel(team1, team2, *, seed: int = 0, turn_limit: int = 60, lookahead: bool = False) -> str:
    """跑一局决斗，返回 p1/p2/draw。默认贪心（快）；`lookahead=True` 用 1 层前瞻（慢）。"""
    battle = Battle(team1, team2, seed=seed, ignore_pp=True)
    rng = random.Random(seed)
    pick = lookahead_action if lookahead else greedy_action
    while not battle.finished and battle.turn < turn_limit:
        battle.step(pick(battle, "p1", rng), pick(battle, "p2", rng))
    if not battle.finished:
        return "draw"
    return battle.result["winner"]


def duel_wins(pet1, pet2, games: int = 60, seed: int = 0) -> int:
    wins = 0
    for index in range(games):
        if duel(pet1, pet2, seed=seed + index) == "p1":
            wins += 1
    return wins


def duel_win_rate(pet1, pet2, games: int = 60, seed: int = 0) -> float:
    return duel_wins(pet1, pet2, games, seed) / games


def wilson_interval(wins: int, games: int, z: float = 1.96) -> tuple:
    """Wilson 95% 置信区间，样本少时比正态近似稳。"""
    if games <= 0:
        return (0.0, 1.0)
    p = wins / games
    denominator = 1 + z * z / games
    centre = (p + z * z / (2 * games)) / denominator
    margin = z * ((p * (1 - p) / games + z * z / (4 * games * games)) ** 0.5) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


__all__ = [
    "score_move",
    "greedy_action",
    "duel",
    "duel_wins",
    "duel_win_rate",
    "wilson_interval",
]
