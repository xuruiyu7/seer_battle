# -*- coding: utf-8 -*-
"""基于 observation 的规则策略（不读对手隐藏信息）。

只使用：
- 己方全量信息（技能、血量）；
- 对手当前精灵的物种 + 公开资料（属性）；
- 合法动作列表。

打分：属性克制 × 威力 + 本系；低血时优先回复技能（若带）；
残血且替补有明显属性优势时换人。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from seer.engine.pet import load_pet
from seer.engine.types import effectiveness
from seer.sim.battle import Battle
from seer.sim.observation import observation

PETS_DIR = Path(__file__).resolve().parents[2] / "data" / "pets"
_SPECIES_CACHE: Dict[str, object] = {}


def _species(pet_id: str):
    if pet_id not in _SPECIES_CACHE:
        for path in PETS_DIR.glob("*.yaml"):
            profile = load_pet(path)
            if profile.id == pet_id:
                _SPECIES_CACHE[pet_id] = profile
                break
    return _SPECIES_CACHE.get(pet_id)


def rule_policy(battle: Battle, side: str) -> dict:
    """返回一个合法动作；只用 observation 里的信息。"""
    view = observation(battle, side)
    actions = view["actions"]
    me = view["me"]
    opponent_profile = _species(view["opponent"]["species"])

    from seer.sim.selfplay import switch_score

    best_switch = None
    best_switch_score = -1e9
    best_move = None
    best_move_score = -1e9

    for action in actions:
        if action["kind"] == "switch":
            # 换人扣回合成本 + 对手未知替补的惩罚
            value = switch_score(battle, side, action["slot"] - 1, turn_cost=0.6)
            value -= 0.15 * int(view["opponent_unseen"])
            if value > best_switch_score:
                best_switch_score, best_switch = value, action
            continue

        move = next((m for m in me["moves"] if m["name"] == action["move"]), None)
        if move is None:
            continue
        power = int(move.get("power") or 0)
        if power <= 0:
            score = 0.5 if me["hp_ratio"] < 0.4 else 0.2
        else:
            type_mult = (
                effectiveness(move.get("type"), opponent_profile.types)
                if opponent_profile is not None
                else 1.0
            )
            score = power * type_mult
            if move.get("type") in me["types"]:
                score *= 1.5
        if score > best_move_score:
            best_move_score, best_move = score, action

    # 残血 + 替补有明显克制优势 → 换人（阈值偏保守，避免来回换）
    if best_switch is not None and me["hp_ratio"] < 0.25 and best_switch_score > 2.0:
        return best_switch
    return best_move or best_switch or actions[0]


def observation_policy(battle: Battle, side: str, rng=None) -> dict:
    """给 `selfplay.win_rate(policy=...)` 用的统一签名（rng 不使用）。"""
    return rule_policy(battle, side)


__all__ = ["rule_policy", "observation_policy"]
