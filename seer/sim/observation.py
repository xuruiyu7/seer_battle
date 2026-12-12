# -*- coding: utf-8 -*-
"""观察层：只暴露“玩家能看到的信息”。

目前策略函数直接读完整 `Battle`（能看到对手全队与隐藏配置），这在不完全信息下
等于开图。这里给出一个最小 `observation()`：
- 己方：全队可见（含血量/技能/PP）；
- 对手：当前上场精灵的物种、血量比例、能力等级、异常；
- 对手替补：只列已登场过的物种，未登场只给数量。
"""

from __future__ import annotations

from typing import Dict, List, Set

from seer.sim.battle import Battle


def revealed_species(battle: Battle, side: str) -> Set[str]:
    """对手已登场过的物种（当前 + 历史换人记录）。"""
    opponent = "p2" if side == "p1" else "p1"
    seen: Set[str] = {
        battle.teams[opponent][0].profile.id,
        battle.teams[opponent][battle.active[opponent]].profile.id,
    }
    for turn in battle.turns:
        for event in turn.get("events", []):
            if event.get("user") == opponent and event.get("type") in (
                "switch",
                "forced_switch",
                "replacement",
            ):
                if event.get("species"):
                    seen.add(str(event["species"]))
    return seen


def _side_view(battle: Battle, side: str, full: bool) -> Dict[str, object]:
    pet = battle.teams[side][battle.active[side]]
    view: Dict[str, object] = {
        "species": pet.profile.id,
        "name": pet.profile.name,
        "types": pet.profile.types,
        "hp_ratio": round(pet.hp / pet.max_hp, 4),
        "status": pet.status,
        "stages": pet.stages.as_dict(),
    }
    if full:
        view["hp"] = pet.hp
        view["max_hp"] = pet.max_hp
        view["moves"] = [
            {
                "name": move["name"],
                "pp": move.get("pp"),
                "type": move.get("type"),
                "category": move.get("category"),
                "power": move.get("power"),
            }
            for move in pet.moves
        ]
        view["bench"] = [
            {
                "species": other.profile.id,
                "name": other.profile.name,
                "hp": other.hp,
                "max_hp": other.max_hp,
                "status": other.status,
            }
            for index, other in enumerate(battle.teams[side])
            if index != battle.active[side]
        ]
    return view


def observation(battle: Battle, side: str) -> Dict[str, object]:
    """返回该视角可见的信息。"""
    opponent = "p2" if side == "p1" else "p1"
    seen = revealed_species(battle, side)
    opp_bench = [
        {
            "species": pet.profile.id,
            "name": pet.profile.name,
            "revealed": pet.profile.id in seen,
        }
        for index, pet in enumerate(battle.teams[opponent])
        if index != battle.active[opponent]
    ]
    return {
        "turn": battle.turn,
        "me": _side_view(battle, side, full=True),
        "opponent": _side_view(battle, opponent, full=False),
        "opponent_bench": opp_bench,
        "opponent_unseen": sum(1 for item in opp_bench if not item["revealed"]),
        "actions": battle.legal_actions(side),
    }


__all__ = ["observation", "revealed_species"]
