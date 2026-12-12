# -*- coding: utf-8 -*-
"""局面 → 特征向量（站在某一方视角），给估值网络用。

只用这一方“该知道”的量也好、全部真实量也好，网络都能学；自对弈时用真实局面（双方都按真实配置），
对弈时 AI 用的是按信念确定化后的世界，所以特征提取对两种来源一视同仁。

特征分三组（每组都按“我方 / 对方”成对给出，网络学权重，不再手调）：
1. 物质：存活数、总血量比例、在场血量比例、待替补；
2. 在场对拼：带能力等级的双方最好一击占对方当前血量的比例、几下打倒、先后手、能力等级、异常、
   队伍层面的必定致命一击、先制攻击/反击技是否可用；
3. 全队态势：v3 的对拼与横扫威胁（双方各自在场精灵能单挑赢对方几只）、我方替补对对方在场的平均胜负。
"""

from __future__ import annotations

import math
from typing import List

import numpy as np

from seer.arena.evaluation import best_hit, counter_multiplier, race, threat
from seer.engine.status import is_control, speed_multiplier

STAGES = ("atk", "def", "spa", "spd", "spe", "acc")


def _other(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def _side_block(battle, side: str) -> List[float]:
    team = battle.teams[side]
    alive = [p for p in team if not p.fainted]
    me = battle._side(side)
    foe = battle._side(_other(side))
    block = [
        len(alive) / 6.0,
        sum(p.hp / p.max_hp for p in alive) / 6.0,
        (me.hp / me.max_hp) if not me.fainted else 0.0,
        1.0 if battle.pending.get(side) else 0.0,
        min(2, battle.team_crit.get(side, 0) + (0 if me.fainted else me.guaranteed_crit)) / 2.0,
    ]
    block += [me.stages.get(k) / 6.0 for k in STAGES]
    control = dot = 0.0
    if me.status not in ("none", "", None):
        try:
            control = 1.0 if is_control(me.status) else 0.0
        except KeyError:
            control = 0.0
        dot = 1.0 - control
    block += [control, dot]
    if me.fainted or foe.fainted:
        block += [0.0] * 6
    else:
        dmg, priority = best_hit(me, foe)
        ratio = dmg / max(1, foe.hp)
        has_priority = 1.0 if any((m.get("priority") or 0) > 0 and (m.get("power") or 0) > 0
                                  and (m.get("pp") is None or m["pp"] > 0) for m in me.moves) else 0.0
        counter = 1.0 if counter_multiplier(me) else 0.0
        block += [min(3.0, ratio), 1.0 / max(1.0, math.ceil(1.0 / max(ratio, 1e-6))), has_priority, counter,
                  float(priority > 0), min(1.5, dmg / max(1, foe.max_hp))]
    # 替补对对方在场精灵的平均对拼（能力等级按 0：换上来时清零）
    bench = [p for i, p in enumerate(team) if not p.fainted and i != battle.active[side]]
    if bench and not foe.fainted:
        scores = [race(p, foe) for p in bench]
        block += [sum(scores) / len(scores), max(scores)]
    else:
        block += [0.0, 0.0]
    block.append(threat(battle, side))
    return block


def features_list(battle, side: str) -> List[float]:
    """side 视角的特征列表（纯 Python 列表，供高版本特征无拷贝拼接）。"""
    other = _other(side)
    me, foe = battle._side(side), battle._side(other)
    head = [battle.turn / 50.0]
    if me.fainted or foe.fainted:
        head += [0.0, 0.0, 0.0]
    else:
        spe_me = me.staged("spe") * speed_multiplier(me.status)
        spe_foe = foe.staged("spe") * speed_multiplier(foe.status)
        diff = spe_me - spe_foe
        scaled = diff / 300.0
        if scaled > 2.0:
            scaled = 2.0
        elif scaled < -2.0:
            scaled = -2.0
        head += [
            scaled,
            1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0),
            race(
                me,
                foe,
                battle.team_crit.get(side, 0) + (0 if me.fainted else me.guaranteed_crit),
                battle.team_crit.get(other, 0) + (0 if foe.fainted else foe.guaranteed_crit),
            ),
        ]
    return head + _side_block(battle, side) + _side_block(battle, other)


def features(battle, side: str) -> np.ndarray:
    """side 视角的特征向量。终局时也能算（存活为 0 的一方各项为 0）。"""
    return np.asarray(features_list(battle, side), dtype=np.float32)


FEATURE_SIZE = None


def feature_size() -> int:
    global FEATURE_SIZE
    if FEATURE_SIZE is None:
        from seer.sim.battle import Battle
        from seer.sim.teams import load_teams

        teams = load_teams()
        FEATURE_SIZE = len(features(Battle.pvp(teams["sample_d"].members, teams["sample_d"].members), "p1"))
    return FEATURE_SIZE


__all__ = ["features", "feature_size"]
