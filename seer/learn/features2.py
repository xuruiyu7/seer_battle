# -*- coding: utf-8 -*-
"""特征 v2 = v1 + 全队对位覆盖（用预先算好的 1v1 对位表，查表很快）。

v1 只细看在场双方 + 替补对对方在场的粗略对拼；看不到“我这几只能不能处理对面剩下那几只”
（用户：4 火处理不了 2 只以上水系）。v2 加：
- 覆盖：对方每只存活精灵，我方存活精灵里最好/次好应对的胜率（按双方血量比例修正），取平均和最差；
- 双向各算一遍；对位表查不到的精灵（不在库里）按 0.5。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from seer.learn.features import features_list as features_v1_list

_ROW: Dict[tuple, Optional[int]] = {}
_ROW_BY_ID: Dict[int, tuple] = {}
_TABLE = None
_TABLE_LIST = None


def _table():
    global _TABLE, _TABLE_LIST
    if _TABLE is None:
        from seer.belief.team_prior import MatchupTable

        _TABLE = MatchupTable.load()
        _TABLE_LIST = _TABLE.matrix.tolist()
    return _TABLE


def _row(profile) -> Optional[int]:
    pid = id(profile)
    fast = _ROW_BY_ID.get(pid)
    if fast is not None and fast[0] is profile:
        return fast[1]
    key = (profile.id, profile.nature, tuple(sorted((k, int(v)) for k, v in profile.evs.items())),
           tuple(m["name"] for m in profile.moves))
    if key not in _ROW:
        from seer.belief.library import base_stem, merged_library
        from seer.belief.tracker import stem_of

        table = _table()
        stem = stem_of(profile, merged_library())
        row = table.index.get(base_stem(stem)) if stem else None
        if row is None:
            # 变体不在库里：退回同物种的代表配置
            species = str(profile.id).lstrip("0") or "0"
            cands = merged_library().candidates(species)
            if cands:
                row = table.index.get(base_stem(merged_library().most_likely(species).key))
        _ROW[key] = row
    row = _ROW[key]
    if len(_ROW_BY_ID) > 10_000:
        _ROW_BY_ID.clear()
    _ROW_BY_ID[pid] = (profile, row)
    return row


def _coverage(battle, side: str) -> List[float]:
    if _TABLE_LIST is None:
        _table()
    table = _TABLE_LIST
    other = "p2" if side == "p1" else "p1"
    mine = [p for p in battle.teams[side] if not p.fainted]
    theirs = [p for p in battle.teams[other] if not p.fainted]
    if not mine or not theirs:
        return [0.0, 0.0, 0.0, 0.0]
    mine_info = [(_row(p.profile), p.hp / p.max_hp) for p in mine]
    best_sum = 0.0
    best_min = 1.0
    second_sum = 0.0
    weak_count = 0
    for foe in theirs:
        rf = _row(foe.profile)
        hp_foe = foe.hp / foe.max_hp
        b1 = -1.0
        b2 = 0.0
        for rp, hp_me in mine_info:
            base = 0.5 if rf is None or rp is None else table[rp][rf]
            s = base + 0.5 * (hp_me - hp_foe)
            if s < 0.0:
                s = 0.0
            elif s > 1.0:
                s = 1.0
            if s >= b1:
                b2 = b1 if b1 >= 0.0 else 0.0
                b1 = s
            elif s > b2:
                b2 = s
        if b1 < 0.0:
            b1 = 0.0
        best_sum += b1
        if b1 < best_min:
            best_min = b1
        second_sum += b2
        if b1 < 0.4:
            weak_count += 1
    n = len(theirs)
    return [best_sum / n, best_min, second_sum / n, weak_count / n]


def features_list(battle, side: str) -> List[float]:
    other = "p2" if side == "p1" else "p1"
    return features_v1_list(battle, side) + _coverage(battle, side) + _coverage(battle, other)


def features(battle, side: str) -> np.ndarray:
    return np.asarray(features_list(battle, side), dtype=np.float32)


__all__ = ["features", "features_list"]
