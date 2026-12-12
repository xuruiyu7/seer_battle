# -*- coding: utf-8 -*-
"""技能描述解析：固定回复、闪避、多段、概率倍伤等 DP 需要的效果。"""

from __future__ import annotations

import re
from typing import Optional, Tuple


def flat_regen(move: dict) -> Optional[Tuple[int, int]]:
    text = str(move.get("effect") or "")
    match = re.search(r"(\d+)\s*回合.*?恢复\s*(\d+)\s*点体力", text)
    if match:
        return int(match.group(2)), int(match.group(1))
    return None


def dodge(move: dict) -> Optional[int]:
    text = str(move.get("effect") or "")
    match = re.search(r"(\d+)\s*回合.*?技能失效", text)
    if match:
        return int(match.group(1))
    return None


def fixed_damage(move: dict) -> Optional[int]:
    text = str(move.get("effect") or "")
    match = re.search(r"附加\s*(\d+)\s*点固定伤害", text)
    if match:
        return int(match.group(1))
    return None


def power_multiplier_chance(move: dict) -> Optional[Tuple[float, int]]:
    """解析“10%概率伤害为4倍”，返回 (概率, 倍数)；没有则 None。"""
    text = str(move.get("effect") or "")
    match = re.search(r"(\d+)%\s*(?:概率|几率)?\s*伤害为\s*(\d+)\s*倍", text)
    if match:
        return (int(match.group(1)) / 100.0, int(match.group(2)))
    return None
