# -*- coding: utf-8 -*-
"""魂印（怀旧服 PvP 只有盖亚有，用户确认 2026-11-29）。

精灵 YAML 里写 `soul_seal: <名称>` 即挂载对应被动。目前只实现用户描述过的一个：

- 攻击固伤30：攻击技能命中后额外造成 30 点固定伤害（盖亚常带）。

待确认（见 docs/mechanics_checklist.md A9）：是每个技能 +30 还是多段每段 +30；
是否受减伤/免疫/保护影响。当前实现：每次攻击技能命中（未被保护挡下）后，
在伤害修正管线之后额外加 30（不受减伤影响），多段只加一次。
盖亚的另外两个魂印效果未知，暂不实现。
"""

from __future__ import annotations

from typing import Dict, Tuple

SOUL_SEALS: Dict[str, Tuple[dict, ...]] = {
    "攻击固伤30": ({"kind": "attack_flat_damage", "value": 30},),
}


def soul_seal_passives(name: str) -> Tuple[dict, ...]:
    if not name:
        return ()
    if name not in SOUL_SEALS:
        raise ValueError(f"未知魂印：{name}（已实现：{sorted(SOUL_SEALS)}）")
    return tuple(dict(passive) for passive in SOUL_SEALS[name])


__all__ = ["SOUL_SEALS", "soul_seal_passives"]
