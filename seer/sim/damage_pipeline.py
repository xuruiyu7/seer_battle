# -*- coding: utf-8 -*-
"""伤害修正管线：把伤害拆成固定顺序的 11 个阶段。

顺序参考社区实现（simulation-battle-system，Apache-2.0）与官方口径：

    GUARD_DETECT → AMP → AMP_EXTRA → REDUCE_TRAIT → REDUCE_FLAT
    → REDUCE_PCT → FLOOR → CAP → BLOCK → DETECT → FINAL_CORRECT

每个阶段可注册多个回调，回调读/写 `ctx.damage`；阶段顺序即机制顺序。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

PHASES = (
    "GUARD_DETECT",
    "AMP",
    "AMP_EXTRA",
    "REDUCE_TRAIT",
    "REDUCE_FLAT",
    "REDUCE_PCT",
    "FLOOR",
    "CAP",
    "BLOCK",
    "DETECT",
    "FINAL_CORRECT",
)


@dataclass
class DamageContext:
    attacker: object
    defender: object
    damage: int
    move_type: str
    category: str
    spec: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


class DamagePipeline:
    """有序阶段表；每个阶段存 (owner, fn) 列表。"""

    def __init__(self) -> None:
        self._stages: Dict[str, List[Callable[[DamageContext], None]]] = {name: [] for name in PHASES}

    def register(self, phase: str, fn: Callable[[DamageContext], None]) -> "DamagePipeline":
        if phase not in self._stages:
            raise KeyError(f"未知伤害阶段：{phase}")
        self._stages[phase].append(fn)
        return self

    def run(self, ctx: DamageContext) -> int:
        for phase in PHASES:
            for fn in self._stages[phase]:
                fn(ctx)
            ctx.damage = max(0, int(ctx.damage))
        return ctx.damage


__all__ = ["PHASES", "DamageContext", "DamagePipeline"]
