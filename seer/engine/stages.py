# -*- coding: utf-8 -*-
"""能力等级（+6..-6）。

倍率直接复用 `damage_model.stage_multiplier`，保证与参考实现一致：
+1 → 1.5×、-1 → 2/3×、+6 → 4×、-6 → 0.25×。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict

from seer.engine import paths  # noqa: F401
from damage_model import stage_multiplier

STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe", "acc")
#: 可被能力等级影响的项目（体力除外）
STAGE_KEYS = ("atk", "def", "spa", "spd", "spe", "acc")
MIN_STAGE = -6
MAX_STAGE = 6


@dataclass
class StageSet:
    """六项能力等级，默认全 0。体力没有能力等级。"""

    values: Dict[str, int] = field(
        default_factory=lambda: {key: 0 for key in STAGE_KEYS}
    )

    def get(self, stat: str) -> int:
        return self.values.get(stat, 0)

    def set(self, stat: str, stage: int) -> None:
        if stat not in STAGE_KEYS:
            raise ValueError(f"未知能力项：{stat}")
        if not MIN_STAGE <= stage <= MAX_STAGE:
            raise ValueError(f"能力等级必须在 {MIN_STAGE}..{MAX_STAGE}，收到 {stage}")
        self.values[stat] = stage

    def reset(self) -> None:
        for key in STAGE_KEYS:
            self.values[key] = 0

    def multiplier(self, stat: str) -> Fraction:
        return stage_multiplier(self.get(stat))

    def as_dict(self) -> Dict[str, int]:
        return dict(self.values)


def accuracy_multiplier(stage: int) -> float:
    """命中等级修正（怀旧服规则）：
    - 正等级与其他属性强化一致：(2 + n) / 2（+1→1.5, +2→2.0, ..., +6→4.0），最终命中率在战斗内封顶 100%；
    - 负等级：-1→85%, -2→70%, -3→55%, -4→45%, -5→35%, -6→25%。
    """
    if stage >= 0:
        return (2 + stage) / 2.0
    level = -stage
    reduction = 0.15 * min(3, level) + 0.10 * max(0, level - 3)
    return max(0.0, 1.0 - reduction)


__all__ = [
    "StageSet",
    "STAT_KEYS",
    "STAGE_KEYS",
    "MIN_STAGE",
    "MAX_STAGE",
    "accuracy_multiplier",
]
