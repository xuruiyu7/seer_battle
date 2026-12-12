# -*- coding: utf-8 -*-
"""规则引擎（P0 最小骨架）。

模块分工：

- `paths`   ：把 `reference/`、`tools/` 加进 sys.path（复用公式与解析器）；
- `pet`     ：`PetProfile` / `load_pet` / `load_pets`；
- `damage`  ：`move_damage` 等，默认 `GLOBAL_MULTIPLIER = 2`；
- `buffs`   ：私有服自定义 buff 的加载与 hook；
- `combatant`：`Combatant`，带当前血量与 buff 修正。
"""

from seer.engine.buffs import BuffRule, apply_stat_mods, designed_rules, load_buffs
from seer.engine.combatant import Combatant
from seer.engine.damage import (
    GLOBAL_MULTIPLIER,
    distribution_summary,
    expected_damage,
    ko_probability,
    move_damage,
)
from seer.engine.pet import PetProfile, load_pet, load_pets
from seer.engine.stages import StageSet
from seer.engine.status import tick_damage
from seer.engine.types import effectiveness, load_chart, single_multiplier

__all__ = [
    "BuffRule",
    "Combatant",
    "GLOBAL_MULTIPLIER",
    "PetProfile",
    "StageSet",
    "apply_stat_mods",
    "designed_rules",
    "distribution_summary",
    "effectiveness",
    "expected_damage",
    "ko_probability",
    "load_buffs",
    "load_chart",
    "load_pet",
    "load_pets",
    "move_damage",
    "single_multiplier",
    "tick_damage",
]
