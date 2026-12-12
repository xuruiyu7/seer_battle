# -*- coding: utf-8 -*-
"""战斗单位：把 PetProfile + 自定义 buff 变成可参与对战的当前状态。"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

from seer.engine.buffs import BuffRule, apply_stat_mods
from seer.engine.pet import PetProfile
from seer.engine.stages import StageSet
from seer.engine.status import default_turns, is_control, wakes_on_hit


@dataclass
class Combatant:
    profile: PetProfile
    stats: Dict[str, int]
    hp: int
    max_hp: int
    moves: list = field(default_factory=list)
    buff: Optional[BuffRule] = None
    status: str = "none"
    status_turns: int = 0
    statuses: Dict[str, int] = field(default_factory=dict)
    stages: StageSet = field(default_factory=StageSet)
    protect_turns: int = 0
    guaranteed_crit: int = 0
    regen_turns: int = 0
    regen_fraction: float = 0.0
    passives: tuple = ()
    gender: Optional[str] = None
    mods: Dict[str, object] = field(default_factory=dict)

    def _sync_primary_status(self) -> None:
        """同步主展示字段 `status`/`status_turns`（优先展示控制类状态，供旧接口/特征兼容）。"""
        if not self.statuses:
            self.status = "none"
            self.status_turns = 0
            return
        for key, turns in self.statuses.items():
            if is_control(key):
                self.status = key
                self.status_turns = turns
                return
        key, turns = next(iter(self.statuses.items()))
        self.status = key
        self.status_turns = turns

    def active_statuses(self) -> Dict[str, int]:
        """返回当前生效的全部异常状态 `{status: remaining_turns}`（兼容直接写 `pet.status` 的旧代码）。"""
        if self.statuses:
            return self.statuses
        if self.status and self.status != "none":
            return {self.status: self.status_turns}
        return {}

    def has_status(self, key: str) -> bool:
        return (key in self.statuses) or (self.status == key)

    def add_status(self, status: str, turns: int = 0) -> None:
        """叠加施加异常状态；若已存在同类状态（如再次中毒），只刷新其持续回合。"""
        if status == "none":
            self.clear_status()
            return
        if not self.statuses and self.status and self.status != "none":
            self.statuses[self.status] = self.status_turns
        self.statuses[status] = turns if turns > 0 else default_turns(status)
        self._sync_primary_status()

    def remove_status(self, status: str) -> None:
        self.statuses.pop(status, None)
        if self.statuses:
            self._sync_primary_status()
        elif self.status == status:
            self.status = "none"
            self.status_turns = 0

    def set_status(self, status: str, turns: int = 0) -> None:
        """设为单一异常状态（测试/回放用；对战内叠加请用 `add_status`）。"""
        self.statuses.clear()
        if status == "none":
            self.status = "none"
            self.status_turns = 0
            return
        self.statuses[status] = turns if turns > 0 else default_turns(status)
        self._sync_primary_status()

    def clear_status(self) -> None:
        self.statuses.clear()
        self.status = "none"
        self.status_turns = 0

    def staged(self, stat: str) -> int:
        """带能力等级修正后的数值：强化 `raw*(2+n)/2`（向下取整），弱化 `raw*2/(2+n)`（向上取整）。"""
        val = self.stats[stat] * self.stages.multiplier(stat)
        if self.stages.get(stat) < 0:
            return int(math.ceil(val))
        return int(val)

    @classmethod
    def from_pet(
        cls,
        profile: PetProfile,
        buff: Optional[BuffRule] = None,
        equipment: Iterable = (),
    ) -> "Combatant":
        from seer.engine.abilities import ability_passives
        from seer.engine.buffs import buff_for
        from seer.engine.equipment import apply_equipment
        from seer.engine.soul_seals import soul_seal_passives

        explicit_buff = buff is not None
        if not explicit_buff:
            buff = buff_for(profile.id)
        try:
            stats = profile.computed_stats()
            if explicit_buff and buff is not None:
                # 仅显式传入时叠加：面板值通常已包含 buff 的 stat_mods，自动挂载时避免重复
                stats = apply_stat_mods(stats, buff)
        except ValueError:
            # 070 雷伊这类缺种族值的个体：直接用面板实测值
            stats = dict(profile.actual_stats)
            if explicit_buff and buff is not None:
                stats = apply_stat_mods(stats, buff)
        if not explicit_buff and buff is not None and "精灵Buff" in (profile.flags or ()):
            # 面板未包含赛季主场 Buff 的数值时（如肯扎特 S8），按 buff 的 stat_mods 补上
            stats = apply_stat_mods(stats, buff)
        if equipment:
            stats = apply_equipment(stats, equipment)
        moves = [dict(move) for move in profile.moves]
        if buff is not None:
            for move in moves:
                override = buff.override_for(move["name"])
                if override and "pp" in override:
                    move["pp"] = int(override["pp"])
                    move["pp_max"] = int(override["pp"])
        max_hp = int(stats["hp"])
        return cls(
            profile=profile,
            stats=stats,
            hp=max_hp,
            max_hp=max_hp,
            moves=moves,
            buff=buff,
            passives=(tuple(buff.passives) if buff is not None else ())
            + ability_passives(profile.ability)
            + soul_seal_passives(profile.soul_seal),
        )

    def fast_copy(self) -> "Combatant":
        """搜索用的快速复制：共享只读的 profile/buff，复制对战中会变的容器。

        对战中被修改的只有 hp/状态/计数（标量）、stats、moves 里的 pp、
        stages、mods（值是标量或元组，整体替换而非原地修改），
        以及被动里的次数计数（如迷你果免疫的 `uses`，原地递减）。
        """
        clone = copy.copy(self)
        clone.stats = dict(self.stats)
        clone.moves = [dict(move) for move in self.moves]
        clone.passives = tuple(dict(passive) for passive in self.passives)
        clone.stages = StageSet(dict(self.stages.values))
        clone.statuses = dict(self.statuses)
        clone.mods = dict(self.mods)
        return clone

    @property
    def fainted(self) -> bool:
        return self.hp <= 0

    def apply_damage(self, amount: int) -> int:
        """扣血并返回实际扣掉的数值（不会低于 0）；睡眠受任意伤害立刻解除。"""
        if amount < 0:
            raise ValueError("伤害不能为负")
        dealt = min(amount, self.hp)
        self.hp -= dealt
        if dealt > 0:
            for st in list(self.active_statuses()):
                if wakes_on_hit(st):
                    self.remove_status(st)
        return dealt

    def heal(self, amount: int) -> int:
        if amount < 0:
            raise ValueError("回复量不能为负")
        if self.mods.get("heal_inversion"):
            # 治疗反转：回复量改为等量伤害
            return -self.apply_damage(int(amount))
        healed = min(amount, self.max_hp - self.hp)
        self.hp += healed
        return healed

    def move_by_name(self, name: str) -> Optional[dict]:
        for move in self.moves:
            if move.get("name") == name:
                return move
        return None

    def priority_of(self, move_name: str) -> int:
        """先制等级：buff 覆盖优先，其次技能自带 priority。"""
        if self.buff is not None:
            override = self.buff.override_for(move_name)
            if override and "priority" in override:
                return int(override["priority"])
        move = self.move_by_name(move_name) or {}
        return int(move.get("priority", 0))


__all__ = ["Combatant"]
