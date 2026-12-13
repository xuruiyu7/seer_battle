# -*- coding: utf-8 -*-
"""最小对战循环（支持 1v1 与 6v6 队伍、换人）。

约定（P0 骨架，后续逐步替换成完整规则）：

- 双方各 1-6 只精灵；每回合各选 move 或 switch（switch 先结算，消耗本回合）；
- 先制看 `Combatant.priority_of`，同先制比速度，同速用 RNG 决定；
- 伤害复用 `damage_for_roll`（默认 ×1；×2 只用于复现计算器）：先抽会心与 roll
  （217..255）再算伤害，日志可逐步回放；
- 属性克制查 `data/type_chart.json`；技能属性为 `"?"` 时按 1.0 处理并在事件里标出；
- 技能类别缺省按物理（`atk`/`def`），`special` 用 `spa`/`spd`；
- 命中：`accuracy` 缺省 100；小于 100 时掷骰，未命中记 `hit=false`、伤害 0；
- PP：技能 PP 为 0 不能再用；四个技能都用完时只能换人或“无操作”（pass）；
- 倒下后的替补：`auto_replace=True`（旧 1v1 工具）自动换上第一只存活精灵（forced_switch）；
  `auto_replace=False`（怀旧服 PvP 规则）倒下方在**下一回合**与对方**同时**决定
  “派谁上场 + 新精灵用什么技能”（replace 动作），双方互相看不到对方这一回合的选择；
- 回合上限（PvP 50 回合）：到上限仍未分胜负时，在场精灵当前体力数值高者胜，
  相同则面板速度低者胜，再相同判平；
- 暂不实现：状态、能力等级、道具/刻印/称号、先制换人规则细节。
"""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from seer.engine.combatant import Combatant
from seer.engine.damage import GLOBAL_MULTIPLIER, stab_multiplier
from seer.engine.effects import parse_effect
from seer.engine.pet import PetProfile
from seer.engine.stages import STAGE_KEYS, accuracy_multiplier
from seer.engine.status import (
    attack_power_multiplier,
    has_turn_range,
    heals_opponent,
    is_control,
    max_turns,
    min_turns,
    normalize_status,
    speed_multiplier,
    tick_damage,
    wakes_on_hit,
)
from seer.engine.types import effectiveness
from seer.sim.damage_pipeline import DamageContext, DamagePipeline
from damage_model import ROLLS, damage_for_roll

DATA_VERSION = "classic-2026.11"
#: 怀旧服 PvP 回合上限（用户确认 2026-11-29）
PVP_TURN_LIMIT = 50
CRIT_RATE = 1 / 16

Side = str


@dataclass(frozen=True)
class Action:
    """一个回合的动作（slot 从 1 开始）：

    - `move`：使用技能；
    - `switch`：主动换人（消耗本回合）；
    - `replace`：倒下后的替补回合专用，派第 slot 只上场并使用 move（move 为空表示上场后无操作）；
    - `pass`：无操作（只有四个技能 PP 全部用完时合法）。
    """

    kind: str
    move: Optional[str] = None
    slot: Optional[int] = None

    @classmethod
    def from_value(cls, value) -> "Action":
        if isinstance(value, Action):
            return value
        if isinstance(value, str):
            return cls(kind="move", move=value)
        if isinstance(value, dict):
            return cls(
                kind=str(value.get("kind", "move")),
                move=value.get("move"),
                slot=value.get("slot"),
            )
        raise TypeError(f"无法解析动作：{value!r}")


def sample_damage(dist: Dict[int, "Fraction"], rng: random.Random) -> int:  # noqa: F821
    """按概率分布抽一个伤害值（升序累积，避免依赖 dict 顺序）。"""
    roll = rng.random()
    cumulative = 0.0
    for damage in sorted(dist):
        cumulative += float(dist[damage])
        if roll <= cumulative:
            return damage
    return max(dist)


def _as_team(pets: Union[Combatant, "PetProfile", Sequence]) -> List[Combatant]:
    team = [pets] if isinstance(pets, (Combatant, PetProfile)) else list(pets)
    if not 1 <= len(team) <= 6:
        raise ValueError(f"队伍必须是 1-6 只，收到 {len(team)}")
    return [Combatant.from_pet(pet) if isinstance(pet, PetProfile) else pet for pet in team]


def _only_self_targets(spec: Dict) -> bool:
    """技能效果是否全部作用于自身（自我强化/回复）——这类技能不做命中判定。"""
    targets = []
    for value in spec.values():
        if isinstance(value, list):
            targets += [c.get("target") for c in value if isinstance(c, dict) and c.get("target")]
    return bool(targets) and all(t == "self" for t in targets)


class Battle:
    """对战。`p1`/`p2` 可以是单只 Combatant 或 1-6 只的列表。"""

    def __init__(
        self,
        p1: Union[Combatant, Sequence[Combatant]],
        p2: Union[Combatant, Sequence[Combatant]],
        *,
        seed: int = 0,
        battle_id: Optional[str] = None,
        data_version: str = DATA_VERSION,
        ignore_pp: bool = False,
        auto_replace: bool = True,
        turn_limit: Optional[int] = None,
    ) -> None:
        """`auto_replace=False`：怀旧服 PvP 替补规则（见文件头）；倒下方下一回合的合法动作
        只有 replace。`turn_limit`：回合上限，到达后按体力/速度判定（None 不限）。
        正式 PvP 设置用 `Battle.pvp(...)`。"""
        self.ignore_pp = ignore_pp
        self.auto_replace = auto_replace
        self.turn_limit = turn_limit
        #: 随机结果钩子：oracle(kind, info) 返回非 None 时强制该次随机结果（回放/搜索用）。
        self.oracle = None
        self._templates = (
            copy.deepcopy(_as_team(p1)),
            copy.deepcopy(_as_team(p2)),
        )
        self.seed = seed
        self.battle_id = battle_id or f"sim-{seed:06d}"
        self.data_version = data_version
        self.reset()

    @classmethod
    def pvp(cls, p1, p2, *, seed: int = 0, **kwargs) -> "Battle":
        """怀旧服 PvP 规则：倒下方与对方同时决定替补+技能，50 回合上限。"""
        kwargs.setdefault("auto_replace", False)
        kwargs.setdefault("turn_limit", PVP_TURN_LIMIT)
        return cls(p1, p2, seed=seed, **kwargs)

    # -- 生命周期 ---------------------------------------------------------
    def reset(self) -> "Battle":
        self.teams: Dict[Side, List[Combatant]] = {
            "p1": copy.deepcopy(self._templates[0]),
            "p2": copy.deepcopy(self._templates[1]),
        }
        self.active: Dict[Side, int] = {"p1": 0, "p2": 0}
        self.rng = random.Random(self.seed)
        self.turn = 0
        self.turns: List[dict] = []
        self.result: Optional[dict] = None
        self.fields: List[dict] = []
        self.pending: Dict[Side, bool] = {"p1": False, "p2": False}
        #: 队伍层面的效果：剩余“必定致命一击”的攻击技能次数；下一只出战精灵的能力等级加成
        self.team_crit: Dict[Side, int] = {"p1": 0, "p2": 0}
        self.next_pet_stages: Dict[Side, dict] = {"p1": {}, "p2": {}}
        self.next_pet_hp_cut: Dict[Side, float] = {"p1": 0.0, "p2": 0.0}
        #: 同速出手规则：后换上场第一回合先手，同时上场第一回合随机，之后每回合 ABABAB 交替
        self.tie_first: Optional[Side] = None
        self.tie_base_turn: int = 1
        self._trigger_switch_in("p1")
        self._trigger_switch_in("p2")
        return self

    def clone(self) -> "Battle":
        """快速复制当前局面（搜索用）。

        `_templates` 只在 reset 时被深拷贝读取，可以共享；回合日志条目追加后不再修改，
        浅拷贝列表即可；场地条目的 duration 会原地递减，需逐条复制。
        `deep_clone()` 保留旧的完全深拷贝，用于对照测试。
        """
        clone = copy.copy(self)
        clone.teams = {side: [pet.fast_copy() for pet in team] for side, team in self.teams.items()}
        clone.active = dict(self.active)
        clone.pending = dict(self.pending)
        clone.team_crit = dict(self.team_crit)
        clone.next_pet_stages = {side: dict(stages) for side, stages in self.next_pet_stages.items()}
        clone.next_pet_hp_cut = dict(self.next_pet_hp_cut)
        clone.rng = random.Random()
        clone.rng.setstate(self.rng.getstate())
        clone.turns = list(self.turns)
        clone.fields = [dict(field) for field in self.fields]
        clone.result = dict(self.result) if self.result is not None else None
        return clone

    def deep_clone(self) -> "Battle":
        return copy.deepcopy(self)

    # -- 随机源（全部经过这里，便于回放强制结果、搜索枚举机会节点） ---------------
    #   默认路径与直接调用 self.rng 的消耗顺序完全一致，固定 seed 的结果不变。
    def _proc(self, kind: str, prob: float, **info) -> bool:
        """概率事件（“X% 触发”、命中、会心、同速先手）。"""
        if self.oracle is not None:
            forced = self.oracle(kind, dict(info, prob=prob))
            if forced is not None:
                return bool(forced)
        return self.rng.random() < prob

    def _proc_hit(self, accuracy: float, **info) -> bool:
        """命中判定（accuracy 为百分数，<100 时才会调用）。"""
        if self.oracle is not None:
            forced = self.oracle("hit", dict(info, prob=accuracy / 100))
            if forced is not None:
                return bool(forced)
        return not (self.rng.random() * 100 >= accuracy)

    def _roll(self, **info) -> int:
        """伤害随机档（217..255）。"""
        if self.oracle is not None:
            forced = self.oracle("roll", info)
            if forced is not None:
                return int(forced)
        return self.rng.choice(ROLLS)

    def _randint(self, kind: str, low: int, high: int, **info) -> int:
        if self.oracle is not None:
            forced = self.oracle(kind, dict(info, low=low, high=high))
            if forced is not None:
                return int(forced)
        return self.rng.randint(low, high)

    # -- 查询 -------------------------------------------------------------
    @property
    def p1(self) -> Combatant:
        return self.teams["p1"][self.active["p1"]]

    @property
    def p2(self) -> Combatant:
        return self.teams["p2"][self.active["p2"]]

    @property
    def finished(self) -> bool:
        return self.result is not None

    def _side(self, side: Side) -> Combatant:
        return self.teams[side][self.active[side]]

    def _opponent(self, side: Side) -> Side:
        return "p2" if side == "p1" else "p1"

    def _alive_slots(self, side: Side) -> List[int]:
        return [i for i, pet in enumerate(self.teams[side]) if not pet.fainted]

    def pending_replacement(self) -> List[Side]:
        """本回合需要派替补的一方（auto_replace=False 时，上回合有精灵倒下）。"""
        return [side for side in ("p1", "p2") if self.pending.get(side)]

    def decision_sides(self) -> List[Side]:
        """需要做决定的一方：未结束时总是双方同时（替补回合也是同时决定）。"""
        if self.finished:
            return []
        return ["p1", "p2"]

    def _usable_moves(self, pet: Combatant) -> List[str]:
        if self.ignore_pp:
            return [move["name"] for move in pet.moves]
        return [move["name"] for move in pet.moves if move.get("pp") is None or int(move["pp"]) > 0]

    def legal_actions(self, side: Side) -> List[dict]:
        """当前可执行的动作。

        - 替补回合（上回合倒下）：每只存活精灵 × 它可用的技能，组成 replace 动作；
          该精灵技能全空时为“上场后无操作”（replace 不带 move）；
        - 平时：PP>0 的技能 + 可换上的替补；技能全空时多一个 pass（无操作）。
        """
        if self.pending.get(side):
            actions: List[dict] = []
            for index in self._alive_slots(side):
                moves = self._usable_moves(self.teams[side][index])
                if moves:
                    actions.extend({"kind": "replace", "slot": index + 1, "move": name} for name in moves)
                else:
                    actions.append({"kind": "replace", "slot": index + 1})
            return actions
        pet = self._side(side)
        actions = [{"kind": "move", "move": name} for name in self._usable_moves(pet)]
        has_move = bool(actions)
        for index, other in enumerate(self.teams[side]):
            if index != self.active[side] and not other.fainted:
                actions.append({"kind": "switch", "slot": index + 1})
        if not has_move:
            actions.append({"kind": "pass"})
        return actions

    def observe(self) -> dict:
        return {
            "turn": self.turn,
            "finished": self.finished,
            "p1": self._side_state("p1"),
            "p2": self._side_state("p2"),
        }

    def _side_state(self, side: Side) -> dict:
        active = self._side(side)
        state = {
            "species": active.profile.id,
            "hp": {"max": active.max_hp, "current": active.hp},
            "status": active.status,
            "stages": active.stages.as_dict(),
            "fainted": active.fainted,
            "active": self.active[side] + 1,
        }
        state["team"] = [
            {
                "species": pet.profile.id,
                "hp": pet.hp,
                "max_hp": pet.max_hp,
                "fainted": pet.fainted,
            }
            for pet in self.teams[side]
        ]
        return state

    # -- 主循环 -----------------------------------------------------------
    def step(self, p1_action, p2_action) -> List[dict]:
        if self.finished:
            raise RuntimeError("对局已结束，不能再 step；需要继续请先 reset()")
        actions = {
            "p1": Action.from_value(p1_action),
            "p2": Action.from_value(p2_action),
        }
        logged = dict(actions)
        for side, action in actions.items():
            if action.kind not in ("move", "switch", "replace", "pass"):
                raise ValueError(f"{side} 的动作类型不合法：{action.kind}")
            if action.kind == "move" and not action.move:
                raise ValueError(f"{side} 的 move 动作缺少技能名")
            if self.pending.get(side) and action.kind != "replace":
                raise ValueError(f"{side} 上回合精灵倒下，本回合必须是 replace（派替补+技能）")
            if action.kind == "replace" and not self.pending.get(side):
                raise ValueError(f"{side} 没有倒下的精灵，不能 replace")
            if action.kind == "move" and not self.ignore_pp:
                # 选招时 PP 已经是 0 → 非法（同回合中途被被动耗光的，到出招时再按失败处理）
                chosen = self._side(side).move_by_name(action.move)
                if chosen is not None and chosen.get("pp") is not None and int(chosen["pp"]) <= 0:
                    others = any(int(m.get("pp") or 0) > 0 for m in self._side(side).moves) or bool(
                        [i for i, pet in enumerate(self.teams[side]) if i != self.active[side] and not pet.fainted]
                    )
                    if others:
                        raise ValueError(f"{side} 的技能 {action.move} 已经没有 PP")

        self.turn += 1
        events: List[dict] = []

        # 0) 替补上场（倒下方本回合的选择，双方都选完后再结算登场效果），再按其技能参与本回合
        replaced = [side for side in ("p1", "p2") if actions[side].kind == "replace"]
        for side in replaced:
            events.append(self._replace_in(side, actions[side].slot))
        for side in replaced:
            self._trigger_switch_in(side)
            move = actions[side].move
            actions[side] = Action(kind="move", move=move) if move else Action(kind="pass")
        if len(replaced) == 1:
            self.tie_first = replaced[0]
            self.tie_base_turn = self.turn
        elif len(replaced) == 2:
            self.tie_first = None
            self.tie_base_turn = self.turn

        # 1) 换人先结算（双方都换则都不挨打）
        switched: List[Side] = []
        for side in ("p1", "p2"):
            if actions[side].kind == "switch":
                switched.append(side)
                events.append(self._switch(side, actions[side].slot))
            elif actions[side].kind == "pass":
                events.append({"type": "pass", "user": side})
        if len(switched) == 1:
            self.tie_first = switched[0]
            self.tie_base_turn = self.turn + 1
        elif len(switched) == 2:
            self.tie_first = None
            self.tie_base_turn = self.turn + 1

        # 2) 攻击按先制/速度排序；目标已倒下则跳过后续动作
        movers = [side for side in ("p1", "p2") if actions[side].kind == "move"]
        if len(movers) == 2:
            order = self._order(actions["p1"].move, actions["p2"].move)
        elif len(movers) == 1:
            order = [(movers[0], actions[movers[0]].move)]
        else:
            order = []
        for order_index, (side, move_name) in enumerate(order):
            defender_side = self._opponent(side)
            if self._side(side).fainted or self._side(defender_side).fainted:
                break
            # 虚无：若对方（防御方）本回合先手使用攻击技能，则我方技能失效
            if order_index == 1:
                first_side, first_name = order[0]
                first_actor = self._side(first_side)
                first_move = first_actor.move_by_name(first_name)
                void_defender = self._side(defender_side)
                if (
                    first_side == defender_side
                    and void_defender.mods.get("void_turns", 0) > 0
                    and int((first_move or {}).get("power") or 0) > 0
                ):
                    void_defender.mods["void_turns"] = int(void_defender.mods["void_turns"]) - 1
                    events.append(
                        {
                            "type": "voided",
                            "user": side,
                            "by": defender_side,
                            "turns_left": void_defender.mods["void_turns"],
                        }
                    )
                    continue
            actor = self._side(side)
            skip = self._check_skip(side, actor)
            if skip is not None:
                events.append(skip)
                continue
            defender = self._side(defender_side)
            events.append(
                self._use_move(
                    side, actor, defender, move_name, is_first=(order_index == 0)
                )
            )
            if defender.fainted:
                break

        # 回合结束：异常持续扣血/寄生吸血 → 持续回复 → buff 场地/每回合效果 → 倒下换人
        events.extend(self._end_turn_status_ticks())
        events.extend(self._regen_ticks())
        events.extend(self._buff_ticks())
        events.extend(self._resolve_faints())

        entry = {
            "turn": self.turn,
            "actions": {
                "p1": self._action_log(logged["p1"]),
                "p2": self._action_log(logged["p2"]),
            },
            "events": events,
            "state_after": {
                "p1": {
                    "hp": {"max": self.p1.max_hp, "current": self.p1.hp},
                    "status": self.p1.status,
                    "stages": self.p1.stages.as_dict(),
                    "active": self.active["p1"] + 1,
                },
                "p2": {
                    "hp": {"max": self.p2.max_hp, "current": self.p2.hp},
                    "status": self.p2.status,
                    "stages": self.p2.stages.as_dict(),
                    "active": self.active["p2"] + 1,
                },
            },
        }
        self.turns.append(entry)
        self._check_result()
        self._check_timeout()
        if self.result is not None and self.result.get("reason") == "timeout":
            events.append({"type": "timeout", **self.result})
        return events

    @staticmethod
    def _action_log(action: Action) -> dict:
        if action.kind == "switch":
            return {"kind": "switch", "slot": action.slot}
        if action.kind == "replace":
            return {"kind": "replace", "slot": action.slot, "move": action.move}
        if action.kind == "pass":
            return {"kind": "pass"}
        return {"kind": "move", "move": action.move}

    def _crit_rate(self, actor: Combatant, move_type: str) -> float:
        """暴击率被动覆盖：如“全部攻击技能暴击率 100%”。"""
        rate = CRIT_RATE
        bonus = actor.mods.get("crit_bonus")
        if bonus:
            rate += float(bonus[0])
        for passive in actor.passives:
            if passive.get("kind") == "crit_bonus":
                rate += float(passive.get("value", 0.0))
            if passive.get("kind") != "crit_rate_override":
                continue
            scope = passive.get("scope", "all_attacks")
            if scope not in ("all_attacks", "all", move_type):
                continue
            rate = float(passive.get("value", rate))
        return rate

    def _apply_reduction(self, attacker: Combatant, defender: Combatant, damage: int) -> int:
        """减伤被动：如“面对雄性精灵时获得 40% 减伤”。"""
        for passive in defender.passives:
            if passive.get("kind") != "damage_reduction":
                continue
            condition = passive.get("condition") or {}
            wanted = condition.get("opponent_gender")
            if wanted and attacker.gender != wanted:
                continue
            damage = int(damage * (1 - float(passive.get("value", 0))))
        return max(0, damage)

    def _apply_immunity(self, defender: Combatant, move_type: str, damage: int) -> int:
        """首个非本系伤害免疫（迷你果）：只挡第一次，之后失效。"""
        if damage <= 0:
            return damage
        if stab_multiplier(move_type, defender.profile.types) > 1.0:
            return damage
        for passive in defender.passives:
            if passive.get("kind") != "first_non_stab_immunity":
                continue
            uses = int(passive.get("uses", 1))
            if uses > 0:
                passive["uses"] = uses - 1
                return 0
        return damage

    def _run_damage_pipeline(self, actor, defender, move_type, category, total, spec):
        """按 11 个阶段修正伤害（顺序即机制）。"""
        ctx = DamageContext(
            attacker=actor,
            defender=defender,
            damage=int(total),
            move_type=move_type,
            category=category,
            spec=spec,
        )
        pipeline = DamagePipeline()

        def amp(context):
            context.damage = int(context.damage * self._outgoing_multiplier(actor, move_type))

        def amp_extra(context):
            chance = context.spec.get("damage_multiplier_chance")
            if chance:
                prob, mult = chance
                if self._proc("damage_multiplier", float(prob)):
                    context.damage = int(context.damage * float(mult))

        def reduce_trait(context):
            context.damage = self._apply_reduction(actor, defender, context.damage)

        def reduce_pct(context):
            vulnerable = defender.mods.get("damage_taken_multiplier")
            if vulnerable:
                context.damage = int(context.damage * float(vulnerable[0]))

        def floor_stage(context):
            fixed = int(context.spec.get("fixed_damage", 0))
            if fixed:
                chance = float(context.spec.get("fixed_damage_chance", 1.0))
                if chance >= 1.0 or self._proc("fixed_damage", chance):
                    context.damage += fixed
            floor = int(context.spec.get("floor_damage", 0))
            if floor:
                context.damage = max(context.damage, floor)

        def cap_stage(context):
            cap = int(context.spec.get("damage_cap", 0))
            if cap:
                context.damage = min(context.damage, cap)

        def block_stage(context):
            context.damage = self._apply_immunity(defender, move_type, context.damage)

        pipeline.register("AMP", amp)
        pipeline.register("AMP_EXTRA", amp_extra)
        pipeline.register("REDUCE_TRAIT", reduce_trait)
        pipeline.register("REDUCE_PCT", reduce_pct)
        pipeline.register("FLOOR", floor_stage)
        pipeline.register("CAP", cap_stage)
        pipeline.register("BLOCK", block_stage)
        pipeline.run(ctx)
        return ctx

    def _reflect_damage(self, attacker: Combatant, defender: Combatant, damage: int) -> int:
        """反伤被动：按本次伤害比例反弹，致死档位与上限可配。"""
        total = 0
        for passive in defender.passives:
            if passive.get("kind") != "damage_reflect":
                continue
            lethal = defender.hp <= 0
            value = float(passive.get("lethal_value", passive.get("value", 0))) if lethal else float(
                passive.get("value", 0)
            )
            total += int(damage * value)
        if total <= 0:
            return 0
        if any(p.get("cap") == "self_max_hp" for p in defender.passives):
            total = min(total, defender.max_hp)
        attacker.apply_damage(total)
        return total

    def _trigger_switch_in(self, side: Side) -> None:
        """登场被动：如卡库“登场让对方攻击/特攻 -1”；以及上一只牺牲时留给“下一只出战精灵”的加成。"""
        pet = self._side(side)
        opponent = self._side(self._opponent(side))
        bonus = self.next_pet_stages.get(side) if hasattr(self, "next_pet_stages") else None
        if bonus:
            for stat, delta in bonus.items():
                pet.stages.set(stat, max(-6, min(6, pet.stages.get(stat) + int(delta))))
            self.next_pet_stages[side] = {}
        pending_crit = self.team_crit.get(side, 0) if hasattr(self, "team_crit") else 0
        if pending_crit:
            # 灵魂寄托等：只转移给下一只出战精灵；该精灵倒下或下场后 buff 随之消失
            pet.guaranteed_crit = max(pet.guaranteed_crit, pending_crit)
            self.team_crit[side] = 0
        cut = self.next_pet_hp_cut.get(side) if hasattr(self, "next_pet_hp_cut") else 0
        if cut:
            pet.max_hp = max(1, pet.max_hp - int(pet.max_hp * cut))
            pet.hp = min(pet.hp, pet.max_hp)
            self.next_pet_hp_cut[side] = 0.0
        for passive in pet.passives:
            if passive.get("kind") != "on_switch_in":
                continue
            for effect in passive.get("effects") or []:
                if effect.get("kind") != "stat_stage":
                    continue
                target = pet if effect.get("target") == "self" else opponent
                stat = effect.get("stat")
                if stat not in STAGE_KEYS:
                    continue
                if target is not pet and int(effect.get("delta", 0)) < 0 and target.mods.get("immune_stat_drop"):
                    continue
                stage = target.stages.get(stat) + int(effect.get("delta", 0))
                target.stages.set(stat, max(-6, min(6, stage)))  # 反复登场会叠到界外，按 ±6 截断

    def _outgoing_multiplier(self, actor: Combatant, move_type: str) -> float:
        """被动增伤：如“全部攻击伤害提高 30%”。"""
        multiplier = 1.0
        for passive in actor.passives:
            if passive.get("kind") == "type_damage_multiplier" and passive.get("type") == move_type:
                multiplier *= float(passive.get("value", 1.0))
            if passive.get("kind") != "damage_multiplier":
                continue
            scope = passive.get("scope", "all_attacks")
            if scope not in ("all_attacks", "all", move_type):
                continue
            multiplier *= float(passive.get("value", 1.0))
        return multiplier

    @staticmethod
    def _fraction_of(text, base) -> int:
        num, _, den = str(text or "0/1").partition("/")
        try:
            return int(int(base) * int(num) / int(den or 1))
        except (ValueError, ZeroDivisionError):
            return 0

    def _spec_from_effects(self, effects, actor: Combatant, defender: Combatant) -> dict:
        """把 buff 的 replace/add_effects 转成引擎可结算的 spec（覆盖全部已知 kind）。"""
        stat_names = {"accuracy": "acc", "命中": "acc"}
        spec: dict = {"stat": [], "unknown": []}
        for e in effects:
            kind = e.get("kind")
            if kind == "stat_stage":
                spec["stat"].append(
                    {
                        "target": e.get("target", "self"),
                        "stat": stat_names.get(e.get("stat"), e.get("stat")),
                        "delta": int(e.get("delta", 0)),
                        "chance": float(e.get("chance", 1.0)),
                    }
                )
            elif kind == "status":
                entry = {
                    "name": str(e.get("status")),
                    "chance": float(e.get("chance", 1.0)),
                    "duration": str(e.get("duration") or ""),
                }
                spec["status"] = entry
                spec.setdefault("statuses", []).append(entry)
            elif kind == "heal":
                formula = str(e.get("formula") or "")
                if formula == "opp_spe_stat":
                    spec["heal_flat"] = defender.staged("spe")
                elif formula == "self_spd * 2/5":
                    spec["heal_flat"] = int(actor.staged("spd") * 2 / 5)
                elif "value" in e:
                    spec["heal_flat"] = int(e["value"])
                elif "fraction" in e:
                    spec["heal_fraction"] = self._fraction_of(e["fraction"], actor.max_hp) / max(1, actor.max_hp)
            elif kind in ("fixed_damage", "damage"):
                spec["fixed_damage"] = int(spec.get("fixed_damage", 0)) + int(e.get("value", 0))
            elif kind == "damage_fraction_current_hp":
                spec["fixed_damage"] = int(spec.get("fixed_damage", 0)) + self._fraction_of(e.get("fraction"), defender.hp)
            elif kind == "damage_fraction_stat":
                stat = str(e.get("stat", "opp_spe"))
                base = defender.staged("spe") if stat == "opp_spe" else defender.staged(stat)
                spec["fixed_damage"] = int(spec.get("fixed_damage", 0)) + self._fraction_of(e.get("fraction"), base)
            elif kind == "self_damage_fraction_current_hp":
                spec["self_damage"] = self._fraction_of(e.get("fraction"), actor.hp)
            elif kind == "recoil_fraction_damage":
                spec["recoil_fraction"] = self._fraction_of(e.get("fraction"), 100) / 100
            elif kind == "clear_positive_stages":
                if e.get("target", "opponent") == "opponent":
                    spec["clear_opponent_stages"] = True
                else:
                    spec["clear_self_positive"] = True
            elif kind == "clear_stages":
                spec["clear_stages"] = e
            elif kind == "reduce_max_hp":
                spec["reduce_max_hp"] = int(e.get("value", 0))
            elif kind == "self_faint":
                spec["self_faint"] = True
            elif kind == "guaranteed_crit":
                spec["guaranteed_crit"] = int(e.get("duration") or 2)
            elif kind == "self_guaranteed_crit_received":
                spec["self_crit_received"] = int(e.get("duration") or 2)
            elif kind == "immune_crit_damage":
                spec["immune_crit"] = int(e.get("duration") or 2)
            elif kind == "damage_taken_multiplier":
                spec["vulnerable"] = (float(e.get("value", 1.0)), int(e.get("duration") or 1))
            elif kind == "heal_per_turn":
                spec["heal_per_turn"] = int(e.get("value", 0))
            elif kind == "priority_bonus":
                spec["priority_bonus"] = e
            elif kind == "damage_on_miss":
                spec["damage_on_miss"] = e
            elif kind == "status_on_miss":
                spec["status_on_miss"] = e
            elif kind in ("stat_stage_on_ko", "on_ko_stat_stage"):
                spec["on_ko_stat"] = e
            elif kind == "heal_on_ko":
                spec["heal_on_ko"] = e
            elif kind == "damage_both":
                spec["damage_both"] = int(e.get("value", 0))
            elif kind == "restore_pp_all":
                key = "restore_pp_eot" if e.get("timing") == "end_of_turn" else "restore_pp"
                spec[key] = int(e.get("value", 1))
            elif kind in ("copy_negative_stages", "transfer_negative_stages"):
                spec["transfer_negative"] = e
            elif kind == "immune_stat_drop":
                spec["immune_stat_drop"] = int(e.get("duration") or 1)
            elif kind == "multi_hit_by_hp_loss":
                spec["multi_hit_by_loss"] = int(e.get("per_100_hp", 1))
            elif kind == "on_crit_received":
                spec["on_crit_received"] = e
            elif kind == "heal_both":
                spec["heal_both"] = e
            elif kind == "heal_opponent":
                spec["heal_opponent"] = int(e.get("value", 0))
            elif kind == "heal_if_cleared":
                spec["heal_if_cleared"] = e
            elif kind == "field_effect":
                spec["field"] = e
            elif kind == "passive_heal_inversion":
                spec["heal_inversion"] = int(e.get("cost_pp", 0))
            elif kind == "passive_on_hit":
                spec["passive_on_hit"] = e
            else:
                spec["unknown"].append(e)
        return spec

    def _merge_spec(self, base: dict, extra: dict) -> dict:
        merged = dict(base)
        merged["stat"] = list(base.get("stat", [])) + list(extra.get("stat", []))
        if extra.get("status"):
            merged.setdefault("statuses", []).append(extra["status"])
            merged["status"] = extra["status"]
        for key in ("fixed_damage", "heal_flat", "heal_fraction", "self_damage", "recoil_fraction", "reduce_max_hp",
                    "damage_both", "heal_opponent", "restore_pp", "restore_pp_eot", "heal_per_turn", "immune_stat_drop",
                    "multi_hit_by_loss", "guaranteed_crit", "self_crit_received", "immune_crit", "team_crit"):
            if key in extra:
                merged[key] = merged.get(key, 0) + extra[key]
        for key in ("clear_opponent_stages", "clear_self_positive", "self_faint", "heal_inversion"):
            if extra.get(key):
                merged[key] = True
        for key in ("vulnerable", "priority_bonus", "damage_on_miss", "status_on_miss", "on_ko_stat",
                    "heal_on_ko", "transfer_negative", "on_crit_received", "heal_both", "heal_if_cleared",
                    "field", "passive_on_hit", "clear_stages", "statuses"):
            if key in extra:
                merged[key] = extra[key]
        if extra.get("unknown"):
            merged.setdefault("unknown", []).extend(extra["unknown"])
        return merged

    def _modify_attack_damage(self, actor: Combatant, defender: Combatant, spec: dict, category: str, total: int, event: dict) -> int:
        """技能文字里的伤害修正：按伤害比例附加、对异常目标附加、回合内附加固伤、增伤/减伤/伤害上限/反弹盾。"""
        base = total
        if spec.get("extra_damage_fraction"):
            extra = int(base * float(spec["extra_damage_fraction"]))
            total += extra
            event["extra_damage"] = extra
        bonus = spec.get("bonus_if_target_status")
        if bonus:
            try:
                wanted = normalize_status(bonus[0])
            except KeyError:
                wanted = None
            if wanted and defender.has_status(wanted):
                total += int(bonus[1])
                event["status_bonus"] = int(bonus[1])
        flat_turns = spec.get("flat_bonus_turns")
        active = actor.mods.get("flat_bonus")
        flat = int(flat_turns[0]) if flat_turns else (int(active[0]) if active else 0)
        if flat:
            total += flat
            event["turn_flat_damage"] = flat
        mult = actor.mods.get("damage_out_mult")
        if mult:
            total = int(total * float(mult[0]))
        taken = defender.mods.get(f"damage_in_{category}")
        if taken:
            total = int(total * float(taken[0]))
        cap = defender.mods.get("damage_cap")
        if cap:
            total = min(total, int(cap[0]))
        shield = defender.mods.get("shield_reflect")
        if shield:
            back = actor.apply_damage(int(total * float(shield[0])))
            event["shield_reflect"] = back
            event["shielded"] = True
            total = 0
        return total

    def _apply_text_extras(self, side: Side, actor: Combatant, defender: Combatant, spec: dict, event: dict,
                           damage: int, category: str, is_first: bool) -> None:
        """技能文字里的回合类/条件类效果（命中后结算）。持续 N 回合的效果存成 mods[(值, 回合数)]，回合结束自动递减。"""
        opponent = self._opponent(side)
        if spec.get("clear_self_negative"):
            for key in STAGE_KEYS:
                if actor.stages.get(key) < 0:
                    actor.stages.set(key, 0)
        if spec.get("flat_bonus_turns"):
            value, turns = spec["flat_bonus_turns"]
            actor.mods["flat_bonus"] = (int(value), int(turns))
        if spec.get("dot"):
            value, turns, chance = spec["dot"]
            if self._proc("dot", float(chance), user=side):
                defender.mods["dot"] = (int(value), int(turns))
                event["dot"] = int(value)
        if spec.get("evade_special"):
            actor.mods["evade_special"] = (1, int(spec["evade_special"]))
        if spec.get("opp_damage_mult"):
            value, turns = spec["opp_damage_mult"]
            defender.mods["damage_out_mult"] = (float(value), int(turns))
        if spec.get("self_damage_mult"):
            value, turns = spec["self_damage_mult"]
            actor.mods["damage_out_mult"] = (float(value), int(turns))
        if spec.get("crit_bonus"):
            value, turns = spec["crit_bonus"]
            actor.mods["crit_bonus"] = (float(value), int(turns))
        if spec.get("damage_cap"):
            value, turns = spec["damage_cap"]
            actor.mods["damage_cap"] = (int(value), int(turns))
        if spec.get("damage_in"):
            kind, value, turns = spec["damage_in"]
            actor.mods[f"damage_in_{kind}"] = (float(value), int(turns))
        if spec.get("contact_status"):
            status, chance, turns = spec["contact_status"]
            actor.mods["contact_status"] = ((status, float(chance)), int(turns))
        if spec.get("counter"):
            taken = int(actor.mods.get("taken_turn", (0, 1))[0])
            if taken > 0:
                event["countered"] = defender.apply_damage(int(taken * float(spec["counter"])))
            else:
                actor.mods["counter"] = (float(spec["counter"]), 1)
        if spec.get("shield_reflect") and is_first:
            actor.mods["shield_reflect"] = (float(spec["shield_reflect"]), 1)
        if category != "status":
            if spec.get("max_hp_fraction_damage") and not defender.fainted:
                cut = int(defender.max_hp * spec["max_hp_fraction_damage"])
                event["hp_cut"] = defender.apply_damage(cut)
            below = spec.get("stat_if_damage_below")
            if below and damage < int(below[0]):
                threshold, stat, delta = below
                actor.stages.set(stat, max(-6, min(6, actor.stages.get(stat) + int(delta))))
                event.setdefault("conditional_stat", []).append(stat)
        if spec.get("self_status") and not actor.fainted:
            status, chance = spec["self_status"]
            if self._proc("self_status", float(chance), user=side):
                try:
                    self._apply_status(actor, normalize_status(status))
                    event["self_status"] = status
                except KeyError:
                    pass
        if spec.get("next_pet_max_hp_cut") and defender.fainted:
            self.next_pet_hp_cut[opponent] = float(spec["next_pet_max_hp_cut"])
            event["next_pet_hp_cut"] = float(spec["next_pet_max_hp_cut"])

    def _apply_buff_extras(self, side: Side, actor: Combatant, defender: Combatant, spec: dict, event: dict, damage: int) -> None:
        """结算 buff 特有的状态型效果（伤害之后调用）。"""
        if spec.get("clear_self_positive"):
            for key in STAGE_KEYS:
                if actor.stages.get(key) > 0:
                    actor.stages.set(key, 0)
        clear = spec.get("clear_stages")
        cleared = bool(event.get("cleared_boosts"))
        if clear:
            targets = clear.get("target", "both")
            for key in clear.get("stats") or STAGE_KEYS:
                if targets in ("both", "self"):
                    cleared = cleared or actor.stages.get(key) != 0
                    actor.stages.set(key, 0)
                if targets in ("both", "opponent"):
                    cleared = cleared or defender.stages.get(key) != 0
                    defender.stages.set(key, 0)
        if spec.get("reduce_max_hp"):
            defender.max_hp = max(1, defender.max_hp - int(spec["reduce_max_hp"]))
            defender.hp = min(defender.hp, defender.max_hp)
            event["max_hp_reduced"] = int(spec["reduce_max_hp"])
        if spec.get("recoil_fraction") and damage:
            lost = actor.apply_damage(int(damage * float(spec["recoil_fraction"])))
            event["recoil"] = lost
        if spec.get("self_damage"):
            lost = actor.apply_damage(int(spec["self_damage"]))
            event["self_damage"] = lost
        if spec.get("damage_both"):
            value = int(spec["damage_both"])
            actor.apply_damage(value)
            defender.apply_damage(value)
            event["damage_both"] = value
        if spec.get("heal_opponent"):
            event["heal_opponent"] = self._heal(defender, int(spec["heal_opponent"]))
        if spec.get("heal_both"):
            fraction = str(spec["heal_both"].get("fraction") or "1/8")
            event["heal_both"] = [
                self._heal(actor, self._fraction_of(fraction, actor.max_hp)),
                self._heal(defender, self._fraction_of(fraction, defender.max_hp)),
            ]
        if spec.get("heal_if_cleared") and cleared:
            fraction = str(spec["heal_if_cleared"].get("fraction") or "1/2")
            event["healed"] = self._heal(actor, self._fraction_of(fraction, actor.max_hp))
        if spec.get("vulnerable"):
            value, duration = spec["vulnerable"]
            defender.mods["damage_taken_multiplier"] = (value, duration)
        if spec.get("guaranteed_crit"):
            actor.guaranteed_crit = max(actor.guaranteed_crit, int(spec["guaranteed_crit"]))
        if spec.get("team_crit"):
            self.team_crit[side] = max(self.team_crit[side], int(spec["team_crit"]))
            event["team_crit"] = self.team_crit[side]
        if spec.get("next_pet_stages"):
            self.next_pet_stages[side] = dict(spec["next_pet_stages"])
            event["next_pet_stages"] = dict(spec["next_pet_stages"])
        if spec.get("self_crit_received"):
            actor.mods["crit_received"] = int(spec["self_crit_received"])
        if spec.get("immune_crit"):
            actor.mods["immune_crit"] = int(spec["immune_crit"])
        if spec.get("heal_per_turn"):
            actor.mods["heal_per_turn"] = int(spec["heal_per_turn"])
            actor.mods["heal_per_turn_turns"] = int(spec.get("heal_per_turn_turns", 2))
        if spec.get("priority_bonus"):
            bonus = spec["priority_bonus"]
            condition = bonus.get("condition") or {}
            applies = True
            if "opponent_gender" in condition:
                gender = (defender.gender or "").lower()
                wanted = str(condition["opponent_gender"]).lower()
                applies = gender.startswith(wanted[:1]) if gender else False
            if "opponent_weak_to" in condition:
                type_names = {
                    "flying": "飞行",
                    "psychic": "超能",
                    "fire": "火",
                    "water": "水",
                    "grass": "草",
                    "electric": "电",
                    "ice": "冰",
                    "ground": "地面",
                    "rock": "岩石",
                    "ghost": "幽灵",
                    "dragon": "龙",
                    "dark": "暗影",
                    "steel": "机械",
                    "fighting": "战斗",
                    "poison": "毒",
                    "bug": "虫",
                    "normal": "普通",
                }
                applies = any(
                    effectiveness(type_names.get(t, t), defender.profile.types) > 1
                    for t in condition["opponent_weak_to"]
                )
            if applies:
                actor.mods["priority_bonus"] = (int(bonus.get("value", 0)), int(bonus.get("duration") or 1))
        if spec.get("transfer_negative"):
            for key in STAGE_KEYS:
                stage = defender.stages.get(key)
                if stage < 0:
                    actor.stages.set(key, max(-6, min(6, actor.stages.get(key) - stage)))

        if spec.get("immune_stat_drop"):
            # 回合结束会减 1：值 1 = 只保护本回合；击败对方时多延续 1 回合
            actor.mods["immune_stat_drop"] = int(spec["immune_stat_drop"]) + (1 if defender.fainted else 0)
        if spec.get("restore_pp_eot"):
            actor.mods["restore_pp_eot"] = int(actor.mods.get("restore_pp_eot", 0)) + int(spec["restore_pp_eot"])
        if spec.get("restore_pp"):
            for move in actor.moves:
                move["pp"] = min(int(move.get("pp_max") or move.get("pp") or 0), int(move.get("pp") or 0) + int(spec["restore_pp"]))
            event["pp_restored"] = True
        if spec.get("field"):
            field = spec["field"]
            self.fields.append(
                {
                    "name": str(field.get("name") or "field"),
                    "caster": side,
                    "duration": int(field.get("duration") or 1),
                    "per_turn": field.get("per_turn") or [],
                    "unsupported": str(field.get("effect") or ""),
                }
            )
        if spec.get("on_crit_received"):
            actor.mods["on_crit_received"] = spec["on_crit_received"]
        if defender.fainted:
            if spec.get("heal_on_ko"):
                fraction = str(spec["heal_on_ko"].get("fraction") or "1/6")
                event["healed"] = self._heal(actor, self._fraction_of(fraction, actor.max_hp))
            if spec.get("on_ko_stat"):
                change = spec["on_ko_stat"]
                stat = change.get("stat")
                delta = int(change.get("delta", 0))
                if stat and delta:
                    target_tag = change.get("target")
                    if target_tag == "opponent_next":
                        opp = self._opponent(side)
                        cur = self.next_pet_stages[opp]
                        cur[stat] = max(-6, min(6, int(cur.get(stat, 0)) + delta))
                        event["opponent_next_stages"] = {stat: delta}
                    elif target_tag in ("self",):
                        actor.stages.set(stat, max(-6, min(6, actor.stages.get(stat) + delta)))
                        event["on_ko_self_stages"] = {stat: delta}
                    else:
                        defender.stages.set(stat, max(-6, min(6, defender.stages.get(stat) + delta)))
        if spec.get("self_faint"):
            actor.apply_damage(actor.max_hp)
            event["self_faint"] = True

    def _power_from_formula(self, formula: str, actor: Combatant, base: int) -> int:
        """支持 custom_buffs 里出现的三种威力公式。"""
        text = formula.replace(" ", "")
        if text == "iv*5":
            return max(1, int(actor.profile.iv or 0) * 5)
        if text == "max_hp/2+iv":
            return max(1, int(actor.max_hp / 2 + int(actor.profile.iv or 0)))
        match = re.match(r"base\+min\((\d+),opp_base_spe-self_base_spe\)", text)
        if match:
            # “基础速度能力值” = 面板速度（不含能力等级，用户 2026-11-29 确认）
            cap = int(match.group(1))
            opponent = self._side("p2" if actor is self.p1 else "p1")
            return base + min(cap, max(0, int(opponent.stats["spe"]) - int(actor.stats["spe"])))
        return base

    def _apply_miss_effects(self, side: Side, actor: Combatant, defender: Combatant, spec: dict, event: dict) -> None:
        miss = spec.get("damage_on_miss")
        if miss:
            formula = str(miss.get("formula") or "")
            value = self._fraction_of(formula.replace("self_def", str(actor.staged("def"))).replace("*", "/"), 1) if "*" not in formula else 0
            if formula == "self_def * 3/5":
                value = int(actor.staged("def") * 3 / 5)
            if value:
                defender.apply_damage(value)
                event["miss_damage"] = value
                event["target_hp"] = defender.hp
        status = spec.get("status_on_miss")
        if status and self._proc("status_on_miss", float(status.get("chance", 1.0)), user=side):
            try:
                self._apply_status(defender, normalize_status(str(status.get("status"))))
            except KeyError:
                pass

    # -- 回复（奈尼芬多【药剂反噬】被动：对方回复时改为扣血，并回复自身等量体力） --
    def _side_of(self, pet: Combatant) -> Optional[Side]:
        for side, team in self.teams.items():
            if any(member is pet for member in team):
                return side
        return None

    @staticmethod
    def _heal_theft_move(thief: Combatant) -> Optional[dict]:
        if thief.buff is None or thief.fainted:
            return None
        for override in thief.buff.move_overrides:
            effects = override.get("replace_effects") or []
            if any(e.get("kind") == "passive_heal_inversion" for e in effects):
                move = thief.move_by_name(override.get("move"))
                if move is not None and int(move.get("pp") or 0) > 0:
                    return move
        return None

    def _heal(self, pet: Combatant, amount) -> int:
        """回复体力。对方在场精灵带着可用的【药剂反噬】时：消耗 1PP，这次回复变成等量扣血，
        并由它回复等量体力（返回负数表示被反转）。回满时（实际回复为 0）不触发。"""
        amount = int(amount)
        if amount <= 0 or pet.fainted:
            return pet.heal(max(0, amount))
        side = self._side_of(pet)
        if side is not None:
            thief = self._side(self._opponent(side))
            move = self._heal_theft_move(thief) if thief is not pet else None
            effective = min(amount, pet.max_hp - pet.hp)
            if move is not None and effective > 0:
                move["pp"] = int(move["pp"]) - 1
                pet.apply_damage(effective)
                thief.heal(effective)
                return -effective
        return pet.heal(amount)

    def _buff_ticks(self) -> List[dict]:
        """回合结束：场地效果、每回合回复、buff 计时递减、被动回复反转。"""
        events: List[dict] = []
        for field in list(self.fields):
            for effect in field.get("per_turn") or []:
                if effect.get("kind") != "stat_stage":
                    continue
                target_side = field["caster"] if effect.get("target") == "self" else self._opponent(field["caster"])
                target = self._side(target_side)
                if target.fainted:
                    continue
                stat = effect.get("stat")
                if stat:
                    target.stages.set(stat, max(-6, min(6, target.stages.get(stat) + int(effect.get("delta", 0)))))
            field["duration"] -= 1
            if field["duration"] <= 0:
                self.fields.remove(field)
        for side in ("p1", "p2"):
            pet = self._side(side)
            if pet.fainted:
                continue
            dot = pet.mods.get("dot")
            if dot:
                lost = pet.apply_damage(int(dot[0]))
                events.append({"type": "dot_damage", "user": side, "damage": lost, "hp": pet.hp})
                if pet.fainted:
                    continue
            if pet.mods.get("restore_pp_eot"):
                value = int(pet.mods.pop("restore_pp_eot"))
                for move in pet.moves:
                    cap = int(move.get("pp_max") or move.get("pp") or 0)
                    move["pp"] = min(cap, int(move.get("pp") or 0) + value)
                events.append({"type": "pp_restore", "user": side, "value": value})
            if pet.mods.get("heal_per_turn") and pet.mods.get("heal_per_turn_turns", 0) > 0:
                healed = self._heal(pet, int(pet.mods["heal_per_turn"]))
                pet.mods["heal_per_turn_turns"] -= 1
                events.append({"type": "buff_heal", "user": side, "healed": healed, "hp": pet.hp})
            for key in list(pet.mods):
                if isinstance(pet.mods[key], tuple):
                    value, duration = pet.mods[key]
                    if duration <= 1:
                        del pet.mods[key]
                    else:
                        pet.mods[key] = (value, duration - 1)
                elif key in ("crit_received", "immune_crit", "immune_stat_drop") and isinstance(pet.mods[key], int):
                    pet.mods[key] -= 1
                    if pet.mods[key] <= 0:
                        del pet.mods[key]
        return events

    def _passive_priority(self, side: Side, move: str) -> int:
        """被动先制：如“对中毒目标先制+1”。"""
        actor = self._side(side)
        opponent = self._side("p2" if side == "p1" else "p1")
        bonus = 0
        for passive in actor.passives:
            if passive.get("kind") != "priority_vs_status":
                continue
            condition = passive.get("condition") or {}
            if condition.get("target_status") and not opponent.has_status(condition["target_status"]):
                continue
            bonus += int(passive.get("value", 0))
        return bonus

    def _order(self, move1: str, move2: str) -> List[Tuple[Side, str]]:
        """返回 [(side, move_name)]，按先制→实际速度→怀旧服同速规则（后上场先手 / 同上场随机 / 之后 ABABAB）。"""
        def key(side: Side, move: str) -> Tuple[int, float]:
            actor = self._side(side)
            speed = actor.staged("spe") * speed_multiplier(actor.status)
            return actor.priority_of(move) + self._passive_priority(side, move), speed

        p1_key, p2_key = key("p1", move1), key("p2", move2)
        if p1_key == p2_key:
            if self.tie_first is None:
                self.tie_first = "p1" if self._proc("speed_tie_p1_first", 0.5) else "p2"
                self.tie_base_turn = self.turn
            parity = (self.turn - self.tie_base_turn) % 2
            first = self.tie_first if parity == 0 else self._opponent(self.tie_first)
        else:
            first = "p1" if p1_key > p2_key else "p2"
        if first == "p1":
            return [("p1", move1), ("p2", move2)]
        return [("p2", move2), ("p1", move1)]

    def _switch(self, side: Side, slot: Optional[int]) -> dict:
        if slot is None:
            raise ValueError(f"{side} 的 switch 动作缺少 slot")
        index = int(slot) - 1
        team = self.teams[side]
        if not 0 <= index < len(team):
            raise ValueError(f"{side} 没有第 {slot} 只精灵")
        if index == self.active[side]:
            raise ValueError(f"{side} 已经在场上了")
        if team[index].fainted:
            raise ValueError(f"{side} 第 {slot} 只已经倒下")
        old = self.active[side]
        outgoing = self._side(side)
        outgoing.stages.reset()  # 换下后能力等级、异常状态与回合类效果清零
        outgoing.clear_status()
        outgoing.protect_turns = 0
        outgoing.guaranteed_crit = 0
        outgoing.regen_turns = 0
        outgoing.regen_fraction = 0.0
        outgoing.mods.clear()
        self.active[side] = index
        self._trigger_switch_in(side)
        return {
            "type": "switch",
            "user": side,
            "from": old + 1,
            "to": index + 1,
            "species": team[index].profile.id,
        }

    def _apply_status(self, target: Combatant, key: str, duration: int = 0) -> None:
        """叠加施加异常状态；控制类 1–2 回合随机，烧伤/中毒/冻伤 1–3 回合随机（算上本回合）；同类再次触发只刷新持续时间。"""
        if duration > 0:
            target.add_status(key, duration)
            return
        if has_turn_range(key):
            lo, hi = min_turns(key), max_turns(key)
            turns = self._randint("status_turns", lo, hi, status=key) if hi > lo else hi
            target.add_status(key, turns)
            return
        target.add_status(key, 0)

    def _check_skip(self, side: Side, actor: Combatant) -> Optional[dict]:
        """控制类状态（麻痹/害怕/疲惫/睡眠/石化）：持续若干回合无法行动；多状态叠加时仅消耗控制类回合。"""
        active = actor.active_statuses()
        controls = [st for st, turns in active.items() if is_control(st) and turns > 0]
        if not controls:
            return None
        primary = controls[0]
        for st in controls:
            if st in actor.statuses:
                left = actor.statuses[st] - 1
                if left <= 0:
                    actor.statuses.pop(st, None)
                else:
                    actor.statuses[st] = left
            elif actor.status == st:
                actor.status_turns -= 1
                if actor.status_turns <= 0:
                    actor.status = "none"
                    actor.status_turns = 0
        if actor.statuses or actor.status in controls:
            actor._sync_primary_status()
        return {
            "type": "status_skip",
            "user": side,
            "status": primary,
            "reason": primary,
        }

    def _end_turn_status_ticks(self) -> List[dict]:
        """回合末结算双方异常持续扣血（中毒/烧伤/冻伤/寄生）：对手换人时照常扣血，寄生给对方当前在场精灵回血。"""
        events: List[dict] = []
        for side in ("p1", "p2"):
            pet = self._side(side)
            if pet.fainted:
                continue
            healer_side = self._opponent(side)
            for st, turns in list(pet.active_statuses().items()):
                damage = tick_damage(st, pet.max_hp)
                if damage <= 0:
                    continue
                pet.apply_damage(damage)
                event = {
                    "type": "status_damage",
                    "user": side,
                    "status": st,
                    "damage": damage,
                    "target_hp": pet.hp,
                }
                if heals_opponent(st):
                    healer_pet = self._side(healer_side)
                    if not healer_pet.fainted:
                        event["healed"] = self._heal(healer_pet, damage)
                        event["healer"] = healer_side
                events.append(event)
                if st in pet.statuses:
                    if turns > 0:
                        if turns - 1 <= 0:
                            pet.statuses.pop(st, None)
                        else:
                            pet.statuses[st] = turns - 1
                    pet._sync_primary_status()
                elif pet.status == st and pet.status_turns > 0:
                    pet.status_turns -= 1
                    if pet.status_turns <= 0:
                        pet.status = "none"
                if pet.fainted:
                    break
        return events

    def _regen_ticks(self) -> List[dict]:
        events: List[dict] = []
        for side in ("p1", "p2"):
            pet = self._side(side)
            if pet.fainted or pet.regen_turns <= 0:
                continue
            healed = self._heal(pet, int(pet.max_hp * pet.regen_fraction))
            pet.regen_turns -= 1
            events.append({"type": "regen", "user": side, "healed": healed})
        return events

    def _resolve_faints(self) -> List[dict]:
        events: List[dict] = []
        forced_sides: List[Side] = []
        for side in ("p1", "p2"):
            if not self._side(side).fainted:
                continue
            alive = self._alive_slots(side)
            if not alive:
                continue
            old = self.active[side]
            self._side(side).stages.reset()
            self._side(side).clear_status()
            self._side(side).protect_turns = 0
            self._side(side).guaranteed_crit = 0
            if not self.auto_replace:
                self.pending[side] = True
                events.append({"type": "faint_pending", "user": side, "slot": old + 1})
                continue
            forced_sides.append(side)
            self.active[side] = alive[0]
            self._trigger_switch_in(side)
            events.append(
                {
                    "type": "forced_switch",
                    "user": side,
                    "from": old + 1,
                    "to": alive[0] + 1,
                    "species": self.teams[side][alive[0]].profile.id,
                }
            )
        if len(forced_sides) == 1:
            self.tie_first = forced_sides[0]
            self.tie_base_turn = self.turn + 1
        elif len(forced_sides) == 2:
            self.tie_first = None
            self.tie_base_turn = self.turn + 1
        return events

    def _replace_in(self, side: Side, slot: Optional[int]) -> dict:
        """替补上场（不消耗回合；登场效果由调用方在双方都上场后统一结算）。"""
        if slot is None:
            raise ValueError(f"{side} 的 replace 动作缺少 slot")
        index = int(slot) - 1
        team = self.teams[side]
        if not 0 <= index < len(team) or team[index].fainted:
            raise ValueError(f"{side} 不能派出第 {slot} 只")
        old = self.active[side]
        self.active[side] = index
        self.pending[side] = False
        return {"type": "replacement", "user": side, "from": old + 1, "to": index + 1, "species": team[index].profile.id}

    def apply(self, actions: Dict[Side, object]) -> List[dict]:
        """统一推进接口（搜索/对局循环用）：{side: action}，双方同时。"""
        return self.step(actions["p1"], actions["p2"])

    def _check_timeout(self) -> None:
        """回合上限判定：在场精灵当前体力数值高者胜；相同则面板速度低者胜；再相同判平。"""
        if self.result is not None or not self.turn_limit or self.turn < self.turn_limit:
            return
        hp = {side: max(0, self._side(side).hp) for side in ("p1", "p2")}
        speed = {side: int(self._side(side).stats.get("spe", 0)) for side in ("p1", "p2")}
        if hp["p1"] != hp["p2"]:
            winner = "p1" if hp["p1"] > hp["p2"] else "p2"
        elif speed["p1"] != speed["p2"]:
            winner = "p1" if speed["p1"] < speed["p2"] else "p2"
        else:
            winner = "p1" if self._proc("timeout_tie_p1_wins", 0.5) else "p2"
        self.result = {"winner": winner, "turns": self.turn, "reason": "timeout", "hp": hp, "speed": speed}

    def _check_result(self) -> None:
        if self.result is not None:
            return
        p1_alive = bool(self._alive_slots("p1"))
        p2_alive = bool(self._alive_slots("p2"))
        if not p1_alive and not p2_alive:
            self.result = {"winner": "draw", "turns": self.turn}
        elif not p1_alive:
            self.result = {"winner": "p2", "turns": self.turn}
        elif not p2_alive:
            self.result = {"winner": "p1", "turns": self.turn}

    def _use_move(
        self,
        side: Side,
        actor: Combatant,
        defender: Combatant,
        move_name: str,
        *,
        is_first: bool = True,
    ) -> dict:
        move = actor.move_by_name(move_name)
        if move is None:
            raise ValueError(f"{side} 没有技能 {move_name}")
        pp = move.get("pp")
        if pp is not None and not self.ignore_pp:
            if int(pp) <= 0:
                # 所有技能都空且无替补时允许“挣扎”式出手（不扣 PP）
                alternatives = any(
                    int(other.get("pp") or 0) > 0 for other in actor.moves
                ) or bool(
                    [
                        index
                        for index, pet in enumerate(self.teams[side])
                        if index != self.active[side] and not pet.fainted
                    ]
                )
                if alternatives:
                    # 选招时还有 PP，但同回合先被被动消耗掉了（黑暗操控、药剂反噬）：这次出招失败
                    return {"type": "move", "user": side, "move": move_name, "hit": False, "failed": "no_pp",
                            "crit": False, "damage": 0, "roll": None, "type_mult": 1.0}
            else:
                move["pp"] = int(pp) - 1

        move_type = move.get("type")
        if move_type in (None, "", "?"):
            type_mult = 1.0  # 属性未知：先按 1 处理
        else:
            type_mult = effectiveness(move_type, defender.profile.types)
        event = {
            "type": "move",
            "user": side,
            "move": move_name,
            "hit": True,
            "crit": False,
            "damage": 0,
            "roll": None,
            "type_mult": type_mult,
        }

        spec = move.get("_spec")
        if spec is None:
            spec = parse_effect(str(move.get("effect") or ""))
            move["_spec"] = spec
        override = actor.buff.override_for(move_name) if actor.buff is not None else None
        if override and override.get("replace_effects"):
            spec = self._spec_from_effects(override["replace_effects"], actor, defender)
        if override and override.get("add_effects"):
            spec = self._merge_spec(spec, self._spec_from_effects(override["add_effects"], actor, defender))

        always_hit = bool(move.get("always_hit")) or bool(override and override.get("always_hit"))
        if always_hit:
            accuracy = 100.0
        else:
            accuracy = float(
                override.get("accuracy", move.get("accuracy", 100))
                if override
                else move.get("accuracy", 100)
            ) * accuracy_multiplier(actor.stages.get("acc"))
            for passive in actor.passives:
                if passive.get("kind") == "accuracy_bonus":
                    accuracy *= 1 + float(passive.get("value", 0.0))
            # 回避（evasion）只对攻击类技能生效：变化技/属性技不吃闪避
            attacking = str(move.get("category") or "") in ("physical", "special") and int(move.get("power") or 0) > 0
            if attacking:
                for passive in defender.passives:
                    if passive.get("kind") == "evasion":
                        accuracy *= 1 - float(passive.get("value", 0.0))
            accuracy = max(0.0, min(100.0, accuracy))
        event["accuracy"] = round(accuracy, 1)
        # 效果全部作用于自身的技能（自我强化/回复）不做命中判定
        if not _only_self_targets(spec) and accuracy < 100 and not self._proc_hit(accuracy, user=side, move=move_name):
            event["hit"] = False
            self._apply_miss_effects(side, actor, defender, spec, event)
            return event
        if str(move.get("category") or "") == "special" and defender.mods.get("evade_special"):
            event["hit"] = False
            event["evaded"] = True
            return event

        power = int(move.get("power") or 0)
        if override:
            if "power" in override:
                power = int(override["power"])
            if "power_delta" in override:
                power = max(1, power + int(override["power_delta"]))
            if "power_formula" in override:
                power = self._power_from_formula(str(override["power_formula"]), actor, power)
            condition = override.get("power_multiplier_condition")
            if condition:
                kind = condition.get("kind")
                if kind == "moved_first" and is_first:
                    power = int(power * float(condition.get("value", 1.0)))
                elif "self_hp_below" in condition and actor.hp <= float(condition["self_hp_below"]) * actor.max_hp:
                    power = int(power * float(condition.get("value", 1.0)))
        random_power = spec.get("random_power")
        if random_power:
            power = self._randint("random_power", int(random_power[0]), int(random_power[1]), user=side, move=move_name)
        ramp = spec.get("ramp_power")
        if ramp:
            key = f"ramp_{move_name}"
            count = int(actor.mods.get(key, 0))
            power = min(int(ramp[1]), power + int(ramp[0]) * count)
            for other in [k for k in actor.mods if k.startswith("ramp_") and k != key]:
                actor.mods.pop(other, None)
            actor.mods[key] = count + 1
        target_status = spec.get("power_if_target_status")
        if target_status and defender.has_status(target_status[0]):
            power = int(power * float(target_status[1]))
        for field in self.fields:
            if field.get("caster") != side:
                continue
            boost = field.get("type_boost")
            if boost and boost[0] == move_type:
                power = int(power * float(boost[1]))
        if power <= 0:
            # 属性技：先结算固定伤害（如按对方速度 1/6），再结算效果（强化/状态/回复/保护）
            fixed = int(spec.get("fixed_damage", 0))
            if fixed:
                chance = float(spec.get("fixed_damage_chance", 1.0))
                if chance < 1.0 and not self._proc("fixed_damage", chance):
                    fixed = 0
            if spec.get("sacrifice_damage"):
                low, high = spec["sacrifice_damage"]
                fixed = self._randint("sacrifice_damage", int(low), int(high), user=side, move=move_name)
                if spec.get("leave_one") and fixed >= defender.hp:
                    fixed = max(0, defender.hp - 1)  # 造成致命伤害时对手剩 1 点体力
            if fixed:
                defender.apply_damage(fixed)
                event["damage"] = fixed
                event["target_hp"] = defender.hp
            self._apply_effects(side, actor, defender, spec, event, damage=fixed)
            self._apply_text_extras(side, actor, defender, spec, event, fixed, "status", is_first)
            self._apply_buff_extras(side, actor, defender, spec, event, fixed)
            return event

        if defender.protect_turns > 0:
            defender.protect_turns -= 1
            event["protected"] = True
            return event

        if is_first and spec.get("power_if_first"):
            power = int(power * spec["power_if_first"])
        if not is_first and spec.get("power_if_last"):
            power = int(power * spec["power_if_last"])
        if defender.hp * 2 <= defender.max_hp and spec.get("power_if_target_low"):
            power = int(power * spec["power_if_target_low"])
        low = spec.get("power_if_self_low")
        if low and actor.hp * int(low[1]) < actor.max_hp * int(low[0]):
            power = int(power * float(low[2]))

        category = str(move.get("category") or "physical")
        if actor.has_status("burn"):
            # 怀旧服烧伤：双攻（物攻与特攻）攻击技能初始威力均 ×0.5
            power = max(1, int(power * attack_power_multiplier("burn")))
        if category == "special":
            atk, df = actor.staged("spa"), defender.staged("spd")
            df_key = "spd"
        else:
            atk, df = actor.staged("atk"), defender.staged("def")
            df_key = "def"
        if spec.get("pierce_boost") and defender.stages.get(df_key) > 0:
            df = defender.stats[df_key]  # 正等级视作 0，弱化保留
        ignore_pct = int(spec.get("ignore_defense_pct") or 0)
        if ignore_pct:
            df = max(1, int(df * (100 - ignore_pct) / 100))
        if spec.get("no_weakness") and type_mult < 1.0:
            type_mult = 1.0
            event["type_mult"] = type_mult
        if type_mult == 0:
            # 0× 属性免疫：不造成伤害、不消耗必暴、不触发命中后附加效果
            event["immune"] = True
            return event
        stab = stab_multiplier(move_type, actor.profile.types)

        hits = spec.get("multi_hit")
        hit_count = self._randint("hit_count", int(hits[0]), int(hits[1]), user=side, move=move_name) if hits else 1
        if spec.get("multi_hit_by_loss"):
            lost_hp = max(0, actor.max_hp - actor.hp)
            hit_count = 1 + (lost_hp // 100) * int(spec["multi_hit_by_loss"])
        crit_override = float(override.get("crit_rate", 0.0)) if override else 0.0
        total = 0
        rolls: List[int] = []
        crit_any = False
        # 必定致命一击按“攻击技能次数”消耗（多段技能每段都致命），先用队伍层面的
        forced = False
        if self.team_crit.get(side, 0) > 0:
            self.team_crit[side] -= 1
            forced = True
        elif actor.guaranteed_crit > 0:
            actor.guaranteed_crit -= 1
            forced = True
        for _ in range(hit_count):
            crit = forced or crit_override >= 1.0 or self._proc("crit", self._crit_rate(actor, move_type), user=side, move=move_name)
            if crit and defender.mods.get("immune_crit"):
                crit = False
            if defender.mods.get("crit_received"):
                crit = True
            roll = self._roll(user=side, move=move_name)
            rolls.append(roll)
            total += damage_for_roll(
                level=actor.profile.level,
                power=power,
                atk=atk,
                df=df,
                roll=roll,
                type_mult=type_mult,
                stab=stab,
                crit_mult=2 if crit else 1,
                global_multiplier=GLOBAL_MULTIPLIER,
            )
            crit_any = crit_any or crit
        ctx = self._run_damage_pipeline(actor, defender, move_type, category, total, spec)
        total = self._modify_attack_damage(actor, defender, spec, category, ctx.damage, event)
        flat = sum(int(p.get("value", 0)) for p in actor.passives if p.get("kind") == "attack_flat_damage")
        if flat and total > 0:
            # 魂印“攻击固伤”：仅当造成伤害 > 0 时额外加一次，不受减伤扣除
            total += flat
            event["flat_damage"] = flat
        was_sleeping = any(wakes_on_hit(st) for st in defender.active_statuses())
        defender.apply_damage(total)
        if was_sleeping and total > 0:
            event["woke"] = True
        if crit_any and total > 0 and not defender.fainted and defender.stages.get(df_key) > 0:
            # 怀旧服会心机制：本次会心伤害计算时对方防御强化仍生效，命中结算后清空对方对应正防御强化（物攻消物防、特攻消特防）
            defender.stages.set(df_key, 0)
            event["crit_cleared_stat"] = df_key
        if total > 0:
            defender.mods["taken_turn"] = (int(defender.mods.get("taken_turn", (0, 1))[0]) + total, 1)
            counter = defender.mods.get("counter")
            if counter and not defender.fainted:
                event["countered"] = actor.apply_damage(int(total * float(counter[0])))
            contact = defender.mods.get("contact_status")
            if contact and category == "physical" and not actor.fainted:
                status, chance = contact[0]
                if self._proc("contact_status", float(chance), user=side):
                    try:
                        self._apply_status(actor, normalize_status(status))
                        event["contact_status"] = status
                    except KeyError:
                        pass
        if defender.fainted:
            for passive in defender.passives:
                if passive.get("kind") == "survive_lethal_chance" and self._proc("survive_lethal_chance", float(passive.get("value", 0.0)), user=side):
                    defender.hp = 1
                    event["survived"] = True
                    break
        if total > 0 and not defender.fainted:
            for passive in defender.passives:
                if (
                    passive.get("kind") == "low_hp_heal_chance"
                    and defender.hp * 8 <= defender.max_hp
                    and self._proc("low_hp_heal_chance", float(passive.get("value", 0.0)), user=side)
                ):
                    if passive.get("heal") == "full":
                        self._heal(defender, defender.max_hp)
                    else:
                        self._heal(defender, max(1, defender.max_hp // 8))
                    event["low_hp_heal"] = True
            for passive in actor.passives:
                if passive.get("kind") == "ohko_chance" and self._proc("ohko_chance", float(passive.get("value", 0.0)), user=side):
                    defender.apply_damage(defender.hp)
                    event["ohko"] = True
            for passive in defender.passives:
                if passive.get("kind") == "counter_status_chance" and category == "physical" and self._proc("counter_status_chance", float(passive.get("value", 0.0)), user=side):
                    self._apply_status(actor, normalize_status(str(passive.get("status", "害怕"))))
                    event["counter_status"] = passive.get("status", "fear")
                if passive.get("kind") == "counter_stat_chance" and self._proc("counter_stat_chance", float(passive.get("value", 0.0)), user=side):
                    stat = passive.get("stat")
                    if stat:
                        defender.stages.set(stat, max(-6, min(6, defender.stages.get(stat) + int(passive.get("delta", 1)))))
                        event["counter_buff"] = stat
                if passive.get("kind") == "counter_debuff_chance" and self._proc("counter_debuff_chance", float(passive.get("value", 0.0)), user=side):
                    actor.stages.set("atk", max(-6, actor.stages.get("atk") - 1))
                    event["counter_debuff"] = True
        if total > 0 and not defender.fainted and defender.buff is not None:
            for override in defender.buff.move_overrides:
                for effect in override.get("replace_effects") or []:
                    if effect.get("kind") == "passive_on_hit" and effect.get("effect") == "set_base_atk_to_opponent_higher_atk":
                        move = defender.move_by_name(override.get("move"))
                        if move is not None and int(move.get("pp") or 0) > 0:
                            move["pp"] = int(move["pp"]) - int(effect.get("cost_pp", 1))
                            defender.stats["atk"] = max(int(actor.stats["atk"]), int(actor.stats["spa"]))
                            event["dark_control"] = defender.stats["atk"]
        reflect = self._reflect_damage(actor, defender, total)
        event.update(
            {
                "crit": crit_any,
                "damage": total,
                "roll": rolls[0] if rolls else None,
                "hits": hit_count,
                "reflect": reflect,
                "target_hp": defender.hp,
            }
        )
        # 睡眠解除已在 apply_damage 中按“任意伤害 > 0”处理
        self._apply_effects(side, actor, defender, spec, event, damage=total)
        self._apply_text_extras(side, actor, defender, spec, event, total, category, is_first)
        self._apply_buff_extras(side, actor, defender, spec, event, total)
        if crit_any and defender.mods.get("on_crit_received"):
            extra = self._spec_from_effects(defender.mods["on_crit_received"].get("effects") or [], defender, actor)
            self._apply_effects(self._opponent(side), defender, actor, extra, event, damage=0)
        # 攻击未造成伤害且自身存活 → 回满（闪光电击兔）
        if power > 0 and total == 0 and not actor.fainted:
            for passive in actor.passives:
                if passive.get("kind") == "heal_to_full_on_zero_damage":
                    actor.hp = actor.max_hp
                    event["healed_full"] = True
        return event

    def _apply_effects(
        self,
        side: Side,
        actor: Combatant,
        defender: Combatant,
        spec: dict,
        event: dict,
        *,
        damage: int,
    ) -> None:
        """结算技能附加效果（强化/弱化/异常/回复/清强化/保护）。"""
        for change in spec.get("stat", []):
            if not self._proc("stat_change", float(change.get("chance", 1.0)), user=side, stat=change.get("stat")):
                continue
            target = actor if change["target"] == "self" else defender
            if target is not actor and int(change["delta"]) < 0 and target.mods.get("immune_stat_drop"):
                event["stat_drop_blocked"] = True
                continue
            stage = target.stages.get(change["stat"]) + int(change["delta"])
            target.stages.set(change["stat"], max(-6, min(6, stage)))
            if float(change.get("chance", 1.0)) < 1.0:
                # 只记概率触发的（必定触发的不需要回放时强制）
                event.setdefault("stat_procs", []).append(change["stat"])
        status = spec.get("status")
        immune_types = set(spec.get("immune_types") or ())
        if status and immune_types & set(defender.profile.types):
            event["status_immune"] = status.get("name")   # 如“寄生种子对草系无效”
        elif status and self._proc("status", float(status.get("chance", 1.0)), user=side, status=status.get("status")):
            try:
                key = normalize_status(status["name"])
            except KeyError:
                key = None
            if key:
                self._apply_status(defender, key, int(spec.get("status_duration", 0)))
                event["status_applied"] = key
        regen = spec.get("regen")
        if regen:
            actor.regen_turns = int(regen["turns"])
            actor.regen_fraction = float(regen["fraction"])
        heal_fraction = spec.get("heal_fraction")
        if heal_fraction:
            event["healed"] = self._heal(actor, int(actor.max_hp * float(heal_fraction)))
        if spec.get("heal_flat"):
            event["healed"] = self._heal(actor, int(spec["heal_flat"]))
        if damage and spec.get("drain_fraction"):
            event["drained"] = self._heal(actor, int(damage * float(spec["drain_fraction"])))
        if spec.get("clear_opponent_stages"):
            # “消除对手能力提升/强化”：只清正等级，弱化保留
            for key in STAGE_KEYS:
                if defender.stages.get(key) > 0:
                    defender.stages.set(key, 0)
                    event["cleared_boosts"] = True
        if spec.get("clear_fields"):
            self.fields = [field for field in self.fields if field.get("caster") != self._opponent(side)]
        if spec.get("steal_stages"):
            for key in STAGE_KEYS:
                actor.stages.set(key, defender.stages.get(key))
        if spec.get("protect"):
            actor.protect_turns = int(spec["protect"])
        if spec.get("void"):
            actor.mods["void_turns"] = int(spec["void"])
        if spec.get("field_type_boost"):
            boost_type, mult, turns = spec["field_type_boost"]
            self.fields.append({"caster": side, "type_boost": (boost_type, float(mult)), "duration": int(turns)})
        if spec.get("guaranteed_crit"):
            actor.guaranteed_crit = int(spec["guaranteed_crit"])

    # -- 日志 -------------------------------------------------------------
    def to_log(self) -> dict:
        return {
            "battle_id": self.battle_id,
            "data_version": self.data_version,
            "seed": self.seed,
            "teams": {
                "p1": [
                    {"species": pet.profile.id, "set": pet.profile.build}
                    for pet in self._templates[0]
                ],
                "p2": [
                    {"species": pet.profile.id, "set": pet.profile.build}
                    for pet in self._templates[1]
                ],
            },
            "turns": self.turns,
            "result": self.result,
        }

    def write_jsonl(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(self.to_log(), ensure_ascii=False) + "\n")


__all__ = ["Action", "Battle", "sample_damage", "DATA_VERSION"]
