# -*- coding: utf-8 -*-
"""对手配置的贝叶斯推断 + 按信念生成“确定化世界”。

可观察信息（怀旧服界面）：对手在场物种、用的技能名、每次伤害数字、是否会心/未命中、
能力等级变化、异常状态、血条比例、双方出手先后。看不到：对手体力数字、性格/学习力、
未用过的技能、未登场的精灵。

推断方法（每回合）：
1. 登场的物种进入信念（先验来自 `BuildLibrary`）；
2. 用过的技能：不含该技能的候选直接排除；
3. 伤害与先后手：把上一回合开始时的局面里对手这只换成候选配置，按记录的动作重演这一回合，
   可观察的随机结果（会心/命中/附加效果触发/同速先后）按记录强制，不可观察的
   （伤害档、连击次数、随机威力、概率增伤）分别取最低/最高，得到伤害区间 [lo, hi]；
   观测伤害落在区间内的似然取 1/(hi-lo+1)（伤害档近似均匀），否则取很小的 EPS；
   出手顺序与记录不符也乘 EPS。

生成世界：把对手每个已登场的槽位换成按后验抽样（或取最可能）的配置，未登场的槽位换成
按先验抽到的、尚未出现过的物种。己方信息全部为真。搜索在这些世界上进行。
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Set

from seer.belief.library import BuildLibrary, default_library, species_key
from seer.engine.combatant import Combatant
from seer.engine.pet import PetProfile
from seer.engine.stages import StageSet
from seer.sim.battle import ROLLS, Battle

EPS = 1e-4
_FLAG_FOR_PROC = {
    "survive_lethal_chance": "survived",
    "low_hp_heal_chance": "low_hp_heal",
    "ohko_chance": "ohko",
    "counter_status_chance": "counter_status",
    "counter_stat_chance": "counter_buff",
    "counter_debuff_chance": "counter_debuff",
}

_TEMPLATE_CACHE: Dict[int, Combatant] = {}


def _template(profile: PetProfile) -> Combatant:
    key = id(profile)
    cached = _TEMPLATE_CACHE.get(key)
    if cached is None or cached.profile is not profile:
        cached = Combatant.from_pet(profile)
        _TEMPLATE_CACHE[key] = cached
    return cached


def swap_profile(battle: Battle, side: str, slot: int, profile: PetProfile) -> None:
    """把 battle 里 side 第 slot 只换成 profile 配置，保留可观察的对战状态（血条比例、状态、等级、PP 消耗）。"""
    old = battle.teams[side][slot]
    if old.profile is profile:
        return
    new = _template(profile).fast_copy()
    if old.fainted:
        new.hp = 0
    elif old.hp < old.max_hp:
        new.hp = max(1, min(new.max_hp, round(old.hp / old.max_hp * new.max_hp)))
    new.status, new.status_turns = old.status, old.status_turns
    new.statuses = dict(old.statuses)
    new.stages = StageSet(dict(old.stages.values))
    new.protect_turns = old.protect_turns
    new.guaranteed_crit = old.guaranteed_crit
    new.regen_turns, new.regen_fraction = old.regen_turns, old.regen_fraction
    new.mods = dict(old.mods)
    for move in new.moves:
        previous = old.move_by_name(move["name"])
        if previous is not None and previous.get("pp") is not None:
            move["pp"] = previous["pp"]
    battle.teams[side][slot] = new


class ObservedOracle:
    """按记录强制可观察的随机结果；不可观察的取 low/high 两个极端。"""

    def __init__(self, events: List[dict], mode: str):
        self.mode = mode
        self.moves: Dict[str, dict] = {}
        order = []
        for event in events:
            if event.get("type") == "move":
                self.moves.setdefault(event["user"], event)
                order.append(event["user"])
        self.first = order[0] if len(order) >= 2 else None
        self.current: Optional[str] = None
        self.crits: Dict[str, int] = {}

    def __call__(self, kind: str, info: dict):
        if info.get("user"):
            self.current = info["user"]
        side = info.get("user") or self.current
        event = self.moves.get(side) or {}
        high = self.mode == "high"
        if kind == "speed_tie_p1_first":
            return None if self.first is None else self.first == "p1"
        if kind == "hit":
            return bool(event.get("hit", True))
        if kind == "crit":
            if not event.get("crit"):
                return False
            count = self.crits.get(side, 0)
            self.crits[side] = count + 1
            return True if high else count == 0
        if kind == "roll":
            return ROLLS[-1] if high else ROLLS[0]
        if kind in ("hit_count", "random_power") or ("low" in info and "high" in info):
            return info["high"] if high else info["low"]
        if kind == "damage_multiplier":
            return high
        if kind == "status":
            return bool(event.get("status_applied"))
        if kind == "stat_change":
            if float(info.get("prob", 1.0)) >= 1.0:
                return True
            return info.get("stat") in (event.get("stat_procs") or [])
        if kind in _FLAG_FOR_PROC:
            return bool(event.get(_FLAG_FOR_PROC[kind]))
        return False


def _move_events(events: List[dict]) -> List[dict]:
    return [e for e in events if e.get("type") == "move"]


def _sequence_consistent(observed: List[dict], low: List[dict], high: List[dict]) -> bool:
    """出手序列是否相符。伤害取最低档时可能打不倒、取最高档时可能提前打倒，
    所以只要求：观测序列是低档序列的前缀，且高档序列是观测序列的前缀（或相反）。"""

    def seq(events):
        return [(e["user"], e["move"]) for e in events]

    obs, lo, hi = seq(observed), seq(low), seq(high)

    def prefix(a, b):
        return b[: len(a)] == a

    return (prefix(obs, lo) and prefix(hi, obs)) or (prefix(obs, hi) and prefix(lo, obs))


def turn_likelihood(pre: Battle, turn: dict, side: str, slot: int, profile: PetProfile, others: Dict[int, PetProfile]) -> float:
    """对手第 slot 只为 profile 配置时，观测到这一回合的似然（相对值）。"""
    opp = "p2" if side == "p1" else "p1"
    observed = _move_events(turn.get("events", []))
    sims: Dict[str, List[dict]] = {}
    for mode in ("low", "high"):
        world = pre.clone()
        for other_slot, other_profile in others.items():
            if other_slot != slot:
                swap_profile(world, opp, other_slot, other_profile)
        swap_profile(world, opp, slot, profile)
        world.oracle = ObservedOracle(turn.get("events", []), mode)
        try:
            sims[mode] = _move_events(world.step(turn["actions"]["p1"], turn["actions"]["p2"]))
        except ValueError:
            return EPS * EPS
    low, high = sims["low"], sims["high"]
    likelihood = 1.0
    if not _sequence_consistent(observed, low, high):
        likelihood *= EPS
    for index, obs in enumerate(observed):
        if index >= len(low) or low[index]["user"] != obs["user"]:
            continue
        lo = int(low[index].get("damage") or 0)
        hi_event = high[index] if index < len(high) and high[index]["user"] == obs["user"] else None
        hi = int(hi_event.get("damage") or 0) if hi_event else math.ceil(lo * ROLLS[-1] / ROLLS[0])
        lo, hi = min(lo, hi), max(lo, hi)
        value = int(obs.get("damage") or 0)
        if lo == hi == value == 0:
            continue
        width = hi - lo + 1
        likelihood *= (1.0 / width) if lo - 1 <= value <= hi + 1 else EPS / width
    return likelihood


_STEM_CACHE: Dict[tuple, Optional[str]] = {}


def _profile_signature(profile: PetProfile) -> tuple:
    return (
        species_key(profile),
        profile.nature,
        tuple(sorted((k, int(v)) for k, v in profile.evs.items())),
        tuple(m["name"] for m in profile.moves),
    )


def stem_of(profile: PetProfile, library: BuildLibrary) -> Optional[str]:
    """一个配置在先验库里属于哪个存档（变体也归到所属存档）。"""
    signature = _profile_signature(profile)
    key = (id(library), signature)
    if key not in _STEM_CACHE:
        found = None
        for cand in library.candidates(species_key(profile)):
            if _profile_signature(cand.profile) == signature:
                found = cand.key
                break
        _STEM_CACHE[key] = found
    return _STEM_CACHE[key]


class BeliefTracker:
    """一方视角下对手配置的后验。每次决策前调用 `observe(battle)`（只读取可观察信息）。"""

    def __init__(self, side: str, library: Optional[BuildLibrary] = None, *, infer: bool = True, team_prior=None):
        self.side = side
        self.opp = "p2" if side == "p1" else "p1"
        self.library = library or default_library()
        self.infer = infer
        #: 阵容先验（`TeamPrior`）：给了就用“阵容强度 + 对手换人行为”推断未登场的精灵，否则按物种先验独立抽
        self.team_prior = team_prior
        self.decisions: list = []
        self.posterior: Dict[str, Dict[str, float]] = {}
        self.slot_species: Dict[int, str] = {}
        self.used_moves: Dict[str, Set[str]] = {}
        self._snapshot: Optional[Battle] = None
        self._seen = 0

    # -- 更新 -------------------------------------------------------------
    def reveal(self, slot: int, species: str) -> None:
        species = str(species).lstrip("0") or "0"
        if species not in self.posterior:
            prior = self.library.prior(species)
            if not prior:
                raise KeyError(f"先验库里没有物种 {species}")
            self.posterior[species] = dict(prior)
            self.used_moves[species] = set()
        self.slot_species[slot] = species

    def _normalize(self, species: str) -> None:
        weights = self.posterior[species]
        total = sum(weights.values())
        if total <= 0:
            prior = self.library.prior(species)
            weights.update(prior)
            total = 1.0
        for key in weights:
            weights[key] /= total

    def map_profile(self, species: str) -> PetProfile:
        weights = self.posterior[species]
        key = max(weights, key=weights.get)
        return self.library.get(species, key).profile

    def observe(self, battle: Battle) -> None:
        if self._snapshot is None or len(battle.turns) < self._seen:
            self.__init__(self.side, self.library, infer=self.infer, team_prior=self.team_prior)
            self.reveal(battle.active[self.opp], species_key(battle.teams[self.opp][battle.active[self.opp]].profile))
        new_turns = battle.turns[self._seen:]
        for index, turn in enumerate(new_turns):
            self._update(turn, self._snapshot if index == 0 else None)
        self.reveal(battle.active[self.opp], species_key(battle.teams[self.opp][battle.active[self.opp]].profile))
        self._snapshot = battle.clone()
        self._seen = len(battle.turns)

    def _record_decision(self, turn: dict, pre: Battle) -> None:
        """记录对手这一回合的换人决策（留场/换人/倒下后派谁），供阵容推断用。"""
        from seer.belief.team_prior import Decision

        if pre.pending.get(self.side):
            return  # 我方也在派替补：对手不知道我方在场的是谁
        action = turn["actions"][self.opp]
        kind = action.get("kind")
        my_stem = self.team_prior.row_of(stem_of(pre.teams[self.side][pre.active[self.side]].profile, self.library))
        if my_stem is None:
            return
        active = pre.teams[self.opp][pre.active[self.opp]]
        chosen = None
        if kind in ("switch", "replace"):
            chosen = species_key(pre.teams[self.opp][int(action["slot"]) - 1].profile)
        fainted = tuple(
            species_key(pet.profile)
            for slot, pet in enumerate(pre.teams[self.opp])
            if pet.fainted and slot in self.slot_species
        )
        self.decisions.append(
            Decision(
                kind={"replace": "replace", "switch": "switch"}.get(kind, "stay"),
                opponent_active=self.team_prior.table.keys[my_stem],
                active_species=species_key(active.profile),
                chosen=chosen,
                fainted=fainted,
            )
        )

    def _update(self, turn: dict, pre: Optional[Battle]) -> None:
        events = turn.get("events", [])
        if self.team_prior is not None and pre is not None:
            self._record_decision(turn, pre)
        active = pre.active[self.opp] if pre is not None else None
        involved: List[int] = [] if active is None else [active]
        for event in events:
            if event.get("user") != self.opp:
                continue
            if event.get("type") in ("switch", "replacement", "forced_switch"):
                active = int(event["to"]) - 1
                self.reveal(active, event["species"])
                involved.append(active)
            elif event.get("type") == "move" and active is not None:
                species = self.slot_species.get(active)
                if species is None:
                    continue
                self.used_moves[species].add(event["move"])
                for key in self.posterior[species]:
                    moves = {m["name"] for m in self.library.get(species, key).profile.moves}
                    if event["move"] not in moves:
                        self.posterior[species][key] = 0.0
                self._normalize(species)
        if not self.infer or pre is None:
            return
        others = {s: self.map_profile(sp) for s, sp in self.slot_species.items()}
        for slot in dict.fromkeys(involved):
            species = self.slot_species.get(slot)
            if species is None:
                continue
            weights = self.posterior[species]
            live = [key for key, w in weights.items() if w > 0]
            if len(live) < 2:
                continue
            for key in live:
                profile = self.library.get(species, key).profile
                weights[key] *= turn_likelihood(pre, turn, self.side, slot, profile, others)
            self._normalize(species)

    # -- 生成世界 ---------------------------------------------------------
    def world(self, battle: Battle, rng: random.Random, *, sample: bool = True) -> Battle:
        """按信念确定化：已登场的按后验抽样（sample=False 取最可能），未登场的按先验抽新物种。"""
        world = battle.clone()
        taken = set(self.posterior)
        unknown = [slot for slot in range(len(world.teams[self.opp])) if slot not in self.slot_species]
        planned: List[str] = []
        if self.team_prior is not None and unknown:
            planned = self.team_prior.complete(
                list(self.posterior), len(world.teams[self.opp]), rng, decisions=self.decisions
            )
        for slot in range(len(world.teams[self.opp])):
            species = self.slot_species.get(slot)
            if species is not None:
                weights = self.posterior[species]
                if sample:
                    keys = list(weights)
                    key = rng.choices(keys, weights=[weights[k] for k in keys])[0]
                else:
                    key = max(weights, key=weights.get)
                profile = self.library.get(species, key).profile
            else:
                if planned:
                    picks = [planned.pop()]
                else:
                    picks = self.library.sample_species(rng, 1, exclude=taken)
                if not picks:
                    continue
                taken.add(picks[0])
                profile = self.library.sample_build(picks[0], rng).profile
            swap_profile(world, self.opp, slot, profile)
        return world

    def summary(self, top: int = 3) -> Dict[str, List[tuple]]:
        out = {}
        for species, weights in self.posterior.items():
            ranked = sorted(weights.items(), key=lambda kv: -kv[1])[:top]
            out[species] = [(key, round(w, 3)) for key, w in ranked]
        return out


__all__ = ["BeliefTracker", "ObservedOracle", "swap_profile", "turn_likelihood", "stem_of", "EPS"]
