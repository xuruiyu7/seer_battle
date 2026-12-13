# -*- coding: utf-8 -*-
"""人机对弈：本地网页 + 引擎。你是 p1，AI 是 p2。

    python -m seer.play.server --port 8765

页面只显示你在游戏里能看到的东西：对手在场精灵、血条（不显示数字）、能力等级、异常、
用过的技能、已登场过的精灵；伤害数字照常显示。AI 默认也不开图（`belief2`：推断你的配置）。
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

from seer.belief import rules
from seer.engine.status import load_rules
from seer.sim.battle import Battle

HERE = Path(__file__).resolve().parent
ME, AI = "p1", "p2"
STAGE_CN = {"atk": "攻击", "def": "防御", "spa": "特攻", "spd": "特防", "spe": "速度", "acc": "命中"}
_STATUS_CN = {key: (spec or {}).get("name_cn", key) for key, spec in load_rules()["status"].items()}
_STATUS_CN["none"] = ""

AI_LEVELS = {
    "belief_mcts": "策略价值 MCTS · 不开图（最强，DUCT-600）",
    "belief2n": "估值网络 · 不开图（两步 nn2pt）",
    "belief2": "两步搜索 · 不开图（推断你的配置）",
    "belief2t": "两步搜索 · 不开图 · 看威胁（实验：对 AI 整体更弱）",
    "search2": "两步搜索 · 开图（能看到你的配置）",
    "search1": "一步搜索 · 开图",
    "greedy": "贪心（最弱）",
}


def status_cn(status: str) -> str:
    return _STATUS_CN.get(status, status)


def statuses_cn(pet) -> str:
    sts = pet.active_statuses()
    if not sts:
        return ""
    return "、".join(status_cn(s) for s in sts)


ROOT = HERE.parents[1]
SAVED_TEAMS = ROOT / "data" / "teams_custom.json"
HUMAN_RECORDS = ROOT / "data" / "records" / "human"
_POOL: Optional[Dict[str, dict]] = None


def _pool_dirs():
    from seer.belief.library import META_DIR, PET_DIR

    return {"pets": PET_DIR, "meta": META_DIR}


def pool() -> Dict[str, dict]:
    """可选的全部配置：key = "pets:<文件名>"（你自己的精灵）或 "meta:<文件名>"（视频里的常见配置）。"""
    global _POOL
    if _POOL is None:
        from seer.engine.combatant import Combatant
        from seer.engine.pet import load_pet

        _POOL = {}
        for source, directory in _pool_dirs().items():
            for path in sorted(directory.glob("*.yaml")):
                profile = load_pet(path)
                try:
                    combatant = Combatant.from_pet(profile)
                    stats = combatant.stats
                except Exception:
                    continue
                species = str(profile.id).lstrip("0") or "0"
                _POOL[f"{source}:{path.stem}"] = {
                    "key": f"{source}:{path.stem}",
                    "source": source,
                    "species": species,
                    "points": rules.points(species),
                    "banned": rules.is_banned(species, profile.name),
                    "id": profile.id,
                    "name": profile.name,
                    "types": list(profile.types),
                    "nature": profile.nature,
                    "ability": profile.ability,
                    "evs": {k: int(v) for k, v in profile.evs.items() if int(v)},
                    "stats": dict(stats),
                    "moves": [Game._move_view(m, combatant) for m in profile.moves],
                }
    return _POOL


def load_profile(key: str):
    from seer.engine.pet import load_pet

    source, stem = key.split(":", 1)
    path = _pool_dirs()[source] / f"{stem}.yaml"
    if not path.exists():
        raise ValueError(f"没有这个配置：{key}")
    return load_pet(path)


def saved_teams() -> Dict[str, List[str]]:
    if SAVED_TEAMS.exists():
        return json.loads(SAVED_TEAMS.read_text(encoding="utf-8"))
    return {}


def validate_custom(keys: List[str]) -> List[str]:
    if not 1 <= len(keys) <= 6:
        raise ValueError("队伍需要 1–6 只")
    items = [pool()[k] for k in keys if k in pool()]
    if len(items) != len(keys):
        raise ValueError("有不存在的配置")
    problems = rules.check_team((item["species"], item["name"]) for item in items)
    if problems:
        raise ValueError("；".join(problems))
    return keys


def check_profiles(team, label: str):
    problems = rules.check_team((p.id, p.name) for p in team)
    if problems:
        raise ValueError(f"{label}不符合 PVP 规则：{'；'.join(problems)}")
    return team


def save_team(name: str, keys: List[str]) -> Dict[str, List[str]]:
    name = name.strip()
    if not name:
        raise ValueError("给队伍起个名字")
    teams = saved_teams()
    teams[name] = validate_custom(list(keys))
    SAVED_TEAMS.write_text(json.dumps(teams, ensure_ascii=False, indent=2), encoding="utf-8")
    return teams


def delete_team(name: str) -> Dict[str, List[str]]:
    teams = saved_teams()
    teams.pop(name, None)
    SAVED_TEAMS.write_text(json.dumps(teams, ensure_ascii=False, indent=2), encoding="utf-8")
    return teams


def team_options() -> Dict[str, str]:
    from seer.sim.teams import load_teams

    options = {}
    for name, keys in saved_teams().items():
        total = sum(pool()[k]["points"] for k in keys if k in pool())
        options[f"saved:{name}"] = f"★ {name}（{total} 分）"
    for key, team in load_teams().items():
        if rules.check_team((p.id, p.name) for p in team.members):
            continue  # 超分/带禁用精灵的样本队不再列出
        total = rules.team_points(p.id for p in team.members)
        options[f"team:{key}"] = f"{team.name}（{total} 分）"
    options["meta:random"] = "随机常见阵容（视频里的配置）"
    return options


def build_team(choice, rng: random.Random):
    """choice：配置 key 列表（自组），或 "saved:名字" / "team:样本队" / "meta:random"。"""
    if isinstance(choice, list):
        return [load_profile(k) for k in validate_custom(choice)]
    if choice.startswith("team:"):
        from seer.sim.teams import load_teams

        return check_profiles(load_teams()[choice.split(":", 1)[1]].members, "这支样本队")
    if choice.startswith("saved:"):
        keys = saved_teams().get(choice.split(":", 1)[1])
        if not keys:
            raise ValueError(f"没有保存过这支队伍：{choice}")
        return [load_profile(k) for k in validate_custom(keys)]
    if choice.startswith("team:"):
        from seer.sim.teams import load_teams

        return load_teams()[choice.split(":", 1)[1]].members
    from seer.belief.team_prior import load_team_prior

    prior = load_team_prior("meta")
    return [prior.library.sample_build(s, rng).profile for s in prior.sample_team(rng)]


def make_ai(level: str):
    """不开图的 AI 用“你的精灵 + 常见配置”合并的配置先验，以及阵容先验。"""
    from seer.arena.bots import make_bot

    if level not in ("belief_mcts", "belief_hint", "belief2", "belief2t", "belief2n", "belief2d"):
        return make_bot(level)
    from seer.belief.bots import InfoSetBot
    from seer.belief.library import merged_library
    from seer.belief.team_prior import load_team_prior

    if level == "belief_hint":
        from seer.learn.model import DEFAULT_MODEL

        # 建议专用：DUCT-600 + 根节点联合矩阵补齐 + 纳什均衡（推荐比例、每招胜率、对手预判三者自洽）
        return InfoSetBot(f"ductmx:{DEFAULT_MODEL}", infer="full", library=merged_library(),
                          team_prior=load_team_prior("all"), worlds=3, sample=True)

    if level == "belief_mcts":
        from seer.learn.model import DEFAULT_MODEL

        # 最强：Open-Loop 策略-价值 DUCT-MCTS（对 nn2pt 77% 胜率），抽 3 个信念世界平均
        return InfoSetBot(f"duct600:{DEFAULT_MODEL}", infer="full", library=merged_library(),
                          team_prior=load_team_prior("all"), worlds=3, sample=True)

    if level == "belief2d":
        from seer.arena.bots import POLICY_MODEL
        from seer.learn.model import DEFAULT_MODEL

        prefix = "nn2pt" if Path(POLICY_MODEL).exists() else "nn2r"
        # 同 belief2n，但**确定性出招**：每回合都走搜索给出的最优解，不按概率抽
        return InfoSetBot(f"{prefix}:{DEFAULT_MODEL}", infer="full", library=merged_library(),
                          team_prior=load_team_prior("all"), worlds=3, sample=False, greedy=True)
    if level == "belief2n":
        from seer.arena.bots import POLICY_MODEL
        from seer.learn.model import DEFAULT_MODEL

        prefix = "nn2pt" if Path(POLICY_MODEL).exists() else "nn2r"
        # 自对弈训练的估值网络 + 策略先验二层排序 + 平手看对手可能怎么走；抽 3 种可能配置平均
        return InfoSetBot(f"{prefix}:{DEFAULT_MODEL}", infer="full", library=merged_library(),
                          team_prior=load_team_prior("all"), worlds=3, sample=True)
    if level == "belief2t":
        # 你的配置看不全：抽 4 种可能的配置（含极速/耐久型）分别算，再把策略平均——会“赌”，而不是假设最常见配置
        return InfoSetBot("search2t", infer="full", library=merged_library(), team_prior=load_team_prior("all"),
                          worlds=4, sample=True)
    return InfoSetBot("search2", infer="full", library=merged_library(), team_prior=load_team_prior("all"))


class Game:
    def __init__(self, my_team, ai_team, level: str, seed: Optional[int] = None):
        self.seed = seed if seed is not None else random.randrange(1_000_000)
        self.choices = {"my_team": my_team, "ai_team": ai_team}
        rng = random.Random(self.seed)
        mine = build_team(my_team, rng)
        theirs = build_team(ai_team, rng)
        self.battle = Battle.pvp(mine, theirs, seed=self.seed)
        self.level = level
        self.ai = make_ai(level)
        self.hint_bot = None
        self.rng = random.Random(self.seed + 1)
        self.log: List[dict] = []
        self.ai_last: Optional[dict] = None
        self.lock = threading.Lock()

    # -- 可见信息 ---------------------------------------------------------
    def _revealed_ai_slots(self) -> set:
        seen = {0, self.battle.active[AI]}
        for turn in self.battle.turns:
            for event in turn.get("events", []):
                if event.get("user") == AI and event.get("type") in ("switch", "replacement", "forced_switch"):
                    seen.add(int(event["to"]) - 1)
        return seen

    def _used_moves(self, side: str) -> Dict[int, List[str]]:
        used: Dict[int, List[str]] = {}
        active = 0
        for turn in self.battle.turns:
            for event in turn.get("events", []):
                if event.get("user") != side:
                    continue
                if event.get("type") in ("switch", "replacement", "forced_switch"):
                    active = int(event["to"]) - 1
                elif event.get("type") == "move":
                    names = used.setdefault(active, [])
                    if event["move"] not in names:
                        names.append(event["move"])
        return used

    @staticmethod
    def _move_label(pet, move_name: str) -> str:
        pri = pet.priority_of(move_name)
        return f"{move_name}[先制{pri:+d}]" if pri else move_name

    @staticmethod
    def _describe_override_effects(effects: List[dict]) -> str:
        stat_names = {"atk": "攻击", "def": "防御", "spa": "特攻", "spd": "特防", "spe": "速度", "acc": "命中"}
        parts: List[str] = []
        for e in effects or ():
            kind = e.get("kind")
            if kind == "fixed_damage":
                parts.append(f"附加{int(e.get('value', 0))}点固定伤害")
            elif kind == "heal_on_ko":
                parts.append(f"击败对方时回复自身最大体力的{e.get('fraction', '')}")
            elif kind == "stat_stage":
                who = "自身" if e.get("target", "self") == "self" else "对手"
                st = stat_names.get(str(e.get("stat", "")), str(e.get("stat", "")))
                pct = round(float(e.get("chance", 1.0)) * 100)
                parts.append(f"{pct}%使{who}{st}{int(e.get('delta', 0)):+d}")
            elif kind == "status":
                pct = round(float(e.get("chance", 1.0)) * 100)
                parts.append(f"{pct}%令对方{status_cn(str(e.get('status', '')))}")
            elif kind == "clear_positive_stages":
                parts.append("消除对手能力提升状态")
            elif kind == "reduce_max_hp":
                parts.append(f"削减对手最大体力{int(e.get('value', 0))}")
            elif kind == "damage_fraction_current_hp":
                parts.append(f"减少对手当前体力的{e.get('fraction', '')}")
            elif kind == "recoil_fraction_damage":
                parts.append(f"自身承受伤害的{e.get('fraction', '')}")
            elif kind == "heal" and e.get("fraction"):
                parts.append(f"回复自身最大体力的{e['fraction']}")
            elif kind == "self_faint":
                parts.append("消耗自身全部体力")
            elif kind == "damage_taken_multiplier":
                parts.append(f"{int(e.get('duration', 1))}回合受到伤害×{e.get('value', 1)}")
            elif kind in ("on_ko_stat_stage", "stat_stage_on_ko"):
                who = "自身" if e.get("target") == "self" else "对方新登场精灵"
                st = stat_names.get(str(e.get("stat", "")), str(e.get("stat", "")))
                parts.append(f"击败对方时令{who}{st}{int(e.get('delta', 0)):+d}")
        return "；".join(p for p in parts if p)

    @classmethod
    def _move_view(cls, move: dict, pet=None) -> dict:
        pri = pet.priority_of(move["name"]) if pet is not None else int(move.get("priority") or 0)
        power = int(move.get("power") or 0)
        accuracy = int(move.get("accuracy") or 100)
        effect = str(move.get("effect") or "")
        ov = pet.buff.override_for(move["name"]) if (pet is not None and pet.buff is not None) else None
        if ov:
            if "power" in ov:
                power = int(ov["power"])
            if "power_delta" in ov:
                power = max(1, power + int(ov["power_delta"]))
            if "power_formula" in ov:
                formula = str(ov["power_formula"]).replace(" ", "")
                if formula == "iv*5":
                    power = max(1, int(pet.profile.iv or 0) * 5)
                elif formula == "max_hp/2+iv":
                    power = max(1, int(pet.max_hp / 2 + int(pet.profile.iv or 0)))
            if "accuracy" in ov:
                accuracy = int(ov["accuracy"])
            if ov.get("replace_effects"):
                desc = cls._describe_override_effects(ov["replace_effects"])
                if desc:
                    effect = desc
            elif ov.get("add_effects"):
                desc = cls._describe_override_effects(ov["add_effects"])
                if desc:
                    effect = f"{effect}；{desc}" if effect else desc
            if float(ov.get("crit_rate", 0)) >= 1.0 and "必定致命" not in effect:
                effect = f"必定致命一击；{effect}" if effect else "必定致命一击"
        return {
            "name": move["name"],
            "type": move.get("type"),
            "category": move.get("category"),
            "power": power,
            "accuracy": accuracy,
            "always_hit": bool(move.get("always_hit")) or bool(ov and ov.get("always_hit")),
            "pp": move.get("pp"),
            "pp_max": move.get("pp_max"),
            "priority": pri,
            "effect": effect,
        }

    def state(self) -> dict:
        b = self.battle
        my_team = []
        for slot, pet in enumerate(b.teams[ME]):
            my_team.append(
                {
                    "slot": slot + 1,
                    "name": pet.profile.name,
                    "types": list(pet.profile.types),
                    "hp": pet.hp,
                    "max_hp": pet.max_hp,
                    "status": statuses_cn(pet),
                    "fainted": pet.fainted,
                    "stats": dict(pet.stats),
                    "nature": pet.profile.nature,
                    "moves": [self._move_view(m, pet) for m in pet.moves],
                }
            )
        me_active = b.teams[ME][b.active[ME]]
        revealed = self._revealed_ai_slots()
        used = self._used_moves(AI)
        ai_team = []
        for slot, pet in enumerate(b.teams[AI]):
            if slot not in revealed:
                continue
            ai_team.append(
                {
                    "name": pet.profile.name,
                    "types": list(pet.profile.types),
                    "hp_ratio": round(pet.hp / pet.max_hp, 3),
                    "status": statuses_cn(pet),
                    "fainted": pet.fainted,
                    "active": slot == b.active[AI],
                    "seen_moves": [self._move_label(pet, name) for name in used.get(slot, [])],
                }
            )
        ai_active = b.teams[AI][b.active[AI]]
        return {
            "seed": self.seed,
            "level": self.level,
            "level_name": AI_LEVELS.get(self.level, self.level),
            "turn": b.turn,
            "turn_limit": b.turn_limit,
            "finished": b.finished,
            "result": b.result,
            "pending": {"me": bool(b.pending.get(ME)), "ai": bool(b.pending.get(AI))},
            "me": {
                "points": rules.team_points(p.profile.id for p in b.teams[ME]),
                "active": b.active[ME] + 1,
                "stages": {STAGE_CN[k]: v for k, v in me_active.stages.as_dict().items() if v},
                "team": my_team,
            },
            "ai": {
                "active_name": ai_active.profile.name,
                "stages": {STAGE_CN[k]: v for k, v in ai_active.stages.as_dict().items() if v},
                "team": ai_team,
                "unseen": len(b.teams[AI]) - len(revealed),
                "alive": sum(1 for p in b.teams[AI] if not p.fainted),
            },
            "legal": b.legal_actions(ME) if not b.finished else [],
            "log": self.log,
            "ai_last": self.ai_last,
        }

    # -- 推进 -------------------------------------------------------------
    def _action_text(self, side: str, action: dict, masked: bool) -> str:
        team = self.battle.teams[side]
        kind = action.get("kind")
        if kind == "move":
            return f"使用 {action['move']}"
        if kind == "pass":
            return "无操作"
        slot = int(action["slot"]) - 1
        name = team[slot].profile.name
        if masked and slot not in self._revealed_ai_slots():
            name = "未登场的精灵"
        text = f"换上 {name}" if kind == "switch" else f"派出 {name}"
        if kind == "replace" and action.get("move"):
            text += f" + {action['move']}"
        return text

    def _describe(self, turn: dict, pre_active: Dict[str, int]) -> List[str]:
        active_slots = dict(pre_active)
        names = {side: self.battle.teams[side][active_slots[side]].profile.name for side in (ME, AI)}
        who = {ME: "你的", AI: "AI 的"}
        lines = []
        for event in turn.get("events", []):
            side = event.get("user")
            kind = event.get("type")
            if kind in ("switch", "replacement", "forced_switch"):
                active_slots[side] = int(event["to"]) - 1
                names[side] = self.battle.teams[side][active_slots[side]].profile.name
                verb = "换上了" if kind == "switch" else "派出了"
                lines.append(f"{'你' if side == ME else 'AI '}{verb} {names[side]}")
            elif kind == "move":
                pet = self.battle.teams[side][active_slots[side]]
                move_label = self._move_label(pet, event["move"])
                text = f"{who[side]}{names[side]} 使用 {move_label}"
                if not event.get("hit", True):
                    acc = event.get("accuracy")
                    text += f"，未命中（命中率 {acc:g}%）" if acc else "，未命中"
                elif event.get("protected"):
                    text += "，被挡下了"
                elif event.get("immune"):
                    text += "，属性无效（0×）"
                elif int(event.get("damage") or 0) > 0:
                    text += f"，造成 {event['damage']} 伤害"
                    if event.get("crit"):
                        text += "（会心！）"
                    if event.get("crit_cleared_stat"):
                        stat_name = STAGE_CN.get(event["crit_cleared_stat"], event["crit_cleared_stat"])
                        text += f"，消除了对方{stat_name}强化"
                    mult = event.get("type_mult", 1.0)
                    if mult and mult > 1:
                        text += "，效果拔群"
                    elif mult and mult < 1:
                        text += "，效果不好"
                if event.get("evaded"):
                    text = f"{who[side]}{names[side]} 使用 {move_label}，被闪避（特殊攻击必定 miss）"
                if event.get("shielded"):
                    text += f"，被挡下并反弹 {event.get('shield_reflect', 0)} 伤害"
                if event.get("hp_cut"):
                    text += f"，额外削减 {event['hp_cut']} 体力"
                if event.get("countered"):
                    text += f"，反击 {event['countered']} 伤害"
                if event.get("dot"):
                    text += f"，对方每回合将受到 {event['dot']} 固定伤害"
                if event.get("self_status"):
                    text += f"，自身{event['self_status']}"
                if event.get("contact_status"):
                    text += f"，被反制{event['contact_status']}"
                if event.get("self_faint"):
                    text += "，消耗了全部体力"
                if event.get("team_crit"):
                    text += f"，下一只出战精灵接下来 {event['team_crit']} 次攻击技能必定致命一击"
                if event.get("next_pet_stages"):
                    text += "，下一只出战精灵能力提升"
                if event.get("opponent_next_stages"):
                    stat_cn = {"atk": "攻击", "def": "防御", "spa": "特攻", "spd": "特防", "spe": "速度", "acc": "命中"}
                    st_txt = "、".join(f"{stat_cn.get(k, k)}{int(v):+d}" for k, v in event["opponent_next_stages"].items())
                    text += f"，令对方下一只登场精灵{st_txt}"
                if event.get("on_ko_self_stages"):
                    stat_cn = {"atk": "攻击", "def": "防御", "spa": "特攻", "spd": "特防", "spe": "速度", "acc": "命中"}
                    st_txt = "、".join(f"{stat_cn.get(k, k)}{int(v):+d}" for k, v in event["on_ko_self_stages"].items())
                    text += f"，击败对手令自身{st_txt}"
                if event.get("status_applied"):
                    text += f"，附加了{status_cn(event['status_applied'])}"
                if event.get("healed"):
                    text += f"，回复了 {event['healed']} 体力" if side == ME else "，回复了体力"
                lines.append(text)
            elif kind == "status_skip":
                lines.append(f"{who[side]}{names[side]} 无法行动")
            elif kind == "pass":
                lines.append(f"{who[side]}{names[side]} 没有行动")
            elif kind == "dot_damage":
                lines.append(f"{who[side]}{names[side]} 受到持续伤害 {event.get('damage', '')}")
            elif kind == "status_damage":
                st_label = status_cn(event.get("status", "")) or "异常"
                line = f"{who[side]}{names[side]} 受到{st_label}伤害 {event.get('damage', '')}"
                if event.get("healed"):
                    healer = event.get("healer")
                    line += f"（{'你' if healer == ME else 'AI '}回复了 {event['healed']} 体力）" if healer == ME else "（AI 回复了体力）"
                lines.append(line)
            elif kind == "faint_pending":
                lines.append(f"{who[side]}{names[side]} 倒下了")
            elif kind == "timeout":
                lines.append("到达回合上限，按在场精灵体力判定")
        return lines

    def act(self, action: dict) -> dict:
        with self.lock:
            b = self.battle
            if b.finished:
                raise ValueError("对局已结束")
            if action not in b.legal_actions(ME):
                raise ValueError(f"不合法的动作：{action}")
            start = time.perf_counter()
            # AI 只看到行动前的局面，看不到你这回合选了什么
            if hasattr(self.ai, "policy"):
                decision = self.ai.policy(b, AI, self.rng)
                ai_action = self.rng.choices(decision["actions"], weights=decision["strategy"])[0]
            else:
                decision = None
                ai_action = self.ai(b, AI, self.rng)
            think = time.perf_counter() - start
            pre_active = dict(b.active)
            b.apply({ME: action, AI: ai_action})
            turn = b.turns[-1]
            if decision is not None:
                ranked = sorted(zip(decision["actions"], decision["strategy"]), key=lambda kv: -kv[1])
                self.ai_last = {
                    "chosen": self._action_text(AI, ai_action, masked=True),
                    "think_seconds": round(think, 2),
                    "value": round(float(decision.get("value", 0.0)), 3),
                    "options": [
                        {"text": self._action_text(AI, a, masked=True), "prob": round(p, 3)}
                        for a, p in ranked[:6]
                        if p >= 0.01
                    ],
                }
            else:
                self.ai_last = {"chosen": self._action_text(AI, ai_action, masked=True), "think_seconds": round(think, 2)}
            self.log.append({"turn": turn["turn"], "lines": self._describe(turn, pre_active)})
            if b.finished:
                winner = (b.result or {}).get("winner")
                text = {ME: "你赢了！", AI: "AI 赢了", "draw": "平局"}.get(winner, "对局结束")
                self.log.append({"turn": turn["turn"], "lines": [text]})
                self.save_record()
            return self.state()

    def save_record(self) -> Optional[Path]:
        """打完的对局存到 data/records/human/：种子 + 双方队伍 + 全部回合，能原样重建（复盘/训练用）。

        `*_team_profiles` 存的是实际出战的完整配置（性格/学习力/技能/面板）——只靠种子**不能**
        复现 AI 的随机阵容（实测四种子都对不上），所以必须把队伍本身存下来。
        """
        try:
            folder = HUMAN_RECORDS
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{self.seed}.json"
            data = {
                "seed": self.seed, "level": self.level, **self.choices,
                "my_team_names": [p.profile.name for p in self.battle.teams[ME]],
                "ai_team_names": [p.profile.name for p in self.battle.teams[AI]],
                "my_team_profiles": [asdict(p.profile) for p in self.battle.teams[ME]],
                "ai_team_profiles": [asdict(p.profile) for p in self.battle.teams[AI]],
                "result": self.battle.result, "log": self.log, "turns": self.battle.turns,
            }
            path.write_text(json.dumps(data, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
            return path
        except Exception:
            return None

    def hint(self) -> dict:
        """站在你的视角（看不到 AI 的配置）给出建议与文字战术解释。"""
        with self.lock:
            b = self.battle
            if b.finished:
                return {"turn": b.turn, "next_turn": b.turn, "finished": True, "options": []}
            if self.hint_bot is None:
                from seer.learn.model import DEFAULT_MODEL

                self.hint_bot = make_ai("belief_mcts" if DEFAULT_MODEL.exists() else "belief2")
            from seer.play.explain import explain_hint

            rng = random.Random(b.turn)
            decision = self.hint_bot.policy(b, ME, rng)
            if hasattr(self.hint_bot, "tracker"):
                tracker = self.hint_bot.tracker(b, ME)
                map_world = tracker.world(b, random.Random(b.turn + 1000), sample=False)
            else:
                map_world = b.clone()
            return explain_hint(
                battle=b,
                map_world=map_world,
                decision=decision,
                me_side=ME,
                ai_side=AI,
                revealed_ai_slots=self._revealed_ai_slots(),
                action_text_fn=self._action_text,
            )


GAME: Optional[Game] = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # 安静一点
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code: int = 200) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}") if length else {}

    def do_GET(self):
        global GAME
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/options":
            self._json({"teams": team_options(), "levels": AI_LEVELS, "saved": saved_teams(),
                        "rules": {"cap": rules.cap(), "season": rules.load_rules()["season"],
                                  "banned": list(rules.load_rules()["banned"].values())}})
        elif self.path == "/api/pool":
            self._json(list(pool().values()))
        elif self.path == "/api/state":
            self._json(GAME.state() if GAME else {"none": True})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        global GAME
        try:
            body = self._body()
            if self.path == "/api/new":
                GAME = Game(body.get("my_team", "team:sample_a"), body.get("ai_team", "meta:random"),
                            body.get("level", "belief2"), body.get("seed"))
                self._json(GAME.state())
            elif self.path == "/api/act":
                if GAME is None:
                    raise ValueError("先开一局")
                self._json(GAME.act(body["action"]))
            elif self.path == "/api/save_team":
                self._json({"saved": save_team(body.get("name", ""), body.get("keys", [])), "teams": team_options()})
            elif self.path == "/api/delete_team":
                self._json({"saved": delete_team(body.get("name", "")), "teams": team_options()})
            elif self.path == "/api/hint":
                if GAME is None:
                    raise ValueError("先开一局")
                self._json(GAME.hint())
            else:
                self._json({"error": "not found"}, 404)
        except Exception as error:  # 把错误显示在页面上
            self._json({"error": f"{type(error).__name__}: {error}"}, 400)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="人机对弈网页")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（局域网访问可传 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{url_host}:{args.port}"
    print(f"打开 {url}", flush=True)
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
