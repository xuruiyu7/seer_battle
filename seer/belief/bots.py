# -*- coding: utf-8 -*-
"""不完全信息 bot：维护对手配置信念，在确定化世界上跑完全信息搜索，再合并策略（PIMC）。

- infer="none"  ：已登场的对手一律当成先验里最常见的配置（“假设默认配置”）；
- infer="moves" ：同上，但排除和已见技能矛盾的配置；
- infer="full"  ：再用伤害数字与先后手做贝叶斯推断（`BeliefTracker`）。

未登场的对手精灵在每次决策时按先验抽样（各档一致）；给了 `team_prior` 时改用阵容先验 + 对手换人行为推断。

opp_model="view"：对手也不知道我方未登场的精灵。每个世界里，先在“对手视角世界”（我方未登场槽位换成
按阵容先验抽的物种）解出对手的策略 σ，再在真实世界里算我方每个动作对 σ 的期望值，
我方策略 = (1-α)·纳什策略 + α·softmax(期望值/温度)。
"""

from __future__ import annotations

import json
import random
from typing import Dict, Optional

from seer.belief.library import BuildLibrary, default_library
from seer.belief.tracker import BeliefTracker
from seer.sim.battle import Battle


class InfoSetBot:
    def __init__(
        self,
        base: str = "search2",
        *,
        infer: str = "full",
        worlds: int = 1,
        sample: bool = False,
        library: Optional[BuildLibrary] = None,
        name: Optional[str] = None,
        peek: tuple = (),
        team_prior=None,
        opp_model: str = "nash",
        alpha: float = 0.5,
        temperature: float = 0.03,
        greedy: bool = False,
    ):
        from seer.arena.bots import make_bot

        if infer not in ("none", "moves", "full"):
            raise ValueError(f"infer 只能是 none/moves/full，收到 {infer}")
        self.base_name = base
        self.base = make_bot(base)
        if not hasattr(self.base, "policy"):
            raise TypeError(f"{base} 没有 policy()，不能作为确定化搜索的底座")
        self.infer = infer
        self.worlds = worlds
        self.sample = sample
        self.greedy = greedy
        self.library = library or default_library()
        self.name = name or f"infoset[{base},{infer},{worlds}]"
        #: 诊断用（偷看真相，拆解信息差来源）："builds" 已登场的用真实配置；"species" 未登场的用真实物种（配置仍取先验最常见）
        self.peek = tuple(peek)
        self.team_prior = team_prior
        if opp_model not in ("nash", "view"):
            raise ValueError(f"opp_model 只能是 nash/view，收到 {opp_model}")
        if opp_model == "view" and team_prior is None:
            raise ValueError("opp_model=view 需要 team_prior（用来抽我方未登场的精灵）")
        self.opp_model = opp_model
        self.alpha = alpha
        self.temperature = temperature
        self._trackers: Dict[str, tuple] = {}
        self.last: Optional[dict] = None

    def tracker(self, battle: Battle, side: str) -> BeliefTracker:
        key = (id(battle), battle.battle_id)
        entry = self._trackers.get(side)
        if entry is None or entry[0] != key:
            tracker = BeliefTracker(side, self.library, infer=self.infer == "full", team_prior=self.team_prior)
            self._trackers[side] = (key, tracker)
        return self._trackers[side][1]

    def policy(self, battle: Battle, side: str, rng: random.Random) -> Dict[str, object]:
        tracker = self.tracker(battle, side)
        tracker.observe(battle)
        if self.infer == "none":
            for species in tracker.posterior:
                tracker.posterior[species] = dict(self.library.prior(species))
        totals: Dict[str, float] = {}
        actions: Dict[str, dict] = {}
        val_sums: Dict[str, float] = {}
        val_cnts: Dict[str, float] = {}
        opp_totals: Dict[str, float] = {}
        opp_actions: Dict[str, dict] = {}
        pair_sums: Dict[str, Dict[str, float]] = {}
        pair_cnts: Dict[str, Dict[str, int]] = {}
        jpair_w: Dict[str, Dict[str, float]] = {}
        jpair_n: Dict[str, Dict[str, float]] = {}
        world_decisions = []
        value = 0.0
        for _ in range(self.worlds):
            world = tracker.world(battle, rng, sample=self.sample)
            if self.peek:
                self._apply_peek(battle, world, tracker)
            if self.opp_model == "view":
                decision = self._view_policy(battle, world, side, rng)
            else:
                decision = self.base.policy(world, side, rng)
            world_decisions.append(decision)
            a_vals = decision.get("action_values")
            a_vis = decision.get("action_visits")
            for idx, (action, prob) in enumerate(zip(decision["actions"], decision["strategy"])):
                key = json.dumps(action, sort_keys=True, ensure_ascii=False)
                actions[key] = action
                totals[key] = totals.get(key, 0.0) + prob / self.worlds
                if a_vals is not None and idx < len(a_vals):
                    w = float(a_vis[idx]) if (a_vis is not None and idx < len(a_vis)) else 1.0
                    if w > 0.0:
                        val_sums[key] = val_sums.get(key, 0.0) + float(a_vals[idx]) * w
                        val_cnts[key] = val_cnts.get(key, 0.0) + w
            for opp_act, opp_prob in zip(decision.get("opponent_actions") or (), decision.get("opponent_strategy") or ()):
                okey = json.dumps(opp_act, sort_keys=True, ensure_ascii=False)
                opp_actions[okey] = opp_act
                opp_totals[okey] = opp_totals.get(okey, 0.0) + float(opp_prob) / self.worlds
            mat = decision.get("matrix")
            if mat is not None and decision.get("opponent_actions"):
                okeys_w = [json.dumps(b, sort_keys=True, ensure_ascii=False) for b in decision["opponent_actions"]]
                for i, action in enumerate(decision["actions"]):
                    mk = json.dumps(action, sort_keys=True, ensure_ascii=False)
                    row_s = pair_sums.setdefault(mk, {})
                    row_c = pair_cnts.setdefault(mk, {})
                    for j, ok in enumerate(okeys_w):
                        row_s[ok] = row_s.get(ok, 0.0) + float(mat[i][j])
                        row_c[ok] = row_c.get(ok, 0) + 1
            elif decision.get("joint_n") is not None and decision.get("joint_w") is not None and decision.get("opponent_actions"):
                jn = decision["joint_n"]
                jw = decision["joint_w"]
                okeys_w = [json.dumps(b, sort_keys=True, ensure_ascii=False) for b in decision["opponent_actions"]]
                for i, action in enumerate(decision["actions"]):
                    mk = json.dumps(action, sort_keys=True, ensure_ascii=False)
                    row_w = jpair_w.setdefault(mk, {})
                    row_n = jpair_n.setdefault(mk, {})
                    for j, ok in enumerate(okeys_w):
                        n_ij = float(jn[i][j])
                        if n_ij > 0.0:
                            row_w[ok] = row_w.get(ok, 0.0) + float(jw[i][j])
                            row_n[ok] = row_n.get(ok, 0.0) + n_ij
            value += float(decision["value"]) / self.worlds
        keys = list(totals)
        okeys = list(opp_totals)
        result = {
            "actions": [actions[k] for k in keys],
            "strategy": [totals[k] for k in keys],
            "action_values": [val_sums[k] / val_cnts[k] if val_cnts.get(k) else value for k in keys],
            "action_visits": [val_cnts.get(k, 0.0) for k in keys],
            "opponent_actions": [opp_actions[k] for k in okeys],
            "opponent_strategy": [opp_totals[k] for k in okeys],
            "value": value,
            "beliefs": tracker.summary(),
        }
        if pair_sums:
            result["pair_values"] = {
                mk: {ok: s / pair_cnts[mk][ok] for ok, s in row.items()} for mk, row in pair_sums.items()
            }
            result["opponent_action_map"] = opp_actions
            if all(d.get("matrix") is not None for d in world_decisions):
                self._joint_solve(result, world_decisions, keys, actions)
        elif jpair_n:
            filtered_pairs = {
                mk: {ok: jpair_w[mk][ok] / n for ok, n in row.items() if n >= 10.0}
                for mk, row in jpair_n.items()
            }
            filtered_pairs = {mk: row for mk, row in filtered_pairs.items() if row}
            if filtered_pairs:
                result["pair_values"] = filtered_pairs
                result["opponent_action_map"] = opp_actions
        return result

    @staticmethod
    def _joint_solve(result: dict, decisions: list, keys: list, actions: Dict[str, dict]) -> None:
        """多世界联合均衡：我方在所有信念世界共用一个混合策略，对手在各自世界里知道自己的配置并各自应对。
        这样“推荐比例”和“每招胜率”在均衡意义下自洽（支撑里的招胜率相同，支撑外的更低）。"""
        import numpy as np

        from seer.solve.fast_matrix import solve_worlds_robust

        index = {k: i for i, k in enumerate(keys)}
        mats = []
        col_keys = []
        priors = []
        for d in decisions:
            mat = np.asarray(d["matrix"], dtype=float)
            full = np.full((len(keys), mat.shape[1]), float(mat.min()) if mat.size else -1.0)
            for i, a in enumerate(d["actions"]):
                full[index[json.dumps(a, sort_keys=True, ensure_ascii=False)]] = mat[i]
            mats.append(full)
            col_keys.append([json.dumps(b, sort_keys=True, ensure_ascii=False) for b in d["opponent_actions"]])
            priors.append(d.get("opponent_prior"))
        # 与 DUCTBot(matrix_root) 的默认“手抖”一致：对手有 25% 概率按策略网的常见打法走；
        # 再做均衡选择：胜率相近的招里剔除“对手换个合理打法就大亏”的高风险招
        row, ys, value, row_values, keep = solve_worlds_robust(mats, priors=priors, tremble=0.25)
        best = float(np.max(row_values))
        risky = [keys[i] for i in range(len(keys)) if i not in keep and row_values[i] >= best - 0.03]
        row = np.where(row < 0.01, 0.0, row)
        row = row / row.sum() if row.sum() > 0 else np.full(len(row), 1.0 / len(row))
        opp_totals: Dict[str, float] = {}
        for ck, y in zip(col_keys, ys):
            for k, p in zip(ck, y):
                opp_totals[k] = opp_totals.get(k, 0.0) + float(p) / len(ys)
        okeys = [k for k, p in opp_totals.items() if p >= 0.005]
        total = sum(opp_totals[k] for k in okeys) or 1.0
        opp_map = result["opponent_action_map"]
        result.update({
            "actions": [actions[k] for k in keys],
            "strategy": row.tolist(),
            "action_values": [float(v) for v in row_values],
            "opponent_actions": [opp_map[k] for k in okeys],
            "opponent_strategy": [opp_totals[k] / total for k in okeys],
            "value": float(value),
            "risky_actions": risky,
        })

    @staticmethod
    def _revealed_slots(battle: Battle, side: str) -> set:
        """我方哪些精灵已经被对手看到过（首发 + 换上/派出过的）。"""
        seen = {0, battle.active[side]}
        for turn in battle.turns:
            for event in turn.get("events", []):
                if event.get("user") == side and event.get("type") in ("switch", "replacement", "forced_switch"):
                    seen.add(int(event["to"]) - 1)
        return seen

    def _opponent_view(self, battle: Battle, world: Battle, side: str, rng: random.Random) -> Battle:
        from seer.belief.library import species_key
        from seer.belief.tracker import swap_profile

        view = world.clone()
        team = battle.teams[side]
        revealed = self._revealed_slots(battle, side)
        hidden = [slot for slot in range(len(team)) if slot not in revealed]
        if not hidden:
            return view
        known = [species_key(team[slot].profile) for slot in revealed]
        guesses = self.team_prior.complete(known, len(team), rng)
        for slot, species in zip(hidden, guesses):
            swap_profile(view, side, slot, self.library.sample_build(species, rng).profile)
        return view

    def _view_policy(self, battle: Battle, world: Battle, side: str, rng: random.Random) -> dict:
        import numpy as np

        from seer.solve.fast_matrix import solve_fast

        mine, theirs, values = self.base.matrix(world, side, rng)
        nash = solve_fast(values, iterations=getattr(self.base, "iterations", 300))
        view = self.base.policy(self._opponent_view(battle, world, side, rng), side, rng)
        key = lambda a: json.dumps(a, sort_keys=True, ensure_ascii=False)  # noqa: E731
        sigma_by_key = {key(a): p for a, p in zip(view["opponent_actions"], view["opponent_strategy"])}
        sigma = np.array([sigma_by_key.get(key(b), 0.0) for b in theirs])
        if sigma.sum() <= 0:
            sigma = np.asarray(nash.col)
        sigma = sigma / sigma.sum()
        expected = np.asarray(values) @ sigma
        logits = (expected - expected.max()) / self.temperature
        response = np.exp(logits) / np.exp(logits).sum()
        strategy = (1 - self.alpha) * np.asarray(nash.row) + self.alpha * response
        return {"actions": mine, "strategy": (strategy / strategy.sum()).tolist(), "value": float(expected @ strategy)}

    def _apply_peek(self, battle: Battle, world: Battle, tracker: BeliefTracker) -> None:
        from seer.belief.library import species_key
        from seer.belief.tracker import swap_profile

        opp = tracker.opp
        for slot, pet in enumerate(battle.teams[opp]):
            if slot in tracker.slot_species:
                if "builds" in self.peek:
                    swap_profile(world, opp, slot, pet.profile)
            elif "species" in self.peek:
                swap_profile(world, opp, slot, self.library.most_likely(species_key(pet.profile)).profile)

    def __call__(self, battle: Battle, side: str, rng: random.Random) -> dict:
        decision = self.policy(battle, side, rng)
        self.last = decision
        if self.greedy:
            # 确定性：总走混合策略里概率最高的那招（对局时更"讲道理"，代价是可被针对）
            weights = decision["strategy"]
            return decision["actions"][max(range(len(weights)), key=lambda i: weights[i])]
        return rng.choices(decision["actions"], weights=decision["strategy"])[0]


__all__ = ["InfoSetBot"]
