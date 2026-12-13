# -*- coding: utf-8 -*-
"""同时出招的策略-价值 MCTS（Open-Loop DUCT / PUCT）。

针对 6v6 赛尔号这类“双方同时出招 + 随机伤害/会心/控制”的零和博弈：
- 树上每个节点维护双方的解耦统计（N1/W1 与 N2/W2），每次模拟独立按 PUCT 选动作；
- 每次模拟从根节点克隆局面，沿树推进时使用新随机种子（Open-Loop），避免记住单次幸运暴击；
- 扩展叶节点时用策略先验网络（policy_v2）给双方合法动作赋先验概率，用价值网络（value.npz）估值；
- 根节点输出经验访问分布，完全兼容 `SearchBot.policy()` 接口，可直接接入评测场与对弈页面。
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from seer.arena.evaluation import useless_actions
from seer.sim.battle import Battle


def _priors_and_value(
    battle: Battle, side: str, actions: List[dict], model_path: str, policy_path: str
) -> Tuple[np.ndarray, Optional[float]]:
    """用策略头给合法动作计算先验分布；若 model_path 为双头网络，同时返回价值估值避免重复前向。"""
    n = len(actions)
    if n <= 1:
        return np.ones(n, dtype=np.float64), None
    if battle.pending.get(side):
        from seer.learn.evaluator import replace_and_value
        from seer.learn.selfplay import replace_slot

        val_side: Optional[float] = None
        logits_r = None
        if model_path and Path(model_path).exists():
            val_side, logits_r = replace_and_value(model_path, battle, side)
        if logits_r is None and policy_path and Path(policy_path).exists():
            _, logits_r = replace_and_value(policy_path, battle, side)
        if logits_r is None:
            return np.full(n, 1.0 / n, dtype=np.float64), val_side
        slot_list = [replace_slot(battle, side, a) for a in actions]
        distinct = sorted({s for s in slot_list if 0 <= s < len(logits_r)})
        if not distinct:
            return np.full(n, 1.0 / n, dtype=np.float64), val_side
        s_raw = np.array([float(logits_r[s]) for s in distinct], dtype=np.float64)
        s_raw -= s_raw.max()
        s_ex = np.exp(s_raw)
        s_probs = s_ex / s_ex.sum() if s_ex.sum() > 0 else np.full(len(distinct), 1.0 / len(distinct))
        slot_prob = {s: float(p) for s, p in zip(distinct, s_probs)}
        counts = {s: sum(1 for x in slot_list if x == s) for s in distinct}
        out = np.empty(n, dtype=np.float64)
        for i, s in enumerate(slot_list):
            out[i] = (slot_prob[s] / counts[s]) if s in slot_prob else 1e-6
        tot = out.sum()
        return (out / tot if tot > 0 else np.full(n, 1.0 / n, dtype=np.float64)), val_side
    from seer.learn.evaluator import policy_and_value, policy_logits
    from seer.learn.selfplay import action_slot

    val_side: Optional[float] = None
    logits = None
    if model_path and Path(model_path).exists():
        val_side, logits = policy_and_value(model_path, battle, side)
    if logits is None and policy_path and Path(policy_path).exists():
        logits = policy_logits(policy_path, battle, side)
    if logits is None:
        return np.full(n, 1.0 / n, dtype=np.float64), val_side
    raw = np.empty(n, dtype=np.float64)
    for i, action in enumerate(actions):
        slot = action_slot(battle, side, action)
        raw[i] = float(logits[slot]) if 0 <= slot < len(logits) else -5.0
    raw -= raw.max()
    ex = np.exp(raw)
    total = ex.sum()
    return (ex / total if total > 0 else np.full(n, 1.0 / n, dtype=np.float64)), val_side


def _softmax_priors(battle: Battle, side: str, actions: List[dict], model_path: str, policy_path: str) -> np.ndarray:
    """用策略头给合法动作计算先验分布；替补回合或无策略头时退回均匀分布。"""
    return _priors_and_value(battle, side, actions, model_path, policy_path)[0]


class _Node:
    __slots__ = ("p1_actions", "p2_actions", "p1_prior", "p2_prior",
                 "n1", "w1", "n2", "w2", "visits", "children")

    def __init__(self, p1_actions: List[dict], p2_actions: List[dict],
                 p1_prior: np.ndarray, p2_prior: np.ndarray):
        self.p1_actions = p1_actions
        self.p2_actions = p2_actions
        self.p1_prior = p1_prior
        self.p2_prior = p2_prior
        self.n1 = np.zeros(len(p1_actions), dtype=np.float64)
        self.w1 = np.zeros(len(p1_actions), dtype=np.float64)
        self.n2 = np.zeros(len(p2_actions), dtype=np.float64)
        self.w2 = np.zeros(len(p2_actions), dtype=np.float64)
        self.visits = 0
        self.children: Dict[Tuple[int, int], "_Node"] = {}

    def select(self, c_puct: float, rng: random.Random) -> Tuple[int, int]:
        sq = math.sqrt(self.visits + 1.0)
        q1 = np.where(self.n1 > 0, self.w1 / np.maximum(self.n1, 1.0), 0.0)
        u1 = q1 + c_puct * self.p1_prior * sq / (1.0 + self.n1)
        q2 = np.where(self.n2 > 0, self.w2 / np.maximum(self.n2, 1.0), 0.0)
        u2 = q2 + c_puct * self.p2_prior * sq / (1.0 + self.n2)
        # 微小随机打破严格平手
        m1 = u1.max()
        cand1 = np.flatnonzero(u1 >= m1 - 1e-9)
        i = int(cand1[0]) if len(cand1) == 1 else int(rng.choice(cand1.tolist()))
        m2 = u2.max()
        cand2 = np.flatnonzero(u2 >= m2 - 1e-9)
        j = int(cand2[0]) if len(cand2) == 1 else int(rng.choice(cand2.tolist()))
        return i, j


class DUCTBot:
    """策略-价值引导的 Open-Loop DUCT-MCTS。"""

    def __init__(
        self,
        model_path: str = "",
        policy_path: str = "",
        *,
        sims: int = 300,
        c_puct: float = 1.2,
        max_depth: int = 5,
        temperature: float = 0.5,
        greedy: bool = False,
        name: str = "duct",
        matrix_root: bool = False,
        fill_min: int = 4,
        fill_max: int = 900,
        tremble: float = 0.25,
        refine_rounds: int = 3,
        refine_target: int = 16,
        refine_max: int = 1500,
    ):
        from seer.arena.bots import POLICY_MODEL
        from seer.learn.evaluator import nn_evaluator
        from seer.learn.model import DEFAULT_MODEL

        self.model_path = str(Path(model_path) if model_path else DEFAULT_MODEL)
        self.policy_path = policy_path or POLICY_MODEL
        self.evaluate = nn_evaluator(self.model_path)
        self.sims = int(sims)
        self.c_puct = float(c_puct)
        self.max_depth = int(max_depth)
        self.temperature = float(temperature)
        self.greedy = greedy
        self.name = name
        #: 建议模式：根节点记录双方联合动作的收益矩阵，补齐少访问的格子后解纳什均衡，
        #: 使“推荐比例”和“每招胜率（对上对手均衡应对）”自洽，对手预测也来自均衡而非探索访问次数
        self.matrix_root = bool(matrix_root)
        self.fill_min = int(fill_min)
        self.fill_max = int(fill_max)
        #: “手抖”均衡：假设对手有 ε 的概率按策略网的常见打法走，剔除只在对手最优应对下持平的弱劣势招
        self.tremble = float(tremble)
        self.refine_rounds = int(refine_rounds)
        self.refine_target = int(refine_target)
        self.refine_max = int(refine_max)
        self.last: Optional[dict] = None

    def _make_node_with_val(self, battle: Battle, filter_useless: bool = False) -> Tuple[_Node, Optional[float]]:
        a1 = battle.legal_actions("p1")
        a2 = battle.legal_actions("p2")
        if filter_useless:
            a1 = useless_actions(battle, "p1", a1)
            a2 = useless_actions(battle, "p2", a2)
        p1, v_p1 = _priors_and_value(battle, "p1", a1, self.model_path, self.policy_path)
        p2, _ = _priors_and_value(battle, "p2", a2, self.model_path, self.policy_path)
        return _Node(a1, a2, p1, p2), v_p1

    def _make_node(self, battle: Battle, filter_useless: bool = False) -> _Node:
        return self._make_node_with_val(battle, filter_useless=filter_useless)[0]

    def _terminal_value_p1(self, battle: Battle) -> float:
        winner = (battle.result or {}).get("winner")
        return 0.0 if winner == "draw" else (1.0 if winner == "p1" else -1.0)

    def policy(self, battle: Battle, side: str, rng: random.Random) -> Dict[str, object]:
        root = self._make_node(battle, filter_useless=True)
        my_actions = root.p1_actions if side == "p1" else root.p2_actions
        opp_actions = root.p2_actions if side == "p1" else root.p1_actions
        if len(my_actions) == 1:
            v = float(self.evaluate(battle, side))
            return {
                "actions": my_actions,
                "strategy": [1.0],
                "action_values": [v],
                "action_visits": [1.0],
                "opponent_actions": opp_actions,
                "opponent_strategy": [1.0 / len(opp_actions)] * len(opp_actions),
                "value": v,
            }

        n1, n2 = len(root.p1_actions), len(root.p2_actions)
        joint_n = np.zeros((n1, n2), dtype=np.float64)
        joint_w = np.zeros((n1, n2), dtype=np.float64)

        def simulate(forced: Optional[Tuple[int, int]] = None) -> None:
            state = battle.clone()
            state.rng.seed(rng.getrandbits(32))
            node = root
            path: List[Tuple[_Node, int, int]] = []
            depth = 0
            leaf_v_p1: Optional[float] = None
            while not state.finished and depth < self.max_depth:
                if forced is not None and node is root:
                    i, j = forced
                else:
                    i, j = node.select(self.c_puct, rng)
                a1, a2 = node.p1_actions[i], node.p2_actions[j]
                try:
                    state.step(a1, a2)
                except ValueError:
                    # Open-Loop 随机分支导致旧节点缓存动作不再合法（如 PP 耗尽/意外击倒）：直接估值回传
                    break
                path.append((node, i, j))
                depth += 1
                if state.finished:
                    break
                child = node.children.get((i, j))
                if child is None:
                    # 扩展一层新节点并用价值网络估值，立即回传
                    if depth < self.max_depth:
                        child, leaf_v_p1 = self._make_node_with_val(state, filter_useless=False)
                        node.children[(i, j)] = child
                    break
                # Open-Loop 下若随机事件导致合法动作集合变化（例如意外击倒进入替补），直接估值回传
                if state.pending.get("p1") != (child.p1_actions[0].get("kind") == "replace") or \
                   state.pending.get("p2") != (child.p2_actions[0].get("kind") == "replace"):
                    break
                node = child

            if not path:
                return
            if state.finished:
                v_p1 = self._terminal_value_p1(state)
            elif leaf_v_p1 is not None:
                v_p1 = leaf_v_p1
            else:
                v_p1 = float(self.evaluate(state, "p1"))
            _, i0, j0 = path[0]
            joint_n[i0, j0] += 1.0
            joint_w[i0, j0] += v_p1
            for visited, i, j in path:
                if forced is not None and visited is root:
                    continue  # 补格子的模拟不污染根节点边际访问分布
                visited.visits += 1
                visited.n1[i] += 1.0
                visited.w1[i] += v_p1
                visited.n2[j] += 1.0
                visited.w2[j] -= v_p1

        for _ in range(self.sims):
            simulate()

        if self.matrix_root:
            return self._matrix_policy(root, side, joint_n, joint_w, simulate)

        my_n = root.n1 if side == "p1" else root.n2
        my_w = root.w1 if side == "p1" else root.w2
        opp_n = root.n2 if side == "p1" else root.n1
        if self.temperature <= 0.05:
            strat = np.zeros_like(my_n)
            strat[int(np.argmax(my_n))] = 1.0
            opp_strat = np.zeros_like(opp_n)
            if opp_n.sum() > 0:
                opp_strat[int(np.argmax(opp_n))] = 1.0
            else:
                opp_strat[:] = 1.0 / len(opp_n)
        else:
            powered = np.power(np.maximum(my_n, 0.0), 1.0 / self.temperature)
            strat = powered / powered.sum() if powered.sum() > 0 else np.full(len(my_n), 1.0 / len(my_n))
            opp_pow = np.power(np.maximum(opp_n, 0.0), 1.0 / self.temperature)
            opp_strat = opp_pow / opp_pow.sum() if opp_pow.sum() > 0 else np.full(len(opp_n), 1.0 / len(opp_n))
        val = float(my_w.sum() / max(1.0, my_n.sum()))
        action_vals = [float(my_w[i] / my_n[i]) if my_n[i] > 0 else val for i in range(len(my_actions))]
        my_joint_n = joint_n if side == "p1" else joint_n.T
        my_joint_w = joint_w if side == "p1" else -joint_w.T
        return {
            "actions": my_actions,
            "strategy": strat.tolist(),
            "action_values": action_vals,
            "action_visits": my_n.tolist(),
            "joint_n": my_joint_n.tolist(),
            "joint_w": my_joint_w.tolist(),
            "opponent_actions": opp_actions,
            "opponent_strategy": opp_strat.tolist(),
            "value": val,
        }

    def _matrix_policy(self, root: _Node, side: str, joint_n: np.ndarray, joint_w: np.ndarray, simulate) -> Dict[str, object]:
        """补齐根节点联合收益矩阵 → 纳什均衡。返回的每招价值 = 对上对手均衡策略的期望值。"""
        from seer.solve.fast_matrix import solve_fast

        n1, n2 = joint_n.shape
        # 补格子：优先给访问次数最少的联合动作补模拟，直到每格至少 fill_min 次或用完预算
        budget = self.fill_max
        while budget > 0:
            flat = int(np.argmin(joint_n))
            i, j = divmod(flat, n2)
            if joint_n[i, j] >= self.fill_min:
                break
            before = joint_n[i, j]
            simulate((i, j))
            budget -= 1
            if joint_n[i, j] == before:  # 该联合动作在根节点不可推进：标记为已填以免死循环
                joint_n[i, j] = float(self.fill_min)
                joint_w[i, j] = 0.0

        # 收缩估计：少样本格子向“行均值 + 列均值 − 总均值”的加性模型收缩，抑制偶然暴击带来的虚高
        from seer.solve.fast_matrix import solve_worlds

        if side == "p1":
            my_actions, opp_actions = root.p1_actions, root.p2_actions
            opp_prior = np.asarray(root.p2_prior, dtype=np.float64)
        else:
            my_actions, opp_actions = root.p2_actions, root.p1_actions
            opp_prior = np.asarray(root.p1_prior, dtype=np.float64)

        def build_matrix() -> np.ndarray:
            total_n = max(1.0, joint_n.sum())
            overall = joint_w.sum() / total_n
            row_mean = joint_w.sum(axis=1) / np.maximum(joint_n.sum(axis=1), 1.0)
            col_mean = joint_w.sum(axis=0) / np.maximum(joint_n.sum(axis=0), 1.0)
            base = row_mean[:, None] + col_mean[None, :] - overall
            k = 2.0
            q = np.clip((joint_w + k * base) / (joint_n + k), -1.0, 1.0)  # p1 视角
            return q if side == "p1" else -q.T

        def solve(mat):
            return solve_worlds([mat], iterations=2000, priors=[opp_prior], tremble=self.tremble)
        # 精细化：只给“会影响结论”的格子补模拟——我方候选招（胜率接近最优）× 对手实际会走的招，
        # 每轮把这些格子的样本数抬高，避免纳什解去“利用”4 次模拟的噪声
        refine_budget = self.refine_max
        for rnd in range(self.refine_rounds):
            mat = build_matrix()
            row, ys, _, rv = solve(mat)
            y = ys[0]
            best = float(np.max(rv))
            order = np.argsort(-rv)
            contenders = [int(i) for i in order[:8] if rv[i] >= best - 0.08 or row[i] >= 0.02]
            key_cols = [int(j) for j in np.argsort(-y) if y[j] >= 0.03][:4]
            target = self.refine_target * (rnd + 1)
            for i in contenders:
                for j in key_cols:
                    cell = (i, j) if side == "p1" else (j, i)
                    while joint_n[cell] < target and refine_budget > 0:
                        before = joint_n[cell]
                        simulate(cell)
                        refine_budget -= 1
                        if joint_n[cell] == before:
                            joint_n[cell] = float(target)
                            break
            if refine_budget <= 0:
                break

        mat = build_matrix()
        from seer.solve.fast_matrix import solve_worlds_robust

        row, ys, value, row_values, keep = solve_worlds_robust([mat], priors=[opp_prior], tremble=self.tremble)
        col = ys[0]
        row = np.where(row < 0.01, 0.0, row)
        row = row / row.sum() if row.sum() > 0 else np.full(len(row), 1.0 / len(row))
        action_vals = [float(v) for v in row_values]
        return {
            "actions": my_actions,
            "strategy": row.tolist(),
            "action_values": action_vals,
            "opponent_actions": opp_actions,
            "opponent_strategy": col.tolist(),
            "opponent_prior": opp_prior.tolist(),
            "value": float(row @ np.asarray(row_values)),
            "matrix": mat.tolist(),
            "matrix_counts": (joint_n if side == "p1" else joint_n.T).tolist(),
        }

    def __call__(self, battle: Battle, side: str, rng: random.Random) -> dict:
        decision = self.policy(battle, side, rng)
        self.last = decision
        weights = np.asarray(decision["strategy"])
        if self.greedy:
            index = int(np.argmax(weights))
        else:
            index = int(np.searchsorted(np.cumsum(weights), rng.random() * weights.sum()))
        return decision["actions"][min(index, len(decision["actions"]) - 1)]


__all__ = ["DUCTBot"]
