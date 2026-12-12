# -*- coding: utf-8 -*-
"""基线对手：统一签名 `bot(battle, side, rng) -> action`（替补阶段只会收到换人选项）。

- random  ：合法动作里均匀随机；
- greedy  ：技能按 1v1 打分、换人按克制/血量打分，取最高（seer.sim.selfplay.greedy_action）；
- rule    ：只用观察信息的规则型（seer.sim.policy.rule_policy）；
- search1 ：一步同时出招矩阵博弈。对每对 (我方动作, 对方动作) 克隆局面推进 k 次，
            用启发式估值打分，解零和矩阵得混合策略再按概率抽样。
            注意：它克隆完整局面，**能看到对手全部配置**（完全信息基线，P3 的起点）。
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional

import numpy as np

from pathlib import Path as _Path

#: 策略先验模型（固定文件，和候选的价值模型解耦）：nn2rp / nn2pt 用它给动作排序
POLICY_MODEL = str(_Path(__file__).resolve().parents[2] / "data" / "models" / "policy_v2.npz")

from seer.sim.battle import Battle
from seer.sim.policy import rule_policy
from seer.sim.selfplay import greedy_action, random_action
from seer.solve.fast_matrix import solve_fast

Bot = Callable[[Battle, str, random.Random], dict]


def _other(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def evaluate(battle: Battle, side: str) -> float:
    """局面估值 ∈ [-1, 1]：终局 ±1；否则（我方剩余血量比例和 − 对方）/ 队伍规模。"""
    if battle.finished:
        winner = (battle.result or {}).get("winner")
        return 0.0 if winner == "draw" else (1.0 if winner == side else -1.0)

    def total(s: str) -> float:
        return sum(pet.hp / pet.max_hp for pet in battle.teams[s] if not pet.fainted)

    size = max(len(battle.teams["p1"]), len(battle.teams["p2"]))
    return 0.9 * (total(side) - total(_other(side))) / size


def _race(battle: Battle, side: str) -> float:
    """在场双方的对拼：谁先把对方打倒（期望伤害 + 带等级速度），返回 [-1, 1]。"""
    from seer.sim.selfplay import _best_expected_damage

    me, foe = battle._side(side), battle._side(_other(side))
    if me.fainted or foe.fainted:
        return 0.0
    mine = _best_expected_damage(me, foe, [m for m in me.moves if m.get("pp") is None or int(m["pp"]) > 0])
    theirs = _best_expected_damage(foe, me, [m for m in foe.moves if m.get("pp") is None or int(m["pp"]) > 0])
    turns_me = math.ceil(foe.hp / mine) if mine > 0 else 99
    turns_foe = math.ceil(me.hp / theirs) if theirs > 0 else 99
    if turns_me != turns_foe:
        return 1.0 if turns_me < turns_foe else -1.0
    my_speed, foe_speed = me.staged("spe"), foe.staged("spe")
    return 0.0 if my_speed == foe_speed else (1.0 if my_speed > foe_speed else -1.0)


def evaluate_v2(battle: Battle, side: str) -> float:
    """估值 v2：血量比例差 + 存活数差 + 在场对拼，∈ [-1, 1]。"""
    if battle.finished:
        return evaluate(battle, side)
    other = _other(side)

    def hp(s: str) -> float:
        return sum(p.hp / p.max_hp for p in battle.teams[s] if not p.fainted)

    def alive(s: str) -> int:
        return sum(1 for p in battle.teams[s] if not p.fainted)

    size = max(len(battle.teams["p1"]), len(battle.teams["p2"]))
    value = 0.55 * (hp(side) - hp(other)) / size + 0.25 * (alive(side) - alive(other)) / size + 0.1 * _race(battle, side)
    return max(-0.95, min(0.95, value))


def _evaluate_v3(battle: Battle, side: str) -> float:
    from seer.arena.evaluation import evaluate_v3

    return evaluate_v3(battle, side)


EVALUATORS = {"v1": evaluate, "v2": evaluate_v2, "v3": _evaluate_v3}


def greedy_replacement(battle: Battle, side: str, rng: random.Random) -> dict:
    """替补回合（倒下后）：按克制/血量选上场精灵，再按 1v1 评分选它的技能。"""
    return greedy_action(battle, side, rng)


class SearchBot:
    """一步矩阵博弈搜索（完全信息）。

    rollout_turns > 0 时，每个格子推进一步后再让双方按 `rollout_policy`（默认贪心）续演若干回合，
    再用 `evaluate` 打分——把“下一回合会不会被收割/换人后谁占优”算进来。
    """

    def __init__(
        self,
        samples: int = 2,
        iterations: int = 300,
        name: str = "search1",
        rollout_turns: int = 0,
        rollout_policy: Optional[Bot] = None,
        evaluator: str = "v1",
        crn: bool = False,
        prune: bool = False,
        robust: float = 0.0,
        greedy: bool = False,
        use_policy: bool = False,
    ):
        #: 用双头网络的策略头给根节点动作排序、只保留前 k 个（省搜索成本、聚焦可能的招）
        self.use_policy = use_policy
        self.model_path = evaluator.split(":", 1)[1] if str(evaluator).startswith("nn") and ":" in str(evaluator) else ""
        #: 评测用：直接取混合策略里概率最高的动作，不抽样。
        #: 这样同一批队伍 + 同一串种子下，对局是完全确定的（可复现、方差小），
        #: 用来测“新网络是否更强”；部署/产数据仍然用抽样（混合策略才是博弈上的正确打法）。
        self.greedy = greedy
        #: 公共随机数：同一次决策里所有格子用同一串随机数（同样的伤害档/会心/命中），
        #: 比较动作时不再被各格子各自的运气噪声淹没。
        self.crn = crn
        #: 根节点去掉被完全压制的动作（如 27 体力时的克制：任何情况都不比直接攻击好）
        self.prune = prune
        #: 平手时看“对所有可能应对的平均表现”：纳什解假设对手永远走最优，
        #: 当最坏情况下几个动作一样（如 27 体力的鲁斯王：对方一攻击怎么都死）时，
        #: 它不会去想“万一对方在强化呢”。给每行加 robust × 该行平均值再求解（颤抖手扰动）。
        self.robust = robust
        self._crn_seed = 0
        self.samples = samples
        self.iterations = iterations
        self.name = name
        self.rollout_turns = rollout_turns
        self.rollout_policy = rollout_policy or greedy_action
        if evaluator.startswith("nn"):
            from seer.learn.evaluator import nn_evaluator

            # "nn" = data/models/value.npz；"nn:路径" = 指定模型（迭代时新旧模型对打）
            self.evaluate = nn_evaluator(evaluator.split(":", 1)[1] if ":" in evaluator else "")
        else:
            self.evaluate = EVALUATORS[evaluator]
        self.last: Optional[dict] = None  # 最近一次决策的矩阵与策略（调试/展示用）

    def _leaf(self, child: Battle, side: str, rng: random.Random) -> float:
        for _ in range(self.rollout_turns):
            if child.finished:
                break
            child.apply({s: self.rollout_policy(child, s, rng) for s in child.decision_sides()})
        return self.evaluate(child, side)

    def _policy_prune(self, battle: Battle, side: str, actions: List[dict], k: int = 5) -> List[dict]:
        """用策略头的概率给动作排序，保留前 k 个（策略头不可用时原样返回）。"""
        from seer.learn.evaluator import policy_logits
        from seer.learn.selfplay import action_slot

        if not _Path(POLICY_MODEL).exists():
            return actions
        logits = policy_logits(POLICY_MODEL, battle, side)
        if logits is None:
            return actions
        scored = []
        for action in actions:
            slot = action_slot(battle, side, action)
            scored.append((float(logits[slot]) if 0 <= slot < len(logits) else -1e9, action))
        scored.sort(key=lambda kv: -kv[0])
        return [a for _, a in scored[:max(2, k)]]

    def matrix(self, battle: Battle, side: str, rng: random.Random):
        mine = battle.legal_actions(side)
        if self.use_policy and self.model_path:
            mine = self._policy_prune(battle, side, mine)
        if self.prune:
            # 先把“必然没收益”的动作剔掉（满血回复、对免疫属性用状态技、强化已封顶）
            from seer.arena.evaluation import useless_actions

            mine = useless_actions(battle, side, mine)
        theirs = battle.legal_actions(_other(side))
        values = np.zeros((len(mine), len(theirs)))
        seeds = [rng.getrandbits(32) for _ in range(self.samples)]
        self._crn_seed = rng.getrandbits(32)
        batch_fn = getattr(self.evaluate, "batch", None)
        if batch_fn is not None and type(self) is SearchBot and self.rollout_turns == 0:
            children = []
            for a in mine:
                for b in theirs:
                    for sample in range(self.samples):
                        child = battle.clone()
                        child.rng.seed(seeds[sample] if self.crn else rng.getrandbits(32))
                        pair = {side: a, _other(side): b}
                        child.step(pair["p1"], pair["p2"])
                        children.append(child)
            scores = batch_fn(children, side)
            idx = 0
            for i in range(len(mine)):
                for j in range(len(theirs)):
                    values[i, j] = sum(scores[idx : idx + self.samples]) / self.samples
                    idx += self.samples
            return mine, theirs, values
        for i, a in enumerate(mine):
            for j, b in enumerate(theirs):
                acc = 0.0
                for sample in range(self.samples):
                    child = battle.clone()
                    child.rng.seed(seeds[sample] if self.crn else rng.getrandbits(32))
                    pair = {side: a, _other(side): b}
                    child.step(pair["p1"], pair["p2"])
                    acc += self._leaf(child, side, rng)
                values[i, j] = acc / self.samples
        return mine, theirs, values

    def policy(self, battle: Battle, side: str, rng: random.Random) -> Dict[str, object]:
        """返回完整决策信息：我方混合策略、对手预测、局面估值。"""
        mine, theirs, values = self.matrix(battle, side, rng)
        if self.prune and len(mine) > 1:
            from seer.arena.evaluation import prune_dominated

            values, mine, _ = prune_dominated(values, mine)
        if self.robust:
            import numpy as _np

            arr = _np.asarray(values, dtype=float)
            # 对手“可能怎么走”：一半押在简单贪心预测的那一招上，一半均匀（不然换人选项太多会淹没主要威胁）
            likely = _np.full(arr.shape[1], 0.5 / arr.shape[1])
            try:
                guess = greedy_action(battle, _other(side), rng)
                if guess in theirs:
                    likely[theirs.index(guess)] += 0.5
                else:
                    likely += 0.5 / arr.shape[1]
            except Exception:
                likely += 0.5 / arr.shape[1]
            perturbed = arr + self.robust * (arr @ likely)[:, None]
            solution = solve_fast(perturbed, iterations=self.iterations)
            value = float(_np.asarray(solution.row) @ arr @ _np.asarray(solution.col))
            solution = type(solution)(value=value, row=solution.row, col=solution.col, exploitability=solution.exploitability)
        else:
            solution = solve_fast(values, iterations=self.iterations)
        import numpy as _np

        row_vals = (_np.asarray(values, dtype=float) @ _np.asarray(solution.col, dtype=float)).tolist()
        return {
            "actions": mine,
            "strategy": solution.row.tolist(),
            "action_values": row_vals,
            "opponent_actions": theirs,
            "opponent_strategy": solution.col.tolist(),
            "value": solution.value,
            "matrix": values.tolist(),
        }

    def __call__(self, battle: Battle, side: str, rng: random.Random) -> dict:
        # 替补回合也是同时决策：矩阵的行就是“替补 × 技能”的组合
        decision = self.policy(battle, side, rng)
        self.last = decision
        weights = np.asarray(decision["strategy"])
        if self.greedy:
            index = int(np.argmax(weights))
        else:
            index = int(np.searchsorted(np.cumsum(weights), rng.random() * weights.sum()))
        return decision["actions"][min(index, len(decision["actions"]) - 1)]


class DepthTwoBot(SearchBot):
    """两步矩阵博弈搜索（完全信息）：根节点每个格子推进一步后，再解下一回合的矩阵博弈取其值。

    不假设对手之后按某个固定策略走（区别于 rollout 版）。为控制开销，第二层每方只保留
    top-k 个动作：用“对上对方贪心应对推进一步后的估值”快速排序。
    """

    def __init__(self, k: int = 4, samples: int = 1, iterations: int = 300, inner_iterations: int = 150,
                 name: str = "search2", evaluator: str = "v1", crn: bool = False, prune: bool = False,
                 robust: float = 0.0, greedy: bool = False, use_policy: bool = False, top_policy: bool = False):
        super().__init__(samples=samples, iterations=iterations, name=name, evaluator=evaluator, crn=crn, prune=prune,
                         robust=robust, greedy=greedy, use_policy=use_policy)
        self.k = k
        self.inner_iterations = inner_iterations
        self.top_policy = top_policy

    def _step_eval(self, state: Battle, side: str, a: dict, b: dict, rng: random.Random) -> float:
        child = state.clone()
        child.rng.seed(self._crn_seed if self.crn else rng.getrandbits(32))
        pair = {side: a, _other(side): b}
        child.step(pair["p1"], pair["p2"])
        return self.evaluate(child, side)

    def _top(self, state: Battle, who: str, rng: random.Random) -> List[dict]:
        actions = state.legal_actions(who)
        if len(actions) <= self.k:
            return actions
        if self.top_policy:
            from seer.learn.evaluator import policy_logits
            from seer.learn.selfplay import action_slot

            logits = policy_logits(self.model_path, state, who) if self.model_path and _Path(self.model_path).exists() else None
            if logits is None and _Path(POLICY_MODEL).exists():
                logits = policy_logits(POLICY_MODEL, state, who)
            if logits is not None and not state.pending.get(who):
                scored = []
                for i, a in enumerate(actions):
                    slot = action_slot(state, who, a)
                    scored.append((float(logits[slot]) if 0 <= slot < len(logits) else -1e9, i))
                scored.sort(reverse=True)
                return [actions[i] for _, i in scored[: self.k]]
        reply = greedy_action(state, _other(who), rng)
        batch_fn = getattr(self.evaluate, "batch", None)
        if batch_fn is not None:
            children = []
            other = _other(who)
            for a in actions:
                child = state.clone()
                child.rng.seed(self._crn_seed if self.crn else rng.getrandbits(32))
                pair = {who: a, other: reply}
                child.step(pair["p1"], pair["p2"])
                children.append(child)
            scores = batch_fn(children, who)
            scored = sorted(((s, i) for i, s in enumerate(scores)), reverse=True)
            return [actions[i] for _, i in scored[: self.k]]
        scored = [(self._step_eval(state, who, a, reply, rng), i) for i, a in enumerate(actions)]
        scored.sort(reverse=True)
        return [actions[i] for _, i in scored[: self.k]]

    def _leaf(self, child: Battle, side: str, rng: random.Random) -> float:
        if child.finished:
            return self.evaluate(child, side)
        mine = self._top(child, side, rng)
        theirs = self._top(child, _other(side), rng)
        batch_fn = getattr(self.evaluate, "batch", None)
        if batch_fn is not None:
            other = _other(side)
            children = []
            for a in mine:
                for b in theirs:
                    nxt = child.clone()
                    nxt.rng.seed(self._crn_seed if self.crn else rng.getrandbits(32))
                    pair = {side: a, other: b}
                    nxt.step(pair["p1"], pair["p2"])
                    children.append(nxt)
            scores = batch_fn(children, side)
            n_cols = len(theirs)
            values = [scores[i * n_cols : (i + 1) * n_cols] for i in range(len(mine))]
            return solve_fast(values, iterations=self.inner_iterations).value
        values = [[self._step_eval(child, side, a, b, rng) for b in theirs] for a in mine]
        return solve_fast(values, iterations=self.inner_iterations).value


class DepthThreeBot(DepthTwoBot):
    """选择性三步矩阵博弈搜索（nn3pt）：

    1. 先用两步搜索（DepthTwoBot + 策略头二层排序）算出完整根节点矩阵与初始均衡；
    2. 若存在绝对占优纯策略（次优动作低 > margin），直接返回，不浪费三步算力；
    3. 否则只挑出双方均衡支撑度/期望值最高的 top-m（默认 3×3）关键格子，加深到第 3 层
       （第 2、3 层每方用策略头取 top-k3=3，所有第 3 层叶节点合并为单次批量前向推理），
       把精算后的值回填到根矩阵后再解最终纳什均衡。
    """

    def __init__(self, k: int = 4, refine_top: int = 3, k3: int = 3, skip_margin: float = 0.20,
                 samples: int = 1, iterations: int = 300, inner_iterations: int = 120,
                 name: str = "search3", evaluator: str = "v1", crn: bool = False, prune: bool = True,
                 robust: float = 0.3, greedy: bool = False, use_policy: bool = False, top_policy: bool = True):
        super().__init__(k=k, samples=samples, iterations=iterations, inner_iterations=inner_iterations,
                         name=name, evaluator=evaluator, crn=crn, prune=prune, robust=robust,
                         greedy=greedy, use_policy=use_policy, top_policy=top_policy)
        self.refine_top = refine_top
        self.k3 = k3
        self.skip_margin = skip_margin

    def _top_k(self, state: Battle, who: str, k: int, rng: random.Random) -> List[dict]:
        saved = self.k
        self.k = k
        try:
            return self._top(state, who, rng)
        finally:
            self.k = saved

    def _depth3_value(self, child: Battle, side: str, rng: random.Random) -> float:
        """把第 1 层子节点 child 再展开两步（共 3 步），所有第 3 层叶子一次批量估值。"""
        if child.finished:
            return self.evaluate(child, side)
        other = _other(side)
        m2 = self._top_k(child, side, self.k3, rng)
        t2 = self._top_k(child, other, self.k3, rng)
        # 展开第 2 层所有格子
        d2_states: List[Tuple[int, int, Battle]] = []
        d2_matrix = np.zeros((len(m2), len(t2)), dtype=float)
        # 收集第 3 层全部叶子做一次性批量推理
        leaves: List[Battle] = []
        leaf_slices: List[Tuple[int, int, int, int, int]] = []  # (i2, j2, n_rows, n_cols, start_idx)
        for i2, a2 in enumerate(m2):
            for j2, b2 in enumerate(t2):
                s2 = child.clone()
                s2.rng.seed(self._crn_seed if self.crn else rng.getrandbits(32))
                pair2 = {side: a2, other: b2}
                s2.step(pair2["p1"], pair2["p2"])
                if s2.finished:
                    d2_matrix[i2, j2] = self.evaluate(s2, side)
                    continue
                m3 = self._top_k(s2, side, self.k3, rng)
                t3 = self._top_k(s2, other, self.k3, rng)
                start = len(leaves)
                for a3 in m3:
                    for b3 in t3:
                        s3 = s2.clone()
                        s3.rng.seed(self._crn_seed if self.crn else rng.getrandbits(32))
                        pair3 = {side: a3, other: b3}
                        s3.step(pair3["p1"], pair3["p2"])
                        leaves.append(s3)
                leaf_slices.append((i2, j2, len(m3), len(t3), start))
        if leaves:
            batch_fn = getattr(self.evaluate, "batch", None)
            scores = batch_fn(leaves, side) if batch_fn is not None else [self.evaluate(s, side) for s in leaves]
            for i2, j2, nr, nc, start in leaf_slices:
                sub = [scores[start + r * nc : start + (r + 1) * nc] for r in range(nr)]
                d2_matrix[i2, j2] = solve_fast(sub, iterations=self.inner_iterations).value
        return solve_fast(d2_matrix, iterations=self.inner_iterations).value

    def matrix(self, battle: Battle, side: str, rng: random.Random):
        mine, theirs, values = super().matrix(battle, side, rng)
        if len(mine) <= 1 or len(theirs) <= 1:
            return mine, theirs, values
        sol = solve_fast(values, iterations=self.iterations)
        # 检查是否已有压倒性纯策略（次优动作差值 > skip_margin）
        row_ev = values @ sol.col
        col_ev = sol.row @ values
        row_order = sorted(range(len(mine)), key=lambda i: (sol.row[i] > 0.05, row_ev[i]), reverse=True)
        col_order = sorted(range(len(theirs)), key=lambda j: (sol.col[j] > 0.05, -col_ev[j]), reverse=True)
        if len(row_order) >= 2 and (row_ev[row_order[0]] - row_ev[row_order[1]]) > self.skip_margin and sol.row[row_order[0]] > 0.95:
            return mine, theirs, values
        top_r = row_order[: min(self.refine_top, len(mine))]
        top_c = col_order[: min(self.refine_top, len(theirs))]
        other = _other(side)
        refined = values.copy()
        for i in top_r:
            for j in top_c:
                child = battle.clone()
                child.rng.seed(self._crn_seed if self.crn else rng.getrandbits(32))
                pair = {side: mine[i], other: theirs[j]}
                child.step(pair["p1"], pair["p2"])
                refined[i, j] = self._depth3_value(child, side, rng)
        return mine, theirs, refined


def _rule_bot(battle: Battle, side: str, rng: random.Random) -> dict:
    if battle.pending.get(side):
        return greedy_replacement(battle, side, rng)
    return rule_policy(battle, side)


BOTS: Dict[str, Callable[[], Bot]] = {
    "random": lambda: random_action,
    "greedy": lambda: greedy_action,
    "rule": lambda: _rule_bot,
    "search1": lambda: SearchBot(),
    # 一步矩阵 + 双方贪心续演 3 回合（每格 1 次采样）
    "search_r3": lambda: SearchBot(samples=1, rollout_turns=3, name="search_r3"),
    "search_r3v2": lambda: SearchBot(samples=1, rollout_turns=3, evaluator="v2", name="search_r3v2"),
    "search_r6": lambda: SearchBot(samples=1, rollout_turns=6, name="search_r6"),
    # 两步矩阵博弈（第二层每方 top-4）
    "search2": lambda: DepthTwoBot(k=4),
    "search2k6": lambda: DepthTwoBot(k=6, name="search2k6"),
    # 公共随机数（降噪）
    "search1c": lambda: SearchBot(crn=True, name="search1c"),
    "search2c": lambda: DepthTwoBot(k=4, crn=True, name="search2c"),
    "search2c3": lambda: DepthTwoBot(k=4, crn=True, samples=3, name="search2c3"),
    # 会看威胁的估值 v3 + 根节点剪掉被压制的动作 + 公共随机数（2026-11-29 复盘后）
    "search2t": lambda: DepthTwoBot(k=4, evaluator="v3", crn=True, samples=2, prune=True, robust=0.3, name="search2t"),
    "search2v3": lambda: DepthTwoBot(k=4, evaluator="v3", name="search2v3"),
    # 估值网络（P5，data/models/value.npz）
    # 消融：只加“平手看对手可能怎么走 + 剪掉被压制动作”，估值不变
    "search2r": lambda: DepthTwoBot(k=4, prune=True, robust=0.3, name="search2r"),
    "search1n": lambda: SearchBot(evaluator="nn", name="search1n"),
    "search2n": lambda: DepthTwoBot(k=4, evaluator="nn", name="search2n"),
}


def make_nn_bot(model_path: str, depth: int = 2, robust: bool = False, greedy: bool = False,
                use_policy: bool = False, top_policy: bool = False):
    """指定模型文件的网络搜索 bot（迭代评测用）。

    robust：平手看对手可能怎么走 + 剪掉被压制动作；
    greedy：取混合策略里概率最高的动作，不抽样（评测用：同队伍同种子下完全确定）。
    """
    if robust:
        return DepthTwoBot(k=4, evaluator=f"nn:{model_path}", prune=True, robust=0.3, greedy=greedy,
                           use_policy=use_policy, top_policy=top_policy, name=f"search2nr[{model_path}]")
    if depth == 1:
        return SearchBot(evaluator=f"nn:{model_path}", greedy=greedy, name=f"search1n[{model_path}]")
    return DepthTwoBot(k=4, evaluator=f"nn:{model_path}", greedy=greedy, name=f"search2n[{model_path}]")


def _infoset(base: str, infer: str, worlds: int = 1, sample: bool = False, peek: tuple = (), meta: bool = False,
             team: bool = False, opp_model: str = "nash", source: str = "meta"):
    from seer.belief.bots import InfoSetBot

    library = team_prior = None
    if meta:
        from seer.belief.library import meta_library

        library = meta_library()
    if team:
        from seer.belief.team_prior import load_team_prior

        team_prior = load_team_prior(source)
    return InfoSetBot(base, infer=infer, worlds=worlds, sample=sample, peek=peek, library=library,
                      team_prior=team_prior, opp_model=opp_model)


def _nn_default_spec() -> str:
    from seer.learn.model import DEFAULT_MODEL

    prefix = "nn2pt" if _Path(POLICY_MODEL).exists() else "nn2r"
    return f"{prefix}:{DEFAULT_MODEL}"


def _infoset_worlds(prefix: str):
    """与对弈页面 AI 相同的不完全信息配置：完整推断 + 阵容先验 + 3 个抽样世界。"""
    from seer.belief.bots import InfoSetBot
    from seer.belief.library import meta_library
    from seer.belief.team_prior import load_team_prior
    from seer.learn.model import DEFAULT_MODEL

    return InfoSetBot(f"{prefix}:{DEFAULT_MODEL}", infer="full", library=meta_library(),
                      team_prior=load_team_prior("meta"), worlds=3, sample=True)


# 不完全信息（P4）：在隐藏配置的评测场里用（`arena --hidden`）
BOTS.update(
    {
        "default1": lambda: _infoset("search1", "none"),
        "belief1": lambda: _infoset("search1", "full"),
        "default2": lambda: _infoset("search2", "none"),
        "moves2": lambda: _infoset("search2", "moves"),
        "belief2": lambda: _infoset("search2", "full"),
        "belief2s4": lambda: _infoset("search2", "full", worlds=4, sample=True),
        # 诊断：偷看部分真相，拆解信息差来自“配置”还是“未登场物种”
        "peekb1": lambda: _infoset("search1", "none", peek=("builds",)),
        "peeks1": lambda: _infoset("search1", "none", peek=("species",)),
        "peekb2": lambda: _infoset("search2", "none", peek=("builds",)),
        "peeks2": lambda: _infoset("search2", "none", peek=("species",)),
        # 常见配置环境（视频转录，`arena --meta`）：阵容先验 + 换人行为推断 + 对手视角
        "m_default1": lambda: _infoset("search1", "none", meta=True),
        "m_team1": lambda: _infoset("search1", "full", meta=True, team=True),
        "m_view1": lambda: _infoset("search1", "full", meta=True, team=True, opp_model="view"),
        "m_default2": lambda: _infoset("search2", "none", meta=True),
        "m_belief2": lambda: _infoset("search2", "full", meta=True),
        "m_team2": lambda: _infoset("search2", "full", meta=True, team=True),
        "m_view2": lambda: _infoset("search2", "full", meta=True, team=True, opp_model="view"),
        "m_peeks2": lambda: _infoset("search2", "none", meta=True, peek=("species",)),
        # 估值网络底座的不完全信息评测（Step 3 重验 P4 信息价值）
        "m_default2n": lambda: _infoset(_nn_default_spec(), "none", meta=True),
        "m_belief2n": lambda: _infoset(_nn_default_spec(), "full", meta=True),
        "m_team2n": lambda: _infoset(_nn_default_spec(), "full", meta=True, team=True),
        "m_view2n": lambda: _infoset(_nn_default_spec(), "full", meta=True, team=True, opp_model="view"),
        "m_open2n": lambda: make_bot(_nn_default_spec()),
        # 对弈页面 AI 的两种出招方式对照：DUCT-600 访问分布 vs 根节点联合矩阵纳什（3 个信念世界）
        "m_duct3": lambda: _infoset_worlds("duct600"),
        "m_ductmx3": lambda: _infoset_worlds("ductmx"),
        # 同一套机制在 data/pets 的 49 只上（`arena --team-pool pets`）
        "p_team1": lambda: _infoset("search1", "full", team=True, source="pets"),
        "p_view1": lambda: _infoset("search1", "full", team=True, opp_model="view", source="pets"),
        "p_team2": lambda: _infoset("search2", "full", team=True, source="pets"),
        "p_view2": lambda: _infoset("search2", "full", team=True, opp_model="view", source="pets"),
    }
)


def make_bot(name: str) -> Bot:
    import re

    m_duct = re.fullmatch(r"duct(\d+)d(\d+):(.*)", name)
    if m_duct:
        from seer.solve.duct import DUCTBot

        return DUCTBot(m_duct.group(3), sims=int(m_duct.group(1)), max_depth=int(m_duct.group(2)), name=name)
    if name.startswith("nn3pt:"):      # 选择性三步矩阵博弈 + 策略头排序
        return DepthThreeBot(evaluator=f"nn:{name.split(':', 1)[1]}", prune=True, robust=0.3, top_policy=True, name=name)
    if name.startswith("ductmx:"):     # 建议模式：DUCT-600 + 根节点联合矩阵补齐 + 纳什均衡（推荐比例与胜率自洽）
        from seer.solve.duct import DUCTBot

        return DUCTBot(name.split(":", 1)[1], sims=600, name=name, matrix_root=True)
    if name.startswith("duct600:"):    # Open-Loop DUCT-MCTS（600 次模拟）
        from seer.solve.duct import DUCTBot

        return DUCTBot(name.split(":", 1)[1], sims=600, name=name)
    if name.startswith("duct:"):       # Open-Loop DUCT-MCTS（300 次模拟）
        from seer.solve.duct import DUCTBot

        return DUCTBot(name.split(":", 1)[1], sims=300, name=name)
    if name.startswith("nn2pt:"):      # 双头网络：第二层用策略头排序（根节点不硬剪枝）
        return make_nn_bot(name.split(":", 1)[1], robust=True, top_policy=True)
    if name.startswith("nn2rp:"):      # 双头网络：策略头剪枝 + robust
        return make_nn_bot(name.split(":", 1)[1], robust=True, use_policy=True)
    if name.startswith("nn2rg:"):      # 评测用：robust + 取 argmax（不抽样）
        return make_nn_bot(name.split(":", 1)[1], robust=True, greedy=True)
    if name.startswith("nn2g:"):       # 评测用：两步 + 取 argmax（不抽样）
        return make_nn_bot(name.split(":", 1)[1], depth=2, greedy=True)
    if name.startswith("nn2r:"):
        return make_nn_bot(name.split(":", 1)[1], robust=True)
    if name.startswith("nn1:") or name.startswith("nn2:"):
        return make_nn_bot(name.split(":", 1)[1], depth=int(name[2]))
    if name not in BOTS:
        raise KeyError(f"没有名为 {name} 的 bot；可选 {sorted(BOTS)}")
    return BOTS[name]()


__all__ = ["BOTS", "SearchBot", "evaluate", "make_bot", "greedy_replacement"]
