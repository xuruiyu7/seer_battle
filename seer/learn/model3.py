# -*- coding: utf-8 -*-
"""实体注意力三头网络（纯 numpy）：全局特征 + 12 精灵跨队注意力 + 价值 / 常规策略 / 倒下选替补指针头。

输入 357 维（features_v6e）：
- [:189] 全局与在场特征（v5p）；
- [189:273] 己方 6 只精灵 × 14 维动态角色向量（0 号位=在场，1..5 号位=替补）；
- [273:357] 敌方 6 只精灵 × 14 维动态角色向量。

架构：
1. 共享实体编码器（14 -> 32, tanh）：己方与敌方 12 只精灵共享同一编码权重；
2. 跨队注意力（32 -> 16）：每只己方精灵向敌方存活精灵做注意力交互（学谁克谁、谁替谁联防/消强）；
3. 置换不变池化（mean + max）：汇总成全局状态表示（349 维）输入主干 MLP（192 -> 96）；
4. 三输出头：
   - 价值头（logit_v -> P(赢)）；
   - 常规 9 槽位策略头（4 技能 + 5 替补）；
   - 替补选人指针头（用 5 个替补槽位融合上下文后的实体表示 Z_bench + 主干上下文直接打分，专攻 pending 救场/推队选人）。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from seer.learn.features6 import ENTITY_DIM, GLOBAL_DIM, TEAM_SLOTS

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "data" / "models"
SLOTS = 9
BENCH_SLOTS = 5
ENT_DIM = 32
ATT_DIM = 16
REP_HIDDEN = 32


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class EntityPolicyValueNet:
    def __init__(self, hidden: Sequence[int] = (192, 96), seed: int = 0):
        rng = np.random.default_rng(seed)
        self.hidden = [int(h) for h in hidden]
        self.trunk_in = GLOBAL_DIM + 2 * (ENT_DIM + ATT_DIM) + 2 * ENT_DIM  # 189 + 96 + 64 = 349
        self.mean_g = np.zeros(GLOBAL_DIM, dtype=np.float32)
        self.std_g = np.ones(GLOBAL_DIM, dtype=np.float32)
        self.mean_e = np.zeros(ENTITY_DIM, dtype=np.float32)
        self.std_e = np.ones(ENTITY_DIM, dtype=np.float32)

        def _w(fan_in: int, fan_out: int) -> np.ndarray:
            return (rng.standard_normal((fan_in, fan_out)) * math.sqrt(1.0 / fan_in)).astype(np.float32)

        self.params: Dict[str, np.ndarray] = {
            "We": _w(ENTITY_DIM, ENT_DIM),
            "be": np.zeros(ENT_DIM, dtype=np.float32),
            "Wq": _w(ENT_DIM, ATT_DIM),
            "Wk": _w(ENT_DIM, ATT_DIM),
            "Wva": _w(ENT_DIM, ATT_DIM),
        }
        sizes = [self.trunk_in, *self.hidden]
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.params[f"W{i}"] = _w(a, b)
            self.params[f"b{i}"] = np.zeros(b, dtype=np.float32)
        last = sizes[-1]
        z_dim = ENT_DIM + ATT_DIM
        self.params["Wv"] = _w(last, 1)
        self.params["bv"] = np.zeros(1, dtype=np.float32)
        self.params["Wp"] = _w(last, SLOTS)
        self.params["bp"] = np.zeros(SLOTS, dtype=np.float32)
        self.params["Wr_ent"] = _w(z_dim, REP_HIDDEN)
        self.params["Wr_ctx"] = _w(last, REP_HIDDEN)
        self.params["br_h"] = np.zeros(REP_HIDDEN, dtype=np.float32)
        self.params["Wr_out"] = _w(REP_HIDDEN, 1)
        self.params["br_out"] = np.zeros(1, dtype=np.float32)

    def _forward_full(
        self,
        x: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        keep_prob: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        b = x.shape[0]
        p = self.params
        g_raw = x[:, :GLOBAL_DIM]
        e_my_raw = x[:, GLOBAL_DIM:GLOBAL_DIM + TEAM_SLOTS * ENTITY_DIM].reshape(b, TEAM_SLOTS, ENTITY_DIM)
        e_foe_raw = x[:, GLOBAL_DIM + TEAM_SLOTS * ENTITY_DIM:GLOBAL_DIM + 2 * TEAM_SLOTS * ENTITY_DIM].reshape(
            b, TEAM_SLOTS, ENTITY_DIM
        )
        m_my = (e_my_raw[:, :, 0] > 0.0).astype(np.float32)
        m_foe = (e_foe_raw[:, :, 0] > 0.0).astype(np.float32)

        g = ((g_raw - self.mean_g) / self.std_g).astype(np.float32)
        e_my = (((e_my_raw - self.mean_e) / self.std_e) * m_my[:, :, None]).astype(np.float32)
        e_foe = (((e_foe_raw - self.mean_e) / self.std_e) * m_foe[:, :, None]).astype(np.float32)

        h_my = np.tanh(e_my @ p["We"] + p["be"]) * m_my[:, :, None]
        h_foe = np.tanh(e_foe @ p["We"] + p["be"]) * m_foe[:, :, None]

        q = h_my @ p["Wq"]
        k = h_foe @ p["Wk"]
        v = h_foe @ p["Wva"]
        scale = 1.0 / math.sqrt(ATT_DIM)
        scores = np.einsum("btd,bsd->bts", q, k) * scale
        scores_masked = scores + np.where(m_foe[:, None, :] > 0.0, 0.0, -1e9).astype(np.float32)
        scores_shift = scores_masked - scores_masked.max(axis=-1, keepdims=True)
        ex = np.exp(scores_shift) * m_foe[:, None, :]
        att = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
        c_my = np.einsum("bts,bsd->btd", att, v) * m_my[:, :, None]
        z_my = np.concatenate([h_my, c_my], axis=-1)

        cnt_my = np.maximum(m_my.sum(axis=1, keepdims=True), 1.0)
        pool_my_mean = z_my.sum(axis=1) / cnt_my
        my_any = (m_my.sum(axis=1, keepdims=True) > 0.0).astype(np.float32)
        z_my_masked = np.where(m_my[:, :, None] > 0.0, z_my, -1e9)
        idx_my_max = np.argmax(z_my_masked, axis=1)
        pool_my_max = np.where(
            my_any > 0.0, np.take_along_axis(z_my, idx_my_max[:, None, :], axis=1)[:, 0, :], 0.0
        )

        cnt_foe = np.maximum(m_foe.sum(axis=1, keepdims=True), 1.0)
        pool_foe_mean = h_foe.sum(axis=1) / cnt_foe
        foe_any = (m_foe.sum(axis=1, keepdims=True) > 0.0).astype(np.float32)
        h_foe_masked = np.where(m_foe[:, :, None] > 0.0, h_foe, -1e9)
        idx_foe_max = np.argmax(h_foe_masked, axis=1)
        pool_foe_max = np.where(
            foe_any > 0.0, np.take_along_axis(h_foe, idx_foe_max[:, None, :], axis=1)[:, 0, :], 0.0
        )

        t0 = np.concatenate([g, pool_my_mean, pool_my_max, pool_foe_mean, pool_foe_max], axis=1)
        h_act = t0
        trunk_z = []
        trunk_h = []
        dmasks = [] if (rng is not None and keep_prob < 1.0) else None
        for i in range(len(self.hidden)):
            z = np.tanh(h_act @ p[f"W{i}"] + p[f"b{i}"])
            trunk_z.append(z)
            if dmasks is not None:
                md = (rng.random(z.shape) < keep_prob).astype(np.float32) / np.float32(keep_prob)
                h_act = z * md
                dmasks.append(md)
            else:
                h_act = z
            trunk_h.append(h_act)

        logit_v = (h_act @ p["Wv"] + p["bv"])[:, 0]
        logits_p = h_act @ p["Wp"] + p["bp"]
        z_bench = z_my[:, 1:TEAM_SLOTS, :]
        r_pre = z_bench @ p["Wr_ent"] + (h_act @ p["Wr_ctx"])[:, None, :] + p["br_h"]
        r_h = np.tanh(r_pre)
        logits_r = (r_h @ p["Wr_out"] + p["br_out"])[:, :, 0]

        cache = {
            "e_my": e_my, "e_foe": e_foe, "m_my": m_my, "m_foe": m_foe,
            "h_my": h_my, "h_foe": h_foe, "q": q, "k": k, "v": v, "att": att,
            "cnt_my": cnt_my, "my_any": my_any, "idx_my_max": idx_my_max,
            "cnt_foe": cnt_foe, "foe_any": foe_any, "idx_foe_max": idx_foe_max,
            "t0": t0, "trunk_z": trunk_z, "trunk_h": trunk_h, "dmasks": dmasks,
            "h_trunk": h_act, "z_bench": z_bench, "r_h": r_h,
        }
        return logit_v, logits_p, logits_r, cache

    def _backward(
        self,
        gv: np.ndarray,
        gp: np.ndarray,
        gr: np.ndarray,
        cache: dict,
        l2: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        p = self.params
        grads: Dict[str, np.ndarray] = {}
        b = gv.shape[0]
        h_trunk = cache["h_trunk"]
        z_bench = cache["z_bench"]
        r_h = cache["r_h"]
        z_dim = ENT_DIM + ATT_DIM

        # 1. 替补指针头反传
        gr3 = gr[:, :, None]
        grads["Wr_out"] = r_h.reshape(-1, REP_HIDDEN).T @ gr3.reshape(-1, 1) + l2 * p["Wr_out"]
        grads["br_out"] = gr.sum(axis=(0, 1)).reshape(1)
        dr_h = gr3 @ p["Wr_out"].T
        dr_pre = dr_h * (1.0 - r_h ** 2)
        grads["br_h"] = dr_pre.sum(axis=(0, 1))
        grads["Wr_ent"] = z_bench.reshape(-1, z_dim).T @ dr_pre.reshape(-1, REP_HIDDEN) + l2 * p["Wr_ent"]
        dz_bench = dr_pre @ p["Wr_ent"].T
        dr_ctx = dr_pre.sum(axis=1)
        grads["Wr_ctx"] = h_trunk.T @ dr_ctx + l2 * p["Wr_ctx"]
        dh_from_r = dr_ctx @ p["Wr_ctx"].T

        # 2. 价值头 + 常规策略头 + 主干反传
        grads["Wv"] = h_trunk.T @ gv + l2 * p["Wv"]
        grads["bv"] = gv.sum(axis=0)
        grads["Wp"] = h_trunk.T @ gp + l2 * p["Wp"]
        grads["bp"] = gp.sum(axis=0)
        dh = gv @ p["Wv"].T + gp @ p["Wp"].T + dh_from_r

        trunk_z = cache["trunk_z"]
        trunk_h = cache["trunk_h"]
        dmasks = cache["dmasks"]
        t0 = cache["t0"]
        for i in reversed(range(len(self.hidden))):
            if dmasks is not None:
                dh = dh * dmasks[i]
            dz = dh * (1.0 - trunk_z[i] ** 2)
            in_act = t0 if i == 0 else trunk_h[i - 1]
            grads[f"W{i}"] = in_act.T @ dz + l2 * p[f"W{i}"]
            grads[f"b{i}"] = dz.sum(axis=0)
            dh = dz @ p[f"W{i}"].T

        # 3. 池化反传
        off = GLOBAL_DIM
        dpool_my_mean = dh[:, off:off + z_dim]
        off += z_dim
        dpool_my_max = dh[:, off:off + z_dim]
        off += z_dim
        dpool_foe_mean = dh[:, off:off + ENT_DIM]
        off += ENT_DIM
        dpool_foe_max = dh[:, off:off + ENT_DIM]

        m_my = cache["m_my"]
        m_foe = cache["m_foe"]
        dz_my = (dpool_my_mean / cache["cnt_my"])[:, None, :] * m_my[:, :, None]
        rows_b = np.arange(b)[:, None]
        dz_my[rows_b, cache["idx_my_max"], np.arange(z_dim)[None, :]] += dpool_my_max * cache["my_any"]
        dz_my[:, 1:TEAM_SLOTS, :] += dz_bench
        dz_my = dz_my * m_my[:, :, None]

        dh_my = dz_my[:, :, :ENT_DIM].copy()
        dc_my = dz_my[:, :, ENT_DIM:]

        dh_foe = (dpool_foe_mean / cache["cnt_foe"])[:, None, :] * m_foe[:, :, None]
        dh_foe[rows_b, cache["idx_foe_max"], np.arange(ENT_DIM)[None, :]] += dpool_foe_max * cache["foe_any"]
        dh_foe = dh_foe * m_foe[:, :, None]

        # 4. 跨队注意力反传
        att = cache["att"]
        q = cache["q"]
        k = cache["k"]
        v = cache["v"]
        h_my = cache["h_my"]
        h_foe = cache["h_foe"]
        da = np.einsum("btd,bsd->bts", dc_my, v)
        dv = np.einsum("bts,btd->bsd", att, dc_my)
        ds = att * (da - np.sum(da * att, axis=-1, keepdims=True))
        ds_scaled = ds * (1.0 / math.sqrt(ATT_DIM))
        dq = np.einsum("bts,bsd->btd", ds_scaled, k)
        dk = np.einsum("bts,btd->bsd", ds_scaled, q)

        grads["Wq"] = h_my.reshape(-1, ENT_DIM).T @ dq.reshape(-1, ATT_DIM) + l2 * p["Wq"]
        grads["Wk"] = h_foe.reshape(-1, ENT_DIM).T @ dk.reshape(-1, ATT_DIM) + l2 * p["Wk"]
        grads["Wva"] = h_foe.reshape(-1, ENT_DIM).T @ dv.reshape(-1, ATT_DIM) + l2 * p["Wva"]

        dh_my = (dh_my + dq @ p["Wq"].T) * m_my[:, :, None]
        dh_foe = (dh_foe + dk @ p["Wk"].T + dv @ p["Wva"].T) * m_foe[:, :, None]

        # 5. 共享实体编码器反传
        dz_e_my = dh_my * (1.0 - h_my ** 2) * m_my[:, :, None]
        dz_e_foe = dh_foe * (1.0 - h_foe ** 2) * m_foe[:, :, None]
        grads["We"] = (
            cache["e_my"].reshape(-1, ENTITY_DIM).T @ dz_e_my.reshape(-1, ENT_DIM)
            + cache["e_foe"].reshape(-1, ENTITY_DIM).T @ dz_e_foe.reshape(-1, ENT_DIM)
            + l2 * p["We"]
        )
        grads["be"] = dz_e_my.sum(axis=(0, 1)) + dz_e_foe.sum(axis=(0, 1))
        return grads

    def _predict_one(self, x1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """单样本极速推理路径：跳过 3D einsum/take_along_axis 与 cache 分配，仅对存活精灵做 2D BLAS。"""
        p = self.params
        g = (x1[:GLOBAL_DIM] - self.mean_g) / self.std_g
        e_my_raw = x1[GLOBAL_DIM:GLOBAL_DIM + TEAM_SLOTS * ENTITY_DIM].reshape(TEAM_SLOTS, ENTITY_DIM)
        e_foe_raw = x1[GLOBAL_DIM + TEAM_SLOTS * ENTITY_DIM:GLOBAL_DIM + 2 * TEAM_SLOTS * ENTITY_DIM].reshape(
            TEAM_SLOTS, ENTITY_DIM
        )
        m_my = e_my_raw[:, 0] > 0.0
        m_foe = e_foe_raw[:, 0] > 0.0
        has_my = bool(m_my.any())
        has_foe = bool(m_foe.any())

        if has_foe:
            h_foe_a = np.tanh(((e_foe_raw[m_foe] - self.mean_e) / self.std_e) @ p["We"] + p["be"])
            pool_foe_mean = h_foe_a.mean(axis=0)
            pool_foe_max = h_foe_a.max(axis=0)
        else:
            h_foe_a = None
            pool_foe_mean = np.zeros(ENT_DIM, dtype=np.float32)
            pool_foe_max = pool_foe_mean

        if has_my:
            h_my_a = np.tanh(((e_my_raw[m_my] - self.mean_e) / self.std_e) @ p["We"] + p["be"])
            if has_foe:
                q_a = h_my_a @ p["Wq"]
                k_a = h_foe_a @ p["Wk"]
                v_a = h_foe_a @ p["Wva"]
                sc = (q_a @ k_a.T) * np.float32(1.0 / math.sqrt(ATT_DIM))
                sc -= sc.max(axis=1, keepdims=True)
                ex = np.exp(sc)
                att = ex / np.maximum(ex.sum(axis=1, keepdims=True), np.float32(1e-12))
                c_my_a = att @ v_a
            else:
                c_my_a = np.zeros((len(h_my_a), ATT_DIM), dtype=np.float32)
            z_my_a = np.concatenate((h_my_a, c_my_a), axis=1)
            pool_my_mean = z_my_a.mean(axis=0)
            pool_my_max = z_my_a.max(axis=0)
            z_my_full = np.zeros((TEAM_SLOTS, ENT_DIM + ATT_DIM), dtype=np.float32)
            z_my_full[m_my] = z_my_a
            z_bench = z_my_full[1:]
        else:
            pool_my_mean = np.zeros(ENT_DIM + ATT_DIM, dtype=np.float32)
            pool_my_max = pool_my_mean
            z_bench = np.zeros((BENCH_SLOTS, ENT_DIM + ATT_DIM), dtype=np.float32)

        h_act = np.concatenate((g, pool_my_mean, pool_my_max, pool_foe_mean, pool_foe_max))
        for i in range(len(self.hidden)):
            h_act = np.tanh(h_act @ p[f"W{i}"] + p[f"b{i}"])

        logit_v = float(h_act @ p["Wv"][:, 0] + p["bv"][0])
        prob_v = np.array([1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_v))))], dtype=np.float32)
        logits_p = (h_act @ p["Wp"] + p["bp"])[None, :]
        r_h = np.tanh(z_bench @ p["Wr_ent"] + (h_act @ p["Wr_ctx"] + p["br_h"]))
        logits_r = (r_h @ p["Wr_out"][:, 0] + p["br_out"][0])[None, :]
        return prob_v, logits_p, logits_r

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            return self._predict_one(arr)
        if arr.shape[0] == 1:
            return self._predict_one(arr[0])
        logit_v, logits_p, logits_r, _ = self._forward_full(arr)
        prob_v = 1.0 / (1.0 + np.exp(-np.clip(logit_v, -30.0, 30.0)))
        return prob_v, logits_p, logits_r

    def save(self, path: Path, **meta) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            net_type=np.array("entity_v8"),
            hidden=np.array(self.hidden),
            mean_g=self.mean_g,
            std_g=self.std_g,
            mean_e=self.mean_e,
            std_e=self.std_e,
            **self.params,
            **{f"meta_{k}": np.array(str(v)) for k, v in meta.items()},
        )

    @classmethod
    def load(cls, path: Path) -> "EntityPolicyValueNet":
        data = np.load(path)
        net = cls([int(v) for v in data["hidden"]])
        for key in list(net.params):
            net.params[key] = data[key].astype(np.float32)
        net.mean_g = data["mean_g"].astype(np.float32)
        net.std_g = data["std_g"].astype(np.float32)
        net.mean_e = data["mean_e"].astype(np.float32)
        net.std_e = data["std_e"].astype(np.float32)
        return net


def _load(paths: List[str]):
    xs, ys, gs, ps, ms, rps, rms = [], [], [], [], [], [], []
    offset = 0
    for path in paths:
        d = np.load(path)
        n = len(d["y"])
        xs.append(d["x"].astype(np.float32))
        ys.append(d["y"].astype(np.float32))
        ps.append(d["p"].astype(np.float32))
        ms.append(d["pmask"].astype(np.float32))
        if "rp" in d and "rmask" in d:
            rps.append(d["rp"].astype(np.float32))
            rms.append(d["rmask"].astype(np.float32))
        else:
            rps.append(np.zeros((n, BENCH_SLOTS), dtype=np.float32))
            rms.append(np.zeros((n, BENCH_SLOTS), dtype=np.float32))
        g = d["game"] + offset
        gs.append(g)
        offset = int(g.max()) + 1
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(gs),
        np.concatenate(ps),
        np.concatenate(ms),
        np.concatenate(rps),
        np.concatenate(rms),
    )


def split_masks(g: np.ndarray, seed: int = 0):
    rng = np.random.default_rng(seed)
    games = np.unique(g)
    games = games[rng.permutation(len(games))]
    n = len(games)
    n_val = max(1, int(n * 0.1))
    n_test = max(1, int(n * 0.1))
    train = set(games[: n - n_val - n_test].tolist())
    val = set(games[n - n_val - n_test : n - n_test].tolist())
    test = set(games[n - n_test :].tolist())
    return (
        np.array([v in train for v in g]),
        np.array([v in val for v in g]),
        np.array([v in test for v in g]),
    )


def _masked_ce_and_grad(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray, labelled: np.ndarray, weight: float):
    mm = np.where(mask > 0, 0.0, -1e9).astype(np.float32)
    lp = logits + mm
    lp = lp - lp.max(axis=1, keepdims=True)
    ex = np.exp(lp) * mask
    prob = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    lab = labelled[:, None]
    n_lab = max(1.0, float(labelled.sum()))
    grad = np.float32(weight) * ((prob - targets) * mask * lab) / np.float32(n_lab)
    return grad.astype(np.float32)


def _evaluate(net: EntityPolicyValueNet, x, y, p, mask, rp, rmask) -> dict:
    prob_v, logits_p, logits_r = net.predict(x)
    value_ce = log_loss(prob_v, y)
    acc = float(np.mean((prob_v > 0.5) == (y > 0.5)))

    labelled_p = (mask.sum(axis=1) > 0) & (p.sum(axis=1) > 0.99)
    if labelled_p.any():
        mm = np.where(mask[labelled_p] > 0, 0.0, -1e9)
        lp = logits_p[labelled_p] + mm
        lp = lp - lp.max(axis=1, keepdims=True)
        ex = np.exp(lp) * mask[labelled_p]
        prob_p = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        ce_p = float(-np.sum(p[labelled_p] * np.log(np.maximum(prob_p, 1e-12))) / labelled_p.sum())
        uni_p = float(
            -np.sum(p[labelled_p] * np.log(np.maximum(mask[labelled_p] / mask[labelled_p].sum(axis=1, keepdims=True), 1e-12)))
            / labelled_p.sum()
        )
        top1_p = float(np.mean(np.argmax(prob_p, axis=1) == np.argmax(p[labelled_p], axis=1)))
    else:
        ce_p = uni_p = float("nan")
        top1_p = 0.0

    labelled_r = (rmask.sum(axis=1) > 0) & (rp.sum(axis=1) > 0.99)
    if labelled_r.any():
        rm = np.where(rmask[labelled_r] > 0, 0.0, -1e9)
        lr_ = logits_r[labelled_r] + rm
        lr_ = lr_ - lr_.max(axis=1, keepdims=True)
        exr = np.exp(lr_) * rmask[labelled_r]
        prob_r = exr / np.maximum(exr.sum(axis=1, keepdims=True), 1e-12)
        ce_r = float(-np.sum(rp[labelled_r] * np.log(np.maximum(prob_r, 1e-12))) / labelled_r.sum())
        top1_r = float(np.mean(np.argmax(prob_r, axis=1) == np.argmax(rp[labelled_r], axis=1)))
    else:
        ce_r = float("nan")
        top1_r = 0.0

    total = value_ce + (0.0 if math.isnan(ce_p) else ce_p) + (0.0 if math.isnan(ce_r) else 0.5 * ce_r)
    return {
        "value": value_ce,
        "acc": acc,
        "policy": ce_p,
        "uniform": uni_p,
        "top1": top1_p,
        "replace": ce_r,
        "replace_top1": top1_r,
        "total": total,
    }


def train(
    paths: List[str],
    out: Path,
    hidden: Tuple[int, ...] = (192, 96),
    epochs: int = 35,
    batch: int = 512,
    lr: float = 8e-4,
    l2: float = 3e-4,
    seed: int = 0,
    policy_weight: float = 1.0,
    replace_weight: float = 0.5,
    dropout: float = 0.12,
    log=print,
) -> dict:
    x, y, g, p, mask, rp, rmask = _load(paths)
    mt, mv, ms = split_masks(g, seed)
    xt, xv, xs = x[mt], x[mv], x[ms]
    yt, yv, ys = y[mt], y[mv], y[ms]
    pt, pv_, ps = p[mt], p[mv], p[ms]
    mt_, mv_, ms_ = mask[mt], mask[mv], mask[ms]
    rpt, rpv, rps = rp[mt], rp[mv], rp[ms]
    rmt, rmv, rms = rmask[mt], rmask[mv], rmask[ms]

    net = EntityPolicyValueNet(hidden=hidden, seed=seed)
    net.mean_g = xt[:, :GLOBAL_DIM].mean(axis=0).astype(np.float32)
    net.std_g = (xt[:, :GLOBAL_DIM].std(axis=0) + 1e-6).astype(np.float32)
    e_all = np.concatenate(
        [
            xt[:, GLOBAL_DIM:GLOBAL_DIM + TEAM_SLOTS * ENTITY_DIM].reshape(-1, ENTITY_DIM),
            xt[:, GLOBAL_DIM + TEAM_SLOTS * ENTITY_DIM:GLOBAL_DIM + 2 * TEAM_SLOTS * ENTITY_DIM].reshape(-1, ENTITY_DIM),
        ],
        axis=0,
    )
    alive_rows = e_all[e_all[:, 0] > 0.0]
    if len(alive_rows) > 0:
        net.mean_e = alive_rows.mean(axis=0).astype(np.float32)
        net.std_e = (alive_rows.std(axis=0) + 1e-6).astype(np.float32)

    rng = np.random.default_rng(seed)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in net.params.items()}
    step = 0
    best = (math.inf, None)
    labelled_pt = (mt_.sum(axis=1) > 0) & (pt.sum(axis=1) > 0.99)
    labelled_rt = (rmt.sum(axis=1) > 0) & (rpt.sum(axis=1) > 0.99)
    keep_prob = 1.0 - float(dropout)
    log(
        f"训练 {len(yt)} / 验证 {len(yv)} / 测试 {len(ys)} 个样本；"
        f"常规策略标签 {float(labelled_pt.mean()):.0%}，替补选人标签 {float(labelled_rt.mean()):.0%}"
    )

    for epoch in range(epochs):
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs))))
        order = rng.permutation(len(xt))
        for start in range(0, len(xt), batch):
            idx = order[start:start + batch]
            xb, yb = xt[idx], yt[idx]
            pb, mb, lab_p = pt[idx], mt_[idx], labelled_pt[idx]
            rpb, rmb, lab_r = rpt[idx], rmt[idx], labelled_rt[idx]

            logit_v, logits_p, logits_r, cache = net._forward_full(xb, rng=rng, keep_prob=keep_prob)
            prob_v = 1.0 / (1.0 + np.exp(-np.clip(logit_v, -30.0, 30.0)))
            gv = ((prob_v - yb) / np.float32(len(xb)))[:, None].astype(np.float32)
            gp = _masked_ce_and_grad(logits_p, pb, mb, lab_p, policy_weight)
            gr = _masked_ce_and_grad(logits_r, rpb, rmb, lab_r, replace_weight)

            grads = net._backward(gv, gp, gr, cache, l2=l2)
            step += 1
            for key, grad in grads.items():
                m, v = state[key]
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad * grad
                state[key] = (m, v)
                mh = m / (1 - 0.9 ** step)
                vh = v / (1 - 0.999 ** step)
                net.params[key] -= lr_now * mh / (np.sqrt(vh) + 1e-8)

        val = _evaluate(net, xv, yv, pv_, mv_, rpv, rmv)
        r_str = f"{val['replace']:.4f}" if not math.isnan(val["replace"]) else "n/a"
        log(
            f"  第 {epoch + 1} 轮 验证 价值 {val['value']:.4f}  "
            f"策略 {val['policy']:.4f}  替补 {r_str}  合计 {val['total']:.4f}"
        )
        if val["total"] < best[0]:
            best = (val["total"], {k: v.copy() for k, v in net.params.items()})
    if best[1] is not None:
        net.params = best[1]

    test = _evaluate(net, xs, ys, ps, ms_, rps, rms)
    base_ll = log_loss(np.full_like(ys, yt.mean()), ys)
    report = {
        "value_logloss": test["value"],
        "value_accuracy": test["acc"],
        "policy_logloss": test["policy"],
        "policy_top1": test["top1"],
        "replace_logloss": test["replace"],
        "replace_top1": test["replace_top1"],
        "val_logloss": test["value"],
        "val_accuracy": test["acc"],
        "test_logloss": test["value"],
        "baseline_logloss": base_ll,
        "calibration": [],
        "seconds": 0.0,
    }
    net.save(out, **{k: v for k, v in report.items() if k != "calibration"}, data=",".join(paths))
    log(f"**测试集** 价值交叉熵 {test['value']:.4f}（常数基线 {base_ll:.4f}）准确率 {test['acc']:.3f}")
    log(
        f"**策略** 交叉熵 {test['policy']:.4f}（均匀 {test['uniform']:.4f}，首选一致 {test['top1']:.1%}） | "
        f"**替补选人** 交叉熵 {test['replace']:.4f}（首选一致 {test['replace_top1']:.1%}）"
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="训练 v8 实体注意力三头网络")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", default=str(MODELS / "entity_v8.npz"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--hidden", type=int, nargs="+", default=[192, 96])
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--l2", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--policy-weight", type=float, default=1.0)
    parser.add_argument("--replace-weight", type=float, default=0.5)
    args = parser.parse_args(argv)
    start = time.perf_counter()
    report = train(
        args.data,
        Path(args.out),
        hidden=tuple(args.hidden),
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
        dropout=args.dropout,
        policy_weight=args.policy_weight,
        replace_weight=args.replace_weight,
    )
    report["seconds"] = round(time.perf_counter() - start, 1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


__all__ = ["EntityPolicyValueNet", "train", "log_loss"]

if __name__ == "__main__":
    raise SystemExit(main())
