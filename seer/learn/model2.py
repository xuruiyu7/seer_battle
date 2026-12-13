# -*- coding: utf-8 -*-
"""价值 + 策略双头网络（纯 numpy）。

输入 111 维（features3），共享两层 64-32 的 trunk，两个输出头：
- 价值头：我方获胜概率（BCE，标签 = 终局胜负）；
- 策略头：9 个槽位（4 技能 + 5 替补）的 logit，用自对弈时搜索给出的**混合策略**做 soft 标签
  （masked cross-entropy，只对合法且有标签的槽位算）。

    python -m seer.learn.model2 --data data/learn/pol/r*.npz --out data/models/policy_v1.npz

保存的 npz 同时包含两个头，以及标准化参数；`PolicyValueNet.load()` 可直接加载。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "data" / "models"
SLOTS = 9


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class PolicyValueNet:
    def __init__(self, sizes: Sequence[int], seed: int = 0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.params: Dict[str, np.ndarray] = {}
        for i, (a, b) in enumerate(zip(self.sizes[:-1], self.sizes[1:])):
            self.params[f"W{i}"] = (rng.standard_normal((a, b)) * np.sqrt(1.0 / a)).astype(np.float32)
            self.params[f"b{i}"] = np.zeros(b, dtype=np.float32)
        last = self.sizes[-1]
        self.params["Wv"] = (rng.standard_normal((last, 1)) * np.sqrt(1.0 / last)).astype(np.float32)
        self.params["bv"] = np.zeros(1, dtype=np.float32)
        self.params["Wp"] = (rng.standard_normal((last, SLOTS)) * np.sqrt(1.0 / last)).astype(np.float32)
        self.params["bp"] = np.zeros(SLOTS, dtype=np.float32)
        self.mean = np.zeros(self.sizes[0], dtype=np.float32)
        self.std = np.ones(self.sizes[0], dtype=np.float32)

    # -- 前向 --------------------------------------------------------------
    def _forward(self, x: np.ndarray):
        h = ((x - self.mean) / self.std).astype(np.float32)
        cache = [h]
        for i in range(len(self.sizes) - 1):
            h = np.tanh(h @ self.params[f"W{i}"] + self.params[f"b{i}"])
            cache.append(h)
        logit_v = cache[-1] @ self.params["Wv"] + self.params["bv"]
        logits_p = cache[-1] @ self.params["Wp"] + self.params["bp"]
        return logit_v[:, 0], logits_p, cache

    def predict(self, x: np.ndarray):
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        logit_v, logits_p, _ = self._forward(x)
        return 1.0 / (1.0 + np.exp(-logit_v)), logits_p

    # -- 存取 --------------------------------------------------------------
    def save(self, path: Path, **meta) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std, sizes=np.array(self.sizes), **self.params,
                 **{f"meta_{k}": np.array(str(v)) for k, v in meta.items()})

    @classmethod
    def load(cls, path: Path) -> "PolicyValueNet":
        data = np.load(path)
        net = cls([int(v) for v in data["sizes"]])
        for key in list(net.params):
            net.params[key] = data[key]
        net.mean, net.std = data["mean"], data["std"]
        return net


def _load(paths: List[str]):
    xs, ys, gs, ps, ms = [], [], [], [], []
    offset = 0
    for path in paths:
        d = np.load(path)
        xs.append(d["x"].astype(np.float32))
        ys.append(d["y"].astype(np.float32))
        ps.append(d["p"].astype(np.float32))
        ms.append(d["pmask"].astype(np.float32))
        g = d["game"] + offset
        gs.append(g)
        offset = int(g.max()) + 1
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(gs),
            np.concatenate(ps), np.concatenate(ms))


def split_masks(g: np.ndarray, seed: int = 0):
    rng = np.random.default_rng(seed)
    games = np.unique(g)
    games = games[rng.permutation(len(games))]
    n = len(games)
    n_val = max(1, int(n * 0.1))
    n_test = max(1, int(n * 0.1))
    train = set(games[:n - n_val - n_test].tolist())
    val = set(games[n - n_val - n_test:n - n_test].tolist())
    test = set(games[n - n_test:].tolist())
    return (np.array([v in train for v in g]), np.array([v in val for v in g]),
            np.array([v in test for v in g]))


def train(paths: List[str], out: Path, hidden=(64, 32), epochs: int = 30, batch: int = 512,
          lr: float = 5e-4, l2: float = 1e-5, seed: int = 0, policy_weight: float = 1.0,
          heads: str = "both", dropout: float = 0.0, log=print) -> dict:
    x, y, g, p, mask = _load(paths)
    mt, mv, ms = split_masks(g, seed)
    xt, xv, xs = x[mt], x[mv], x[ms]
    yt, yv, ys = y[mt], y[mv], y[ms]
    pt, pv_, ps = p[mt], p[mv], p[ms]
    mt_, mv_, ms_ = mask[mt], mask[mv], mask[ms]

    net = PolicyValueNet([x.shape[1], *hidden], seed=seed)
    net.mean = xt.mean(axis=0)
    net.std = xt.std(axis=0) + 1e-6
    rng = np.random.default_rng(seed)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in net.params.items()}
    step = 0
    best = (math.inf, None)
    labelled_t = (mt_.sum(axis=1) > 0) & (pt.sum(axis=1) > 0.99)
    keep_prob = 1.0 - float(dropout)
    log(f"训练 {len(yt)} / 验证 {len(yv)} / 测试 {len(ys)} 个样本；有策略标签 {float(labelled_t.mean()):.0%}")

    for epoch in range(epochs):
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs))))
        order = rng.permutation(len(xt))
        for start in range(0, len(xt), batch):
            idx = order[start:start + batch]
            xb, yb, pb, mb = xt[idx], yt[idx], pt[idx], mt_[idx]
            lab = labelled_t[idx][:, None]
            if dropout > 0.0:
                h_act = ((xb - net.mean) / net.std).astype(np.float32)
                cache = [h_act]
                dmasks = []
                for i in range(len(net.sizes) - 1):
                    z = np.tanh(h_act @ net.params[f"W{i}"] + net.params[f"b{i}"])
                    mask_d = (rng.random(z.shape) < keep_prob).astype(np.float32) / keep_prob
                    h_act = z * mask_d
                    cache.append(z)
                    dmasks.append(mask_d)
                logit_v = (h_act @ net.params["Wv"] + net.params["bv"])[:, 0]
                logits_p = h_act @ net.params["Wp"] + net.params["bp"]
                h = h_act
            else:
                logit_v, logits_p, cache = net._forward(xb)
                dmasks = None
                h = cache[-1]
            prob_v = 1.0 / (1.0 + np.exp(-logit_v))
            gv = ((prob_v - yb) / len(xb))[:, None] if heads != "policy" else np.zeros_like(logit_v)[:, None]

            masked = np.where(mb > 0, 0.0, -1e9)
            lp = logits_p + masked
            lp = lp - lp.max(axis=1, keepdims=True)
            ex = np.exp(lp) * mb
            denom = ex.sum(axis=1, keepdims=True)
            prob_p = ex / np.maximum(denom, 1e-12)
            n_lab = max(1.0, float(labelled_t[idx].sum()))
            gp = policy_weight * ((prob_p - pb) * mb * lab) / n_lab

            dh = gv @ net.params["Wv"].T + gp @ net.params["Wp"].T
            grads = {"Wv": h.T @ gv + l2 * net.params["Wv"], "bv": gv.sum(axis=0),
                     "Wp": h.T @ gp + l2 * net.params["Wp"], "bp": gp.sum(axis=0)}
            for i in reversed(range(len(net.sizes) - 1)):
                if dmasks is not None:
                    dh = dh * dmasks[i]
                # dh 是 dL/d(第 i 层输出，tanh 之后)；先乘 tanh 导数得到 dL/dz
                dz = dh * (1.0 - cache[i + 1] ** 2)
                in_act = cache[i] if (dmasks is None or i == 0) else (cache[i] * dmasks[i - 1])
                grads[f"W{i}"] = in_act.T @ dz + l2 * net.params[f"W{i}"]
                grads[f"b{i}"] = dz.sum(axis=0)
                dh = dz @ net.params[f"W{i}"].T
            step += 1
            for key, grad in grads.items():
                m, v = state[key]
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad * grad
                state[key] = (m, v)
                mh = m / (1 - 0.9 ** step)
                vh = v / (1 - 0.999 ** step)
                net.params[key] -= lr_now * mh / (np.sqrt(vh) + 1e-8)

        val = _evaluate(net, xv, yv, pv_, mv_)
        score_val = val["value"] + (policy_weight * val["policy"] if not math.isnan(val["policy"]) else 0.0)
        log(f"  第 {epoch + 1} 轮 验证 价值 {val['value']:.4f}  策略 {val['policy']:.4f}  合计 {score_val:.4f}")
        if score_val < best[0]:
            best = (score_val, {k: v.copy() for k, v in net.params.items()})
    if best[1] is not None:
        net.params = best[1]

    test = _evaluate(net, xs, ys, ps, ms_)
    report = {
        "value_logloss": test["value"],
        "policy_logloss": test["policy"],
        "policy_top1": test["top1"],
        "value_accuracy": test["acc"],
        "seconds": 0.0,
        # 给 iterate.py 用的别名
        "val_logloss": test["value"],
        "val_accuracy": test["acc"],
        "test_logloss": test["value"],
        "baseline_logloss": log_loss(np.full_like(ys, yt.mean()), ys),
        "calibration": [],
    }
    net.save(out, **{k: v for k, v in report.items() if k != "calibration"}, data=",".join(paths))
    log(f"**测试集** 价值交叉熵 {test['value']:.4f}（常数基线 "
        f"{log_loss(np.full_like(ys, yt.mean()), ys):.4f}）准确率 {test['acc']:.3f}")
    log(f"**策略** 交叉熵 {test['policy']:.4f}（均匀基线 {test['uniform']:.4f}）"
        f"，与搜索首选一致 {test['top1']:.1%}")
    return report


def _evaluate(net: PolicyValueNet, x, y, p, mask) -> dict:
    prob_v, logits_p = net.predict(x)
    labelled = (mask.sum(axis=1) > 0) & (p.sum(axis=1) > 0.99)
    if not labelled.any():
        return {"value": log_loss(prob_v, y), "policy": float("nan"), "top1": 0.0,
                "uniform": float("nan"), "acc": float(np.mean((prob_v > 0.5) == (y > 0.5))),
                "total": log_loss(prob_v, y)}
    mm = np.where(mask > 0, 0.0, -1e9)
    lp = logits_p[labelled] + mm[labelled]
    lp = lp - lp.max(axis=1, keepdims=True)
    ex = np.exp(lp) * mask[labelled]
    prob = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    target = p[labelled]
    ce = float(-np.sum(target * np.log(np.maximum(prob, 1e-12))) / labelled.sum())
    uniform = float(-np.sum(target * np.log(np.maximum(mask[labelled] / mask[labelled].sum(axis=1, keepdims=True), 1e-12)))
                    / labelled.sum())
    top1 = float(np.mean(np.argmax(prob, axis=1) == np.argmax(target, axis=1)))
    value = log_loss(prob_v, y)
    return {"value": value, "policy": ce, "top1": top1, "uniform": uniform,
            "acc": float(np.mean((prob_v > 0.5) == (y > 0.5))), "total": value + ce}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="训练价值+策略双头网络")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", default=str(MODELS / "policy_v1.npz"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--policy-weight", type=float, default=1.0)
    parser.add_argument("--heads", default="both", choices=["both", "policy"],
                        help="policy = 只训练策略头（价值头保持随机，不用）")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    report = train(args.data, Path(args.out), tuple(args.hidden), args.epochs,
                   lr=args.lr, l2=args.l2, policy_weight=args.policy_weight,
                   heads=args.heads, dropout=args.dropout)
    report["seconds"] = round(time.perf_counter() - start, 1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
