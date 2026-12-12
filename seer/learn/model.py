# -*- coding: utf-8 -*-
"""纯 numpy 的小型估值网络（本机没有 PyTorch）：特征 → 我方获胜概率。

结构：标准化 → 全连接 64 → tanh → 全连接 32 → tanh → 全连接 1 → sigmoid；
损失：交叉熵；优化：Adam + 小 L2；按对局划分验证集（同一局的样本不跨训练/验证）。

    python -m seer.learn.model --data data/learn/r0.npz --out data/models/value_r0.npz
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "data" / "models" / "value.npz"


class ValueNet:
    def __init__(self, sizes: List[int], seed: int = 0):
        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {}
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.params[f"W{i}"] = (rng.standard_normal((a, b)) * np.sqrt(1.0 / a)).astype(np.float32)
            self.params[f"b{i}"] = np.zeros(b, dtype=np.float32)
        self.layers = len(sizes) - 1
        self.mean = np.zeros(sizes[0], dtype=np.float32)
        self.std = np.ones(sizes[0], dtype=np.float32)

    # -- 前向 --------------------------------------------------------------
    def _forward(self, x: np.ndarray, keep: bool = False):
        h = (x - self.mean) / self.std
        cache = [h]
        for i in range(self.layers):
            z = h @ self.params[f"W{i}"] + self.params[f"b{i}"]
            h = np.tanh(z) if i < self.layers - 1 else z
            cache.append(h)
        logits = h[:, 0]
        return (logits, cache) if keep else logits

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        return 1.0 / (1.0 + np.exp(-self._forward(x)))

    # -- 训练 --------------------------------------------------------------
    def fit(self, x, y, xv=None, yv=None, epochs: int = 30, batch: int = 512, lr: float = 2e-3, l2: float = 1e-5,
            seed: int = 0, log=print, standardize: bool = True, dropout: float = 0.0, cosine: bool = False):
        rng = np.random.default_rng(seed)
        if standardize:
            self.mean = x.mean(axis=0)
            self.std = x.std(axis=0) + 1e-6
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(p) for k, p in self.params.items()}
        step = 0
        best = (np.inf, None)
        keep_prob = 1.0 - float(dropout)
        for epoch in range(epochs):
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs)))) if cosine else lr
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                idx = order[start:start + batch]
                if dropout > 0.0:
                    h = (x[idx] - self.mean) / self.std
                    cache = [h]
                    masks = []
                    for i in range(self.layers):
                        z = h @ self.params[f"W{i}"] + self.params[f"b{i}"]
                        if i < self.layers - 1:
                            h = np.tanh(z)
                            mask = (rng.random(h.shape) < keep_prob).astype(np.float32) / keep_prob
                            h = h * mask
                            masks.append(mask)
                        else:
                            h = z
                        cache.append(h)
                    logits = h[:, 0]
                else:
                    logits, cache = self._forward(x[idx], keep=True)
                    masks = None
                prob = 1.0 / (1.0 + np.exp(-logits))
                grad = ((prob - y[idx]) / len(idx))[:, None]
                step += 1
                for i in reversed(range(self.layers)):
                    h_in = cache[i]
                    gw = h_in.T @ grad + l2 * self.params[f"W{i}"]
                    gb = grad.sum(axis=0)
                    if i > 0:
                        dh = grad @ self.params[f"W{i}"].T
                        if masks is not None:
                            dh = dh * masks[i - 1]
                            h_act = cache[i] * keep_prob  # 还原未缩放 tanh 输出（被丢弃处为 0）
                        else:
                            h_act = cache[i]
                        grad = dh * (1.0 - h_act ** 2)
                    for key, g in ((f"W{i}", gw), (f"b{i}", gb)):
                        m[key] = 0.9 * m[key] + 0.1 * g
                        v[key] = 0.999 * v[key] + 0.001 * g * g
                        mh = m[key] / (1 - 0.9 ** step)
                        vh = v[key] / (1 - 0.999 ** step)
                        self.params[key] -= lr_now * mh / (np.sqrt(vh) + 1e-8)
            train_loss = log_loss(self.predict(x[:20000]), y[:20000])
            msg = f"  第 {epoch + 1} 轮 训练 {train_loss:.4f}"
            if xv is not None:
                val = log_loss(self.predict(xv), yv)
                msg += f"  验证 {val:.4f}"
                if val < best[0]:
                    best = (val, {k: p.copy() for k, p in self.params.items()})
            log(msg)
        if best[1] is not None:
            self.params = best[1]
        return self

    # -- 存取 --------------------------------------------------------------
    def save(self, path: Path = DEFAULT_MODEL, **meta) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std, layers=self.layers, **self.params,
                 **{f"meta_{k}": np.array(str(v)) for k, v in meta.items()})

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL) -> "ValueNet":
        data = np.load(path)
        layers = int(data["layers"])
        sizes = [data["W0"].shape[0]] + [data[f"W{i}"].shape[1] for i in range(layers)]
        net = cls(sizes)
        for i in range(layers):
            net.params[f"W{i}"] = data[f"W{i}"]
            net.params[f"b{i}"] = data[f"b{i}"]
        net.mean, net.std = data["mean"], data["std"]
        return net


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def load_data(paths: List[str]):
    """返回 (x, y, game, v)。v = 每步的搜索估值（[-1,1]，本方视角），旧数据没有这一列就是 None。"""
    xs, ys, gs, vs = [], [], [], []
    has_values = False
    offset = 0
    for path in paths:
        d = np.load(path)
        x, y = d["x"], d["y"]
        xs.append(x)
        ys.append(y)
        if "v" in d and len(d["v"]) == len(y):
            vs.append(np.asarray(d["v"], dtype=np.float32))
            has_values = True
        else:
            vs.append(np.full(len(y), np.nan, dtype=np.float32))
        g = d["game"] + offset
        gs.append(g)
        offset = int(g.max()) + 1
    return (np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32),
            np.concatenate(gs), np.concatenate(vs) if has_values else None)


def make_target(y: np.ndarray, v, mode: str = "outcome", blend: float = 0.5) -> np.ndarray:
    """训练目标：终局胜负 / 搜索估值 / 两者混合。

    搜索估值 v ∈ [-1,1] 映射成胜率 (v+1)/2；没有搜索的样本（随机/强化分支）退回终局胜负。
    """
    if mode == "outcome" or v is None:
        return y
    win = np.clip((np.asarray(v, dtype=np.float32) + 1.0) / 2.0, 0.0, 1.0)
    ok = np.isfinite(v)
    out = y.copy()
    if mode == "search":
        out[ok] = win[ok]
    elif mode == "blend":
        out[ok] = blend * y[ok] + (1.0 - blend) * win[ok]
    else:
        raise ValueError(f"未知的训练目标：{mode}")
    return out


def split_masks(g: np.ndarray, seed: int = 0):
    """按对局切 train / val / test（同一局的样本不跨集合），返回三个布尔掩码。"""
    rng = np.random.default_rng(seed)
    games = np.unique(g)
    games = games[rng.permutation(len(games))]
    n = len(games)
    n_val = max(1, int(n * 0.1))
    n_test = max(1, int(n * 0.1))
    train_games = set(games[: n - n_val - n_test].tolist())
    val_games = set(games[n - n_val - n_test: n - n_test].tolist())
    test_games = set(games[n - n_test:].tolist())
    return (np.array([gid in train_games for gid in g]),
            np.array([gid in val_games for gid in g]),
            np.array([gid in test_games for gid in g]))


def train(paths: List[str], out: Path, hidden=(64, 32), epochs: int = 30, seed: int = 0, log=print,
          target: str = "outcome", blend: float = 0.5, init: str = "", lr: float = 2e-3, dim: int = 0,
          l2: float = 1e-5, dropout: float = 0.0, cosine: bool = False) -> dict:
    """训练估值网络。init 给一个已有模型文件时，从它 warm start（保留权重和标准化），用小学习率微调。"""
    x, y, g, v = load_data(paths)
    if dim and dim < x.shape[1]:
        x = x[:, :dim]
    mask_t, mask_v, mask_s = split_masks(g, seed)
    xt, xv, xs = x[mask_t], x[mask_v], x[mask_s]
    yt, yv, ys = y[mask_t], y[mask_v], y[mask_s]
    vt = v[mask_t] if v is not None else None
    vv = v[mask_v] if v is not None else None
    vt_target = make_target(yt, vt, target, blend)
    vv_target = make_target(yv, vv, target, blend)
    log(f"目标 {target}{'' if target == 'outcome' else f'（混合系数 {blend}）'}；"
        f"训练 {len(yt)} / 验证 {len(yv)} / 测试 {len(ys)} 个样本，特征 {x.shape[1]} 维")
    if v is not None:
        log(f"搜索估值覆盖：训练集 {np.mean(np.isfinite(vt)):.0%}")
    start = time.perf_counter()
    net = ValueNet([x.shape[1], *hidden, 1], seed=seed)
    if init:
        base = ValueNet.load(Path(init))
        if base.params["W0"].shape[0] != x.shape[1]:
            raise SystemExit(f"warm start 失败：{init} 的输入是 {base.params['W0'].shape[0]} 维，数据是 {x.shape[1]} 维")
        if base.layers != net.layers or any(
                base.params[k].shape != net.params[k].shape for k in net.params):
            raise SystemExit(f"warm start 失败：{init} 的网络结构与当前设置不一致")
        net.params = {k: p.copy() for k, p in base.params.items()}
        net.mean, net.std = base.mean.copy(), base.std.copy()
        log(f"warm start：从 {Path(init).name} 载入权重，lr={lr}")
    net.fit(xt, vt_target, xv, vv_target, epochs=epochs, lr=lr, l2=l2, log=log,
            standardize=not init, dropout=dropout, cosine=cosine)
    # 三个集合都对着**真实胜负**评（不同训练目标之间才可比）
    pv, ps = net.predict(xv), net.predict(xs)
    base = log_loss(np.full_like(yv, yt.mean()), yv)
    base_test = log_loss(np.full_like(ys, yt.mean()), ys)
    report = {
        "target": target,
        "val_logloss": log_loss(pv, yv),
        "baseline_logloss": base,
        "val_accuracy": float(np.mean((pv > 0.5) == (yv > 0.5))),
        "test_logloss": log_loss(ps, ys),
        "test_baseline_logloss": base_test,
        "test_accuracy": float(np.mean((ps > 0.5) == (ys > 0.5))),
        "seconds": time.perf_counter() - start,
    }
    # 校准：按预测概率分桶，实际胜率（测试集）
    bins = np.clip((ps * 5).astype(int), 0, 4)
    report["calibration"] = [(round(float(ps[bins == b].mean()), 2), round(float(ys[bins == b].mean()), 2), int((bins == b).sum()))
                             for b in range(5) if (bins == b).any()]
    net.save(out, data=",".join(paths), **{k: v for k, v in report.items() if k != "calibration"})
    log(f"验证交叉熵 {report['val_logloss']:.4f}（常数基线 {base:.4f}），准确率 {report['val_accuracy']:.3f}")
    log(f"**测试集** {report['test_logloss']:.4f}（常数基线 {base_test:.4f}），准确率 {report['test_accuracy']:.3f}")
    log(f"校准（预测, 实际, 样本数）：{report['calibration']}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="训练估值网络")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", default=str(DEFAULT_MODEL))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--target", default="outcome", choices=["outcome", "search", "blend"],
                        help="训练目标：终局胜负 / 搜索估值 / 两者混合")
    parser.add_argument("--blend", type=float, default=0.5, help="混合时终局胜负的权重")
    parser.add_argument("--lr", type=float, default=2e-3, help="学习率")
    parser.add_argument("--l2", type=float, default=1e-5, help="L2 权重衰减")
    parser.add_argument("--dropout", type=float, default=0.0, help="隐藏层 dropout 比例")
    parser.add_argument("--cosine", action="store_true", help="余弦学习率衰减")
    parser.add_argument("--dim", type=int, default=0, help="只取前 dim 维特征（0 = 全部）")
    args = parser.parse_args(argv)
    train(args.data, Path(args.out), tuple(args.hidden), args.epochs, target=args.target,
          blend=args.blend, lr=args.lr, dim=args.dim, l2=args.l2, dropout=args.dropout, cosine=args.cosine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
