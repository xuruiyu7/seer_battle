# -*- coding: utf-8 -*-
"""在同一份 v4p 语料、同一套按对局划分的 train/val/test 上对照：
1. v2 (56 维, 64-32)
2. v4 (122 维, 64-32)
3. v4 (122 维, 128-64)
4. v4p 双头 (177 维, 128-64, value + clean policy)
5. v4p 纯策略头 (177 维, 128-64, policy only)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seer.learn.model import ValueNet, log_loss, split_masks  # noqa: E402
from seer.learn.model2 import PolicyValueNet, _evaluate  # noqa: E402


def _eval_value(net: ValueNet, xv, yv, xs, ys, yt_mean: float) -> dict:
    pv, ps = net.predict(xv), net.predict(xs)
    return {
        "val_logloss": log_loss(pv, yv),
        "val_acc": float(np.mean((pv > 0.5) == (yv > 0.5))),
        "test_logloss": log_loss(ps, ys),
        "test_acc": float(np.mean((ps > 0.5) == (ys > 0.5))),
        "baseline": log_loss(np.full_like(ys, yt_mean), ys),
    }


def _train_value_slice(x, y, mt, mv, ms, dim: int, hidden: tuple, epochs: int, lr: float, out: Path, label: str) -> dict:
    t0 = time.perf_counter()
    xt, xv, xs = x[mt, :dim], x[mv, :dim], x[ms, :dim]
    yt, yv, ys = y[mt], y[mv], y[ms]
    net = ValueNet([dim, *hidden, 1], seed=0)
    print(f"\n=== {label} (dim={dim}, hidden={hidden}, lr={lr}) ===", flush=True)
    net.fit(xt, yt, xv, yv, epochs=epochs, lr=lr, log=lambda m: None)
    rep = _eval_value(net, xv, yv, xs, ys, float(yt.mean()))
    rep["seconds"] = round(time.perf_counter() - t0, 1)
    net.save(out, dim=dim, hidden=str(hidden), **rep)
    print(f"  val={rep['val_logloss']:.4f} (acc {rep['val_acc']:.3f})  "
          f"test={rep['test_logloss']:.4f} (acc {rep['test_acc']:.3f})  {rep['seconds']}s -> {out.name}", flush=True)
    return rep


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "models"))
    args = parser.parse_args(argv)

    xs, ys, gs, ps, ms = [], [], [], [], []
    offset = 0
    for path in args.data:
        d = np.load(path)
        xs.append(d["x"].astype(np.float32))
        ys.append(d["y"].astype(np.float32))
        ps.append(d["p"].astype(np.float32))
        ms.append(d["pmask"].astype(np.float32))
        g = d["game"] + offset
        gs.append(g)
        offset = int(g.max()) + 1
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    g = np.concatenate(gs)
    p = np.concatenate(ps)
    mask = np.concatenate(ms)
    mt, mv, mtest = split_masks(g, seed=0)
    print(f"样本总数 {len(y)}（训练 {mt.sum()} / 验证 {mv.sum()} / 测试 {mtest.sum()}），维度 {x.shape[1]}", flush=True)

    out_dir = Path(args.out_dir)
    results = {}
    results["v2_64_32"] = _train_value_slice(x, y, mt, mv, mtest, 56, (64, 32), args.epochs, 2e-3,
                                             out_dir / "ablate_v2_64_32.npz", "v2 (56d) 64-32")
    results["v4_64_32"] = _train_value_slice(x, y, mt, mv, mtest, 122, (64, 32), args.epochs, 2e-3,
                                             out_dir / "value_v5_64_32.npz", "v4 (122d) 64-32")
    results["v4_128_64"] = _train_value_slice(x, y, mt, mv, mtest, 122, (128, 64), args.epochs, 1.5e-3,
                                              out_dir / "value_v5_r0.npz", "v4 (122d) 128-64")

    from seer.learn.model2 import train as train_both

    print("\n=== v4p 双头 (177d, 128-64, both) ===", flush=True)
    t0 = time.perf_counter()
    rep_both = train_both(args.data, out_dir / "policy_v2.npz", hidden=(128, 64), epochs=args.epochs, lr=1e-3,
                          policy_weight=0.5, heads="both", log=lambda m: print(" ", m, flush=True))
    rep_both["seconds"] = round(time.perf_counter() - t0, 1)
    results["v4p_both_128_64"] = rep_both

    print("\n=== SUMMARY ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
