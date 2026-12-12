# -*- coding: utf-8 -*-
"""标签 A/B：同一份数据、同一套切分，比较三种训练目标，并检查“搜索估值本身准不准”。

    python tools/label_ab.py --data data/learn/lab/r0.npz --tag _lab

输出两段：
1. 搜索估值（v∈[-1,1]）当预测值时的校准情况（分桶预测 vs 实际、对数损失、Brier）；
2. 用终局胜负 / 搜索估值 / 两者混合训练的三个网络，在同一测试集（按对局切分、不参与选轮）上的对数损失。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seer.learn.model import ValueNet, load_data, log_loss, split_masks, train  # noqa: E402

MODELS = ROOT / "data" / "models"


def score(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return {
        "logloss": log_loss(p, y),
        "acc": float(np.mean((p > 0.5) == (y > 0.5))),
        "brier": float(np.mean((p - y) ** 2)),
    }


def calibration_report(v: np.ndarray, y: np.ndarray) -> None:
    win = np.clip((v + 1.0) / 2.0, 0.0, 1.0)
    ok = np.isfinite(v)
    win, truth = win[ok], y[ok]
    print(f"\n一、搜索估值本身准不准（{ok.sum()} 个有估值的样本）")
    print(f"  对数损失 {log_loss(win, truth):.4f}（常数基线 {log_loss(np.full_like(truth, truth.mean()), truth):.4f}）"
          f"  Brier {float(np.mean((win - truth) ** 2)):.4f}")
    print("  分桶（预测 → 实际，样本数）：")
    bins = np.clip((win * 5).astype(int), 0, 4)
    for b in range(5):
        m = bins == b
        if m.any():
            print(f"    {win[m].mean():.2f} → {truth[m].mean():.2f}  ({int(m.sum())})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="标签 A/B")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--tag", default="_lab")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--blend", type=float, default=0.5)
    parser.add_argument("--raw-model", default="", help="冠军网络文件，用来对比“网络原始输出 vs 搜索值”")
    parser.add_argument("--skip-calibration", action="store_true")
    args = parser.parse_args(argv)

    x, y, g, v = load_data(args.data)
    print(f"数据：{len(y)} 个样本 / {len(np.unique(g))} 局，特征 {x.shape[1]} 维，"
          f"有搜索估值的样本 {0 if v is None else np.mean(np.isfinite(v)):.0%}")
    if v is None:
        print("这份数据没有搜索估值（v），只能做终局胜负基线")
        return 1
    if not args.skip_calibration:
        calibration_report(v, y)

    # 统一在一批“测试集里且有搜索估值”的局面上比，五个预测器看到的是同一批样本
    masks = split_masks(g, 0)
    keep = masks[2] & np.isfinite(v)
    ys = y[keep]
    print(f"\n二、五个预测器（同一测试集，{int(keep.sum())} 个样本）")
    rows = [("常数基线(猜均值)", {"logloss": log_loss(np.full_like(ys, ys.mean()), ys), "acc": float("nan"),
                            "brier": float(np.mean((ys.mean() - ys) ** 2))})]
    if args.raw_model:
        raw = ValueNet.load(Path(args.raw_model))
        rows.append(("网络原始输出", score(raw.predict(x[keep]), ys)))
    rows.append(("搜索值 (v+1)/2", score(np.clip((v[keep] + 1) / 2, 0, 1), ys)))

    trained = []
    for mode, name in (("outcome", "胜负标签重训"), ("search", "搜索标签重训"), ("blend", "混合标签重训")):
        out = MODELS / f"value{args.tag}_{mode}.npz"
        train(args.data, out, epochs=args.epochs, target=mode, blend=args.blend, log=lambda *_: None)
        net = ValueNet.load(out)
        sc = score(net.predict(x[keep]), ys)
        rows.append((name, sc))
        trained.append((mode, sc))

    print(f"  {'预测器':<16s} {'对数损失':>8s} {'准确率':>7s} {'Brier':>7s}")
    for name, r in rows:
        acc = "   —  " if not np.isfinite(r["acc"]) else f"{r['acc']:.3f}"
        print(f"  {name:<16s} {r['logloss']:>8.4f} {acc:>7s} {r['brier']:>7.4f}")
    best_name, best = min(rows, key=lambda kv: kv[1]["logloss"])
    best_mode, best_trained = min(trained, key=lambda kv: kv[1]["logloss"])
    print(f"\n全场最好的是 {best_name}（{best['logloss']:.4f}）")
    print(f"三个重训目标里最好的是 {best_mode}（{best_trained['logloss']:.4f}）")
    print(f"TARGET_BEST={best_mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
