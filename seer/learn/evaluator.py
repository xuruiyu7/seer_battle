# -*- coding: utf-8 -*-
"""估值网络作为搜索的局面估值：v = 2·P(我方赢) − 1；终局 ±1。

支持两种模型文件：
- 单头价值网络（`ValueNet`，features v1/v2）；
- 价值+策略双头网络（`PolicyValueNet`，features v3）——这里只取价值头。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

from seer.learn.model import DEFAULT_MODEL, ValueNet

_NETS: Dict[str, object] = {}


def _load(model_path: str):
    import numpy as np

    data = np.load(model_path)
    if "net_type" in data and str(data["net_type"]) == "entity_v8":
        from seer.learn.model3 import EntityPolicyValueNet

        return EntityPolicyValueNet.load(model_path)
    if "Wp" in data:                      # 双头网络：带策略头
        from seer.learn.model2 import PolicyValueNet

        return PolicyValueNet.load(model_path)
    return ValueNet.load(model_path)


def feature_fn(net) -> Callable:
    """按模型结构或输入维度选特征版本：EntityNet=v6e(357)，其余 48..189 依次映射。"""
    if "We" in net.params:
        from seer.learn.features6 import features_v6e as features

        return features
    width = net.params["W0"].shape[0]
    if width == 48:
        from seer.learn.features import features
    elif width == 56:
        from seer.learn.features2 import features
    elif width == 111:
        from seer.learn.features3 import features
    elif width == 122:
        from seer.learn.features4 import features
    elif width == 134:
        from seer.learn.features5 import features
    elif width == 177:
        from seer.learn.features3 import features_v4p as features
    elif width == 189:
        from seer.learn.features5 import features_v5p as features
    elif width == 357:
        from seer.learn.features6 import features_v6e as features
    else:
        raise ValueError(f"未知特征维度：{width}")
    return features


def _predict(net, x):
    if "Wp" in net.params:
        return net.predict(x)[0]
    return net.predict(x)


def nn_evaluator(path: str = "") -> Callable:
    model_path = str(Path(path) if path else DEFAULT_MODEL)

    def _get():
        net = _NETS.get(model_path)
        if net is None:
            net = _NETS[model_path] = _load(model_path)
        return net

    def evaluate(battle, side: str) -> float:
        if battle.finished:
            winner = (battle.result or {}).get("winner")
            return 0.0 if winner == "draw" else (1.0 if winner == side else -1.0)
        net = _get()
        return float(2.0 * _predict(net, feature_fn(net)(battle, side))[0] - 1.0)

    def evaluate_batch(battles, side: str):
        import numpy as np

        out = [0.0] * len(battles)
        pending_idx = []
        rows = []
        net = None
        fn = None
        for i, battle in enumerate(battles):
            if battle.finished:
                winner = (battle.result or {}).get("winner")
                out[i] = 0.0 if winner == "draw" else (1.0 if winner == side else -1.0)
            else:
                if net is None:
                    net = _get()
                    fn = feature_fn(net)
                pending_idx.append(i)
                rows.append(fn(battle, side))
        if pending_idx:
            probs = _predict(net, np.asarray(rows, dtype=np.float32))
            for idx, prob in zip(pending_idx, probs):
                out[idx] = float(2.0 * prob - 1.0)
        return out

    evaluate.batch = evaluate_batch
    return evaluate


def policy_logits(model_path: str, battle, side: str):
    """双头网络的策略头输出（9 个槽位 logit）；单头网络返回 None。"""
    _, logits = policy_and_value(model_path, battle, side)
    return logits


def policy_and_value(model_path: str, battle, side: str):
    """多头网络一次前向同时返回 (value_in_[-1,1], policy_logits)；单头/不可用返回 (None, None)。"""
    if not model_path or not Path(model_path).exists():
        return None, None
    net = _NETS.get(model_path)
    if net is None:
        net = _NETS[model_path] = _load(model_path)
    if "Wp" not in net.params:
        return None, None
    out = net.predict(feature_fn(net)(battle, side))
    return float(2.0 * out[0][0] - 1.0), out[1][0]


def replace_and_value(model_path: str, battle, side: str):
    """实体注意力三头网络一次前向返回 (value_in_[-1,1], replace_logits_5)；不可用返回 (None, None)。"""
    if not model_path or not Path(model_path).exists():
        return None, None
    net = _NETS.get(model_path)
    if net is None:
        net = _NETS[model_path] = _load(model_path)
    if "Wr_out" not in net.params:
        return None, None
    prob, _, logits_r = net.predict(feature_fn(net)(battle, side))
    return float(2.0 * prob[0] - 1.0), logits_r[0]


__all__ = ["nn_evaluator", "policy_logits", "policy_and_value", "replace_and_value"]
