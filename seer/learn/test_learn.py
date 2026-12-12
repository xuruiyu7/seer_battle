# -*- coding: utf-8 -*-
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from seer.learn.features import feature_size, features
from seer.learn.model import ValueNet, log_loss
from seer.sim.battle import Battle
from seer.sim.teams import load_teams


class FeatureTest(unittest.TestCase):
    def test_shape_and_finite(self):
        teams = load_teams()
        b = Battle.pvp(teams["sample_d"].members, teams["sample_a"].members, seed=0)
        f1, f2 = features(b, "p1"), features(b, "p2")
        self.assertEqual(len(f1), feature_size())
        self.assertTrue(np.all(np.isfinite(f1)) and np.all(np.isfinite(f2)))

    def test_damage_changes_material_features(self):
        teams = load_teams()
        b = Battle.pvp(teams["sample_d"].members, teams["sample_a"].members, seed=0)
        before = features(b, "p1").copy()
        b._side("p2").apply_damage(b._side("p2").max_hp // 2)
        after = features(b, "p1")
        self.assertFalse(np.allclose(before, after))

    def test_features4_and_v4p_shape_and_tactical_signals(self):
        from seer.learn.features3 import features_v4p
        from seer.learn.features4 import feature_size as v4_size, features as features_v4

        teams = load_teams()
        b = Battle.pvp(teams["sample_d"].members, teams["sample_a"].members, seed=0)
        f4 = features_v4(b, "p1")
        f4p = features_v4p(b, "p1")
        self.assertEqual(len(f4), v4_size())
        self.assertEqual(len(f4p), v4_size() + 55)
        self.assertTrue(np.all(np.isfinite(f4)) and np.all(np.isfinite(f4p)))
        # 施加睡眠和保护后，v4 特征应发生变化（v2 看不到保护）
        b2 = b.clone()
        b2._side("p1").protect_turns = 2
        b2._side("p2").set_status("sleep", turns=2)
        self.assertFalse(np.allclose(f4, features_v4(b2, "p1")))


class ModelTest(unittest.TestCase):
    def test_training_reduces_loss_and_roundtrip(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((4000, 8)).astype(np.float32)
        y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(np.float32)
        net = ValueNet([8, 16, 1])
        base = log_loss(net.predict(x), y)
        net.fit(x, y, epochs=40, log=lambda *_: None)
        self.assertLess(log_loss(net.predict(x), y), base * 0.5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.npz"
            net.save(path)
            again = ValueNet.load(path)
            self.assertTrue(np.allclose(again.predict(x[:10]), net.predict(x[:10])))


class SelfPlayTest(unittest.TestCase):
    def test_one_game_labels(self):
        from seer.arena.arena import meta_team_pairs
        from seer.learn.selfplay import play_one

        t1, t2 = meta_team_pairs(1, 3)[0]
        x, y, v, pol, mask, turns = play_one((t1, t2, 7, "greedy", 0.2, 0.1))
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(v), len(y))
        self.assertEqual(len(pol), len(y))
        self.assertEqual(len(mask), len(y))
        self.assertEqual(x.shape[1], feature_size())
        # 两个视角成对出现：p1 赢则 p2 输
        self.assertTrue(np.allclose(y[0::2] + y[1::2], 1.0))
        # greedy 不是搜索 bot，没有估值与策略标签
        self.assertTrue(np.all(np.isnan(v)))
        self.assertEqual(int(mask.sum()), 0)

    def test_search_value_recorded(self):
        from seer.arena.arena import meta_team_pairs
        from seer.learn.selfplay import play_one

        t1, t2 = meta_team_pairs(1, 5)[0]
        x, y, v, pol, mask, turns = play_one((t1, t2, 11, "search1", 0.05, 0.0))
        finite = np.isfinite(v)
        self.assertGreater(finite.sum(), 0, "搜索 bot 的决策应该记录估值")
        self.assertTrue(np.all(v[finite] >= -1.0) and np.all(v[finite] <= 1.0))
        self.assertEqual(len(v), len(y))
        # 带策略掩码的样本必须对应有搜索估值的决策，且策略分布求和为 1（不混入 explore 残余）
        labelled = mask.sum(axis=1) > 0
        self.assertGreater(labelled.sum(), 0)
        self.assertTrue(np.all(finite[labelled]))
        self.assertTrue(np.allclose(pol[labelled].sum(axis=1), 1.0, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
