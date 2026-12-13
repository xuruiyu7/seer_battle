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

    def test_features5_and_v5p_pending_and_sweep_signals(self):
        from seer.learn.features5 import (
            feature_size as v5_size,
            feature_size_v5p as v5p_size,
            features as features_v5,
            features_v5p,
        )

        teams = load_teams()
        b = Battle.pvp(teams["sample_d"].members, teams["sample_a"].members, seed=0)
        f5 = features_v5(b, "p1")
        f5p = features_v5p(b, "p1")
        self.assertEqual(len(f5), v5_size())
        self.assertEqual(len(f5p), v5p_size())
        self.assertEqual(v5_size(), 134)
        self.assertEqual(v5p_size(), 189)
        self.assertTrue(np.all(np.isfinite(f5)) and np.all(np.isfinite(f5p)))

        # 对手刚倒下待替补时，v5 在场特征（如速度、技能战术）不能清零
        b_pending = b.clone()
        b_pending._side("p2").hp = 0
        b_pending.pending["p2"] = True
        f5_pend = features_v5(b_pending, "p1")
        f5p_pend = features_v5p(b_pending, "p1")
        self.assertTrue(np.all(np.isfinite(f5p_pend)))
        # 第 56 + (7+12+8) = 83 维是我方 spe_norm，foe 倒下时应仍 > 0
        self.assertGreater(float(f5_pend[56 + 19 + 8]), 0.0)

        # 强化到全面超速且可一击秒杀时，sweep_ohko_frac（第 56+33 = 89 维）应升至 1.0
        b_sweep = b.clone()
        p1 = b_sweep._side("p1")
        p1.stages.set("atk", 6)
        p1.stages.set("spa", 6)
        p1.stages.set("spe", 6)
        for fp in b_sweep.teams["p2"]:
            fp.hp = 10
        f5_sw = features_v5(b_sweep, "p1")
        self.assertAlmostEqual(float(f5_sw[56 + 33]), 1.0, places=4)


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

    def test_dual_head_dropout_and_v5p_duct_integration(self):
        from seer.learn.evaluator import policy_and_value
        from seer.learn.features5 import feature_size_v5p
        from seer.learn.model2 import train as train_both
        from seer.learn.selfplay import generate
        from seer.solve.duct import DUCTBot

        x, y, v, pol, mask, g = generate(4, seed=21, base="greedy", explore=0.2, setup=0.1,
                                         workers=1, log=lambda *_: None, version="v5p", custom_ratio=0.5)
        self.assertEqual(x.shape[1], feature_size_v5p())
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "r0.npz"
            model_path = Path(tmp) / "dual.npz"
            np.savez_compressed(data_path, x=x.astype(np.float16), y=y, v=v, p=pol, pmask=mask, game=g)
            report = train_both([str(data_path)], model_path, hidden=(32, 16), epochs=3,
                                dropout=0.12, l2=3e-4, log=lambda *_: None)
            self.assertIn("value_logloss", report)
            teams = load_teams()
            b = Battle.pvp(teams["sample_d"].members, teams["sample_a"].members, seed=1)
            val, logits = policy_and_value(str(model_path), b, "p1")
            self.assertIsNotNone(val)
            self.assertEqual(len(logits), 9)
            bot = DUCTBot(str(model_path), sims=8, max_depth=3)
            dec = bot.policy(b, "p1", random.Random(2))
            self.assertTrue(dec["actions"])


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


class V8EntityTest(unittest.TestCase):
    def test_league_teams_valid_and_unique_species(self):
        import json
        from seer.belief import rules
        from seer.play.server import load_profile, pool

        league_path = Path(__file__).resolve().parents[2] / "data" / "teams_league.json"
        raw = json.loads(league_path.read_text(encoding="utf-8"))
        self.assertEqual(len(raw), 24)
        p = pool()
        for name, keys in raw.items():
            self.assertEqual(len(keys), 6, name)
            species = []
            for k in keys:
                self.assertIn(k, p, f"{name}: missing {k}")
                prof = load_profile(k)
                sp = str(prof.id).lstrip("0") or "0"
                self.assertFalse(rules.is_banned(sp), f"{name}: banned {k}")
                species.append(sp)
            self.assertEqual(len(set(species)), 6, f"{name}: duplicate species")
            self.assertLessEqual(rules.team_points(species), rules.cap(), f"{name}: over 100 pts")

    def test_features6_role_signals(self):
        from seer.learn.features6 import ENTITY_DIM, GLOBAL_DIM, feature_size_v6e, features_v6e
        from seer.play.server import load_profile

        tailesi = load_profile("meta:691_泰勒斯")
        jiabu = load_profile("meta:826_加布")
        yulong = load_profile("pets:729_鱼龙王")
        guoranduo = load_profile("pets:947_超级果然多")
        puni = load_profile("pets:300_谱尼")
        b = Battle.pvp([tailesi, jiabu, yulong, puni, guoranduo], [guoranduo, yulong, puni], seed=1)
        vec = features_v6e(b, "p1")
        self.assertEqual(len(vec), feature_size_v6e())
        self.assertEqual(feature_size_v6e(), 357)
        self.assertTrue(np.all(np.isfinite(vec)))
        # 实体 0 = 泰勒斯：lead_stability(3) 应明显高于有 2x 弱点的鱼龙王(实体 2)
        e0 = vec[GLOBAL_DIM : GLOBAL_DIM + ENTITY_DIM]
        e2 = vec[GLOBAL_DIM + 2 * ENTITY_DIM : GLOBAL_DIM + 3 * ENTITY_DIM]
        self.assertGreater(float(e0[3]), 0.60)
        self.assertGreater(float(e0[3]), float(e2[3]))
        # 实体 1 = 加布：敌方有强化手时 anti_sweep_clear(5) == 1.0
        e1 = vec[GLOBAL_DIM + ENTITY_DIM : GLOBAL_DIM + 2 * ENTITY_DIM]
        self.assertAlmostEqual(float(e1[5]), 1.0, places=4)
        # 若全队只剩加布唯一一只消强，则 unique_role_scarcity(13) 应拉满至 1.0
        yanmo = load_profile("pets:760_炎魔")
        huoren = load_profile("pets:601_火刃")
        b_uniq = Battle.pvp([yanmo, jiabu, yulong, huoren], [guoranduo, yulong, puni], seed=1)
        vec_u = features_v6e(b_uniq, "p1")
        e1_u = vec_u[GLOBAL_DIM + ENTITY_DIM : GLOBAL_DIM + 2 * ENTITY_DIM]
        self.assertAlmostEqual(float(e1_u[13]), 1.0, places=4)
        # 若把敌方全部强化技删除（清空效果），加布的 anti_sweep_clear 应归零
        from dataclasses import replace as dc_replace

        b_noclear = b.clone()
        for fp in b_noclear.teams["p2"]:
            fp.profile = dc_replace(fp.profile)
            for mv in fp.moves:
                mv["effect"] = ""
                mv.pop("_spec", None)
        vec_nc = features_v6e(b_noclear, "p1")
        e1_nc = vec_nc[GLOBAL_DIM + ENTITY_DIM : GLOBAL_DIM + 2 * ENTITY_DIM]
        self.assertAlmostEqual(float(e1_nc[5]), 0.0, places=4)

    def test_entity_net_analytical_gradients_match_numerical(self):
        from seer.learn.model3 import EntityPolicyValueNet

        rng = np.random.default_rng(123)
        net = EntityPolicyValueNet(hidden=(12,), seed=42)
        x = rng.normal(0.0, 0.5, size=(4, 357)).astype(np.float32)
        # 人造死掉一部分精灵以同时覆盖注意力与池化掩码
        x[:, 189:273:14] = np.array([[1.0, 0.8, 0.0, 0.5, 0.0, 0.3],
                                     [0.0, 0.9, 0.6, 0.0, 0.4, 0.0],
                                     [0.7, 0.0, 0.4, 0.8, 0.2, 0.1],
                                     [0.5, 0.6, 0.7, 0.0, 0.9, 0.2]], dtype=np.float32)
        x[:, 273:357:14] = np.array([[1.0, 0.0, 0.6, 0.5, 0.0, 0.2],
                                     [0.8, 0.7, 0.0, 0.4, 0.6, 0.0],
                                     [0.0, 0.5, 0.3, 0.0, 0.8, 0.4],
                                     [0.9, 0.6, 0.0, 0.7, 0.5, 0.1]], dtype=np.float32)
        gv = rng.normal(0.0, 0.2, size=(4, 1)).astype(np.float32)
        gp = rng.normal(0.0, 0.2, size=(4, 9)).astype(np.float32)
        gr = rng.normal(0.0, 0.2, size=(4, 5)).astype(np.float32)

        def scalar_loss() -> float:
            lv, lp, lr_, _ = net._forward_full(x)
            return float(np.sum(lv[:, None] * gv) + np.sum(lp * gp) + np.sum(lr_ * gr))

        _, _, _, cache = net._forward_full(x)
        grads = net._backward(gv, gp, gr, cache, l2=0.0)
        # 校验单样本极速推理 _predict_one 与全批量 _forward_full（含全阵亡边界）严格等价
        for row_i in range(len(x)):
            pv_f, lp_f, lr_f, _ = net._forward_full(x[row_i : row_i + 1])
            pv_f = 1.0 / (1.0 + np.exp(-np.clip(pv_f, -30.0, 30.0)))
            pv_1, lp_1, lr_1 = net.predict(x[row_i])
            self.assertTrue(np.allclose(pv_1, pv_f, atol=1e-5))
            self.assertTrue(np.allclose(lp_1, lp_f, atol=1e-5))
            self.assertTrue(np.allclose(lr_1, lr_f, atol=1e-5))
        x_dead = x[0].copy()
        x_dead[189:273:14] = 0.0
        pv_f, lp_f, lr_f, _ = net._forward_full(x_dead[None, :])
        pv_f = 1.0 / (1.0 + np.exp(-np.clip(pv_f, -30.0, 30.0)))
        pv_1, lp_1, lr_1 = net.predict(x_dead)
        self.assertTrue(np.allclose(pv_1, pv_f, atol=1e-5))
        self.assertTrue(np.allclose(lp_1, lp_f, atol=1e-5))
        self.assertTrue(np.allclose(lr_1, lr_f, atol=1e-5))
        eps = 5e-3
        for key, arr in net.params.items():
            # 每个张量随机抽检最多 6 个元素做中心差分
            flat = arr.reshape(-1)
            gflat = grads[key].reshape(-1)
            idxs = rng.choice(len(flat), size=min(6, len(flat)), replace=False)
            for idx in idxs:
                orig = float(flat[idx])
                flat[idx] = np.float32(orig + eps)
                l_plus = scalar_loss()
                flat[idx] = np.float32(orig - eps)
                l_minus = scalar_loss()
                flat[idx] = np.float32(orig)
                num_g = (l_plus - l_minus) / (2.0 * eps)
                ana_g = float(gflat[idx])
                self.assertLess(
                    abs(num_g - ana_g),
                    max(2e-2, 0.05 * max(abs(num_g), abs(ana_g))),
                    f"Gradient mismatch in {key}[{idx}]: num={num_g} ana={ana_g}",
                )

    def test_entity_v8_selfplay_train_and_pending_duct(self):
        from seer.learn.evaluator import policy_and_value, replace_and_value
        from seer.learn.features6 import feature_size_v6e
        from seer.learn.model3 import train as train_entity
        from seer.learn.selfplay import generate
        from seer.solve.duct import DUCTBot

        x, y, v, pol, mask, rpol, rmask, g = generate(
            6, seed=31, base="search1", explore=0.1, setup=0.1,
            workers=1, log=lambda *_: None, version="v6e", custom_ratio=0.5, include_replace=True,
        )
        self.assertEqual(x.shape[1], feature_size_v6e())
        self.assertEqual(rpol.shape, (len(y), 5))
        self.assertGreater(int(rmask.sum()), 0, "6 局里应产生至少一次 pending 替补标签")
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "r0.npz"
            model_path = Path(tmp) / "entity.npz"
            np.savez_compressed(
                data_path, x=x.astype(np.float16), y=y, v=v,
                p=pol, pmask=mask, rp=rpol, rmask=rmask, game=g,
            )
            report = train_entity(
                [str(data_path)], model_path, hidden=(32, 16), epochs=3,
                dropout=0.12, l2=3e-4, log=lambda *_: None,
            )
            self.assertIn("replace_logloss", report)
            teams = load_teams()
            b = Battle.pvp(teams["sample_d"].members, teams["sample_a"].members, seed=1)
            v1, lp = policy_and_value(str(model_path), b, "p1")
            self.assertIsNotNone(v1)
            self.assertEqual(len(lp), 9)
            b_pend = b.clone()
            b_pend._side("p1").hp = 0
            b_pend.pending["p1"] = True
            v2, lr_ = replace_and_value(str(model_path), b_pend, "p1")
            self.assertIsNotNone(v2)
            self.assertEqual(len(lr_), 5)
            bot = DUCTBot(str(model_path), sims=10, max_depth=3)
            dec_norm = bot.policy(b, "p1", random.Random(2))
            dec_pend = bot.policy(b_pend, "p1", random.Random(3))
            self.assertTrue(dec_norm["actions"])
            self.assertTrue(all(a["kind"] == "replace" for a in dec_pend["actions"]))


if __name__ == "__main__":
    unittest.main()
