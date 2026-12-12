# -*- coding: utf-8 -*-
"""Open-Loop DUCT-MCTS 与选择性三步搜索（nn3pt）测试。"""

from __future__ import annotations

import random
import unittest

from seer.arena.bots import make_bot
from seer.learn.model import DEFAULT_MODEL
from seer.sim.battle import Battle
from seer.sim.teams import load_teams
from seer.solve.duct import DUCTBot


class SearchUpgradeTest(unittest.TestCase):
    def setUp(self):
        teams = load_teams()
        self.battle = Battle.pvp(teams["sample_d"].members, teams["sample_a"].members, seed=7)

    def test_duct_returns_valid_distribution_and_finishes(self):
        if not DEFAULT_MODEL.exists():
            self.skipTest("缺少默认估值模型")
        bot = DUCTBot(str(DEFAULT_MODEL), sims=40, max_depth=4)
        dec = bot.policy(self.battle, "p1", random.Random(0))
        self.assertGreater(len(dec["actions"]), 0)
        self.assertAlmostEqual(sum(dec["strategy"]), 1.0, places=5)
        self.assertGreaterEqual(dec["value"], -1.0)
        self.assertLessEqual(dec["value"], 1.0)
        act = bot(self.battle, "p1", random.Random(1))
        self.assertIn(act, self.battle.legal_actions("p1"))

    def test_depth_three_bot_returns_legal_action(self):
        if not DEFAULT_MODEL.exists():
            self.skipTest("缺少默认估值模型")
        bot = make_bot(f"nn3pt:{DEFAULT_MODEL}")
        dec = bot.policy(self.battle, "p1", random.Random(0))
        self.assertGreater(len(dec["actions"]), 0)
        self.assertAlmostEqual(sum(dec["strategy"]), 1.0, places=5)
        act = bot(self.battle, "p1", random.Random(2))
        self.assertIn(act, self.battle.legal_actions("p1"))

    def test_solve_worlds_robust_drops_high_risk_tie(self):
        import numpy as np
        from seer.solve.fast_matrix import solve_worlds_robust

        mat = np.array([[0.0, 0.0], [0.0, -0.5]], dtype=float)
        prior = np.array([0.8, 0.2], dtype=float)
        row, ys, value, rv, keep = solve_worlds_robust([mat], priors=[prior], tremble=0.25)
        self.assertEqual(keep, [0])
        self.assertGreater(row[0], 0.99)

    def test_solve_worlds_robust_keeps_higher_ev_moderate_risk(self):
        import numpy as np
        from seer.solve.fast_matrix import solve_worlds_robust

        mat = np.array([[0.36, 0.30], [0.26, 0.48]], dtype=float)
        prior = np.array([0.15, 0.85], dtype=float)
        row, ys, value, rv, keep = solve_worlds_robust([mat], priors=[prior], tremble=0.25)
        self.assertIn(1, keep)
        self.assertGreater(row[1], 0.15)

    def test_duct_matrix_root_returns_matrix_and_valid_strategy(self):
        if not DEFAULT_MODEL.exists():
            self.skipTest("缺少默认估值模型")
        bot = DUCTBot(
            str(DEFAULT_MODEL),
            sims=30,
            max_depth=3,
            matrix_root=True,
            fill_min=2,
            fill_max=40,
            refine_rounds=1,
            refine_target=4,
            refine_max=40,
        )
        dec = bot.policy(self.battle, "p1", random.Random(0))
        self.assertIn("matrix", dec)
        self.assertIn("action_values", dec)
        self.assertAlmostEqual(sum(dec["strategy"]), 1.0, places=5)
        self.assertGreaterEqual(dec["value"], -1.0)
        self.assertLessEqual(dec["value"], 1.0)


if __name__ == "__main__":
    unittest.main()
