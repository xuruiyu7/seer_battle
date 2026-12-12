# -*- coding: utf-8 -*-
"""P6 阵容与首发优化测试：100 分规则校验、首发博弈矩阵、PSRO 最小闭环。"""

from __future__ import annotations

import random
import unittest

from seer.belief import rules
from seer.team.lead import lead_matrix, reorder_lead
from seer.team.optimize import is_valid_team, load_candidate_pool, run_psro, seed_teams


class TeamOptimizationTest(unittest.TestCase):
    def test_candidate_pool_excludes_banned_and_underleveled(self):
        pool = load_candidate_pool("owned")
        self.assertGreater(len(pool), 25)
        for b in pool:
            self.assertFalse(rules.is_banned(b.species, b.name))
            self.assertGreaterEqual(b.profile.level, 100)

    def test_seed_teams_respect_pvp_rules(self):
        pool = load_candidate_pool("owned")
        seeds = seed_teams(pool, random.Random(0))
        self.assertGreaterEqual(len(seeds), 3)
        for _, team in seeds:
            self.assertTrue(is_valid_team(team))
            self.assertLessEqual(sum(b.points for b in team), rules.cap())
            self.assertEqual(len({b.species for b in team}), 6)

    def test_lead_matrix_and_reorder(self):
        pool = load_candidate_pool("owned")
        seeds = seed_teams(pool, random.Random(1))
        t1 = [b.profile for b in seeds[0][1]]
        t2 = [b.profile for b in seeds[1][1]]
        re = reorder_lead(t1, 3)
        self.assertEqual(re[0].name, t1[3].name)
        self.assertEqual(len(re), 6)
        rep = lead_matrix(t1[:2], t2[:2], bot="greedy", games_per_cell=1, seed=0, workers=1)
        self.assertAlmostEqual(sum(rep["strategy_a"]), 1.0, places=3)
        self.assertEqual(len(rep["matrix"]), 2)

    def test_psro_smoke_with_greedy(self):
        rep = run_psro("owned", rounds=1, bot="greedy", matrix_pairs=1, br_pairs=1,
                       top_screen=3, workers=1, seed=0, log=lambda *_: None)
        self.assertGreaterEqual(len(rep["teams"]), 3)
        total_w = sum(t["nash_weight"] for t in rep["teams"])
        self.assertAlmostEqual(total_w, 1.0, places=2)
        for item in rep["teams"]:
            self.assertLessEqual(item["points"], rules.cap())
            self.assertEqual(len(item["members"]), 6)


if __name__ == "__main__":
    unittest.main()
