# -*- coding: utf-8 -*-
from __future__ import annotations

import random
import unittest

from seer.belief import rules
from seer.belief.team_prior import TABLE_FILE


class RulesTest(unittest.TestCase):
    def test_points_and_bans(self):
        self.assertEqual(rules.cap(), 100)
        self.assertEqual(rules.points("300"), 95)
        self.assertEqual(rules.points("070"), 20)
        self.assertEqual(rules.points("907"), 0)  # 未收录按 0 分
        self.assertTrue(rules.is_banned("429"))
        self.assertTrue(rules.is_banned("9999", "纳多雷"))
        self.assertFalse(rules.is_banned("300"))

    def test_check_team(self):
        self.assertEqual(rules.check_team([("300", "谱尼"), ("261", "盖亚")]), [])
        self.assertTrue(any("超过上限" in p for p in rules.check_team([("300", "谱尼"), ("125", "萨格罗斯")])))
        self.assertTrue(any("禁用" in p for p in rules.check_team([("403", "泰瑞")])))
        self.assertTrue(any("同一物种" in p for p in rules.check_team([("306", "鲁斯王"), ("306", "鲁斯王")])))


@unittest.skipUnless(TABLE_FILE.exists(), "需要常见配置对位表")
class PriorRespectsRulesTest(unittest.TestCase):
    def test_sampled_teams_are_legal(self):
        from seer.belief.team_prior import load_team_prior

        prior = load_team_prior("meta")
        rng = random.Random(0)
        for _ in range(60):
            team = prior.sample_team(rng)
            self.assertLessEqual(rules.team_points(team), rules.cap())
            self.assertFalse(any(rules.is_banned(s) for s in team))

    def test_seeing_pu_ni_limits_the_rest(self):
        from seer.belief.team_prior import load_team_prior

        prior = load_team_prior("meta")
        rng = random.Random(1)
        for _ in range(40):
            rest = prior.complete(["300"], 6, rng)
            self.assertLessEqual(rules.team_points(rest), 5)


if __name__ == "__main__":
    unittest.main()
