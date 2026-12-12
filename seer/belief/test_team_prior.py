# -*- coding: utf-8 -*-
from __future__ import annotations

import random
import unittest

import numpy as np

from seer.belief.library import default_library
from seer.belief.team_prior import PETS_TABLE_FILE, Decision, MatchupTable, TeamPrior


def _prior() -> TeamPrior:
    return TeamPrior(MatchupTable.load(PETS_TABLE_FILE), default_library())


@unittest.skipUnless(PETS_TABLE_FILE.exists(), "需要先算对位表：python -m seer.belief.team_prior --build --source pets")
class TeamPriorTest(unittest.TestCase):
    def setUp(self):
        self.prior = _prior()
        lib = self.prior.library
        self.types = {s: lib.most_likely(s).profile.types for s in self.prior.species}

    def test_table_is_antisymmetric(self):
        m = self.prior.table.matrix
        self.assertTrue(np.allclose(m + m.T, 1.0, atol=1e-3))

    def test_stacked_types_have_more_shared_weakness(self):
        fire = [self.prior.pos[s] for s in self.prior.species if self.types[s] == ("火",)]
        self.assertGreaterEqual(len(fire), 3)
        others = [k for k in range(len(self.prior.species)) if k not in fire]
        stacked = fire[:3] + others[:3]
        diverse = [fire[0]] + others[3:8]
        self.assertGreater(self.prior.shared_weakness(stacked), self.prior.shared_weakness(diverse))

    def test_completion_avoids_a_fourth_fire_pet(self):
        fire = [s for s in self.prior.species if self.types[s] == ("火",)]
        rng = random.Random(0)
        picks = [s for _ in range(150) for s in self.prior.complete(fire[:3], 6, rng)]
        self.assertTrue(all(s not in fire[:3] for s in picks))
        rate = sum(s in fire for s in picks) / len(picks)
        uniform = (len(fire) - 3) / (len(self.prior.species) - 3)
        self.assertLess(rate, uniform / 2)

    def test_completion_size_and_uniqueness(self):
        rng = random.Random(1)
        known = self.prior.species[:2]
        extra = self.prior.complete(known, 6, rng)
        self.assertEqual(len(extra), 4)
        self.assertEqual(len(set(extra) | set(known)), 6)

    def test_staying_in_a_bad_matchup_lowers_teams_with_a_counter(self):
        prior = self.prior
        m = prior.sub
        # 找一对 (我方在场 j, 对手在场 i)：i 打不过 j，且存在能打过 j 的 c
        for j in range(len(prior.species)):
            losers = [i for i in range(len(prior.species)) if m[i, j] < 0.2]
            counters = [c for c in range(len(prior.species)) if m[c, j] > 0.8]
            neutral = [c for c in range(len(prior.species)) if 0.3 < m[c, j] < 0.5]
            if losers and counters and neutral:
                break
        else:
            self.skipTest("对位表里找不到合适的例子")
        i, c, n = losers[0], next(x for x in counters if x != losers[0]), next(x for x in neutral if x != losers[0])
        my_key = prior.table.keys[prior.rows[j]]
        stay = Decision("stay", my_key, prior.species[i], None, ())
        with_counter = prior.log_likelihood([i, c], [stay])
        without = prior.log_likelihood([i, n], [stay])
        self.assertLess(with_counter, without)


class CommonRandomNumbersTest(unittest.TestCase):
    def test_crn_search_is_reproducible_and_legal(self):
        from seer.arena.bots import make_bot
        from seer.sim.battle import Battle
        from seer.sim.teams import load_teams

        teams = load_teams()
        battle = Battle.pvp(teams["sample_a"].members, teams["sample_b"].members, seed=0)
        bot = make_bot("search2c")
        first = bot.policy(battle, "p1", random.Random(5))
        second = bot.policy(battle, "p1", random.Random(5))
        self.assertEqual(first["strategy"], second["strategy"])
        self.assertIn(bot(battle, "p1", random.Random(5)), battle.legal_actions("p1"))


@unittest.skipUnless(PETS_TABLE_FILE.exists(), "需要对位表")
class ViewBotTest(unittest.TestCase):
    def test_view_bot_returns_legal_distribution(self):
        from seer.arena.arena import meta_team_pairs
        from seer.arena.bots import make_bot
        from seer.sim.battle import Battle

        team1, team2 = meta_team_pairs(1, 0, "pets")[0]
        battle = Battle.pvp(team1, team2, seed=0)
        bot = make_bot("p_view1")
        decision = bot.policy(battle, "p1", random.Random(0))
        self.assertAlmostEqual(sum(decision["strategy"]), 1.0, places=6)
        self.assertIn(bot(battle, "p1", random.Random(0)), battle.legal_actions("p1"))


if __name__ == "__main__":
    unittest.main()
