# -*- coding: utf-8 -*-
from __future__ import annotations

import random
import unittest

from seer.arena.arena import PairResult, bradley_terry, play_game, run_pair, team_pairs_from_pool, wilson
from seer.arena.bots import SearchBot, evaluate, make_bot
from seer.sim.battle import Battle
from seer.sim.teams import load_teams


class ArenaTest(unittest.TestCase):
    def test_every_bot_finishes_games(self):
        teams = load_teams()
        for name in ("random", "greedy", "rule", "search1"):
            bot = make_bot(name)
            winner = play_game(bot, make_bot("random"), teams["sample_a"].members, teams["sample_b"].members, seed=1)
            self.assertIn(winner, ("p1", "p2", "draw"))

    def test_search_policy_is_a_distribution(self):
        teams = load_teams()
        battle = Battle(teams["sample_a"].members, teams["sample_c"].members, seed=0, auto_replace=False)
        decision = SearchBot(samples=1).policy(battle, "p1", random.Random(0))
        self.assertEqual(len(decision["strategy"]), len(decision["actions"]))
        self.assertAlmostEqual(sum(decision["strategy"]), 1.0, places=6)
        self.assertAlmostEqual(sum(decision["opponent_strategy"]), 1.0, places=6)
        self.assertTrue(-1.0 <= decision["value"] <= 1.0)

    def test_rollout_search_returns_legal_action_including_replace_turn(self):
        teams = load_teams()
        battle = Battle.pvp(teams["sample_a"].members, teams["sample_c"].members, seed=0)
        bot = SearchBot(samples=1, rollout_turns=2)
        self.assertIn(bot(battle, "p1", random.Random(0)), battle.legal_actions("p1"))
        battle.teams["p2"][0].apply_damage(battle.teams["p2"][0].max_hp)
        battle._resolve_faints()
        self.assertEqual(battle.pending_replacement(), ["p2"])
        action = bot(battle, "p2", random.Random(1))
        self.assertEqual(action["kind"], "replace")
        self.assertIn(action, battle.legal_actions("p2"))

    def test_depth_two_returns_legal_action_and_prunes(self):
        from seer.arena.bots import DepthTwoBot

        teams = load_teams()
        battle = Battle.pvp(teams["sample_a"].members, teams["sample_b"].members, seed=0)
        bot = DepthTwoBot(k=3, inner_iterations=50)
        self.assertLessEqual(len(bot._top(battle, "p1", random.Random(0))), 3)
        decision = bot.policy(battle, "p1", random.Random(0))
        self.assertAlmostEqual(sum(decision["strategy"]), 1.0, places=6)
        self.assertIn(bot(battle, "p1", random.Random(0)), battle.legal_actions("p1"))

    def test_evaluate_is_antisymmetric(self):
        teams = load_teams()
        battle = Battle(teams["sample_a"].members, teams["sample_b"].members, seed=0)
        battle.teams["p1"][0].apply_damage(100)
        self.assertAlmostEqual(evaluate(battle, "p1"), -evaluate(battle, "p2"))
        self.assertLess(evaluate(battle, "p1"), 0)

    def test_seat_swap_and_counts(self):
        result = run_pair("greedy", "random", team_pairs_from_pool(3, seed=0), seed=0)
        self.assertEqual(result.games, 6)
        self.assertGreater(result.score, 0.5)

    def test_hidden_pairs_and_infoset_bots_finish(self):
        from seer.arena.arena import hidden_team_pairs

        pairs = hidden_team_pairs(2, seed=0)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(len(pairs[0][0]), 6)
        self.assertEqual(hidden_team_pairs(2, seed=0)[1][1], pairs[1][1])
        winner = play_game(make_bot("belief1"), make_bot("peekb1"), pairs[0][0], pairs[0][1], seed=3)
        self.assertIn(winner, ("p1", "p2", "draw"))

    def test_wilson_and_elo(self):
        low, high = wilson(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        elo = bradley_terry([PairResult("a", "random", wins=30, losses=10)], ["random", "a"])
        self.assertEqual(elo["random"], 0.0)
        self.assertGreater(elo["a"], 100)


if __name__ == "__main__":
    unittest.main()
