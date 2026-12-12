# -*- coding: utf-8 -*-
from __future__ import annotations

import random
import unittest

from seer.belief.library import default_library, species_key
from seer.belief.tracker import EPS, BeliefTracker, swap_profile, turn_likelihood
from seer.sim.battle import Battle
from seer.sim.selfplay import greedy_action


def _hidden_game(seed: int):
    library = default_library()
    rng = random.Random(seed)
    return Battle.pvp(library.sample_team(rng), library.sample_team(rng), seed=seed), rng


class LibraryTest(unittest.TestCase):
    def test_priors_normalised_and_variants_differ(self):
        library = default_library()
        self.assertGreaterEqual(len(library.species()), 40)
        for species in library.species():
            prior = library.prior(species)
            self.assertAlmostEqual(sum(prior.values()), 1.0, places=9)
        gaia = {c.key.split("/", 1)[1]: c.profile for c in library.candidates("261")}
        self.assertGreater(gaia["speed/base"].computed_stats()["spe"], gaia["base/base"].computed_stats()["spe"])
        self.assertGreater(gaia["bulk/base"].computed_stats()["hp"], gaia["base/base"].computed_stats()["hp"])
        self.assertEqual(gaia["base/base"].soul_seal, "攻击固伤30")

    def test_sample_team_has_unique_species(self):
        team = default_library().sample_team(random.Random(3))
        self.assertEqual(len(team), 6)
        self.assertEqual(len({species_key(p) for p in team}), 6)


class SwapTest(unittest.TestCase):
    def test_swap_keeps_observable_state(self):
        battle, _ = _hidden_game(1)
        library = default_library()
        pet = battle.teams["p2"][0]
        pet.apply_damage(pet.max_hp // 2)
        pet.stages.set("atk", 2)
        pet.moves[0]["pp"] = 1
        species = species_key(pet.profile)
        other = next(c.profile for c in library.candidates(species) if c.profile != pet.profile) if len(library.candidates(species)) > 1 else pet.profile
        swap_profile(battle, "p2", 0, other)
        new = battle.teams["p2"][0]
        self.assertAlmostEqual(new.hp / new.max_hp, pet.hp / pet.max_hp, delta=0.01)
        self.assertEqual(new.stages.get("atk"), 2)
        same = new.move_by_name(pet.moves[0]["name"])
        if same is not None:
            self.assertEqual(same["pp"], 1)


class TrackerTest(unittest.TestCase):
    def test_true_build_is_never_ruled_out(self):
        library = default_library()
        for seed in range(6):
            battle, rng = _hidden_game(seed)
            tracker = BeliefTracker("p1", library)
            while not battle.finished:
                tracker.observe(battle)
                battle.apply({s: greedy_action(battle, s, rng) for s in battle.decision_sides()})
            tracker.observe(battle)
            for slot, species in tracker.slot_species.items():
                true = battle.teams["p2"][slot].profile
                key = next(c.key for c in library.candidates(species) if c.profile == true)
                self.assertGreater(tracker.posterior[species][key], 0.01, (seed, species, tracker.summary()))

    def test_inference_beats_prior_on_average(self):
        library = default_library()
        posterior, prior = [], []
        for seed in range(10, 18):
            battle, rng = _hidden_game(seed)
            tracker = BeliefTracker("p1", library)
            while not battle.finished:
                tracker.observe(battle)
                battle.apply({s: greedy_action(battle, s, rng) for s in battle.decision_sides()})
            tracker.observe(battle)
            for slot, species in tracker.slot_species.items():
                true = battle.teams["p2"][slot].profile
                key = next(c.key for c in library.candidates(species) if c.profile == true)
                posterior.append(tracker.posterior[species][key])
                prior.append(library.prior(species)[key])
        self.assertGreater(sum(posterior) / len(posterior), sum(prior) / len(prior) + 0.1)

    def test_speed_contradiction_is_penalised(self):
        library = default_library()
        battle, rng = _hidden_game(2)
        for _ in range(40):
            if battle.finished:
                break
            pre = battle.clone()
            battle.apply({s: greedy_action(battle, s, rng) for s in battle.decision_sides()})
            turn = battle.turns[-1]
            moves = [e for e in turn["events"] if e["type"] == "move"]
            if len(moves) == 2 and all(turn["actions"][s]["kind"] == "move" for s in ("p1", "p2")):
                slot = pre.active["p2"]
                true = pre.teams["p2"][slot].profile
                self.assertGreater(turn_likelihood(pre, turn, "p1", slot, true, {}), EPS)
                # 把对手速度改成极端值，先后手必然与记录矛盾（除非有先制差）
                slow = pre.clone()
                fast = pre.clone()
                slow.teams["p2"][slot].stats["spe"] = 1
                fast.teams["p2"][slot].stats["spe"] = 9999
                first = moves[0]["user"]
                contradicting = slow if first == "p2" else fast
                pri = {s: contradicting._side(s).priority_of(turn["actions"][s]["move"]) for s in ("p1", "p2")}
                if pri["p1"] == pri["p2"]:
                    value = turn_likelihood(contradicting, turn, "p1", slot, contradicting.teams["p2"][slot].profile, {})
                    # swap_profile 对同一 profile 不替换，所以改过的速度保留
                    self.assertLessEqual(value, EPS)
                    return
        self.skipTest("没有找到双方都出招的回合")

    def test_world_keeps_my_team_and_revealed_species(self):
        library = default_library()
        battle, rng = _hidden_game(4)
        tracker = BeliefTracker("p1", library)
        for _ in range(8):
            if battle.finished:
                break
            tracker.observe(battle)
            battle.apply({s: greedy_action(battle, s, rng) for s in battle.decision_sides()})
        tracker.observe(battle)
        world = tracker.world(battle, random.Random(0))
        for mine, real in zip(world.teams["p1"], battle.teams["p1"]):
            self.assertIs(mine.profile, real.profile)
            self.assertEqual(mine.hp, real.hp)
        species = [species_key(p.profile) for p in world.teams["p2"]]
        self.assertEqual(len(set(species)), 6)
        for slot, sp in tracker.slot_species.items():
            self.assertEqual(species[slot], sp)
            self.assertEqual(world.teams["p2"][slot].fainted, battle.teams["p2"][slot].fainted)


class InfoSetBotTest(unittest.TestCase):
    def test_returns_legal_actions_including_replace(self):
        from seer.belief.bots import InfoSetBot

        bot = InfoSetBot("search1", infer="full", worlds=2, sample=True)
        battle, rng = _hidden_game(5)
        decision = bot.policy(battle, "p1", rng)
        self.assertAlmostEqual(sum(decision["strategy"]), 1.0, places=6)
        self.assertIn(bot(battle, "p1", rng), battle.legal_actions("p1"))
        battle.teams["p1"][0].apply_damage(battle.teams["p1"][0].max_hp)
        battle._resolve_faints()
        action = bot(battle, "p1", rng)
        self.assertEqual(action["kind"], "replace")
        self.assertIn(action, battle.legal_actions("p1"))

    def test_new_game_resets_tracker(self):
        from seer.belief.bots import InfoSetBot

        bot = InfoSetBot("search1", infer="full")
        first, rng = _hidden_game(6)
        bot(first, "p1", rng)
        second, rng = _hidden_game(7)
        bot(second, "p1", rng)
        tracker = bot.tracker(second, "p1")
        self.assertEqual(set(tracker.posterior), {species_key(second.teams["p2"][0].profile)})


if __name__ == "__main__":
    unittest.main()
