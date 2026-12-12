# -*- coding: utf-8 -*-
from __future__ import annotations

import unittest

from seer.play.server import AI, ME, Game

_TMP = None


def setUpModule():
    """测试里打完的局不要写进真实的 data/records/human。"""
    global _TMP
    import tempfile
    from pathlib import Path

    import seer.play.server as server

    _TMP = tempfile.TemporaryDirectory()
    server._REAL_RECORDS = server.HUMAN_RECORDS
    server.HUMAN_RECORDS = Path(_TMP.name)


def tearDownModule():
    import seer.play.server as server

    server.HUMAN_RECORDS = server._REAL_RECORDS
    _TMP.cleanup()


class GameTest(unittest.TestCase):
    def test_state_hides_ai_information(self):
        game = Game("team:sample_d", "meta:random", "greedy", seed=1)
        state = game.state()
        self.assertEqual(len(state["me"]["team"]), 6)
        self.assertEqual(len(state["ai"]["team"]), 1)  # 只看到首发
        self.assertEqual(state["ai"]["unseen"], 5)
        shown = state["ai"]["team"][0]
        self.assertNotIn("hp", shown)
        self.assertNotIn("moves", shown)
        self.assertIn("hp_ratio", shown)

    def test_full_game_with_replacements(self):
        game = Game("team:sample_d", "meta:random", "greedy", seed=2)
        state = game.state()
        saw_replace = False
        while not state["finished"]:
            legal = state["legal"]
            saw_replace = saw_replace or legal[0]["kind"] == "replace"
            state = game.act(legal[0])
        self.assertTrue(saw_replace)
        self.assertIn(state["result"]["winner"], (ME, AI, "draw"))
        self.assertTrue(game.log[-1]["lines"][-1] in ("你赢了！", "AI 赢了", "平局"))

    def test_finished_game_is_saved(self):
        import tempfile
        from pathlib import Path

        import seer.play.server as server

        old = server.HUMAN_RECORDS
        with tempfile.TemporaryDirectory() as tmp:
            server.HUMAN_RECORDS = Path(tmp)
            try:
                game = Game("team:sample_d", "meta:random", "greedy", seed=11)
                state = game.state()
                while not state["finished"]:
                    state = game.act(state["legal"][0])
                files = list(Path(tmp).glob("*.json"))
                self.assertEqual(len(files), 1)
                self.assertIn('"seed": 11', files[0].read_text(encoding="utf-8"))
            finally:
                server.HUMAN_RECORDS = old

    def test_illegal_action_rejected(self):
        game = Game("team:sample_d", "meta:random", "greedy", seed=3)
        with self.assertRaises(ValueError):
            game.act({"kind": "move", "move": "不存在的技能"})

    def test_ai_thought_masks_unrevealed_pets(self):
        game = Game("team:sample_d", "meta:random", "search1", seed=4)
        state = game.act(game.state()["legal"][0])
        names_hidden = {p.profile.name for i, p in enumerate(game.battle.teams[AI]) if i not in game._revealed_ai_slots()}
        for option in state["ai_last"]["options"]:
            self.assertFalse(any(name in option["text"] for name in names_hidden), option)

    def test_hint_returns_legal_actions(self):
        game = Game("team:sample_d", "meta:random", "greedy", seed=5)
        hint = game.hint()
        legal = game.state()["legal"]
        self.assertTrue(hint["options"])
        self.assertEqual(hint["turn"], 0)
        self.assertIn("summary", hint)
        self.assertTrue(0.0 <= hint["win_prob"] <= 1.0)
        names_hidden = {p.profile.name for i, p in enumerate(game.battle.teams[AI]) if i not in game._revealed_ai_slots()}
        names_hidden -= {p.profile.name for p in game.battle.teams[ME]}  # 双方同名精灵不算泄露
        for pred in hint.get("opponent_pred", []):
            self.assertFalse(any(name in pred["text"] for name in names_hidden), pred)
        for option in hint["options"]:
            self.assertIn(option["action"], legal)
            self.assertTrue(option["reason"], option)
            self.assertTrue(0.0 <= option["win_prob"] <= 1.0)
            self.assertFalse(any(name in option["reason"] for name in names_hidden), option)

    def test_hint_on_finished_game_and_replacement_turn(self):
        game = Game("team:sample_d", "meta:random", "greedy", seed=2)
        state = game.state()
        checked_replace = False
        while not state["finished"]:
            if state["pending"]["me"] and not checked_replace:
                h = game.hint()
                self.assertTrue(h["options"])
                self.assertTrue(all(o["reason"] for o in h["options"]))
                checked_replace = True
            state = game.act(state["legal"][0])
        self.assertTrue(checked_replace)
        done_hint = game.hint()
        self.assertTrue(done_hint.get("finished"))
        self.assertEqual(done_hint["options"], [])

    def test_hint_explains_paralysis_skip_honestly(self):
        game = Game("team:sample_d", "meta:random", "greedy", seed=5)
        game.battle.p1.set_status("paralysis", turns=1)
        hint = game.hint()
        self.assertIn("麻痹", hint["summary"])
        self.assertIn("跳过", hint["summary"])
        move_opts = [o for o in hint["options"] if o["action"].get("kind") == "move"]
        rec_moves = [o for o in move_opts if o["recommended"]]
        self.assertLessEqual(len(rec_moves), 1)
        for opt in move_opts:
            self.assertIn("无法行动", opt["reason"])
            self.assertNotIn("预计直接击倒", opt["reason"])

    def test_move_view_and_hint_reflect_custom_buff_overrides(self):
        from seer.play.explain import explain_hint
        from seer.play.server import pool

        keys = {}
        for k, v in pool().items():
            keys.setdefault(v["name"], []).append(k)
        kalu = next(k for k in keys["卡鲁耶克"] if k.startswith("pets:"))
        info = pool()[kalu]
        moves = {m["name"]: m for m in info["moves"]}
        self.assertEqual(moves["异界幻象"]["power"], 155)
        self.assertIn("50", moves["异界幻象"]["effect"])
        self.assertIn("1/6", moves["超核灵光术"]["effect"])

        rabbit = next(k for k in keys["闪光电击兔"] if k.startswith("meta:"))
        game = Game([kalu], [rabbit], "greedy", seed=1)
        game.battle.p2.hp = 49
        decision = {
            "actions": [{"kind": "move", "move": "异界幻象"}, {"kind": "move", "move": "超核灵光术"}],
            "strategy": [0.5, 0.5],
            "action_values": [0.6, 0.6],
            "opponent_actions": [{"kind": "move", "move": "遍地开花"}],
            "opponent_strategy": [1.0],
            "value": 0.6,
        }
        hint = explain_hint(
            battle=game.battle,
            map_world=game.battle.clone(),
            decision=decision,
            me_side=ME,
            ai_side=AI,
            revealed_ai_slots={0},
            action_text_fn=game._action_text,
        )
        opts = {o["action"]["move"]: o for o in hint["options"]}
        self.assertNotIn("经多步推演综合胜率最高", opts["异界幻象"]["reason"])
        self.assertIn("回复自身体力", opts["超核灵光术"]["reason"])

    def test_hint_uses_belief_mcts_and_exposes_visits(self):
        import random
        from seer.learn.model import DEFAULT_MODEL
        from seer.solve.duct import DUCTBot

        game = Game("team:sample_d", "meta:random", "greedy", seed=5)
        hint = game.hint()
        self.assertTrue(hint["options"])
        if DEFAULT_MODEL.exists():
            self.assertFalse(game.hint_bot.base.matrix_root)
        bot = DUCTBot(sims=12, matrix_root=False)
        dec = bot.policy(game.battle, ME, random.Random(1))
        self.assertEqual(len(dec["action_visits"]), len(dec["actions"]))
        self.assertGreater(sum(dec["action_visits"]), 0.0)


class PvpRulesTest(unittest.TestCase):
    def test_illegal_sample_team_and_custom_teams_rejected(self):
        from seer.play.server import pool

        with self.assertRaises(ValueError):
            Game("team:sample_a", "meta:random", "greedy", seed=9)  # 110 分
        keys = {pool()[k]["species"]: k for k in pool()}
        with self.assertRaises(ValueError):
            Game([keys["300"], keys["125"]], "meta:random", "greedy", seed=9)  # 95 + 80
        with self.assertRaises(ValueError):
            Game([keys["403"]], "meta:random", "greedy", seed=9)  # 禁用
        game = Game([keys["300"], keys["261"]], "meta:random", "greedy", seed=9)  # 95 + 5
        self.assertEqual(game.state()["me"]["points"], 100)


class TeamBuilderTest(unittest.TestCase):
    def test_pool_has_my_pets_and_meta_builds(self):
        from seer.play.server import pool

        items = pool()
        self.assertTrue(any(k.startswith("pets:") for k in items))
        self.assertTrue(any(k.startswith("meta:") for k in items))
        sample = next(iter(items.values()))
        self.assertEqual(len(sample["moves"]), 4)

    def test_custom_team_game_and_duplicate_species(self):
        from seer.play.server import pool

        keys = [k for k in pool() if k.startswith("meta:")]
        chosen, seen = [], set()
        for key in keys:
            species = pool()[key]["species"]
            if species not in seen:
                seen.add(species)
                chosen.append(key)
            if len(chosen) == 6:
                break
        game = Game(chosen, "meta:random", "greedy", seed=6)
        names = [p["name"] for p in game.state()["me"]["team"]]
        self.assertEqual(names, [pool()[k]["name"] for k in chosen])
        dup = [k for k in pool() if pool()[k]["species"] == "306"][:2]
        if len(dup) == 2:
            with self.assertRaises(ValueError):
                Game(dup, "meta:random", "greedy", seed=7)

    def test_save_and_load_team(self):
        import tempfile
        from pathlib import Path

        import seer.play.server as server

        keys = [k for k in server.pool() if k.startswith("pets:")][:3]
        old = server.SAVED_TEAMS
        with tempfile.TemporaryDirectory() as tmp:
            server.SAVED_TEAMS = Path(tmp) / "teams.json"
            try:
                server.save_team("测试队", keys)
                self.assertIn("saved:测试队", server.team_options())
                game = Game("saved:测试队", "team:sample_d", "greedy", seed=8)
                self.assertEqual(len(game.state()["me"]["team"]), 3)
                server.delete_team("测试队")
                self.assertNotIn("saved:测试队", server.team_options())
            finally:
                server.SAVED_TEAMS = old


if __name__ == "__main__":
    unittest.main()
