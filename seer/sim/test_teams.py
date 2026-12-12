#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""队伍加载测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from seer.sim.teams import TEAM_DIR, load_team, load_teams


class TestTeams(unittest.TestCase):
    def test_load_sample_team(self):
        team = load_team(TEAM_DIR / "sample_a.yaml")
        self.assertEqual(len(team), 6)
        self.assertEqual(team.members[0].name, "谱尼")
        self.assertEqual(team.name, "样本队A（均衡）")

    def test_load_all_teams(self):
        teams = load_teams()
        self.assertGreaterEqual(len(teams), 2)
        for team in teams.values():
            self.assertEqual(len(team), 6)

    def test_wrong_size_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text("name: bad\nmembers:\n  - 300\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_team(path)

    def test_unknown_pet_raises(self):
        text = "name: bad\nmembers:\n" + "".join("- 999999\n" for _ in range(6))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad2.yaml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                load_team(path)


if __name__ == "__main__":
    unittest.main()
