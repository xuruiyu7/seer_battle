#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""首发选择测试。"""

from __future__ import annotations

import unittest
from pathlib import Path

from seer.engine.pet import load_pet
from seer.sim.lead import choose_lead, choose_lead_vs

PETS = Path(__file__).resolve().parents[2] / "data" / "pets"


class TestLead(unittest.TestCase):
    def test_grass_beats_water_as_lead(self):
        water = load_pet(PETS / "359_布林克克.yaml")
        grass = load_pet(PETS / "303_丽莎布布.yaml")
        opponent = load_pet(PETS / "306_鲁斯王_a.yaml")
        index, scores = choose_lead([water, grass], [opponent], games=10, seed=1)
        self.assertEqual(index, 1)  # 草系对水系更优
        self.assertEqual(len(scores), 2)
        self.assertGreater(scores[1], scores[0])

    def test_scores_match_length(self):
        team = [load_pet(PETS / "300_谱尼.yaml"), load_pet(PETS / "306_鲁斯王_a.yaml")]
        opponents = [load_pet(PETS / "303_丽莎布布.yaml"), load_pet(PETS / "070_雷伊.yaml")]
        index, scores = choose_lead(team, opponents, games=2, seed=2)
        self.assertIn(index, (0, 1))
        self.assertEqual(len(scores), 2)


    def test_lead_vs_known_team(self):
        water = load_pet(PETS / "359_布林克克.yaml")
        grass = load_pet(PETS / "303_丽莎布布.yaml")
        enemy = [
            load_pet(PETS / "306_鲁斯王_a.yaml"),
            load_pet(PETS / "729_鱼龙王.yaml"),
        ]
        index, _scores = choose_lead_vs([water, grass], enemy, games=5, seed=3)
        self.assertEqual(index, 1)  # 对水系队，草系首发更优


if __name__ == "__main__":
    unittest.main()
