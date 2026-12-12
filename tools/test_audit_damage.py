#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audit_damage 的测试。"""

from __future__ import annotations

import random
import unittest
from pathlib import Path

from audit_damage import compare_once, expected_distribution, same_distribution
from seer.engine.combatant import Combatant
from seer.engine.pet import load_pet

PETS = Path(__file__).resolve().parent.parent / "data" / "pets"


class TestAuditDamage(unittest.TestCase):
    def test_known_case_matches(self):
        a = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        b = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        move = a.move_by_name("混沌潮汐")
        name, actual, expect = compare_once(a, b, move, random.Random(0))
        self.assertEqual(name, "混沌潮汐")
        self.assertTrue(same_distribution(actual, expect))

    def test_distribution_sums_to_one(self):
        dist = expected_distribution(100, 150, 559, 454, 1.0, 1.5)
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
