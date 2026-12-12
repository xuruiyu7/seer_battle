# -*- coding: utf-8 -*-
import unittest
from pathlib import Path

from seer.engine.pet import load_pet
from seer.solve.move_damage import hits_range, move_damage_distribution

ROOT = Path(__file__).resolve().parents[2]


class TestMoveDamage(unittest.TestCase):
    def test_hits_range(self):
        self.assertEqual(hits_range({"effect": "1回合做5~8次攻击"}), (5, 8))
        self.assertEqual(hits_range({"effect": "做3次攻击"}), (3, 3))
        self.assertEqual(hits_range({"effect": ""}), (1, 1))

    def test_multihit_mean(self):
        a = load_pet(ROOT / "data" / "pets" / "125_萨格罗斯.yaml")
        b = load_pet(ROOT / "data" / "pets" / "804_迪符特.yaml")
        move = next(m for m in a.moves if m["name"] == "牙连绝袭击")
        dist = move_damage_distribution(a, b, move)
        mean = sum(d * p for d, p in dist.items())
        # 5 段 × 单段约 40–60 → 均值应在 200–450
        self.assertGreater(mean, 200)
        self.assertLess(mean, 450)


if __name__ == "__main__":
    unittest.main()
