# -*- coding: utf-8 -*-
import unittest

from seer.sim.damage_pipeline import PHASES, DamageContext, DamagePipeline


def ctx(damage=100):
    return DamageContext(attacker=None, defender=None, damage=damage, move_type="普通", category="physical")


class TestDamagePipeline(unittest.TestCase):
    def test_phase_order(self):
        self.assertEqual(PHASES[0], "GUARD_DETECT")
        self.assertEqual(PHASES[-1], "FINAL_CORRECT")
        self.assertLess(PHASES.index("REDUCE_TRAIT"), PHASES.index("FLOOR"))
        self.assertLess(PHASES.index("FLOOR"), PHASES.index("CAP"))
        self.assertLess(PHASES.index("CAP"), PHASES.index("BLOCK"))

    def test_amp_then_reduce(self):
        pipeline = DamagePipeline()
        pipeline.register("AMP", lambda c: setattr(c, "damage", c.damage * 1.5))
        pipeline.register("REDUCE_TRAIT", lambda c: setattr(c, "damage", c.damage * 0.9))
        self.assertEqual(pipeline.run(ctx(100)), 135)

    def test_floor_then_cap(self):
        pipeline = DamagePipeline()
        pipeline.register("FLOOR", lambda c: setattr(c, "damage", max(c.damage, 100)))
        pipeline.register("CAP", lambda c: setattr(c, "damage", min(c.damage, 50)))
        self.assertEqual(pipeline.run(ctx(10)), 50)

    def test_block_last(self):
        pipeline = DamagePipeline()
        pipeline.register("BLOCK", lambda c: setattr(c, "damage", 0))
        self.assertEqual(pipeline.run(ctx(999)), 0)

    def test_clamped_to_zero(self):
        pipeline = DamagePipeline()
        pipeline.register("REDUCE_PCT", lambda c: setattr(c, "damage", c.damage - 500))
        self.assertEqual(pipeline.run(ctx(100)), 0)


if __name__ == "__main__":
    unittest.main()
