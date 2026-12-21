"""Integration checks using the project checkpoints when available."""
import unittest
from pathlib import Path

import torch
from ecosystem import Ecosystem, WOLF


@unittest.skipUnless(WOLF.exists() and (Path(__file__).parent / 'runs/hare_calls_v3_42/hares.pt').exists(),
                     'Requires trained hare and wolf weights')
class MapTests(unittest.TestCase):
    def test_nearest_source_and_no_species_filter(self):
        w = Ecosystem()
        e = w.env
        e.positions[0, 0] = torch.tensor([7, 7])
        e.positions[0, 1] = torch.tensor([3, 7])
        e.positions[0, -1] = torch.tensor([7, 10])
        msg = torch.zeros_like(e._prev_msg)
        msg[0, 1], msg[0, -1] = 2, 1
        w.obs = e._observe(e.positions, msg)
        w.receive()
        self.assertEqual(w.sound[0, 0].argmax().item(), 1)
        self.assertEqual(w.source[0, 0].tolist(), [7, 10])
        e.broadcast = False
        w.obs = e._observe(e.positions, msg)
        w.receive()
        self.assertEqual(w.sound[0, 0].argmax().item(), 2)

    def test_independent_wolves_and_reset(self):
        w = Ecosystem(batch=3, wolves=3, patches=3, steps=10)
        w.history[0, 2, 1, 1] = 1
        self.assertFalse(w.history[:, :2].any())
        self.assertFalse(w.history[1:].any())
        for _ in range(10):
            _, done, _ = w.step()
        self.assertTrue(done.all())
        for memory in (w.history, w.phase, w.ttl, w.follow, w.cooldown):
            self.assertFalse(memory.any())

    def test_map_with_both_real_and_false_food_calls(self):
        w = Ecosystem(seed=91, steps=600)
        found = set()
        for _ in range(600):
            events, _, _ = w.step()
            for key in ('ate_near_call', 'survived_warning', 'caught_after_lure'):
                if events[key].any():
                    found.add(key)
            if len(found) == 3:
                break
        self.assertEqual(len(found), 3)
