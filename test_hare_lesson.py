"""Regression checks for the two-hare curriculum."""
import unittest

import torch

from hare_lesson import HarePolicy, Lesson


class TestHareLesson(unittest.TestCase):
    def test_only_scout_sees_event(self):
        for far in (False, True):
            env = Lesson(256, 13, 'cpu', far)
            obs = env.start()
            cue = obs.vision[:, 0, 1::2].amax((-2, -1)).bool()
            self.assertTrue(torch.equal(cue[:, 0], ~env.danger))
            self.assertTrue(torch.equal(cue[:, 1], env.danger))
            self.assertFalse(obs.vision[:, 1, 1::2].any())
            self.assertEqual(env.direction.unique(dim=0).size(0), 4)
            self.assertTrue((env.positions[:, 0] != env.positions[:, 2]).any(-1).all())

    def test_intervention_changes_symbol_only(self):
        model = HarePolicy()
        with torch.no_grad():
            model.sender[-1].weight.zero_()
            model.sender[-1].bias.copy_(torch.tensor([0., 1., 0.]))
        def first(mode):
            env = Lesson(128, 31, 'cpu')
            result = env.episode(model, mode, random_actions=False)
            return result[5][0]
        normal, swapped, muted = map(first, ('normal', 'swapped', 'muted'))
        self.assertFalse(muted.any())
        self.assertFalse(normal[..., :3].any())
        self.assertTrue(torch.equal(normal[..., 3], swapped[..., 4]))
        self.assertTrue((normal[..., 3].amax(-1) > .9).all())
        self.assertFalse(swapped[..., 3].any())

    def test_catch_uses_real_grid(self):
        env = Lesson(128, 31, 'cpu')
        env.start()
        idle = torch.zeros_like(env._prev_move)
        lost = torch.zeros_like(env.danger)
        for _ in range(5):
            move = idle.clone()
            move[:, 2] = env.chase()
            lost |= env.step(move, idle)[3].caught[:, 1]
        self.assertTrue(torch.equal(lost, env.danger))
