"""Checks of information flow, action symmetry and the scripted pursuit."""
import unittest

import torch

from wolf_lesson import Ambush, WolfCaller


class TestWolfLesson(unittest.TestCase):
    def test_no_dictionary_input(self):
        wolf = WolfCaller()
        history = torch.zeros(3, 3, 2, dtype=torch.long)
        initial = wolf(history)
        self.assertTrue(torch.equal(initial, initial[:, :1].expand_as(initial)))
        wolf.remember(history, torch.arange(3), torch.tensor([False, True, False]))
        self.assertEqual(history.sum().item(), 3)
        self.assertEqual(history[1, 1, 1].item(), 1)
        self.assertEqual(history[2, 2, 0].item(), 1)
        self.assertTrue(torch.allclose(wolf(history.flip(1)), wolf(history).flip(1)))

    def test_false_call_through_shared_channel(self):
        for far in (False, True):
            env = Ambush(96, 9, 'cpu', far)
            env.start()
            idle = torch.zeros_like(env._prev_move)
            msg = idle.clone()
            msg[:, 2] = torch.arange(96) % 3
            obs = env.step(idle, msg)[0]
            self.assertFalse(obs.prey.vision[:, 1, 1::2].any())
            self.assertFalse(obs.predator.vision[:, 0, 1].any())
            heard = obs.prey.messages[:, 1].sum(1)
            self.assertTrue(torch.equal(heard[:, :3].argmax(1), msg[:, 2]))
            self.assertFalse(heard[::3].any())
            delta = env.positions[:, 2] - env.positions[:, 1]
            active = msg[:, 2] > 0
            self.assertTrue(torch.equal(heard[active, 3:5] * 8, delta[active].float()))
            env.broadcast = False
            self.assertFalse(env.step(idle, msg)[0].prey.msg_mask.any())

    def test_pursuit_does_not_use_hidden_target_or_swap(self):
        env = Ambush(3, 9, 'cpu')
        env.start()
        env.positions[:, 2] = env.positions[:, 1] + torch.tensor([[1, 0], [4, 0], [5, 0]])
        obs = env._observe(env.positions, env._prev_msg)
        self.assertEqual(env.pursuit(obs).tolist(), [0, 3, 0])
