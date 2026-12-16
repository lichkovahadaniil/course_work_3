"""Run with python -B -m unittest -v test_env."""

import os
import time
import unittest

import torch

from config import EnvConfig
from env import BatchedPredatorPreyEnv


DEVICE = os.environ.get("COURSE_TEST_DEVICE", "cuda")


class EnvironmentTest(unittest.TestCase):
    def check_observation(self, obs, batch, device):
        for species, n, side in ((obs.prey, 6, 7), (obs.predator, 3, 9)):
            for tensor, shape, dtype in (
                (species.vision, (batch, n, 4, side, side), torch.float32),
                (species.self_state, (batch, n, 13), torch.float32),
                (species.messages, (batch, n, 8, 11), torch.float32),
                (species.msg_mask, (batch, n, 8), torch.bool),
            ):
                self.assertEqual(tensor.shape, shape)
                self.assertEqual(tensor.dtype, dtype)
                self.assertEqual(tensor.device, device)

    def test_100_random_steps_and_fps(self):
        cfg = EnvConfig(device=DEVICE)
        env = BatchedPredatorPreyEnv(cfg)
        device = env.positions.device
        shape = (120, cfg.batch_size, cfg.n_agents)
        rng = torch.Generator(device=device).manual_seed(123)
        moves = torch.randint(0, 5, shape, generator=rng, device=device).unbind()
        messages = torch.randint(0, 8, shape, generator=rng, device=device).unbind()
        self.check_observation(env.reset(), cfg.batch_size, device)

        for move, msg in zip(moves[:20], messages[:20]):
            env.step(move, msg)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for move, msg in zip(moves[20:], messages[20:]):
            obs, rewards, terminated, info = env.step(move, msg)
            self.check_observation(obs, cfg.batch_size, device)
            for tensor, tail, dtype in (
                (rewards, (9,), torch.float32),
                (terminated, (), torch.bool),
                (info.caught, (6,), torch.bool),
                (info.predator_catches, (3,), torch.long),
                (info.food_eaten, (6,), torch.long),
                (info.rnn_reset, (9,), torch.bool),
            ):
                self.assertEqual(tensor.shape, (cfg.batch_size, *tail))
                self.assertEqual(tensor.dtype, dtype)
                self.assertEqual(tensor.device, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        world_fps = 100 * cfg.batch_size / elapsed
        print(
            f"\n{device}: {100 / elapsed:,.1f} batched steps/s, "
            f"{world_fps:,.0f} world steps/s ({elapsed:.3f}s for 100 batched steps)",
            flush=True,
        )
        self.assertTrue(torch.isfinite(rewards).all().item())
        self.assertFalse(terminated.any().item())

        # The environment alone must beat the 30-minute budget for 5M world steps.
        floor = 5_000_000 / (30 * 60) if device.type == "cuda" else 0
        self.assertGreater(world_fps, floor)

    def layout(self, **options):
        env = BatchedPredatorPreyEnv(EnvConfig(batch_size=1, device=DEVICE, **options))
        env.positions[:] = env._tensor(
            [[[0, 0], [6, 0], [7, 0], [8, 0], [9, 0], [10, 0], [10, 1], [10, 2], [14, 14]]]
        )
        env.food_cells[:] = env._tensor([[[32, 33, 47, 48], [64, 65, 79, 80]]])
        return env

    def test_channel_and_wall(self):
        for mode in ("open", "closed"):
            env = self.layout(channel_mode=mode)
            obs, _, _, _ = env.step(
                env._tensor([[3, 0, 0, 0, 0, 0, 0, 0, 0]]),
                env._tensor([[7, 0, 0, 0, 0, 1, 2, 0, 3]]),
            )
            self.assertEqual(env.positions[0, 0].tolist(), [0, 0])
            self.assertEqual(obs.prey.vision[0, 0, 0, 3, 2].item(), 1.0)
            mask = obs.prey.msg_mask[0, 0]
            features = obs.prey.messages[0, 0, mask]
            # Same-species sender at distance 10 is heard, the predator just
            # beyond 10 is out of range, and the receiver never hears itself.
            self.assertEqual(features.shape, (1, 11))
            self.assertEqual(features[0, :8].argmax().item(), 1)
            self.assertEqual(features[0, 8:].tolist(), [1.0, 0.0, 1.0])
            self.assertEqual(obs.predator.msg_mask[0, 0, 5].item(), mode == "open")
            self.assertEqual(torch.count_nonzero(obs.prey.messages[0, 0, ~mask]).item(), 0)

    def test_capture_food_rewards_and_reset(self):
        env = self.layout(c_signal=0.1, max_steps=2)
        env.positions[0, 0] = env._tensor([10, 1])
        env.positions[0, 1] = env._tensor([2, 2])
        env.positions[0, 7] = env.positions[0, 6]
        env.food_alive[0, 0, 1:] = False
        env.prey_energy[0, 0] = 5.0
        actions = env._tensor([[0] * 9])
        obs, rewards, terminated, info = env.step(
            actions, env._tensor([[1, 0, 0, 0, 0, 0, 1, 0, 0]])
        )
        self.assertEqual(info.caught.tolist(), [[True, False, False, False, False, False]])
        self.assertEqual(info.predator_catches.tolist(), [[1, 0, 0]])
        self.assertEqual(info.food_eaten.tolist(), [[0, 1, 0, 0, 0, 0]])
        self.assertAlmostEqual(rewards[0, 0].item(), 0.8 * -2.1 + 0.2 * 1.05 / 5, places=5)
        self.assertAlmostEqual(rewards[0, 6].item(), 2.89, places=5)
        self.assertEqual(env.prey_energy[0, :2].tolist(), [1.0, 2.0])
        self.assertTrue(info.rnn_reset[0, 0].item())
        self.assertFalse(terminated.item())
        self.assertEqual(obs.prey.self_state[0, 0, 5:].argmax().item(), 0)
        self.assertEqual(env.food_alive.sum().item(), 8)
        cells = env._ids(env.positions)[0].tolist()
        self.assertNotIn(cells[0], cells[1:])
        self.assertTrue(set(cells).isdisjoint(env.food_cells.flatten().tolist()))

        obs, _, terminated, info = env.step(actions, actions)
        self.assertTrue(terminated.item())
        self.assertTrue(info.rnn_reset.all().item())
        self.assertFalse(obs.prey.msg_mask.any().item())
        self.assertEqual(env.elapsed_steps, 0)


if __name__ == "__main__":
    unittest.main()
