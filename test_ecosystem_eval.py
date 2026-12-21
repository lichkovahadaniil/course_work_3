import unittest
import numpy as np
import torch
from ecosystem import Ecosystem, WOLF
from ecosystem_eval import Control, paired
from ecosystem_packet_eval import simulate


class EvaluationTests(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(paired([3,4,5],[1,2,3]),[2.,2.,2.])
        with self.assertRaises(ValueError):
            paired([1],[1])

    @unittest.skipUnless(WOLF.exists(), 'Needs trained checkpoint')
    def test_control_does_not_change_normal(self):
        original = Ecosystem(batch=8)
        baseline = Control('normal',batch=8)
        silent = Control('mute',batch=8)
        for _ in range(20):
            for w in (original,baseline,silent):
                w.step()
            self.assertTrue(torch.equal(original.env.positions,baseline.env.positions))
            self.assertTrue(torch.equal(original.messages,baseline.messages))
            self.assertFalse(silent.messages.any())

    @unittest.skipUnless(WOLF.exists(), 'Needs trained checkpoint')
    def test_same_event_selected_before_response(self):
        settings = dict(batch=32, steps=24, seed=21)
        for event in ('food','alarm','wolf'):
            ids, data = simulate(settings,'normal',event)
            self.assertTrue((ids[:,0] >= 0).any())
            for mode in ('drop','swap'):
                selected, outcomes = simulate(settings,mode,event)
                np.testing.assert_array_equal(ids,selected)
                self.assertTrue(np.isin(outcomes,[0,1]).all())
