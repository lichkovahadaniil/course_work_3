"""Research checks that cover life boundaries and paired interventions."""
import unittest
import numpy as np
import torch

from config import research, PPOConfig
from env import BatchedPredatorPreyEnv
from metrics import task_metrics
from trust import paired, interval


class MessageBlindPolicy:
    """A control policy whose outcomes cannot depend on a packet."""
    def reset_memory(self,batch):
        self.prey_memory=torch.zeros(batch,6,1)
        self.predator_memory=torch.zeros(batch,1,1)

    def prey(self,obs,memory):
        shape=obs.self_state.shape[:-1]
        return torch.zeros(*shape,5),None,None,memory

    def act(self,obs):
        batch=obs.prey.self_state.shape[0]
        return torch.randint(5,(batch,7)),torch.ones((batch,7),dtype=torch.long)

    def clear_memory(self,reset):
        pass


class AnalysisTests(unittest.TestCase):
    def test_paired_blind_control(self):
        torch.set_num_threads(1)
        report,samples=paired(MessageBlindPolicy(),research(device='cpu',batch_size=16,max_steps=62),return_samples=True)
        self.assertGreater(len(samples),0)
        self.assertEqual(samples.shape[1],20)
        for value in report.values():
            for metric in ('approach_deleted','approach_swapped','capture10_deleted','target_food15_deleted'):
                if value.get(metric):
                    self.assertEqual(value[metric]['mean'],0.,metric)
        # The random streams also agree for multi-step outcomes.
        np.testing.assert_allclose(samples[:,6:10],samples[:,14:18],equal_nan=True)

    def test_life_boundaries(self):
        # One hunger death on step 2, then a capture on step 5.
        caught=np.zeros((1,5,1),dtype=bool)
        starved=np.zeros((1,5,2),dtype=bool)
        starved[0,1,0]=True
        caught[0,4,0]=True
        data=dict(caught=caught,starved=starved,food_eaten=np.zeros_like(caught),
                  helped=np.zeros_like(caught),prey_msg=np.zeros_like(caught),predator_msg=np.zeros_like(caught))
        result=task_metrics(data)
        self.assertEqual(result['completed_lives'],2)
        self.assertEqual(result['completed_lifetime_steps'],2.5)
        self.assertEqual(result['prey_lifetime_until_capture_steps'],3.)

    def test_generation_tracking(self):
        e=BatchedPredatorPreyEnv(research(device='cpu',batch_size=2))
        before=e.food_generation.clone()
        e.food_alive[:,0]=False
        e._refresh_food()
        self.assertTrue(torch.equal(e.food_generation[:,0],before[:,0]+1))
        self.assertTrue(torch.equal(e.food_generation[:,1],before[:,1]))

    def test_invalid_parameters(self):
        for params in (dict(lr=-1),dict(gamma=1.1),dict(gae_lambda=float('nan')),
                       dict(sequence_length=1.5),dict(max_grad_norm=0)):
            with self.assertRaises(ValueError):
                PPOConfig(**params)
        with self.assertRaises(ValueError):
            research(c_signal=float('nan'))

    def test_one_cluster_has_no_interval(self):
        self.assertIsNone(interval(np.array([1.,2.]),np.array([0,0]),1)['ci95'])


if __name__=='__main__':
    unittest.main()
