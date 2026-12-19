"""Exact continuation and frozen-species regression tests on a small CPU run."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch

from experiment import preset,run


class TrainingTests(unittest.TestCase):
    def test_resume_and_freezing(self):
        torch.set_num_threads(1)
        Path('.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir='.tmp',prefix='training_test_') as temporary:
            root=Path(temporary)
            job=preset()
            job.update(amp=False,total_steps=32,checkpoint_every=1)
            job['environment'].update(batch_size=2,device='cpu',max_steps=12,hidden_size=32)
            job['ppo'].update(rollout_steps=8,sequence_length=4,minibatches=2,ppo_epochs=1)
            run(root/'whole',deepcopy(job))
            partial=deepcopy(job)
            partial['total_steps']=16
            run(root/'partial',partial)
            resumed=deepcopy(job)
            resumed.update(source=str(root/'partial/checkpoints/latest.pt'),resume=True)
            run(root/'resumed',resumed)
            def checkpoint(name,kind='latest'):
                return torch.load(root/name/'checkpoints'/f'{kind}.pt',map_location='cpu',weights_only=True)
            whole,again=checkpoint('whole'),checkpoint('resumed')
            for species in ('prey','predator'):
                for name,value in whole[species+'_model'].items():
                    self.assertTrue(torch.equal(value,again[species+'_model'][name]),name)
            for name,value in whole['runtime']['world'].items():
                other=again['runtime']['world'][name]
                self.assertTrue(torch.equal(value,other) if isinstance(value,torch.Tensor) else value==other,name)
            # The scripted-wolf stage never trains its neural policy.
            initial=checkpoint('whole','initial')
            for name,value in whole['predator_model'].items():
                self.assertTrue(torch.equal(value,initial['predator_model'][name]))
            listen=deepcopy(job)
            listen['environment'].update(stage='listen',channel_mode='open')
            listen.update(source=str(root/'whole/checkpoints/latest.pt'),total_steps=16)
            run(root/'listen',listen)
            trained=checkpoint('listen')
            for name,value in whole['prey_model'].items():
                self.assertTrue(torch.equal(value,trained['prey_model'][name]))
            self.assertTrue(any(not torch.equal(v,trained['predator_model'][k])
                                for k,v in whole['predator_model'].items()))


if __name__=='__main__':
    unittest.main()
