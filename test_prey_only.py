"""Check no-predator hunger, reward independence and acoustic modes."""
import unittest
import numpy as np
from dataclasses import asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from config import research,PPOConfig
from env import BatchedPredatorPreyEnv
from models import PreyNet
from symbolic_env import SymbolicConfig,SymbolicPolicy
from prey_train import load_initial_weights,message_entropy_coefficient
from prey_report import episode_delta
from prey_gap_packet_eval import packet_interval


class PreyOnlyTests(unittest.TestCase):
    def test_optional_entropy_schedule_and_constant_default(self):
        self.assertEqual(message_entropy_coefficient(.02,None,800,1000),.02)
        self.assertAlmostEqual(message_entropy_coefficient(.02,.001,0,1000),.02)
        self.assertAlmostEqual(message_entropy_coefficient(.02,.001,400,1000),.0105)
        self.assertAlmostEqual(message_entropy_coefficient(.02,.001,800,1000),.001)
        self.assertAlmostEqual(message_entropy_coefficient(.02,.001,1200,1000),.001)
        with self.assertRaises(ValueError):
            message_entropy_coefficient(.02,.03,0,1000)

    def test_zero_discordance_has_nonzero_uncertainty(self):
        x=np.ones(100)
        mean,low,high=episode_delta(x,x)
        self.assertEqual(mean,0.)
        self.assertLess(low,0.)
        self.assertGreater(high,0.)
        _,count_low,count_high=episode_delta(x*2,x*2,max_abs_delta=10)
        self.assertAlmostEqual(count_high,10*high)
        self.assertAlmostEqual(count_low,10*low)
        packet=packet_interval(np.zeros(100),np.arange(100),100)
        self.assertLess(packet['ci95'][0],0.)
        self.assertGreater(packet['ci95'][1],0.)

    def test_weights_only_initialization_accepts_environment_change_and_rejects_shape_change(self):
        root=Path(__file__).resolve().parent
        cfg=research(batch_size=1,n_pred=0,device='cpu',scenario='information_gap_blind_fixed_urgent',max_steps=16)
        other=replace(cfg,scenario='standard',max_steps=600)
        p=PPOConfig()
        original=PreyNet(cfg.prey_vision,True,cfg)
        target=PreyNet(other.prey_vision,True,other)
        with TemporaryDirectory(dir=root/'.tmp') as folder:
            path=Path(folder)/'weights.pt'
            torch.save(dict(format_version='prey-only-v1',env_config=asdict(cfg),
                            ppo_config=asdict(p),prey_model=original.state_dict()),path)
            load_initial_weights(target,other,p,path,root,'cpu')
            for name,value in original.state_dict().items():
                self.assertTrue(torch.equal(value,target.state_dict()[name]),name)
            incompatible=replace(other,symbols=4)
            with self.assertRaises(ValueError):
                load_initial_weights(target,incompatible,p,path,root,'cpu')

    def test_symbolic_weights_can_initialize_compatible_unmasked_prey_network(self):
        root=Path(__file__).resolve().parent
        symbolic=SymbolicConfig(batch_size=1,device='cpu',seed=42,task='maze',require_message=True)
        source=SymbolicPolicy(symbolic)
        cfg=research(batch_size=1,n_pred=0,device='cpu',prey_vision=2,
                     scenario='information_gap_blind_fixed_urgent',max_steps=16)
        target=PreyNet(cfg.prey_vision,True,cfg)
        p=PPOConfig()
        with TemporaryDirectory(dir=root/'.tmp') as folder:
            path=Path(folder)/'symbolic.pt'
            torch.save(dict(format_version='symbolic-v1',config=asdict(symbolic),
                            ppo_config=asdict(p),model=source.state_dict()),path)
            load_initial_weights(target,cfg,p,path,root,'cpu')
            for name,value in source.state_dict().items():
                self.assertTrue(torch.equal(value,target.state_dict()[name]),name)
            self.assertIs(type(target),PreyNet)

    def test_hunger_and_life_boundary(self):
        cfg=research(batch_size=1,n_prey=2,n_pred=0,device='cpu')
        env=BatchedPredatorPreyEnv(cfg)
        env.positions[:]=torch.tensor([[[0,0],[14,14]]])
        env.age[0]=torch.tensor([46,0])
        action=torch.zeros((1,2),dtype=torch.long)
        _,reward,_,info=env.step(action,action)
        self.assertEqual(info.starved.tolist(),[[True,False]])
        self.assertEqual(info.rnn_reset.tolist(),[[True,False]])
        self.assertAlmostEqual(reward[0,0].item(),-5.)
        self.assertAlmostEqual(reward[0,1].item(),.01,places=5)

    def test_radius_and_geometry(self):
        for mode in ('none','bearing','exact'):
            cfg=research(batch_size=1,n_prey=2,n_pred=0,device='cpu',
                         sound_radius=5.,message_geometry=mode)
            env=BatchedPredatorPreyEnv(cfg,trace_messages=True)
            env.positions[:]=torch.tensor([[[1,1],[4,5]]])
            env.just_born.zero_()
            msg=torch.tensor([[1,0]])
            observation=env._observe(env.positions,msg)
            self.assertTrue(observation.prey.msg_mask[0,1,0])
            geometry=observation.prey.messages[0,1,0,-3:]
            if mode=='none':
                self.assertEqual(geometry.abs().sum().item(),0.)
            elif mode=='bearing':
                torch.testing.assert_close(geometry,torch.tensor([-.6,-.8,0.]))
            else:
                torch.testing.assert_close(geometry,torch.tensor([-.6,-.8,1.]))
            env.positions[0,1]=torch.tensor([4,6])
            observation=env._observe(env.positions,msg)
            self.assertFalse(observation.prey.msg_mask[0,1,0])
            self.assertEqual(observation.prey.messages[0,1].abs().sum().item(),0.)


if __name__=='__main__':
    unittest.main()
